"""Portfolio simulator: signal -> target weights -> daily returns.

Timing (no look-ahead):
  * A decision on day t uses the signal row t, which is built from data up to the close of t.
  * The trade happens on day t+1, at the open (next_open) or the close (next_close).
  * Between rebalances positions are held as shares, so weights drift with prices.
Costs are charged on traded value. Borrowing costs are charged daily when set.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from . import ops

DAYS = 252


@dataclass
class SimResult:
    returns: np.ndarray        # (T,) daily net return; 0 before the first trade
    turnover: np.ndarray       # (T,) traded value / equity on each day (buys + sells)
    gross: np.ndarray          # (T,) long + short exposure at the close
    net: np.ndarray            # (T,) long - short exposure at the close
    decision_rows: np.ndarray  # (K,) rows whose signal was used
    trade_rows: np.ndarray     # (K,) rows where the trade happened (decision row + 1)
    weights: np.ndarray        # (K, N) weights actually set at each trade
    scales: np.ndarray         # (K,) vol-target scale applied


# ------------------------------------------------------------------- targets

def _cap(w: np.ndarray, gross: float, cap: float) -> np.ndarray:
    """Scale positive raw weights to sum to `gross`, no weight above `cap`."""
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if w.sum() <= 0:
        w = np.ones_like(w)
    out = np.zeros_like(w)
    free = np.ones(len(w), bool)
    left = gross
    for _ in range(len(w)):
        tot = w[free].sum()
        if tot <= 0 or left <= 0:
            break
        trial = w * left / tot
        over = free & (trial > cap + 1e-12)
        if not over.any():
            out[free] = trial[free]
            break
        out[over] = cap
        left -= cap * over.sum()
        free &= ~over
    return out


class RebalanceContext:
    """What a custom constraint function is given at one rebalance: the decision day and
    everything before it. Nothing after the decision day is reachable from here."""

    def __init__(self, panel, t, signal_row, eligible, prev_target, spec):
        self._panel, self._t = panel, int(t)
        self.date = panel.dates[t]                # the decision day (numpy datetime64)
        self.tickers = panel.tickers              # column order of every array below
        self.signal = signal_row.copy()           # the formula's score per stock; NaN = none
        self.eligible = eligible.copy()           # True = in the universe with a score today
        self.prev_target = prev_target.copy()     # the weights set at the previous rebalance
        self.settings = spec

    def field(self, name: str) -> np.ndarray:
        """One value per stock for the decision day, e.g. field('close') or field('sector')."""
        return self._panel.field(name)[self._t].copy()

    def history(self, name: str, days: int) -> np.ndarray:
        """The last `days` rows of a field up to and including the decision day (days x stocks)."""
        return self._panel.field(name)[max(0, self._t - int(days) + 1):self._t + 1].copy()

    def label_names(self, name: str) -> dict:
        """Code -> name for a label field, e.g. label_names('sector')."""
        return self._panel.label_names.get(name, {})


def _hard_limits(w: np.ndarray, c) -> np.ndarray:
    """Final clamp to the settings' limits. Built-in weights already satisfy them; this is
    what keeps a custom constraint function from breaking them."""
    w = np.clip(w, -c.max_weight, c.max_weight)
    lo, hi = c.net_exposure
    net = w.sum()
    if net > hi + 1e-12:
        longs = w[w > 0].sum()
        if longs > 0:
            w = np.where(w > 0, w * max(longs - (net - hi), 0.0) / longs, w)
    elif net < lo - 1e-12:
        shorts = -w[w < 0].sum()
        if shorts > 0:
            w = np.where(w < 0, w * max(shorts - (lo - net), 0.0) / shorts, w)
    g = np.abs(w).sum()
    if g > c.max_gross + 1e-12:
        w = w * (c.max_gross / g)
    return w


def _signal_weights(s: np.ndarray, elig: np.ndarray, a, c) -> np.ndarray:
    """Whole-universe weights in proportion to the normalized score."""
    w = np.zeros(len(s))
    idx = np.flatnonzero(elig)
    if len(idx) < 2:
        return w
    x = s[idx]
    if a.normalize == "rank":
        x = ops.rank(x[None, :])[0]
    elif a.normalize == "zscore":
        sd = x.std(ddof=1)
        if not sd > 0:
            return w
        x = np.clip((x - x.mean()) / sd, -a.zscore_clip, a.zscore_clip)
    if a.mode == "long_only":
        x = x - x.min()                                   # lowest score gets zero
        if x.max() > 0:
            w[idx] = _cap(x, a.gross_long, c.max_weight)
    else:
        x = x - x.mean()                                  # weights sum to zero
        pos, neg = np.where(x > 0, x, 0.0), np.where(x < 0, -x, 0.0)
        if pos.sum() > 0 and neg.sum() > 0:
            w[idx] = _cap_side(pos, a.gross_long, c.max_weight) - _cap_side(neg, a.gross_short, c.max_weight)
    return w


def _cap_side(raw: np.ndarray, gross: float, cap: float) -> np.ndarray:
    """_cap for a side where some names have zero raw weight and must stay at zero."""
    out = np.zeros_like(raw)
    live = raw > 0
    out[live] = _cap(raw[live], gross, cap)
    return out


def build_targets(signal: np.ndarray, panel, spec, start: int, mask: np.ndarray | None = None):
    """Target weights for every rebalance. Returns (decision_rows, targets[K, N]).

    Row t of `signal` and of `mask` may only depend on data up to day t. Ties are broken by
    column order. Order of steps at each rebalance: universe -> allocation style -> max_weight
    -> custom_constraints (if the campaign script defines one) -> hard limits."""
    a, c = spec.allocation, spec.constraints
    T, N = signal.shape
    first = max(start - 1, 0)
    rows = np.arange(first, T - 1, a.rebalance_days)
    targets = np.zeros((len(rows), N))
    close = panel.close
    need_vol = a.style == "top_n" and a.weighting in ("invvol", "sqrt_tilt")
    vol = ops.ts_std(panel.field("returns"), 60) if need_vol else None
    hook = spec.custom_constraints
    prev = np.zeros(N)

    def side_weights(idx, t, gross):
        if len(idx) == 0:
            return np.zeros(0)
        if a.weighting == "equal":
            raw = np.ones(len(idx))
        elif a.weighting == "signal":
            raw = np.arange(len(idx), 0, -1, dtype=float)      # best name gets the most
        else:
            v = vol[t, idx]
            good = np.isfinite(v) & (v > 0)
            v = np.where(good, v, np.median(v[good]) if good.any() else 1.0)
            raw = 1.0 / v if a.weighting == "invvol" else 1.0 / np.sqrt(v)
        return _cap(raw, gross, c.max_weight)

    for k, t in enumerate(rows):
        s = signal[t]
        tradable = np.isfinite(close[t]) & (close[t] > 0)
        ok = np.isfinite(s) & tradable
        if mask is not None:
            ok &= mask[t]
        w = np.zeros(N)
        if a.style == "signal_weighted":
            w = _signal_weights(s, ok, a, c)
        else:
            cand = np.flatnonzero(ok)
            if len(cand):
                order = cand[np.argsort(-s[cand], kind="stable")]
                longs = order[:a.n_long]
                w[longs] = side_weights(longs, t, a.gross_long)
                if a.n_short:
                    shorts = order[len(longs):][::-1][:a.n_short]   # worst signal first
                    w[shorts] = -side_weights(shorts, t, a.gross_short)
        if hook is not None:
            out = hook(w.copy(), RebalanceContext(panel, t, s, ok, prev, spec))
            out = np.asarray(out, dtype=np.float64)
            if out.shape != (N,) or not np.isfinite(out).all():
                raise ValueError("custom_constraints must return one finite weight per stock "
                                 f"(an array of length {N}), got shape {out.shape}")
            w = np.where(tradable, out, 0.0)
        w = _hard_limits(w, c)
        targets[k] = w
        prev = w
    return rows, targets


# ----------------------------------------------------------------- simulator

@njit(cache=True)
def _trade(pos, target, price, fee, max_turn, applied):
    """Move positions toward target at `price`. Returns the cost as a fraction of equity."""
    N = len(pos)
    want = 0.0                                                  # gross the targets ask for
    for j in range(N):
        want += abs(target[j])
    frozen = 0.0
    live = 0.0
    for j in range(N):
        if not (np.isfinite(price[j]) and price[j] > 0.0):
            target[j] = pos[j]                                  # no bar today: cannot trade this name
            frozen += abs(pos[j])
        else:
            live += abs(target[j])
    if frozen > 0.0 and live > max(want - frozen, 0.0):
        # a position that cannot be sold still counts: shrink the rest so gross stays on target
        f = max(want - frozen, 0.0) / live
        for j in range(N):
            if np.isfinite(price[j]) and price[j] > 0.0:
                target[j] *= f
    tv = 0.0
    for j in range(N):
        tv += abs(target[j] - pos[j])
    lam = 1.0
    if max_turn > 0.0 and tv / 2.0 > max_turn:
        lam = max_turn / (tv / 2.0)
    traded = 0.0
    for j in range(N):
        new = pos[j] + lam * (target[j] - pos[j])
        traded += abs(new - pos[j])
        pos[j] = new
        applied[j] = new
    # the cost comes out of equity; the weights just set are fractions of what is left
    return traded * fee, traded


@njit(cache=True)
def _move(pos, p0, p1):
    """Apply the price move p0 -> p1 to positions held as equity fractions. Returns the growth."""
    g = 1.0
    for j in range(len(pos)):
        if pos[j] != 0.0:
            a, b = p0[j], p1[j]
            if np.isfinite(a) and np.isfinite(b) and a > 0.0:
                r = b / a - 1.0
                g += pos[j] * r
                pos[j] *= (1.0 + r)
    if g > 0.0:
        for j in range(len(pos)):
            pos[j] /= g
    return g


DELIST_DAYS = 5      # trading days without a price before a position is treated as delisted and closed


@njit(cache=True)
def _simulate(open_, close, trade_rows, targets, exec_open, fee, margin_d, short_d, max_turn):
    T, N = close.shape
    K = len(trade_rows)
    ret = np.zeros(T)
    turn = np.zeros(T)
    gross = np.zeros(T)
    net = np.zeros(T)
    applied = np.zeros((K, N))
    pos = np.zeros(N)
    if K == 0:
        return ret, turn, gross, net, applied
    k = 0
    stale = np.zeros(N, dtype=np.int64)
    for i in range(trade_rows[0], T):
        growth = 1.0
        is_trade = k < K and trade_rows[k] == i
        # A stock with no price for DELIST_DAYS trading days in a row has stopped trading
        # (acquired or delisted): the position is closed at its last price and becomes cash.
        # Without this a dead position stays in the book for good, and over a long window most
        # of the gross ends up in companies that no longer exist.
        for j in range(N):
            if pos[j] != 0.0:
                if np.isfinite(close[i, j]) and close[i, j] > 0.0:
                    stale[j] = 0
                else:
                    stale[j] += 1
                    if stale[j] >= DELIST_DAYS:
                        pos[j] = 0.0
                        stale[j] = 0
        if is_trade and exec_open:
            growth *= _move(pos, close[i - 1], open_[i])
            cost, traded = _trade(pos, targets[k].copy(), open_[i], fee, max_turn, applied[k])
            growth *= (1.0 - cost)
            growth *= _move(pos, open_[i], close[i])
            turn[i] = traded
            k += 1
        else:
            growth *= _move(pos, close[i - 1], close[i])
            if is_trade:
                cost, traded = _trade(pos, targets[k].copy(), close[i], fee, max_turn, applied[k])
                growth *= (1.0 - cost)
                turn[i] = traded
                k += 1
        lv = 0.0
        sv = 0.0
        for j in range(N):
            if pos[j] > 0.0:
                lv += pos[j]
            else:
                sv -= pos[j]
        fin = max(lv - 1.0, 0.0) * margin_d + sv * short_d
        if fin > 0.0:
            growth *= (1.0 - fin)
            for j in range(N):
                pos[j] /= (1.0 - fin)
        if growth <= 0.0:                                       # wiped out
            ret[i] = -1.0
            break
        ret[i] = growth - 1.0
        gross[i] = lv + sv
        net[i] = lv - sv
    return ret, turn, gross, net, applied


def _run(panel, rows, targets, spec):
    a, c = spec.allocation, spec.constraints
    return _simulate(panel.open, panel.close, (rows + 1).astype(np.int64), np.ascontiguousarray(targets),
                     a.execution == "next_open", a.cost_bps / 1e4, a.margin_rate / DAYS,
                     a.short_borrow_rate / DAYS, float(c.max_turnover))


def simulate(panel, signal: np.ndarray, spec, start: int, mask: np.ndarray | None = None) -> SimResult:
    """Run the settings' allocation on a signal. `start` is the first row of the evaluation
    window; the first trade is on that row, decided from the row before it. `mask` is the
    universe (see universe.py); None means every stock with a price."""
    a, c = spec.allocation, spec.constraints
    rows, targets = build_targets(signal, panel, spec, start, mask)
    scales = np.ones(len(rows))
    if a.vol_target > 0 and len(rows):
        unit = _run(panel, rows, targets, spec)[0]
        first_trade = rows[0] + 1
        for k, t in enumerate(rows):
            lo = t - a.vol_window + 1
            s = 1.0
            if lo >= first_trade:
                vol = unit[lo:t + 1].std(ddof=1) * np.sqrt(DAYS)
                if vol > 0:
                    s = float(np.clip(a.vol_target / vol, a.vol_floor, a.vol_cap))
            g = np.abs(targets[k]).sum()
            n = targets[k].sum()
            big = np.abs(targets[k]).max() if g > 0 else 0.0
            if g > 0:
                s = min(s, c.max_gross / g)
            if n > 0:
                s = min(s, c.net_exposure[1] / n)
            if big > 0:
                s = min(s, c.max_weight / big)
            scales[k] = s
        targets = targets * scales[:, None]
    ret, turn, gross, net, applied = _run(panel, rows, targets, spec)
    return SimResult(ret, turn, gross, net, rows, rows + 1, applied, scales)


# --------------------------------------------------------------------- stats

def perf_stats(ret: np.ndarray, bench: np.ndarray, turn: np.ndarray | None = None,
               gross: np.ndarray | None = None) -> dict:
    """Summary numbers for one stretch of daily returns (annualized, risk-free rate 0)."""
    r = np.asarray(ret, dtype=float)
    n = len(r)
    out = {"days": n, "sharpe": 0.0, "ann_return": 0.0, "ann_vol": 0.0, "max_drawdown": 0.0,
           "beta": 0.0, "alpha_sharpe": 0.0, "corr_bench": 0.0, "turnover": 0.0, "avg_gross": 0.0}
    if n < 20:
        return out
    sd = r.std(ddof=1)
    if sd > 0:
        out["sharpe"] = float(r.mean() / sd * np.sqrt(DAYS))
    eq = np.cumprod(1.0 + r)
    out["ann_return"] = float(eq[-1] ** (DAYS / n) - 1.0) if eq[-1] > 0 else -1.0
    out["ann_vol"] = float(sd * np.sqrt(DAYS))
    out["max_drawdown"] = float(np.max(1.0 - eq / np.maximum.accumulate(eq)))
    b = np.asarray(bench, dtype=float)
    ok = np.isfinite(b) & np.isfinite(r)
    if ok.sum() > 20 and b[ok].std() > 0 and sd > 0:
        cov = np.cov(r[ok], b[ok])
        beta = cov[0, 1] / cov[1, 1]
        resid = r[ok] - beta * b[ok]
        out["beta"] = float(beta)
        out["corr_bench"] = float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))
        if resid.std(ddof=1) > 0:
            out["alpha_sharpe"] = float(resid.mean() / resid.std(ddof=1) * np.sqrt(DAYS))
    if turn is not None:
        out["turnover"] = float(np.sum(turn) / 2.0 / (n / DAYS))   # one-way, per year
    if gross is not None:
        out["avg_gross"] = float(np.mean(gross))
    return out
