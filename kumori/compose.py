"""Combined strategies (blends).

A blend holds a weighted average of its members' books: at every rebalance each stock's weight
is the weighted mean of the weights the member formulas would hold on their own.

It is scored as ONE book (book_returns): the averaged weights are set at each rebalance and
trading cost and the short fee are charged on what that one book trades and holds. That is the
book the cloud run trades. The mean of the members' own returns is not used for a gate, because
it charges every member its full costs: where one member buys what another sells the combined
book trades nothing, and where one is long what another is short it borrows nothing. The mean
of the members is still logged and stored next to the gate number, for comparison.

Members come from the campaign's pool: formulas that passed the stability gates on the
in-sample (mining) window. Each check builds up to three blends from the pool (gates.blends
lists which, in the order they get validation looks):

  by_idea   every pool formula; each idea gets the same weight, shared equally by the formulas
            in it. An idea is a group of formulas whose returns move together (the rule that
            counts ideas for the trial count: gates.cluster_corr, market removed). Stops a
            crowded idea from being most of the book.
  spread    at most SPREAD_MAX formulas that move differently from each other: start from the
            best in-sample Sharpe, keep adding the formula least correlated with those already
            chosen, stop when the next one would correlate gates.cluster_corr or more.
  all       every pool formula, equal weight per formula.

Weights and members are set from mining-window returns only. Nothing is fitted to a Sharpe and
the validation window is never used to choose anything. Two blends that come out the same are
checked once.

Gates, in order:
  1. in-sample Sharpe of the combined book        >= gates.combo_sharpe_min
  2. validation-window Sharpe of the combined book >= gates.val_sharpe_min   (one look per blend)
  3. QuantConnect cloud out-of-sample Sharpe       >= gates.oos_sharpe_min   (the final say)

At most MAX_VALIDATIONS_PER_DAY blends a day get a validation look. Every extra blend is one
more chance to pass that window by luck, which is why the limit stays.

Cost: for each window one engine run per pool member (shared by all blends) plus one run of
each combined book.
"""
from __future__ import annotations

import copy
import json
import sqlite3
import time

import numpy as np

from . import qc_cloud
from .dsr import cluster_strategies, remove_market
from .simulate import DAYS, _simulate

SCHEMA = """CREATE TABLE IF NOT EXISTS composites (
    id INTEGER PRIMARY KEY, created TEXT, members TEXT, n INTEGER, avg_corr REAL,
    is_sharpe REAL, val_sharpe REAL, state TEXT, oos_sharpe REAL, stats TEXT, kind TEXT, weights TEXT)"""

MAX_VALIDATIONS_PER_DAY = 3
SPREAD_MAX = 15                     # most formulas in a "spread" blend
KINDS = {"by_idea": "equal weight per idea", "spread": "low-correlation subset", "all": "equal weight per formula"}


def _sharpe(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=np.float64)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(DAYS)) if len(r) > 2 and r.std() > 1e-12 else 0.0


def _ensure(store) -> None:
    """Create the table, or add the columns a store made before blends had kinds and weights."""
    store.db.execute(SCHEMA)
    have = {r[1] for r in store.db.execute("PRAGMA table_info(composites)")}
    for col in ("kind", "weights"):
        if col not in have:
            try:
                store.db.execute(f"ALTER TABLE composites ADD COLUMN {col} TEXT")
            except sqlite3.OperationalError:          # another process added it first
                pass


class Averager:
    """Running weighted mean of weight schedules, so the members' schedules never all sit in memory."""

    def __init__(self):
        self.total = 0.0
        self.by_date: dict[str, dict] = {}
        self.trade: dict[str, str] = {}

    def add(self, sched: list, weight: float = 1.0) -> None:
        self.total += weight
        for row in sched:
            acc = self.by_date.setdefault(row["decision_date"], {})
            self.trade[row["decision_date"]] = row["trade_date"]
            for t, w in row["weights"].items():
                acc[t] = acc.get(t, 0.0) + w * weight

    def result(self) -> list:
        n = self.total if self.total > 0 else 1.0
        return [{"decision_date": d, "trade_date": self.trade[d],
                 "weights": {t: round(w / n, 6) for t, w in self.by_date[d].items() if abs(w / n) > 1e-7}}
                for d in sorted(self.by_date)]


def average_schedules(schedules: list[list], weights: list | None = None) -> list:
    """Mean of several weight schedules, rebalance date by rebalance date (weighted if `weights` is given)."""
    avg = Averager()
    for k, sched in enumerate(schedules):
        avg.add(sched, 1.0 if weights is None else float(weights[k]))
    return avg.result()


def _book(panel, schedule: list, spec, costs: bool = True) -> tuple:
    """Simulate one book that is set to the schedule's weights on each trade date and held as
    shares in between. Returns the simulator's (returns, turnover, gross, net, applied) over
    every row of `panel`. costs=False charges nothing, to show what the costs take."""
    a = spec.allocation
    col = {t: j for j, t in enumerate(panel.tickers)}
    targets = np.zeros((len(schedule), panel.shape[1]))
    rows = np.zeros(len(schedule), dtype=np.int64)
    for k, row in enumerate(schedule):
        i = panel.index_of(row["trade_date"])
        if i >= panel.shape[0] or str(panel.dates[i]) != str(row["trade_date"]):
            raise ValueError(f"trade date {row['trade_date']} is not a day in the price data")
        rows[k] = i
        for t, w in row["weights"].items():
            if t not in col:
                raise ValueError(f"ticker {t} in the schedule is not in the price data")
            targets[k, col[t]] = w
    if len(rows) > 1 and not (np.diff(rows) > 0).all():
        raise ValueError("schedule trade dates must be in increasing order")
    k = 1.0 if costs else 0.0
    return _simulate(panel.open, panel.close, rows, np.ascontiguousarray(targets), a.execution == "next_open",
                     k * a.cost_bps / 1e4, k * a.margin_rate / DAYS, k * a.short_borrow_rate / DAYS, 0.0)


def book_returns(panel, start: int, schedule: list, spec) -> np.ndarray:
    """Daily net returns, from row `start` of `panel` on, of one book that is set to the
    schedule's weights on each trade date and held as shares in between.

    Costs are the campaign's own (allocation.cost_bps on traded value, the short fee, interest
    on borrowed cash), charged on this book's trades and holdings. No turnover cap is applied:
    the weights are the ones the members actually reached, and the cloud run sets them as given."""
    return _book(panel, schedule, spec)[0][start:]


def book_report(panel, start: int, schedule: list, spec) -> tuple[np.ndarray, dict]:
    """book_returns plus what the book costs to run: how much it trades and holds, and how much
    return and Sharpe the trading cost and the short fee take (the same book run free of charge
    is the comparison)."""
    ret, turn, gross, _, _ = _book(panel, schedule, spec)
    free = _book(panel, schedule, spec, costs=False)[0][start:]
    ret = ret[start:]
    years = max(len(ret) / DAYS, 1e-9)
    info = {"turnover_per_year": float(turn[start:].sum() / 2.0 / years),       # one-way
            "avg_gross": float(gross[start:].mean()) if len(ret) else 0.0,
            "vol": float(ret.std(ddof=1) * np.sqrt(DAYS)) if len(ret) > 2 else 0.0,
            "cost_per_year": float((free.sum() - ret.sum()) / years),
            "sharpe_before_costs": _sharpe(free)}
    return ret, info


def netted_run(spec, schedule: list, window: str = "val") -> tuple[np.ndarray, dict]:
    """(daily returns, cost report) of the combined book over one window. Loads prices only."""
    from .data import load_panel
    lo, hi = {"is": spec.data.in_sample, "val": spec.data.validation, "oos": spec.data.out_of_sample}[window]
    s2 = copy.deepcopy(spec)
    s2.data.fields_path = ""
    panel = load_panel(s2).slice(None, hi)
    ret, info = book_report(panel, panel.index_of(lo), schedule, spec)
    return np.asarray(ret, dtype=np.float32), info


def _cost_text(info: dict) -> str:
    return (f"trades {info['turnover_per_year']:.1f}x a year at gross {info['avg_gross']:.2f}; costs take "
            f"{info['cost_per_year']:.2%} a year (Sharpe before costs {info['sharpe_before_costs']:.2f})")


# ----------------------------------------------------------------------------- which blends
def member_corr(R: np.ndarray, market: np.ndarray | None = None) -> np.ndarray:
    """Correlation between the members' mining-window returns, with the market's part removed
    first when `market` is given (so two books are not called alike just for moving with it)."""
    R = np.asarray(R, dtype=float)
    if market is not None and len(market) == R.shape[0]:
        R = remove_market(R, market)
    C = np.nan_to_num(np.atleast_2d(np.corrcoef(R, rowvar=False)))
    np.fill_diagonal(C, 1.0)
    return C


def candidates(ids: list, sharpes, C: np.ndarray, kinds, threshold: float) -> list[dict]:
    """The blends to check for a pool, in the order of `kinds`. Each is
    {"kind", "ids", "weights"} with weights summing to 1. Mining-window information only:
    `sharpes` and `C` are the members' in-sample Sharpes and correlations. Deterministic."""
    n = len(ids)
    if n < 2:
        return []
    sharpes = np.asarray(sharpes, dtype=float)
    labels = cluster_strategies(C, threshold)
    out, seen = [], set()
    for kind in kinds:
        w = np.zeros(n)
        if kind == "all":
            w[:] = 1.0 / n
        elif kind == "by_idea":
            groups = np.unique(labels)
            for k in groups:
                inside = labels == k
                w[inside] = 1.0 / len(groups) / inside.sum()
        elif kind == "spread":
            chosen = [int(np.argmax(sharpes))]
            while len(chosen) < min(SPREAD_MAX, n):
                rest = [j for j in range(n) if j not in chosen]
                closest = C[np.ix_(rest, chosen)].max(axis=1)      # each one's highest correlation with the chosen
                k = int(np.argmin(closest))
                if closest[k] >= threshold:
                    break
                chosen.append(rest[k])
            w[chosen] = 1.0 / len(chosen)
        else:
            raise ValueError(f"unknown blend kind {kind!r}")
        keep = np.flatnonzero(w > 0)
        if len(keep) < 2:
            continue
        blend = {"kind": kind, "ids": [int(ids[j]) for j in keep], "weights": [round(float(w[j]), 6) for j in keep]}
        key = (tuple(blend["ids"]), tuple(blend["weights"]))
        if key not in seen:                                         # e.g. no idea has two formulas: by_idea == all
            seen.add(key)
            out.append(blend)
    return out


def _row_weights(row) -> list:
    """A stored blend's weights. Rows written before blends had weights are equal-weight."""
    n = len(json.loads(row["members"]))
    try:
        w = json.loads(row["weights"]) if row["weights"] else None
    except (ValueError, IndexError, KeyError):
        w = None
    return [float(x) for x in w] if w and len(w) == n else [1.0 / n] * n


def _seen(store, blend: dict) -> bool:
    """True if this exact blend (same members, same weights) has been evaluated before."""
    for row in store.db.execute("SELECT * FROM composites WHERE members=?", (json.dumps(blend["ids"]),)):
        if np.allclose(_row_weights(row), blend["weights"], atol=1e-4):
            return True
    return False


def rows(store) -> list:
    _ensure(store)
    return store.db.execute("SELECT * FROM composites ORDER BY id").fetchall()


# ----------------------------------------------------------------------------- scoring
def blend_windows(spec, formulas: dict, blends: list[dict], window: str, log=print, what: str = "") -> list[tuple]:
    """Run every member of `blends` once over one window and score each blend.
    Returns, per blend: (its averaged schedule, Sharpe of the one combined book, Sharpe of the
    weighted mean of its members' own returns, the combined book's cost report)."""
    what = what or window
    weight = [dict(zip(b["ids"], b["weights"])) for b in blends]
    union = sorted({i for b in blends for i in b["ids"]})
    avgs = [Averager() for _ in blends]
    rets = {}
    for k, tid in enumerate(union):
        qc_cloud._wait_for_memory(log)
        s, r, _ = qc_cloud.in_child(qc_cloud.member_run, spec, formulas[tid], window)
        rets[tid] = np.asarray(r, dtype=np.float64)
        for w, avg in zip(weight, avgs):
            if tid in w:
                avg.add(s, w[tid])
        log(f"  {what} run {k + 1}/{len(union)} done")
    out = []
    for b, avg in zip(blends, avgs):
        sched = avg.result()
        qc_cloud._wait_for_memory(log)
        book, info = qc_cloud.in_child(netted_run, spec, sched, window)
        members = np.average(np.vstack([rets[i] for i in b["ids"]]), axis=0, weights=b["weights"])
        out.append((sched, _sharpe(book), _sharpe(members), info))
    return out


def build(spec, store, log=print) -> list[int]:
    """Build the pool's blends and apply the in-sample and validation gates. Returns the ids of
    the blends that now wait for their cloud out-of-sample run."""
    g = spec.gates
    _ensure(store)
    pool = store.board(("pool",))
    if len(pool) < 2:
        log(f"compose: the pool has {len(pool)} member(s); need at least 2")
        return []
    # checked before any run: the in-sample runs are slow and would be thrown away
    today = time.strftime("%Y-%m-%d")
    used = store.db.execute("SELECT COUNT(*) FROM composites WHERE val_sharpe IS NOT NULL AND created LIKE ?",
                            (today + "%",)).fetchone()[0]
    looks = MAX_VALIDATIONS_PER_DAY - used
    if looks <= 0:
        log(f"compose: {used} validation looks already used today (limit {MAX_VALIDATIONS_PER_DAY}); try tomorrow")
        return []
    ids = sorted(int(e["trial_id"]) for e in pool)
    _, R = store.returns_matrix(ids)
    raw = member_corr(R)
    C = member_corr(R, store.bench() if g.detone else None)
    proposed = candidates(ids, [_sharpe(R[:, k]) for k in range(len(ids))], C, g.blends, g.cluster_corr)
    blends = [b for b in proposed if not _seen(store, b)]
    if not blends:
        log("compose: every blend of this pool has already been evaluated; nothing to do")
        return []
    pos = {i: k for k, i in enumerate(ids)}
    for b in blends:
        idx = [pos[i] for i in b["ids"]]
        n = len(idx)
        b["avg_corr"] = float((raw[np.ix_(idx, idx)].sum() - n) / (n * (n - 1)))
    n_ideas = len(np.unique(cluster_strategies(C, g.cluster_corr)))
    log(f"compose: {len(ids)} pool members in {n_ideas} ideas; blends to check: "
        + "; ".join(f"{b['kind']} ({KINDS[b['kind']]}, {len(b['ids'])} members, average correlation {b['avg_corr']:.2f})"
                    for b in blends))
    formulas = {int(e["trial_id"]): e["formula"] for e in pool}

    def record(b, state, val=None):
        cur = store.db.execute(
            "INSERT INTO composites (created, members, n, avg_corr, is_sharpe, val_sharpe, state, stats, kind, weights) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (time.strftime("%Y-%m-%d %H:%M:%S"), json.dumps(b["ids"]), len(b["ids"]), b["avg_corr"], b["is_sharpe"],
             val, state, json.dumps(b["extra"]), b["kind"], json.dumps(b["weights"])))
        store.commit()
        return cur.lastrowid

    passed = []
    for b, (_, sharpe, members, info) in zip(blends, blend_windows(spec, formulas, blends, "is", log, "in-sample")):
        b["is_sharpe"] = sharpe
        b["extra"] = {"scored_as": "one combined book", "is_mean_of_members": members, "is_book": info}
        ok = sharpe >= g.combo_sharpe_min
        log(f"compose: {b['kind']} blend: combined in-sample Sharpe {sharpe:.2f} (floor {g.combo_sharpe_min:g}; "
            f"the mean of the members' own returns gives {members:.2f}): "
            + ("goes to validation" if ok else "below the in-sample floor; the validation window was not touched"))
        log(f"    the book {_cost_text(info)}")
        if ok:
            passed.append(b)
        else:
            record(b, "failed_is")
    if len(passed) > looks:
        log(f"compose: {looks} validation look(s) left today; {', '.join(b['kind'] for b in passed[looks:])} "
            f"wait for the next check")
        passed = passed[:looks]
    if not passed:
        return []
    out = []
    for b, (_, sharpe, members, info) in zip(passed, blend_windows(spec, formulas, passed, "val", log, "validation")):
        b["extra"].update(val_mean_of_members=members, val_book=info)
        ok = sharpe >= g.val_sharpe_min
        cid = record(b, "pending_oos" if ok else "failed_val", sharpe)
        log(f"compose: combination {cid} ({b['kind']} blend) validation Sharpe {sharpe:.2f} (floor {g.val_sharpe_min:g}; "
            f"the mean of the members' own returns gives {members:.2f}): "
            + ("goes to the cloud out-of-sample run" if ok else "stops here"))
        log(f"    the book {_cost_text(info)}")
        if ok:
            out.append(cid)
    return out


def run_cloud(spec, store, log=print) -> list[dict]:
    """Cloud out-of-sample run for every blend waiting for one."""
    _ensure(store)
    out = []
    pending = store.db.execute("SELECT * FROM composites WHERE state='pending_oos' ORDER BY id").fetchall()
    if not pending:
        return out
    client = qc_cloud.QCClient(spec.lean.cloud_organization, spec.lean.cloud_credentials)
    blends = [{"ids": json.loads(c["members"]), "weights": _row_weights(c)} for c in pending]
    union = sorted({i for b in blends for i in b["ids"]})
    q = ",".join("?" * len(union))
    formulas = {r["id"]: r["formula"] for r in store.db.execute(f"SELECT id, formula FROM trials WHERE id IN ({q})", union)}
    # the engine's number for the same one book the cloud trades, so the two can be compared
    scored = blend_windows(spec, formulas, blends, "oos", log, "out-of-sample")
    for c, (sched, engine_sharpe, members, info) in zip(pending, scored):
        try:
            stats = json.loads(c["stats"]) if c["stats"] else {}
        except ValueError:
            stats = {}
        stats.update(engine_sharpe=engine_sharpe, engine_mean_of_members=members, engine_book=info)
        try:
            stats.update(qc_cloud.cloud_backtest(spec, client, f"combo_{c['id']}",
                                                 qc_cloud.pack(spec, sched, "oos", f"combo_{c['id']}"), log))
        except Exception as ex:                          # one failed upload or run must not stop the others
            log(f"  combination {c['id']}: cloud run failed: {ex}; left pending")
            continue
        sharpe = stats["cloud_sharpe"]
        if sharpe is None:
            log(f"  combination {c['id']}: cloud backtest returned no Sharpe; left pending")
            continue
        state = "active" if sharpe >= spec.gates.oos_sharpe_min else "failed_oos"
        store.db.execute("UPDATE composites SET state=?, oos_sharpe=?, stats=? WHERE id=?",
                         (state, float(sharpe), json.dumps(stats), c["id"]))
        store.commit()
        log(f"  combination {c['id']}: QC cloud out-of-sample Sharpe {sharpe:.2f} (engine {stats['engine_sharpe']:.2f}, "
            f"weight traded {stats['weight_coverage'] or 0:.1%}): "
            + ("PASSES" if state == "active" else "fails") + f" the floor of {spec.gates.oos_sharpe_min:g}")
        out.append({"id": c["id"], "sharpe": sharpe, "state": state})
    return out
