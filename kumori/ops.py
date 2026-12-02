"""Fast formula operators on numpy arrays (rows = days, columns = stocks).

Every operator is causal: the value on day t uses only rows <= t. Time-series
operators need a full window of finite values, otherwise the result is NaN
(same rule as the v1 pandas engine, which these are checked against in
tests/test_ops_vs_v1.py). inf counts as missing inside rolling windows.

Kernels are compiled with Numba and run in parallel across columns.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

NAN = np.nan
TIE_TOL = 1e-10   # relative gap below which two values share a cross-sectional rank


def as_float(x) -> np.ndarray:
    """2D C-contiguous float64 view/copy (bool and int arrays are converted)."""
    a = np.asarray(x)
    if a.ndim != 2:
        raise ValueError("operator expects a days x stocks array, got a scalar or 1D value")
    if a.dtype != np.float64:
        a = a.astype(np.float64)
    return np.ascontiguousarray(a)


def as_bool(x) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim != 2:
        raise ValueError("condition must be a days x stocks array")
    if a.dtype == np.bool_:
        return np.ascontiguousarray(a)
    a = a.astype(np.float64)
    return np.ascontiguousarray(np.isfinite(a) & (a != 0))


def _win(d) -> int:
    if isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, float, np.integer, np.floating)):
        raise ValueError("window must be a number")
    if float(d) != int(d) or int(d) < 1:
        raise ValueError(f"window must be a positive whole number, got {d}")
    if int(d) > 1260:
        raise ValueError(f"window {d} is longer than 1260 days")
    return int(d)


# ------------------------------------------------------------------ rolling sums

@njit(cache=True, parallel=True)
def _roll_sum(x, d, mean):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        s = 0.0
        comp = 0.0
        bad = 0
        same = 0
        prev = np.nan
        for i in range(T):
            v = x[i, j]
            if np.isfinite(v):
                y = v - comp
                t = s + y
                comp = (t - s) - y
                s = t
                if v == prev:
                    same += 1
                else:
                    same = 1
                    prev = v
            else:
                bad += 1
                same = 0
                prev = np.nan
            if i >= d:
                u = x[i - d, j]
                if np.isfinite(u):
                    y = -u - comp
                    t = s + y
                    comp = (t - s) - y
                    s = t
                else:
                    bad -= 1
            if i >= d - 1 and bad == 0:
                if mean:
                    out[i, j] = prev if same >= d else s / d
                else:
                    out[i, j] = prev * d if same >= d else s
    return out


@njit(cache=True, parallel=True)
def _roll_std(x, d):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        n = 0
        mean = 0.0
        ssq = 0.0
        bad = 0
        same = 0
        prev = np.nan
        for i in range(T):
            v = x[i, j]
            if np.isfinite(v):
                n += 1
                delta = v - mean
                mean += delta / n
                ssq += (v - mean) * delta
                if v == prev:
                    same += 1
                else:
                    same = 1
                    prev = v
            else:
                bad += 1
                same = 0
                prev = np.nan
            if i >= d:
                u = x[i - d, j]
                if np.isfinite(u):
                    n -= 1
                    if n > 0:
                        delta = u - mean
                        mean -= delta / n
                        ssq -= (u - mean) * delta
                    else:
                        mean = 0.0
                        ssq = 0.0
                else:
                    bad -= 1
            if i >= d - 1 and bad == 0 and d > 1:
                if same >= d or ssq < 0.0:
                    out[i, j] = 0.0
                else:
                    out[i, j] = np.sqrt(ssq / (d - 1))
    return out


def ts_mean(x, d):
    return _roll_sum(as_float(x), _win(d), True)


def ts_sum(x, d):
    return _roll_sum(as_float(x), _win(d), False)


def ts_std(x, d):
    return _roll_std(as_float(x), _win(d))


# -------------------------------------------------------- per-window scan kernels
# mode: 0 min, 1 max, 2 argmin, 3 argmax, 4 rank of last, 5 product, 6 linear decay,
#       7 skew, 8 kurt, 9 downside std, 10 max drawdown, 11 slope, 12 r2, 13 median

@njit(cache=True, parallel=True)
def _roll_scan(x, d, mode, q):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    wsum = d * (d + 1) / 2.0
    tbar = (d - 1) / 2.0
    tss = 0.0
    for k in range(d):
        tss += (k - tbar) ** 2
    for j in prange(N):
        bad = 0
        buf = np.empty(d)
        for i in range(T):
            if not np.isfinite(x[i, j]):
                bad += 1
            if i >= d and not np.isfinite(x[i - d, j]):
                bad -= 1
            if i < d - 1 or bad > 0:
                continue
            a = i - d + 1
            if mode == 0 or mode == 2:
                best = x[a, j]
                pos = 0
                for k in range(1, d):
                    v = x[a + k, j]
                    if v < best:
                        best = v
                        pos = k
                out[i, j] = best if mode == 0 else pos + 1.0
            elif mode == 1 or mode == 3:
                best = x[a, j]
                pos = 0
                for k in range(1, d):
                    v = x[a + k, j]
                    if v > best:
                        best = v
                        pos = k
                out[i, j] = best if mode == 1 else pos + 1.0
            elif mode == 4:
                last = x[i, j]
                less = 0
                eq = 0
                for k in range(d):
                    v = x[a + k, j]
                    if v < last:
                        less += 1
                    elif v == last:
                        eq += 1
                out[i, j] = (less + (eq + 1) / 2.0) / d
            elif mode == 5:
                p = 1.0
                for k in range(d):
                    p *= x[a + k, j]
                out[i, j] = p
            elif mode == 6:
                s = 0.0
                for k in range(d):
                    s += x[a + k, j] * (k + 1)
                out[i, j] = s / wsum
            elif mode == 7 or mode == 8:
                m = 0.0
                same = True
                first = x[a, j]
                for k in range(d):
                    v = x[a + k, j]
                    m += v
                    if v != first:
                        same = False
                m /= d
                m2 = 0.0
                m3 = 0.0
                m4 = 0.0
                for k in range(d):
                    e = x[a + k, j] - m
                    m2 += e * e
                    m3 += e * e * e
                    m4 += e * e * e * e
                m2 /= d
                m3 /= d
                m4 /= d
                if mode == 7:
                    if d < 3:
                        continue
                    if same:
                        out[i, j] = 0.0
                    elif m2 > 1e-14:
                        out[i, j] = np.sqrt(d * (d - 1.0)) * m3 / ((d - 2.0) * m2 * np.sqrt(m2))
                else:
                    if d < 4:
                        continue
                    if same:
                        out[i, j] = -3.0
                    elif m2 > 1e-14:
                        kk = (d * d - 1.0) * m4 / (m2 * m2) - 3.0 * (d - 1.0) ** 2
                        out[i, j] = kk / ((d - 2.0) * (d - 3.0))
            elif mode == 9:
                s = 0.0
                for k in range(d):
                    v = x[a + k, j]
                    if v < 0.0:
                        s += v * v
                out[i, j] = np.sqrt(s / d)
            elif mode == 10:
                peak = x[a, j]
                worst = 0.0
                for k in range(1, d):
                    v = x[a + k, j]
                    if v > peak:
                        peak = v
                    elif peak > 0.0:
                        dd = 1.0 - v / peak
                        if dd > worst:
                            worst = dd
                out[i, j] = worst
            elif mode == 11 or mode == 12:
                m = 0.0
                for k in range(d):
                    m += x[a + k, j]
                m /= d
                sxy = 0.0
                syy = 0.0
                for k in range(d):
                    e = x[a + k, j] - m
                    sxy += (k - tbar) * e
                    syy += e * e
                if mode == 11:
                    if tss > 0.0:
                        out[i, j] = sxy / tss
                else:
                    if tss > 0.0 and syy > 0.0:
                        out[i, j] = sxy * sxy / (tss * syy)
            else:
                for k in range(d):
                    buf[k] = x[a + k, j]
                buf.sort()
                pos = q * (d - 1)
                lo = int(np.floor(pos))
                hi = lo + 1 if lo + 1 < d else lo
                out[i, j] = buf[lo] + (buf[hi] - buf[lo]) * (pos - lo)
    return out


def _scan(x, d, mode, q=0.5):
    return _roll_scan(as_float(x), _win(d), mode, float(q))


def ts_min(x, d): return _scan(x, d, 0)
def ts_max(x, d): return _scan(x, d, 1)
def ts_argmin(x, d): return _scan(x, d, 2)
def ts_argmax(x, d): return _scan(x, d, 3)
def ts_rank(x, d): return _scan(x, d, 4)
def ts_product(x, d): return _scan(x, d, 5)
def decay_linear(x, d): return _scan(x, d, 6)
def ts_skew(x, d): return _scan(x, d, 7)
def ts_kurt(x, d): return _scan(x, d, 8)
def ts_downside_std(x, d): return _scan(x, d, 9)
def ts_max_drawdown(x, d): return _scan(x, d, 10)
def ts_slope(x, d): return _scan(x, d, 11)
def ts_r2(x, d): return _scan(x, d, 12)
def ts_median(x, d): return _scan(x, d, 13, 0.5)


def ts_quantile(x, d, q):
    if not 0.0 <= float(q) <= 1.0:
        raise ValueError("quantile must be between 0 and 1")
    return _scan(x, d, 13, q)


# ------------------------------------------------------------ two-series kernels
# mode: 0 cov, 1 corr, 2 beta (slope of x on y), 3 residual of the last point

@njit(cache=True, parallel=True)
def _roll_pair(x, y, d, mode):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        bad = 0
        for i in range(T):
            if not (np.isfinite(x[i, j]) and np.isfinite(y[i, j])):
                bad += 1
            if i >= d and not (np.isfinite(x[i - d, j]) and np.isfinite(y[i - d, j])):
                bad -= 1
            if i < d - 1 or bad > 0 or d < 2:
                continue
            a = i - d + 1
            mx = 0.0
            my = 0.0
            for k in range(d):
                mx += x[a + k, j]
                my += y[a + k, j]
            mx /= d
            my /= d
            sxy = 0.0
            sxx = 0.0
            syy = 0.0
            for k in range(d):
                ex = x[a + k, j] - mx
                ey = y[a + k, j] - my
                sxy += ex * ey
                sxx += ex * ex
                syy += ey * ey
            if mode == 0:
                out[i, j] = sxy / (d - 1)
            elif mode == 1:
                den = np.sqrt(sxx * syy)
                if den > 0.0:
                    out[i, j] = sxy / den
            elif syy > 0.0:
                b = sxy / syy
                if mode == 2:
                    out[i, j] = b
                else:
                    out[i, j] = (x[i, j] - mx) - b * (y[i, j] - my)
    return out


def _pair(x, y, d, mode):
    x, y = as_float(x), as_float(y)
    if x.shape != y.shape:
        raise ValueError("both inputs must be days x stocks arrays")
    return _roll_pair(x, y, _win(d), mode)


def ts_cov(x, y, d): return _pair(x, y, d, 0)
def ts_corr(x, y, d): return _pair(x, y, d, 1)
def ts_beta(x, y, d): return _pair(x, y, d, 2)
def ts_resid(x, y, d): return _pair(x, y, d, 3)


def ts_autocorr(x, d, lag):
    lag = _win(lag)
    return _pair(x, ts_delay(x, lag), d, 1)


# --------------------------------------------------------------- simple ts ops

def ts_delay(x, d):
    x = as_float(x)
    d = _win(d)
    out = np.full_like(x, np.nan)
    if d < x.shape[0]:
        out[d:] = x[:-d]
    return out


def ts_delta(x, d):
    x = as_float(x)
    return x - ts_delay(x, d)


def ts_count(x, d):
    """Number of non-missing values in the trailing window (v1 semantics: partial windows count)."""
    a = np.asarray(x)
    valid = np.ones(a.shape) if a.dtype == np.bool_ else (~np.isnan(as_float(a))).astype(np.float64)
    d = _win(d)
    c = np.cumsum(valid, axis=0)
    out = c.copy()
    if d < len(c):
        out[d:] = c[d:] - c[:-d]
    return out


def ts_zscore(x, d):
    x = as_float(x)
    s = ts_std(x, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, (x - ts_mean(x, d)) / s, np.nan)


def ts_ir(x, d):
    s = ts_std(x, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, ts_mean(x, d) / s, np.nan)


@njit(cache=True, parallel=True)
def _ema(x, d):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    alpha = 2.0 / (d + 1.0)
    for j in prange(N):
        state = np.nan
        seen = 0
        for i in range(T):
            v = x[i, j]
            if not np.isfinite(v):
                continue
            state = v if seen == 0 else state + alpha * (v - state)
            seen += 1
            if seen >= d:
                out[i, j] = state
    return out


def ts_ema(x, d):
    return _ema(as_float(x), _win(d))


@njit(cache=True, parallel=True)
def _hump(x, t):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        state = np.nan
        for i in range(T):
            v = x[i, j]
            if not np.isfinite(v):
                continue
            if state != state or abs(v - state) > t:
                state = v
            out[i, j] = state
    return out


def hump(x, t):
    return _hump(as_float(x), float(t))


@njit(cache=True, parallel=True)
def _days_since(c):
    T, N = c.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        last = -1
        for i in range(T):
            if c[i, j]:
                last = i
            if last >= 0:
                out[i, j] = i - last
    return out


def days_since(cond):
    return _days_since(as_bool(cond))


@njit(cache=True, parallel=True)
def _mean_if(x, c, d):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in prange(N):
        for i in range(d - 1, T):
            s = 0.0
            n = 0
            for k in range(i - d + 1, i + 1):
                if c[k, j] and np.isfinite(x[k, j]):
                    s += x[k, j]
                    n += 1
            if n > 0:
                out[i, j] = s / n
    return out


def ts_mean_if(x, cond, d):
    return _mean_if(as_float(x), as_bool(cond), _win(d))


# ------------------------------------------------------------ cross-sectional ops

@njit(cache=True, parallel=True)
def _rank_pct(x):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for i in prange(T):
        idx = np.empty(N, np.int64)
        n = 0
        for j in range(N):
            if x[i, j] == x[i, j]:
                idx[n] = j
                n += 1
        if n == 0:
            continue
        vals = np.empty(n)
        for k in range(n):
            vals[k] = x[i, idx[k]]
        order = np.argsort(vals, kind="mergesort")
        big = 0.0
        for k in range(n):
            if np.isfinite(vals[k]) and abs(vals[k]) > big:
                big = abs(vals[k])
        tol = TIE_TOL * big
        k = 0
        while k < n:
            m = k
            # values closer than the tolerance are ties: rounding noise must not decide a rank
            while m + 1 < n and (vals[order[m + 1]] == vals[order[m]]
                                 or vals[order[m + 1]] - vals[order[m]] <= tol):
                m += 1
            r = (k + m) / 2.0 + 1.0
            for p in range(k, m + 1):
                out[i, idx[order[p]]] = r / n
            k = m + 1
    return out


def rank(x):
    return _rank_pct(as_float(x))


def _row_stats(x):
    with np.errstate(invalid="ignore"):
        n = np.sum(~np.isnan(x), axis=1, keepdims=True)
        mean = np.nansum(x, axis=1, keepdims=True) / np.where(n > 0, n, np.nan)
        var = np.nansum((x - mean) ** 2, axis=1, keepdims=True) / np.where(n > 1, n - 1, np.nan)
    return n, mean, np.sqrt(var)


def zscore(x):
    x = as_float(x)
    _, mean, std = _row_stats(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (x - mean) / np.where(std > 0, std, np.nan)


def demean(x):
    x = as_float(x)
    return x - _row_stats(x)[1]


def scale(x, a=1.0):
    x = as_float(x)
    s = np.nansum(np.abs(x), axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return x * float(a) / np.where(s > 0, s, np.nan)


def winsorize(x, k=3.0):
    """Clip each day's values to mean +/- k standard deviations across stocks."""
    x = as_float(x)
    _, mean, std = _row_stats(x)
    k = float(k)
    lo, hi = mean - k * std, mean + k * std
    with np.errstate(invalid="ignore"):
        out = np.minimum(np.maximum(x, lo), hi)
    return np.where(np.isfinite(std), out, x)


def bucket(x, n):
    """Cross-sectional bucket 1..n by rank."""
    n = _win(n)
    r = rank(x)
    return np.minimum(np.ceil(r * n), n)


@njit(cache=True, parallel=True)
def _neutralize(x, y):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for i in prange(T):
        n = 0
        sx = 0.0
        sy = 0.0
        for j in range(N):
            if np.isfinite(x[i, j]) and np.isfinite(y[i, j]):
                n += 1
                sx += x[i, j]
                sy += y[i, j]
        if n < 3:
            continue
        mx = sx / n
        my = sy / n
        sxy = 0.0
        syy = 0.0
        for j in range(N):
            if np.isfinite(x[i, j]) and np.isfinite(y[i, j]):
                sxy += (x[i, j] - mx) * (y[i, j] - my)
                syy += (y[i, j] - my) ** 2
        b = sxy / syy if syy > 0.0 else 0.0
        for j in range(N):
            if np.isfinite(x[i, j]) and np.isfinite(y[i, j]):
                out[i, j] = (x[i, j] - mx) - b * (y[i, j] - my)
    return out


def neutralize(x, y):
    """Each day, the part of x not explained by y across stocks (regression residual)."""
    x, y = as_float(x), as_float(y)
    if x.shape != y.shape:
        raise ValueError("neutralize needs two days x stocks arrays")
    return _neutralize(x, y)


def peer_mean(x, returns, d, k, refresh=21):
    """Average of x over the k stocks whose returns were most correlated with each stock
    over the previous d days. Peers are re-picked every `refresh` days from past data only."""
    x, r = as_float(x), as_float(returns)
    d, k = _win(d), _win(k)
    T, N = x.shape
    out = np.full((T, N), np.nan)
    if d < 20:
        raise ValueError("peer_mean needs a window of at least 20 days")
    k = min(k, N - 1)
    if k < 1:
        return out
    t = d
    while t < T:
        win = r[t - d + 1:t + 1]
        ok = np.isfinite(win).all(axis=0) & (win.std(axis=0) > 0)
        end = min(t + refresh, T)
        if ok.sum() > k:
            c = np.corrcoef(win[:, ok], rowvar=False)
            np.fill_diagonal(c, -np.inf)
            cols = np.flatnonzero(ok)
            peers = cols[np.argpartition(-c, k - 1, axis=1)[:, :k]]      # (n_ok, k)
            block = x[t:end][:, peers]                                   # (days, n_ok, k)
            with np.errstate(invalid="ignore"):
                cnt = np.sum(np.isfinite(block), axis=2)
                tot = np.nansum(np.where(np.isfinite(block), block, 0.0), axis=2)
                out[t:end][:, cols] = np.where(cnt > 0, tot / np.where(cnt > 0, cnt, 1), np.nan)
        t = end
    return out


# ------------------------------------------------------------- group operators
# g holds integer group codes (sector, industry) as floats; NaN = no group.

@njit(cache=True, parallel=True)
def _group_rank(x, g):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for i in prange(T):
        idx = np.empty(N, np.int64)
        n = 0
        big = 0.0
        for j in range(N):
            if x[i, j] == x[i, j] and np.isfinite(g[i, j]):
                idx[n] = j
                n += 1
                if np.isfinite(x[i, j]) and abs(x[i, j]) > big:
                    big = abs(x[i, j])
        if n == 0:
            continue
        tol = TIE_TOL * big
        vals = np.empty(n)
        grp = np.empty(n)
        for k in range(n):
            vals[k] = x[i, idx[k]]
            grp[k] = g[i, idx[k]]
        o1 = np.argsort(vals, kind="mergesort")
        gs = np.empty(n)
        for k in range(n):
            gs[k] = grp[o1[k]]
        o2 = np.argsort(gs, kind="mergesort")           # stable: within a group, still sorted by value
        a = 0
        while a < n:
            b = a
            while b + 1 < n and gs[o2[b + 1]] == gs[o2[a]]:
                b += 1
            m = b - a + 1
            k = a
            while k <= b:
                e = k
                while e + 1 <= b and (vals[o1[o2[e + 1]]] == vals[o1[o2[e]]]
                                      or vals[o1[o2[e + 1]]] - vals[o1[o2[e]]] <= tol):
                    e += 1
                r = ((k - a) + (e - a)) / 2.0 + 1.0
                for q in range(k, e + 1):
                    out[i, idx[o1[o2[q]]]] = r / m
                k = e + 1
            a = b + 1
    return out


@njit(cache=True, parallel=True)
def _group_demean(x, g, ng):
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for i in prange(T):
        tot = np.zeros(ng)
        cnt = np.zeros(ng)
        for j in range(N):
            if np.isfinite(x[i, j]) and np.isfinite(g[i, j]) and 0 <= g[i, j] < ng:
                c = int(g[i, j])
                tot[c] += x[i, j]
                cnt[c] += 1.0
        for j in range(N):
            if np.isfinite(x[i, j]) and np.isfinite(g[i, j]) and 0 <= g[i, j] < ng:
                c = int(g[i, j])
                out[i, j] = x[i, j] - tot[c] / cnt[c]
    return out


def _groups(x, g):
    x, g = as_float(x), as_float(g)
    if x.shape != g.shape:
        raise ValueError("the group must be a label field such as sector")
    return x, g


def group_rank(x, g):
    """Rank across the stocks of the same group today, 0 to 1."""
    return _group_rank(*_groups(x, g))


def group_neutralize(x, g):
    """x minus today's average of x within the stock's group."""
    x, g = _groups(x, g)
    top = np.nanmax(g) if np.isfinite(g).any() else 0.0
    return _group_demean(x, g, int(top) + 1)


# ------------------------------------------------------------------ element-wise

def log(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        if np.ndim(x) == 0:
            return float(np.log(x)) if x > 0 else np.nan
        x = as_float(x)
        return np.where(x == 0, np.nan, np.log(np.where(x == 0, np.nan, x)))


def abs_(x):
    return np.abs(x)


def sign(x):
    return np.sign(x)


def power(x, e):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.power(np.asarray(x, dtype=np.float64), e)


def signed_power(x, e):
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sign(x) * np.power(np.abs(x), e)


def clip(x, lo, hi):
    return np.clip(np.asarray(x, dtype=np.float64), lo, hi)


def where(cond, a, b):
    c = as_bool(cond)
    return np.where(c, a, b)


def min_(a, b):
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(a) | np.isnan(b), np.nan, np.minimum(a, b)) if np.ndim(b) else np.minimum(a, b)


def max_(a, b):
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(a) | np.isnan(b), np.nan, np.maximum(a, b)) if np.ndim(b) else np.maximum(a, b)
