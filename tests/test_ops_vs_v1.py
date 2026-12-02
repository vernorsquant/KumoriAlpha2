"""The fast operators must give the same numbers as the v1 pandas engine.

One deliberate difference: cross-sectional rank() here gives tied ranks to scores that
are equal up to rounding noise (relative gap under 1e-10). pandas lets 1e-16 noise split
such ties. So expressions containing rank() may differ from v1 by a rank step or two on a
small share of cells; everything else must match to 1e-7.
"""
import collections
import glob
import json
import random
import re

import numpy as np
import pytest

from conftest import V1_RESULTS, v1_engine
from kumori.formula import evaluate

OPS = [
    "ts_mean(close,20)", "ts_mean(returns,63)", "ts_std(returns,21)", "ts_std(close,126)",
    "ts_sum(volume,10)", "ts_min(low,63)", "ts_max(high,63)", "ts_argmax(close,30)", "ts_argmin(close,30)",
    "ts_rank(close,63)", "ts_rank(volume,21)", "ts_delta(close,5)", "ts_delay(close,3)",
    "ts_corr(close,volume,63)", "ts_corr(returns,ts_delay(returns,1),126)", "ts_cov(returns,log(volume),42)",
    "ts_skew(returns,63)", "ts_kurt(returns,63)", "ts_product(1+returns,21)", "decay_linear(returns,42)",
    "ts_count(returns,20)", "rank(close)", "rank(ts_delta(close,5))", "zscore(returns)", "demean(returns)",
    "scale(returns)", "log(volume)", "abs(returns)", "sign(returns)", "signed_power(returns,2)",
    "power(close,0.5)", "clip(returns,-0.01,0.01)", "where(close>open,high,low)", "where(returns>0,1,0)",
    "min(close,open)", "max(close,open)", "max(returns,0)", "close/open", "-1*returns", "vwap", "adv20",
    "log_returns", "(high-low)/close", "returns>0", "rank(volume)*rank(-1*returns)",
    "ts_mean(where(ts_std(returns,21)<ts_std(returns,126),1,0),63)",
    "ts_std(log(close/open+1e-9)-log(open/(ts_delay(close,1)+0.001)+1e-9),126)",
]
_ENGINES = {}


def _v1(which, request):
    if which not in _ENGINES:
        _ENGINES[which] = v1_engine(request.getfixturevalue(which))
    return _ENGINES[which]


def _compare(ours, ref, rtol=1e-7, atol=1e-9):
    ref = np.asarray(ref, dtype=np.float64)
    ref = np.where(np.isinf(ref), np.nan, ref)
    ours = np.where(np.isinf(ours), np.nan, np.asarray(ours, dtype=np.float64))
    nan_mismatch = int((np.isnan(ours) != np.isnan(ref)).sum())
    both = ~np.isnan(ours) & ~np.isnan(ref)
    diff = np.abs(ours[both] - ref[both])
    bad = int((diff > atol + rtol * np.abs(ref[both])).sum())
    corr = float(np.corrcoef(ours[both], ref[both])[0, 1]) if bad and both.sum() > 2 else 1.0
    return nan_mismatch, bad, int(both.sum()), corr


def _has_cs_rank(expr):
    return re.search(r"(?<![a-z_])rank\(", expr) is not None


@pytest.mark.parametrize("which", ["panel", "dirty_panel"])
@pytest.mark.parametrize("expr", OPS)
def test_operator_matches_v1(expr, which, request):
    p = request.getfixturevalue(which)
    nan_mismatch, bad, n, corr = _compare(evaluate(p, expr), _v1(which, request).eval(expr))
    assert n > 0
    assert nan_mismatch == 0, f"{nan_mismatch} cells are missing in one engine but not the other"
    if _has_cs_rank(expr):
        assert bad <= 0.02 * n and corr > 0.9999, f"{bad} of {n} values differ (corr {corr:.6f})"
    else:
        assert bad == 0, f"{bad} of {n} values differ"


def _v1_formulas(n):
    seen = collections.OrderedDict()
    for fp in sorted(glob.glob(str(V1_RESULTS / "configs_q_r*.json"))):
        for c in json.load(open(fp)):
            for k, v in c.items():
                if k.startswith(("formula", "gate", "short_formula")) and isinstance(v, str) \
                        and v.strip() and "LIB:" not in v and "FUND:" not in v:
                    seen[v.strip()] = 1
    formulas = list(seen)
    random.Random(0).shuffle(formulas)
    return formulas[:n]


@pytest.mark.skipif(not V1_RESULTS.exists(), reason="v1 repo not next to this one")
def test_real_v1_formulas_match(dirty_panel):
    """200 real v1 formulas: the signals agree, and so do the top-6 picks on rebalance days."""
    eng = v1_engine(dirty_panel)
    formulas = _v1_formulas(200)
    worse, exact, pick_diff, picks = [], 0, 0, 0
    for f in formulas:
        ours = evaluate(dirty_panel, f)
        ref = eng.eval(f).to_numpy(dtype=np.float64)
        nan_mismatch, bad, n, corr = _compare(ours, ref, rtol=1e-6, atol=1e-8)
        exact += bad == 0 and nan_mismatch == 0
        if nan_mismatch or bad > 0.30 * max(n, 1) or corr < 0.999:
            worse.append((f, nan_mismatch, bad, n, corr))
        for t in range(300, len(ours) - 1, 63):
            a, b = ours[t], ref[t]
            if np.isfinite(a).sum() < 6:
                continue
            picks += 1
            top_a = np.argsort(np.where(np.isfinite(a), a, -np.inf), kind="stable")[-6:]
            top_b = np.argsort(np.where(np.isfinite(b), b, -np.inf), kind="stable")[-6:]
            pick_diff += len(set(top_a) - set(top_b)) > 1      # more than one name swapped
    print(f"\n{exact}/{len(formulas)} formulas identical to v1; "
          f"{pick_diff}/{picks} rebalance picks differ by more than one name")
    assert not worse, f"{len(worse)} of {len(formulas)} formulas differ, e.g. {worse[0]}"
    assert exact >= 0.85 * len(formulas)
    assert pick_diff <= 0.01 * picks
