"""Permutation test: is the strategy better than chance?

    p = (shuffled runs at least as good as the real one + 1) / (runs + 1)

Two methods (gates.perm_method):

  days    Shuffle whole days of history (Panel.permuted), re-evaluate the formula on the
          shuffled prices and re-run the backtest. Keeps the market's drift and the links
          between stocks; destroys time patterns. Tests WHEN: does the signal's timing matter?

  signal  Keep history as it is. At every rebalance, shuffle which stock gets which score,
          within sector when sector labels exist. The formula is not re-evaluated, so it is
          much faster. Tests WHICH: are these stocks better than random ones with the same
          spread of scores? This is the right test for slow signals such as value or quality,
          whose edge is which stocks, not when.

The loop stops as soon as the verdict cannot change: once enough shuffled runs have beaten
the real one that p can no longer fall below the threshold.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from .backtest import Engine


@dataclass
class PermResult:
    p: float            # exact if finished, otherwise a lower bound that already fails the gate
    runs: int
    beaten: int         # shuffled runs with Sharpe >= the real one
    finished: bool
    null_mean: float
    null_p95: float
    method: str = "days"


def _seed(formula: str) -> int:
    return int.from_bytes(hashlib.sha256(formula.encode()).digest()[:8], "little")


def shuffle_signal(signal: np.ndarray, rows: np.ndarray, mask: np.ndarray, groups: np.ndarray | None,
                   rng: np.random.Generator) -> np.ndarray:
    """A copy of `signal` where, on each decision row, the scores of the eligible stocks are
    dealt out again at random (within each group when `groups` is given)."""
    out = signal.copy()
    for t in rows:
        ok = mask[t] & np.isfinite(signal[t])
        if groups is None:
            idx = np.flatnonzero(ok)
            out[t, idx] = signal[t, rng.permutation(idx)]
            continue
        g = groups[t]
        labelled = ok & np.isfinite(g)
        for code in np.unique(g[labelled]):
            idx = np.flatnonzero(labelled & (g == code))
            out[t, idx] = signal[t, rng.permutation(idx)]
        idx = np.flatnonzero(ok & ~np.isfinite(g))          # stocks with no label: shuffle together
        out[t, idx] = signal[t, rng.permutation(idx)]
    return out


def permutation_test(engine: Engine, formula: str, real_sharpe: float, runs: int = 1000,
                     p_max: float | None = None, seed: int | None = None, method: str = "days") -> PermResult:
    if method not in ("days", "signal"):
        raise ValueError("method must be 'days' or 'signal'")
    rng = np.random.default_rng(_seed(formula) if seed is None else seed)
    # p < p_max needs beaten + 1 < p_max * (runs + 1); once beaten reaches this the gate has failed
    stop_at = math.ceil(p_max * (runs + 1)) - 1 if p_max is not None else runs + 1
    if method == "signal":
        signal = engine.signal(formula)
        a = engine.spec.allocation
        rows = np.arange(max(engine.start - 1, 0), signal.shape[0] - 1, a.rebalance_days)
        groups = engine.panel.field("sector") if "sector" in engine.panel.labels else None
    null = []
    beaten = 0
    for _ in range(runs):
        try:
            if method == "days":
                s = engine.run(formula, panel=engine.panel.permuted(rng)).stats["sharpe"]
            else:
                s = engine.run_signal(shuffle_signal(signal, rows, engine.mask, groups, rng)).stats["sharpe"]
        except Exception:
            s = 0.0
        null.append(s)
        beaten += s >= real_sharpe
        if beaten >= stop_at:
            break
    done = len(null)
    p = (beaten + 1) / (runs + 1)      # if stopped early this is a lower bound, already over p_max
    arr = np.array(null) if null else np.zeros(1)
    return PermResult(float(p), done, int(beaten), done == runs, float(arr.mean()),
                      float(np.percentile(arr, 95)), method)
