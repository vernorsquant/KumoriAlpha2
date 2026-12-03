"""Engine: formula -> signal -> simulated returns over one window.

An Engine only ever holds data up to the end of its window. The in-sample engine never
loads a single out-of-sample row; history before the window start is kept as warm-up for
the rolling operators.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Panel, load_panel
from .formula import Evaluator, language_for
from .simulate import SimResult, perf_stats, simulate
from .universe import universe_mask


@dataclass
class Result:
    formula: str
    returns: np.ndarray       # daily net returns inside the window
    stats: dict
    sim: SimResult
    dates: np.ndarray         # dates inside the window


class Engine:
    def __init__(self, spec, panel: Panel | None = None, window: str = "is"):
        if window not in ("is", "val", "oos"):
            raise ValueError("window must be 'is', 'val' or 'oos'")
        self.spec = spec
        self.window = window
        lo, hi = {"is": spec.data.in_sample, "val": spec.data.validation, "oos": spec.data.out_of_sample}[window]
        full = panel if panel is not None else load_panel(spec)
        self.panel = full.slice(None, hi)
        self.start = self.panel.index_of(lo)
        T = self.panel.shape[0]
        if self.start >= T - 1:
            raise ValueError(f"no data inside the {window} window {lo} .. {hi}")
        self.dates = self.panel.dates[self.start:]
        self.bench = self.panel.bench_returns()[self.start:]
        self.lang = language_for(spec, self.panel)          # the search space
        self.mask = universe_mask(self.panel, spec)         # the universe, day by day

    def _mask(self, panel):
        return self.mask if panel is None or panel is self.panel else universe_mask(panel, self.spec)

    def signal(self, formula: str, panel: Panel | None = None, mask=None) -> np.ndarray:
        mask = self._mask(panel) if mask is None else mask
        return Evaluator(panel or self.panel, mask, self.lang).eval(formula)

    def run_signal(self, signal: np.ndarray, formula: str = "", panel: Panel | None = None, mask=None) -> Result:
        p = panel or self.panel
        mask = self._mask(panel) if mask is None else mask
        sim = simulate(p, signal, self.spec, self.start, mask)
        s = slice(self.start, None)
        bench = self.bench if p is self.panel else p.bench_returns()[s]
        stats = perf_stats(sim.returns[s], bench, sim.turnover[s], sim.gross[s])
        stats["trades"] = int(len(sim.trade_rows))
        held = (np.abs(sim.weights) > 1e-9).sum(axis=1)
        stats["avg_names"] = float(held.mean()) if len(held) else 0.0
        return Result(formula, sim.returns[s].copy(), stats, sim, self.dates)

    def run(self, formula: str, panel: Panel | None = None) -> Result:
        mask = self._mask(panel)
        return self.run_signal(self.signal(formula, panel, mask), formula, panel, mask)

    def schedule(self, result: Result) -> list[dict]:
        """The weights set at each rebalance, as dates and tickers (for the LEAN hand-off)."""
        out = []
        tick = self.panel.tickers
        for k, (d_row, t_row) in enumerate(zip(result.sim.decision_rows, result.sim.trade_rows)):
            w = result.sim.weights[k]
            nz = np.flatnonzero(np.abs(w) > 1e-9)
            out.append({"decision_date": str(self.panel.dates[d_row]),
                        "trade_date": str(self.panel.dates[t_row]),
                        "weights": {tick[j]: round(float(w[j]), 6) for j in nz}})
        return out
