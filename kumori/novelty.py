"""Novelty checks that run before a backtest is spent.

1. Text: the formula (ignoring spacing) or its skeleton (ignoring every number) was already
   submitted. Catches "same idea, different window".
2. Signal: on a sample of dates the formula ranks stocks almost the same way as the
   representative of an existing idea (rank correlation >= novelty.signal_corr_max).

Rejected formulas are logged but are not trials: they do not count toward the DSR bar.
"""
from __future__ import annotations

import numpy as np

from . import ops
from .formula import FormulaError

SAMPLE_EVERY = 21
MAX_REPS = 400


def representatives(store, limit: int = MAX_REPS) -> list[dict]:
    """One trial per cluster (its best in-sample Sharpe), largest clusters first, plus every
    live or out-of-sample-failed leaderboard entry."""
    rows = store.trials("status='tested' AND cluster IS NOT NULL", cols="id, formula, cluster, sharpe, territory")
    by = {}
    for r in rows:
        c = by.setdefault(r["cluster"], {"size": 0, "best": r})
        c["size"] += 1
        if r["sharpe"] is not None and r["sharpe"] > (c["best"]["sharpe"] or -9):
            c["best"] = r
    reps = [{"id": c["best"]["id"], "formula": c["best"]["formula"], "size": c["size"],
             "sharpe": c["best"]["sharpe"], "territory": c["best"]["territory"], "cluster": k}
            for k, c in by.items()]
    reps.sort(key=lambda r: -r["size"])
    reps = reps[:limit]
    have = {r["id"] for r in reps}
    for e in store.board(("pending_oos", "active", "failed_oos")):
        if e["trial_id"] not in have:
            reps.append({"id": e["trial_id"], "formula": e["formula"], "size": 1, "sharpe": e["sharpe"],
                         "territory": e["territory"], "cluster": e["cluster"]})
    return reps


class NoveltyChecker:
    def __init__(self, store, engine, spec, log=print):
        self.engine = engine
        self.lang = engine.lang
        self.limit = spec.novelty.signal_corr_max
        self.canon, self.skel = store.known_texts()
        T = engine.panel.shape[0]
        self.rows = np.arange(engine.start, T, SAMPLE_EVERY)
        self.fps: list[np.ndarray] = []
        self.fp_ids: list = []
        for rep in representatives(store):
            try:
                self._remember(engine.signal(rep["formula"]), rep["id"])
            except FormulaError:
                continue
        if self.fps:
            log(f"  novelty: comparing against {len(self.fps)} existing ideas")

    def fingerprint(self, signal: np.ndarray) -> np.ndarray:
        """Centered, unit-length cross-sectional ranks on the sample dates."""
        r = ops.rank(signal[self.rows]) - 0.5
        r = np.where(np.isfinite(r), r, 0.0)
        r -= r.mean(axis=1, keepdims=True)
        norm = np.sqrt((r * r).sum(axis=1, keepdims=True))
        return (r / np.where(norm > 0, norm, 1.0)).astype(np.float32)

    def _remember(self, signal, trial_id):
        self.fps.append(self.fingerprint(signal))
        self.fp_ids.append(trial_id)

    # ----------------------------------------------------------------- checks
    def check_text(self, formula: str):
        """Returns (status, reason, canonical, skeleton). status is 'ok', 'invalid' or 'duplicate'."""
        try:
            canon, skel = self.lang.canonical(formula), self.lang.skeleton(formula)
        except FormulaError as e:
            return "invalid", str(e), "", ""
        if canon in self.canon:
            return "duplicate", "same formula as an earlier one", canon, skel
        if skel in self.skel:
            return "duplicate", "same formula as an earlier one with different numbers", canon, skel
        return "ok", "", canon, skel

    def check_signal(self, signal: np.ndarray):
        """Returns (ok, highest rank correlation, trial id it matched)."""
        if not self.fps:
            return True, 0.0, None
        fp = self.fingerprint(signal)
        sims = np.einsum("rsn,sn->r", np.stack(self.fps), fp) / len(self.rows)
        k = int(np.argmax(sims))
        return bool(sims[k] < self.limit), float(sims[k]), self.fp_ids[k]

    def accept(self, canon: str, skel: str, signal: np.ndarray | None = None, trial_id=None):
        """Record a formula so later ones in the same round are checked against it."""
        self.canon.add(canon)
        self.skel.add(skel)
        if signal is not None:
            self._remember(signal, trial_id)
