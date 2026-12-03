"""Scoring, the in-sample gates, and the leaderboard rules.

Order of the in-sample gates (cheapest first):
  1. beta      |beta to the benchmark| < beta_max
  2. dsr       Deflated Sharpe Ratio >= dsr_min, against all trials so far
  3. oos_dead  not a near-copy (correlation >= corr_max) of something that already failed out of sample
  4. corr      correlation < corr_max with every live leaderboard entry, OR it collides with exactly
               one entry and has the higher DSR, in which case it challenges that entry
  5. perm      permutation p-value < perm_p_max
A trial that passes goes on the leaderboard as pending_oos and waits for its out-of-sample run.
"""
from __future__ import annotations

import json

import numpy as np

from .dsr import TrialEstimate, deflated_sharpe_all, effective_trials
from .permutation import permutation_test
from .simulate import DAYS, perf_stats
from .store import LIVE, Store


def _corr_to(x: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Correlation of vector x with every column of M."""
    if M.shape[1] == 0:
        return np.zeros(0)
    xc = x - x.mean()
    Mc = M - M.mean(axis=0)
    den = np.sqrt((xc @ xc) * np.einsum("ij,ij->j", Mc, Mc))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (xc @ Mc) / den, 0.0)


class Scores:
    """All tested trials' returns with their current DSR and cluster."""

    def __init__(self, ids, R, est: TrialEstimate | None, dsr):
        self.ids, self.R, self.est, self.dsr = ids, R, est, dsr
        self.pos = {int(i): k for k, i in enumerate(ids)}

    def col(self, trial_id) -> np.ndarray:
        return self.R[:, self.pos[int(trial_id)]]

    def cols(self, trial_ids) -> np.ndarray:
        return self.R[:, [self.pos[int(i)] for i in trial_ids]] if len(trial_ids) else np.zeros((self.R.shape[0], 0))

    @property
    def sr0_annual(self) -> float:
        return float(self.est.sr0 * np.sqrt(DAYS)) if self.est else 0.0


def rescore(store: Store, spec, round: int, log=print) -> Scores:
    """Re-cluster every tested trial, recompute every DSR, and drop leaderboard entries whose
    DSR has fallen under the gate."""
    ids, R = store.returns_matrix()
    if len(ids) == 0:
        return Scores(ids, R, None, np.zeros(0))
    g = spec.gates
    est = effective_trials(R, corr_threshold=g.cluster_corr, detone_market=g.detone, market=store.bench())
    dsr = deflated_sharpe_all(R, est.n_clusters, est.var_sharpe, est.mean_sharpe)
    dsr = np.where(np.isfinite(dsr), dsr, 0.0)
    store.db.executemany("UPDATE trials SET dsr=?, cluster=? WHERE id=?",
                         [(float(d), int(c), int(i)) for d, c, i in zip(dsr, est.labels, ids)])
    scores = Scores(ids, R, est, dsr)
    for e in store.board(LIVE):
        d = float(dsr[scores.pos[e["trial_id"]]])
        if d < g.dsr_min:
            store.board_set(e["trial_id"], round, dsr=d, state="dropped",
                            note=f"DSR fell to {d:.3f} in round {round}")
            log(f"  leaderboard: trial {e['trial_id']} dropped, DSR now {d:.3f}")
        else:
            store.board_set(e["trial_id"], dsr=d)
    store.commit()
    return scores


def run_gates(store: Store, spec, engine, round: int, scores: Scores, log=print) -> list[int]:
    """Put this round's tested trials through the in-sample gates. Returns the ids that passed."""
    g = spec.gates
    new = store.trials("round=? AND status='tested'", (round,), order="dsr DESC")
    dead = [r["trial_id"] for r in store.board(("failed_oos",))]
    dead_R = scores.cols(dead)
    passed = []
    for t in new:
        tid = t["id"]
        x = scores.col(tid)
        if abs(t["beta"]) >= g.beta_max:
            store.update_trial(tid, gate="beta")
            continue
        if g.is_sharpe_min > 0 and t["sharpe"] < g.is_sharpe_min:
            store.update_trial(tid, gate="sharpe")
            continue
        if g.min_positive_blocks > 0:
            ok = sum(float(b.mean()) > 0 for b in np.array_split(x, g.n_blocks))
            if ok < g.min_positive_blocks:
                store.update_trial(tid, gate="blocks")
                continue
        if t["dsr"] < g.dsr_min:
            store.update_trial(tid, gate="dsr")
            continue
        if len(dead) and float(np.max(_corr_to(x, dead_R))) >= g.corr_max:
            store.update_trial(tid, gate="oos_dead")
            continue
        live = store.board(LIVE + ("pool",)) if g.pool else store.board(LIVE)
        live_ids = [e["trial_id"] for e in live]
        replaces = None
        max_corr, corr_with = 0.0, None
        if live_ids:
            c = _corr_to(x, scores.cols(live_ids))
            k = int(np.argmax(c))
            max_corr, corr_with = float(c[k]), live_ids[k]
            if max_corr >= g.corr_max:
                collisions = int(np.sum(c >= g.corr_max))
                # higher DSR wins; if both DSRs have saturated at 1.0, the higher Sharpe does
                if collisions == 1 and (t["dsr"], t["sharpe"]) > (live[k]["dsr"], live[k]["sharpe"]):
                    replaces = corr_with
                else:
                    store.update_trial(tid, gate="corr", max_corr=max_corr, corr_with=corr_with)
                    continue
        perm = permutation_test(engine, t["formula"], t["sharpe"], g.perm_runs, g.perm_p_max,
                                method=g.perm_method)
        store.update_trial(tid, perm_p=perm.p, perm_runs=perm.runs, max_corr=max_corr, corr_with=corr_with)
        if perm.p >= g.perm_p_max:
            store.update_trial(tid, gate="perm")
            store.commit()
            log(f"  trial {tid}: failed permutation test (p >= {perm.p:.3f} after {perm.runs} runs)")
            continue
        store.update_trial(tid, gate="passed")
        store.board_add(tid, round, float(t["dsr"]), replaces, state="pool" if g.pool else "pending_oos")
        if replaces is not None:
            inc = store.db.execute("SELECT state FROM leaderboard WHERE trial_id=?", (replaces,)).fetchone()
            if inc and inc["state"] in ("pending_oos", "pool"):         # incumbent never ran out of sample: swap now
                store.board_set(replaces, round, state="replaced", note=f"replaced by trial {tid} before its OOS run")
        store.commit()
        passed.append(tid)
        log(f"  trial {tid}: " + ("joins the pool" if g.pool else "passed in-sample gates") + f" (DSR {t['dsr']:.3f}, Sharpe {t['sharpe']:.2f}, "
            f"beta {t['beta']:.2f}, p {perm.p:.3f}, max corr {max_corr:.2f})"
            + (f", challenges trial {replaces}" if replaces else ""))
    store.commit()
    return passed


def record_oos(store: Store, spec, trial_id: int, sharpe: float, stats: dict, engine: str, round=None) -> str:
    """Store an out-of-sample result and apply the floor. Returns the entry's new state."""
    store.add_oos_run(trial_id, engine, float(sharpe), stats)
    e = store.db.execute("SELECT * FROM leaderboard WHERE trial_id=?", (trial_id,)).fetchone()
    if e is None or e["state"] != "pending_oos":
        store.commit()
        return e["state"] if e else "unknown"
    if sharpe >= spec.gates.oos_sharpe_min:
        state = "active"
        if e["replaces"] is not None:
            inc = store.db.execute("SELECT state FROM leaderboard WHERE trial_id=?", (e["replaces"],)).fetchone()
            if inc and inc["state"] in LIVE:
                store.board_set(e["replaces"], round, state="replaced", note=f"replaced by trial {trial_id}")
    else:
        state = "failed_oos"
    store.board_set(trial_id, round, state=state, oos_sharpe=float(sharpe), oos_stats=json.dumps(stats))
    store.commit()
    return state


def portfolio(store: Store, bench: np.ndarray | None = None) -> dict:
    """The leaderboard as one equal-weight portfolio, in sample."""
    ids = [e["trial_id"] for e in store.board(("active",))]
    if not ids:
        return {"n": 0}
    _, R = store.returns_matrix(ids)
    r = R.mean(axis=1)
    out = perf_stats(r, bench if bench is not None else np.full(len(r), np.nan))
    C = np.corrcoef(R, rowvar=False) if len(ids) > 1 else np.ones((1, 1))
    out.update(n=len(ids), ids=ids, returns=r, corr=C,
               avg_corr=float((C.sum() - len(ids)) / max(len(ids) * (len(ids) - 1), 1)))
    return out
