"""Combined strategies.

A combined strategy holds the average of its members' books: at every rebalance each stock's
weight is the mean of the weights the member formulas would hold on their own. Its return is
therefore the mean of the members' returns (trades that cancel between members make the real
cost slightly lower, never higher).

Members are the campaign's pool: formulas that passed the stability gates on the in-sample
(mining) window. No fitted weights and no selection inside the pool, so there is nothing to
overfit at this step.

Gates, in order:
  1. in-sample Sharpe of the combination        >= gates.combo_sharpe_min
  2. validation-window Sharpe of the combination >= gates.val_sharpe_min   (one look per member set)
  3. QuantConnect cloud out-of-sample Sharpe     >= gates.oos_sharpe_min   (the final say)

The validation window is never shown to the agents and never used to pick members.
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import qc_cloud
from .simulate import DAYS

SCHEMA = """CREATE TABLE IF NOT EXISTS composites (
    id INTEGER PRIMARY KEY, created TEXT, members TEXT, n INTEGER, avg_corr REAL,
    is_sharpe REAL, val_sharpe REAL, state TEXT, oos_sharpe REAL, stats TEXT)"""

MAX_VALIDATIONS_PER_DAY = 3


def _sharpe(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=np.float64)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(DAYS)) if len(r) > 2 and r.std() > 1e-12 else 0.0


def average_schedules(schedules: list[list]) -> list:
    """Mean of several weight schedules, rebalance date by rebalance date."""
    n = len(schedules)
    by_date: dict[str, dict] = {}
    trade: dict[str, str] = {}
    for sched in schedules:
        for row in sched:
            acc = by_date.setdefault(row["decision_date"], {})
            trade[row["decision_date"]] = row["trade_date"]
            for t, w in row["weights"].items():
                acc[t] = acc.get(t, 0.0) + w / n
    return [{"decision_date": d, "trade_date": trade[d],
             "weights": {t: round(w, 6) for t, w in by_date[d].items() if abs(w) > 1e-7}}
            for d in sorted(by_date)]


def rows(store) -> list:
    store.db.execute(SCHEMA)
    return store.db.execute("SELECT * FROM composites ORDER BY id").fetchall()


def build(spec, store, log=print) -> int | None:
    """Combine the current pool, apply the in-sample and validation gates. Returns the composite
    id if it now waits for its cloud out-of-sample run."""
    g = spec.gates
    store.db.execute(SCHEMA)
    pool = store.board(("pool",))
    if len(pool) < 2:
        log(f"compose: the pool has {len(pool)} member(s); need at least 2")
        return None
    ids = sorted(int(e["trial_id"]) for e in pool)
    key = json.dumps(ids)
    if store.db.execute("SELECT 1 FROM composites WHERE members=?", (key,)).fetchone():
        log("compose: this exact pool has already been evaluated; nothing to do")
        return None
    _, R = store.returns_matrix(ids)
    is_sharpe = _sharpe(R.mean(axis=1))
    C = np.corrcoef(R, rowvar=False)
    avg_corr = float((C.sum() - len(ids)) / (len(ids) * (len(ids) - 1)))
    log(f"compose: {len(ids)} pool members, average pairwise correlation {avg_corr:.2f}, "
        f"combined in-sample Sharpe {is_sharpe:.2f} (floor {g.combo_sharpe_min:g})")

    def record(state, val=None):
        cur = store.db.execute(
            "INSERT INTO composites (created, members, n, avg_corr, is_sharpe, val_sharpe, state) VALUES (?,?,?,?,?,?,?)",
            (time.strftime("%Y-%m-%d %H:%M:%S"), key, len(ids), avg_corr, is_sharpe, val, state))
        store.commit()
        return cur.lastrowid

    if is_sharpe < g.combo_sharpe_min:
        record("failed_is")
        log("compose: below the in-sample floor; the validation window was not touched")
        return None
    today = time.strftime("%Y-%m-%d")
    used = store.db.execute("SELECT COUNT(*) FROM composites WHERE val_sharpe IS NOT NULL AND created LIKE ?",
                            (today + "%",)).fetchone()[0]
    if used >= MAX_VALIDATIONS_PER_DAY:
        log(f"compose: {used} validation looks already used today (limit {MAX_VALIDATIONS_PER_DAY}); try tomorrow")
        return None
    formulas = {int(e["trial_id"]): e["formula"] for e in pool}
    val = []
    for k, tid in enumerate(ids):
        qc_cloud._wait_for_memory(log)
        _, r, _ = qc_cloud.in_child(qc_cloud.member_run, spec, formulas[tid], "val")
        val.append(r)
        log(f"  validation run {k + 1}/{len(ids)} done")
    val_sharpe = _sharpe(np.mean(np.vstack(val), axis=0))
    ok = val_sharpe >= g.val_sharpe_min
    cid = record("pending_oos" if ok else "failed_val", val_sharpe)
    log(f"compose: combination {cid} validation Sharpe {val_sharpe:.2f} (floor {g.val_sharpe_min:g}): "
        + ("goes to the cloud out-of-sample run" if ok else "stops here"))
    return cid if ok else None


def run_cloud(spec, store, log=print) -> list[dict]:
    """Cloud out-of-sample run for every combination waiting for one."""
    store.db.execute(SCHEMA)
    out = []
    pending = store.db.execute("SELECT * FROM composites WHERE state='pending_oos' ORDER BY id").fetchall()
    if not pending:
        return out
    client = qc_cloud.QCClient(spec.lean.cloud_organization, spec.lean.cloud_credentials)
    for c in pending:
        ids = json.loads(c["members"])
        q = ",".join("?" * len(ids))
        formulas = {r["id"]: r["formula"] for r in store.db.execute(f"SELECT id, formula FROM trials WHERE id IN ({q})", ids)}
        scheds, rets = [], []
        for k, tid in enumerate(ids):
            qc_cloud._wait_for_memory(log)
            s, r, _ = qc_cloud.in_child(qc_cloud.member_run, spec, formulas[tid], "oos")
            scheds.append(s)
            rets.append(r)
            log(f"  combination {c['id']}: out-of-sample schedule {k + 1}/{len(ids)} computed")
        stats = {"engine_sharpe": _sharpe(np.mean(np.vstack(rets), axis=0))}
        stats.update(qc_cloud.cloud_backtest(spec, client, f"combo_{c['id']}",
                                             qc_cloud.pack(spec, average_schedules(scheds), "oos", f"combo_{c['id']}"), log))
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
