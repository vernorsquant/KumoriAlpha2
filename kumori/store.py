"""The returns store: one SQLite file with every trial, its daily in-sample returns, the
leaderboard, the out-of-sample runs and the round log.

    trials        every formula ever received, with status and (if backtested) returns
    leaderboard   in-sample passers and what became of them
    oos_runs      every out-of-sample run ever made (each one is counted)
    rounds        one row per round
    territory_log what each territory produced in each round
    meta          spec fingerprint and the in-sample dates

Trial status: tested | duplicate | near_copy | invalid | flat
Trial gate (tested only): beta | dsr | corr | oos_dead | perm | passed
Leaderboard state: pending_oos | active | failed_oos | dropped | replaced
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value BLOB);
CREATE TABLE IF NOT EXISTS trials (
    id INTEGER PRIMARY KEY, round INTEGER, agent INTEGER, territory TEXT,
    formula TEXT, canonical TEXT, skeleton TEXT, idea TEXT,
    status TEXT, reason TEXT, created TEXT,
    sharpe REAL, ann_return REAL, ann_vol REAL, max_drawdown REAL, beta REAL, alpha_sharpe REAL,
    turnover REAL, dsr REAL, cluster INTEGER, gate TEXT,
    perm_p REAL, perm_runs INTEGER, max_corr REAL, corr_with INTEGER, returns BLOB);
CREATE INDEX IF NOT EXISTS trials_status ON trials(status);
CREATE INDEX IF NOT EXISTS trials_round ON trials(round);
CREATE INDEX IF NOT EXISTS trials_skeleton ON trials(skeleton);
CREATE TABLE IF NOT EXISTS leaderboard (
    trial_id INTEGER PRIMARY KEY, state TEXT, added_round INTEGER, updated_round INTEGER,
    dsr REAL, replaces INTEGER, oos_sharpe REAL, oos_stats TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS oos_runs (
    id INTEGER PRIMARY KEY, trial_id INTEGER, ran_at TEXT, engine TEXT, sharpe REAL, stats TEXT);
CREATE TABLE IF NOT EXISTS rounds (
    round INTEGER PRIMARY KEY, started TEXT, finished TEXT, received INTEGER, tested INTEGER,
    passed INTEGER, n_trials INTEGER, n_clusters INTEGER, var_sharpe REAL, sr0_annual REAL, notes TEXT);
CREATE TABLE IF NOT EXISTS territory_log (
    round INTEGER, territory TEXT, received INTEGER, tested INTEGER, new_clusters INTEGER, passed INTEGER,
    PRIMARY KEY (round, territory));
"""
TRIAL_STATS = ("sharpe", "ann_return", "ann_vol", "max_drawdown", "beta", "alpha_sharpe", "turnover")
LIVE = ("pending_oos", "active")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Store:
    def __init__(self, path, spec=None, dates=None, bench=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=60)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        if spec is not None:
            self._bind(spec, dates)
            if bench is not None and self.meta("bench") is None:
                self.set_meta("bench", np.nan_to_num(np.asarray(bench, dtype=np.float64)).tobytes())

    def close(self):
        self.db.close()

    # -------------------------------------------------------------------- meta
    def meta(self, key, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return default if row is None else row["value"]

    def set_meta(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, value))
        self.db.commit()

    def _bind(self, spec, dates):
        fp = spec.fingerprint()
        have = self.meta("fingerprint")
        if have is None:
            self.set_meta("fingerprint", fp)
            self.set_meta("created", now())
        elif have != fp:
            raise RuntimeError(
                "The spec sheet's data, allocation or constraints differ from the ones this campaign "
                f"was started with ({self.path}). Old and new trials would not be comparable. "
                "Point [run] workdir at a new folder to start a new campaign.")
        if dates is not None:
            blob = np.asarray(dates, dtype="datetime64[D]").astype(np.int64).tobytes()
            have = self.meta("dates")
            if have is None:
                self.set_meta("dates", blob)
            elif have != blob:
                raise RuntimeError("The in-sample dates in the data no longer match this campaign's store.")

    def dates(self) -> np.ndarray:
        blob = self.meta("dates")
        return np.frombuffer(blob, dtype=np.int64).astype("datetime64[D]") if blob else np.array([], "datetime64[D]")

    def bench(self):
        """The benchmark's daily in-sample returns, if the campaign stored them."""
        blob = self.meta("bench")
        return np.frombuffer(blob, dtype=np.float64) if blob else None

    # ------------------------------------------------------------------ trials
    def add_trial(self, *, round, agent, territory, formula, canonical="", skeleton="", idea="",
                  status, reason="", stats=None, returns=None) -> int:
        stats = stats or {}
        blob = None if returns is None else np.asarray(returns, dtype=np.float32).tobytes()
        cur = self.db.execute(
            "INSERT INTO trials (round, agent, territory, formula, canonical, skeleton, idea, status, reason, "
            "created, sharpe, ann_return, ann_vol, max_drawdown, beta, alpha_sharpe, turnover, returns) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (round, agent, territory, formula, canonical, skeleton, idea, status, reason, now(),
             *[stats.get(k) for k in TRIAL_STATS], blob))
        self.db.commit()
        return int(cur.lastrowid)

    def update_trial(self, trial_id: int, **fields):
        if fields:
            sets = ", ".join(f"{k}=?" for k in fields)
            self.db.execute(f"UPDATE trials SET {sets} WHERE id=?", (*fields.values(), trial_id))

    def commit(self):
        self.db.commit()

    def trial(self, trial_id: int):
        return self.db.execute("SELECT * FROM trials WHERE id=?", (trial_id,)).fetchone()

    def trials(self, where="1", args=(), cols="*", order="id"):
        return self.db.execute(f"SELECT {cols} FROM trials WHERE {where} ORDER BY {order}", args).fetchall()

    def count(self, where="1", args=()) -> int:
        return int(self.db.execute(f"SELECT COUNT(*) FROM trials WHERE {where}", args).fetchone()[0])

    def known_texts(self) -> tuple[set, set]:
        """(canonical formulas, skeletons) of everything already submitted and not invalid."""
        rows = self.db.execute("SELECT canonical, skeleton FROM trials WHERE status != 'invalid'").fetchall()
        return {r["canonical"] for r in rows}, {r["skeleton"] for r in rows}

    def returns_matrix(self, ids=None) -> tuple[np.ndarray, np.ndarray]:
        """(trial ids, days x trials matrix) for tested trials, in id order."""
        if ids is None:
            rows = self.db.execute("SELECT id, returns FROM trials WHERE status='tested' ORDER BY id").fetchall()
        else:
            ids = [int(i) for i in ids]
            if not ids:
                return np.array([], dtype=np.int64), np.zeros((len(self.dates()), 0))
            q = ",".join("?" * len(ids))
            got = {r["id"]: r for r in self.db.execute(f"SELECT id, returns FROM trials WHERE id IN ({q})", ids)}
            rows = [got[i] for i in ids if i in got]
        out_ids = np.array([r["id"] for r in rows], dtype=np.int64)
        if not rows:
            return out_ids, np.zeros((len(self.dates()), 0))
        R = np.column_stack([np.frombuffer(r["returns"], dtype=np.float32) for r in rows]).astype(np.float64)
        return out_ids, R

    def next_round(self) -> int:
        a = self.db.execute("SELECT MAX(round) FROM rounds").fetchone()[0]
        return int(a or 0) + 1

    # ------------------------------------------------------------- leaderboard
    def board(self, states=LIVE):
        q = ",".join("?" * len(states))
        return self.db.execute(
            f"SELECT l.*, t.formula, t.idea, t.territory, t.sharpe, t.beta, t.turnover, t.max_drawdown, "
            f"t.ann_return, t.ann_vol, t.perm_p, t.max_corr, t.cluster, t.round AS trial_round "
            f"FROM leaderboard l JOIN trials t ON t.id = l.trial_id WHERE l.state IN ({q}) "
            f"ORDER BY l.dsr DESC", tuple(states)).fetchall()

    def board_add(self, trial_id, round, dsr, replaces=None, state="pending_oos"):
        self.db.execute("INSERT OR REPLACE INTO leaderboard (trial_id, state, added_round, updated_round, dsr, replaces) "
                        "VALUES (?,?,?,?,?,?)", (trial_id, state, round, round, dsr, replaces))

    def board_set(self, trial_id, round=None, **fields):
        if round is not None:
            fields["updated_round"] = round
        sets = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE leaderboard SET {sets} WHERE trial_id=?", (*fields.values(), trial_id))

    def add_oos_run(self, trial_id, engine, sharpe, stats):
        self.db.execute("INSERT INTO oos_runs (trial_id, ran_at, engine, sharpe, stats) VALUES (?,?,?,?,?)",
                        (trial_id, now(), engine, sharpe, json.dumps(stats)))

    def oos_run_count(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM oos_runs").fetchone()[0])

    # ------------------------------------------------------------------ rounds
    def round_start(self, round):
        self.db.execute("INSERT OR REPLACE INTO rounds (round, started) VALUES (?,?)", (round, now()))
        self.db.commit()

    def round_finish(self, round, **fields):
        fields["finished"] = now()
        sets = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE rounds SET {sets} WHERE round=?", (*fields.values(), round))
        self.db.commit()

    def rounds(self):
        return self.db.execute("SELECT * FROM rounds WHERE finished IS NOT NULL ORDER BY round").fetchall()

    def log_territory(self, round, territory, received, tested, new_clusters, passed):
        self.db.execute("INSERT OR REPLACE INTO territory_log VALUES (?,?,?,?,?,?)",
                        (round, territory, received, tested, new_clusters, passed))

    def territory_log(self):
        return self.db.execute("SELECT * FROM territory_log ORDER BY round").fetchall()
