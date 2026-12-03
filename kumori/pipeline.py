"""One round of the loop, and the loop itself.

round:  plan -> briefs -> agents -> novelty checks -> backtest -> store -> rescore everything
        -> in-sample gates -> out-of-sample hand-off -> dashboard
"""
from __future__ import annotations

import collections
import json
import random
import time
from pathlib import Path

import numpy as np

from . import agents, leaderboard, prompts, scheduler
from .backtest import Engine
from .formula import FormulaError
from .novelty import NoveltyChecker, representatives
from .simulate import DAYS
from .store import LIVE, Store


class Campaign:
    def __init__(self, spec, log=print, panel=None):
        self.spec, self.log = spec, log
        self.workdir = spec.workdir
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.engine = Engine(spec, panel)                         # in-sample only
        self.store = Store(self.workdir / "kumori.db", spec, self.engine.dates, self.engine.bench)
        self._checked = False

    def ensure_selftest(self):
        """Refuse to run a campaign whose own settings or custom_constraints look ahead or
        break a limit. Checked once per process, before the first round."""
        if self._checked:
            return
        from .selftest import selftest
        if not selftest(self.spec, self.engine, self.log):
            raise RuntimeError("selftest failed: fix the settings or custom_constraints before running a round")
        self._checked = True

    # ------------------------------------------------------------------ state
    def prompt_state(self, scores) -> dict:
        """What the agents are told. In-sample facts only."""
        return {
            "usage": prompts.operator_usage(self.store, self.engine.lang),
            "lang": self.engine.lang,
            "field_docs": self.engine.panel.field_docs,
            "reps": representatives(self.store),
            "board": [dict(e) for e in self.store.board(LIVE + ("pool",) if self.spec.gates.pool else LIVE)],
            "n_trials": len(scores.ids),
            "n_clusters": scores.est.n_clusters if scores.est else 0,
            "sr0": scores.sr0_annual,
        }

    # ------------------------------------------------------------------ round
    def run_round(self) -> dict:
        spec, store, engine, log = self.spec, self.store, self.engine, self.log
        self.ensure_selftest()
        rnd = store.next_round()
        rdir = self.workdir / "rounds" / f"r{rnd:04d}"
        rdir.mkdir(parents=True, exist_ok=True)
        store.round_start(rnd)
        t0 = time.time()
        log(f"round {rnd} started")

        scores = leaderboard.rescore(store, spec, rnd, log)
        state = self.prompt_state(scores)
        rng = random.Random(rnd)
        plan = scheduler.plan_round(spec, store, state, rng)
        briefs = {}
        for p in plan:
            j = p["agent"]
            text = prompts.build_brief(spec, store, rnd, j, p["territory"], p["target"],
                                       agents.out_file(rdir, j).resolve(), state, random.Random(rnd * 100 + j))
            briefs[j] = rdir / f"brief_{j}.txt"
            briefs[j].write_text(text, encoding="utf-8")
        (rdir / "plan.json").write_text(json.dumps(
            [{"agent": p["agent"], "territory": p["territory"]["name"], "target": p["target"]} for p in plan],
            indent=1), encoding="utf-8")
        log("  territories: " + ", ".join(p["territory"]["name"] for p in plan))

        delivered = agents.run_agents(spec, rdir, briefs, rnd, log, engine.lang)
        cands = agents.collect(rdir, list(briefs), log)
        log(f"  {delivered} of {len(briefs)} agents delivered, {len(cands)} formulas")

        terr = {p["agent"]: p["territory"]["name"] for p in plan}
        tally = collections.Counter()
        novelty = NoveltyChecker(store, engine, spec, log)
        per_agent = collections.Counter()
        for c in cands:
            j, formula = c["agent"], c["formula"]
            per_agent[j] += 1
            if per_agent[j] > 2 * spec.agents.per_agent:          # an agent that floods is cut off
                continue
            base = dict(round=rnd, agent=j, territory=terr[j], formula=formula, idea=c["idea"])
            status, reason, canon, skel = novelty.check_text(formula)
            if status != "ok":
                store.add_trial(**base, canonical=canon, skeleton=skel, status=status, reason=reason)
                tally[status] += 1
                continue
            try:
                signal = engine.signal(formula)
            except FormulaError as e:
                store.add_trial(**base, canonical=canon, skeleton=skel, status="invalid", reason=str(e))
                tally["invalid"] += 1
                continue
            ok, sim, match = novelty.check_signal(signal)
            if not ok:
                store.add_trial(**base, canonical=canon, skeleton=skel, status="near_copy",
                                reason=f"ranks stocks like trial {match} (rank correlation {sim:.2f})")
                novelty.accept(canon, skel)
                tally["near_copy"] += 1
                continue
            res = engine.run_signal(signal, formula)
            r = res.returns
            if not np.isfinite(r).all() or r.std() == 0 or res.stats["trades"] == 0:
                store.add_trial(**base, canonical=canon, skeleton=skel, status="flat",
                                reason="the formula never produced a usable portfolio")
                novelty.accept(canon, skel)
                tally["flat"] += 1
                continue
            tid = store.add_trial(**base, canonical=canon, skeleton=skel, status="tested",
                                  stats=res.stats, returns=r)
            novelty.accept(canon, skel, signal, tid)
            tally["tested"] += 1
        log("  " + ", ".join(f"{v} {k}" for k, v in tally.most_common()) if tally else "  nothing to test")

        scores = leaderboard.rescore(store, spec, rnd, log)
        passed = leaderboard.run_gates(store, spec, engine, rnd, scores, log) if tally["tested"] else []
        self._log_territories(rnd, plan, cands)
        est = scores.est
        store.round_finish(rnd, received=len(cands), tested=tally["tested"], passed=len(passed),
                           n_trials=len(scores.ids), n_clusters=est.n_clusters if est else 0,
                           var_sharpe=est.var_sharpe if est else 0.0, sr0_annual=scores.sr0_annual,
                           notes=json.dumps(dict(tally)))
        gates = collections.Counter(r["gate"] for r in store.trials("round=? AND status='tested'", (rnd,), cols="gate"))
        log(f"  gates: " + ", ".join(f"{v} {k}" for k, v in gates.most_common()))
        if est:
            log(f"  {len(scores.ids)} trials in {est.n_clusters} ideas; luck bar is Sharpe {scores.sr0_annual:.2f}")

        from . import dashboard, lean_handoff
        lean_handoff.export_pending(spec, store, log)
        if spec.lean.engine_only:
            lean_handoff.run_pending(spec, store, log, round=rnd)
        dashboard.build(spec, store, self.engine)
        log(f"round {rnd} done in {time.time() - t0:.0f}s; {len(store.board(('active',)))} on the leaderboard, "
            f"{len(store.board(('pending_oos',)))} waiting for out-of-sample"
            + (f", {len(store.board(('pool',)))} in the pool" if spec.gates.pool else ""))
        return {"round": rnd, "tested": tally["tested"], "passed": passed}

    def _log_territories(self, rnd, plan, cands):
        """Credit each territory with the new ideas (clusters with no earlier member) it produced."""
        store = self.store
        old = {r["cluster"] for r in store.trials("status='tested' AND round<?", (rnd,), cols="cluster")}
        rows = store.trials("round=?", (rnd,), cols="territory, status, cluster, gate")
        received = collections.Counter(p["territory"]["name"] for p in plan for c in cands if c["agent"] == p["agent"])
        for name in {p["territory"]["name"] for p in plan}:
            mine = [r for r in rows if r["territory"] == name]
            tested = [r for r in mine if r["status"] == "tested"]
            new = {r["cluster"] for r in tested} - old
            store.log_territory(rnd, name, received[name], len(tested), len(new),
                                sum(1 for r in tested if r["gate"] == "passed"))
        store.commit()

    # ------------------------------------------------------------------- loop
    def loop(self, max_rounds: int = 0):
        """Run rounds until max_rounds (0 = no limit) or a STOP file appears in the workdir.
        A PAUSE file holds the loop at the next round boundary."""
        done = 0
        while max_rounds == 0 or done < max_rounds:
            if (self.workdir / "STOP").exists():
                self.log("STOP file found: leaving the loop")
                break
            while (self.workdir / "PAUSE").exists():
                time.sleep(30)
            self.run_round()
            done += 1
