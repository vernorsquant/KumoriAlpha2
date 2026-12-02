"""Three full rounds with mock agents and loosened gates: every stage has to run."""
import json
import re

import numpy as np

from kumori.pipeline import Campaign
from kumori.spec import load_spec

from conftest import ROOT


def test_three_rounds(tmp_path):
    spec = load_spec(ROOT / "tests" / "spec_loose.toml")
    spec.run.workdir = str(tmp_path)
    spec.agents.count, spec.agents.per_agent = 4, 12
    logs = []
    camp = Campaign(spec, logs.append)
    for _ in range(3):
        camp.run_round()
    store = camp.store

    # the in-sample engine holds no out-of-sample rows
    assert str(camp.engine.panel.dates[-1]) <= spec.data.in_sample[1]

    status = {r["status"] for r in store.trials(cols="status")}
    assert "tested" in status and ({"duplicate", "near_copy"} & status), status
    assert len(store.rounds()) == 3
    ids, R = store.returns_matrix()
    assert R.shape == (len(camp.engine.dates), len(ids)) and np.isfinite(R).all()
    assert all(r["dsr"] is not None and r["cluster"] is not None for r in store.trials("status='tested'"))

    # something went through the gates and had its one out-of-sample run
    board = store.board(("active", "pending_oos", "failed_oos", "dropped", "replaced"))
    assert board, "no strategy passed the loosened gates"
    assert store.oos_run_count() >= 1
    assert not store.board(("pending_oos",)), "engine_only mode should score every pending entry"
    job = tmp_path / "lean_jobs" / f"trial_{board[0]['trial_id']}"
    sched = json.loads((job / "schedule.json").read_text())
    assert (job / "main.py").exists() and sched["schedule"]
    assert all(spec.data.out_of_sample[0] <= row["trade_date"] <= spec.data.out_of_sample[1] for row in sched["schedule"])
    assert all(abs(sum(row["weights"].values()) - 1.0) < 1e-3 for row in sched["schedule"])

    # briefs: written for every agent, and they carry no out-of-sample information
    brief = (tmp_path / "rounds" / "r0003" / "brief_0.txt").read_text(encoding="utf-8")
    assert "YOUR TERRITORY" in brief and "ALREADY COVERED" in brief and "tried" in brief
    assert not re.search(r"out[- ]of[- ]sample|\boos\b", brief, re.I)
    for e in board:
        if e["oos_sharpe"] is not None:
            assert f"{e['oos_sharpe']:.2f}" not in brief.split("LEADERBOARD")[1].split("DESIGN RULES")[0]

    page = (tmp_path / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "Leaderboard" in page and "Luck bar" in page and "<svg" in page
    assert len(store.territory_log()) == 12
