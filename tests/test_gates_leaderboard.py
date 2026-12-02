"""Gates and leaderboard rules on made-up returns where the right outcome is known."""
import numpy as np
import pytest

import kumori.leaderboard as lb
from kumori.backtest import Engine
from kumori.permutation import PermResult, permutation_test
from kumori.spec import load_spec
from kumori.store import Store

from conftest import ROOT

T = 2012
DAY = 0.01


@pytest.fixture
def setup(tmp_path, monkeypatch):
    spec = load_spec(ROOT / "tests" / "spec_play.toml")
    store = Store(tmp_path / "k.db", spec, np.arange("2012-01-01", T, dtype="datetime64[D]"))
    monkeypatch.setattr(lb, "permutation_test", lambda *a, **k: PermResult(0.01, 1000, 9, True, 0.0, 0.5))
    return spec, store, np.random.default_rng(5)


def series(rng, sharpe, base=None, noise=0.48):
    """Daily returns with a given annual Sharpe; with `base`, about 0.9 correlated to it."""
    x = rng.normal(0, DAY, T) if base is None else (base - base.mean()) + rng.normal(0, noise * DAY, T)
    x = (x - x.mean()) / x.std() * DAY
    return x + sharpe / np.sqrt(252) * DAY


def add(store, rnd, r, beta=0.3, formula="f"):
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(252)
    return store.add_trial(round=rnd, agent=0, territory="t", formula=f"{formula}{store.count()}",
                           canonical=f"c{store.count()}", skeleton=f"s{store.count()}", status="tested",
                           stats={"sharpe": sharpe, "beta": beta, "turnover": 1.0}, returns=r)


def gate_of(store, tid):
    return store.trial(tid)["gate"]


def state_of(store, tid):
    return store.db.execute("SELECT state FROM leaderboard WHERE trial_id=?", (tid,)).fetchone()["state"]


def play_round(store, spec, rnd):
    scores = lb.rescore(store, spec, rnd, log=lambda *_: None)
    return lb.run_gates(store, spec, None, rnd, scores, log=lambda *_: None)


def test_full_story(setup):
    spec, store, rng = setup
    # round 1: 60 noise ideas, one real edge (A), one real edge that is just market beta (C)
    noise = [add(store, 1, series(rng, 0.0)) for _ in range(60)]
    a_ret = series(rng, 2.6)
    A = add(store, 1, a_ret)
    C = add(store, 1, series(rng, 2.6), beta=1.1)
    assert play_round(store, spec, 1) == [A]
    assert gate_of(store, C) == "beta"
    assert all(gate_of(store, n) == "dsr" for n in noise)
    assert state_of(store, A) == "pending_oos"

    # A passes out of sample
    assert lb.record_oos(store, spec, A, 1.5, {}, "test", 1) == "active"

    # round 2: a better near-copy of A (B) challenges it; a worse near-copy (A2) is rejected
    B = add(store, 2, series(rng, 3.2, base=a_ret))
    A2 = add(store, 2, series(rng, 2.55, base=a_ret))
    D = add(store, 2, series(rng, 2.6))                     # different idea: joins without a fight
    passed = play_round(store, spec, 2)
    assert set(passed) == {B, D}
    assert gate_of(store, A2) == "corr"
    b_row = store.db.execute("SELECT * FROM leaderboard WHERE trial_id=?", (B,)).fetchone()
    assert b_row["replaces"] == A and b_row["state"] == "pending_oos"
    assert state_of(store, A) == "active", "the incumbent stays until the challenger passes out of sample"

    # B clears the 1.2 floor and takes A's place; D misses it
    assert lb.record_oos(store, spec, B, 1.21, {}, "test", 2) == "active"
    assert state_of(store, A) == "replaced"
    d_ret = lb.rescore(store, spec, 2, log=lambda *_: None).col(D)
    assert lb.record_oos(store, spec, D, 1.19, {}, "test", 2) == "failed_oos"
    assert [e["trial_id"] for e in store.board(("active",))] == [B]

    # round 3: a near-copy of the out-of-sample failure does not get a second try
    D2 = add(store, 3, series(rng, 3.0, base=d_ret))
    assert play_round(store, spec, 3) == []
    assert gate_of(store, D2) == "oos_dead"
    assert store.oos_run_count() == 3


def test_entries_drop_off_when_the_bar_rises(setup):
    spec, store, rng = setup
    for _ in range(40):
        add(store, 1, series(rng, 0.0))
    A = add(store, 1, series(rng, 2.2))
    assert play_round(store, spec, 1) == [A]
    lb.record_oos(store, spec, A, 1.4, {}, "test", 1)
    before = store.board(("active",))[0]["dsr"]
    # a much wider, wilder search: 400 new ideas with widely spread Sharpes
    for _ in range(400):
        add(store, 2, series(rng, rng.normal(0, 1.5)))
    play_round(store, spec, 2)
    assert state_of(store, A) == "dropped"
    assert store.trial(A)["dsr"] < spec.gates.dsr_min < before


def test_two_collisions_means_rejection(setup):
    spec, store, rng = setup
    for _ in range(40):
        add(store, 1, series(rng, 0.0))
    a_ret, b_ret = series(rng, 2.6), series(rng, 2.6)
    A, B = add(store, 1, a_ret), add(store, 1, b_ret)
    assert set(play_round(store, spec, 1)) == {A, B}
    mix = (a_ret - a_ret.mean()) + (b_ret - b_ret.mean())      # about 0.7 correlated with each
    mix = mix / mix.std() * DAY + 4.0 / np.sqrt(252) * DAY
    spec.gates.corr_max = 0.6
    M = add(store, 2, mix)
    assert play_round(store, spec, 2) == []
    assert gate_of(store, M) == "corr"


def test_store_refuses_a_changed_spec(tmp_path):
    spec = load_spec(ROOT / "tests" / "spec_play.toml")
    Store(tmp_path / "k.db", spec).close()
    spec.allocation.n_long = 8
    with pytest.raises(RuntimeError, match="not be comparable"):
        Store(tmp_path / "k.db", spec)


def test_permutation_test_on_real_engine(panel):
    spec = load_spec(ROOT / "tests" / "spec_play.toml")
    eng = Engine(spec, panel)
    real = eng.run("rank(-1*ts_delta(close,5))").stats["sharpe"]
    full = permutation_test(eng, "rank(-1*ts_delta(close,5))", real, runs=30, seed=1)
    assert full.finished and full.runs == 30
    assert full.p == pytest.approx((full.beaten + 1) / 31)
    # an impossible bar: every shuffled run loses, p is the smallest possible value
    best = permutation_test(eng, "rank(-1*ts_delta(close,5))", 99.0, runs=30, seed=1)
    assert best.p == pytest.approx(1 / 31)
    # a hopeless bar with a gate: stops as soon as the gate is certain to fail
    early = permutation_test(eng, "rank(-1*ts_delta(close,5))", -99.0, runs=1000, p_max=0.10, seed=1)
    assert not early.finished and early.runs == 100 and early.p >= 0.10
    # same seed, same answer
    again = permutation_test(eng, "rank(-1*ts_delta(close,5))", real, runs=30, seed=1)
    assert again.beaten == full.beaten
