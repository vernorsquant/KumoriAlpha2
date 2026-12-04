import numpy as np

from kumori.compose import average_schedules, _sharpe


def _row(d, w):
    return {"decision_date": d, "trade_date": d, "weights": w}


def test_average_of_one_schedule_is_itself():
    s = [_row("2020-01-02", {"A": 0.5, "B": -0.5}), _row("2020-02-03", {"A": -0.25, "C": 0.25})]
    assert average_schedules([s]) == s


def test_average_nets_opposite_positions_and_halves_single_ones():
    a = [_row("2020-01-02", {"A": 0.4, "B": -0.4})]
    b = [_row("2020-01-02", {"A": -0.4, "C": 0.2})]
    out = average_schedules([a, b])[0]["weights"]
    assert "A" not in out                      # +0.4 and -0.4 cancel
    assert out == {"B": -0.2, "C": 0.1}


def test_average_keeps_dates_sorted_and_handles_missing_dates():
    a = [_row("2020-02-03", {"A": 1.0})]
    b = [_row("2020-01-02", {"B": 1.0})]
    out = average_schedules([a, b])
    assert [r["decision_date"] for r in out] == ["2020-01-02", "2020-02-03"]
    assert out[0]["weights"] == {"B": 0.5} and out[1]["weights"] == {"A": 0.5}


def test_sharpe_of_constant_series_is_zero():
    assert _sharpe(np.full(100, 0.001)) == 0.0


# ------------------------------------------------------------------ the combined book
import pytest  # noqa: E402

from kumori.backtest import Engine  # noqa: E402
from kumori.compose import Averager, book_returns  # noqa: E402

from conftest import play_spec  # noqa: E402

F1 = "ts_delta(close,5)*-1"
F2 = "ts_std(returns,63)*-1"


def neutral_spec(**alloc):
    """A market-neutral, score-weighted book with trading cost, a short fee and a turnover cap."""
    s = play_spec(style="signal_weighted", mode="market_neutral", normalize="zscore", gross_long=1.0,
                  gross_short=1.0, rebalance_days=21, **{"cost_bps": 10.0, "short_borrow_rate": 0.005, **alloc})
    s.constraints.max_weight, s.constraints.max_gross = 0.05, 3.0
    s.constraints.net_exposure, s.constraints.max_turnover = [-0.1, 0.1], 0.25
    return s


def member(eng, formula):
    res = eng.run(formula)
    return eng.schedule(res), res.returns


def test_combined_book_of_one_member_is_that_member(panel):
    s = neutral_spec(vol_target=0.10)
    eng = Engine(s, panel)
    sched, r = member(eng, F1)
    book = book_returns(eng.panel, eng.start, sched, s)
    assert len(book) == len(r)
    assert np.allclose(book, r, atol=1e-5)               # schedules are rounded to 6 decimals
    assert _sharpe(book) == pytest.approx(_sharpe(r), abs=0.01)


def test_opposite_members_trade_nothing_and_pay_nothing(panel):
    """A formula and its mirror image cancel: the combined book is all but empty and costs all
    but nothing, while each member on its own pays trading cost and the short fee. (Not exactly
    empty: each member's weights drift with its own gains between rebalances.)"""
    s = neutral_spec()
    eng = Engine(s, panel)
    (sa, ra), (sb, rb) = member(eng, F1), member(eng, f"({F1})*-1")
    book = book_returns(eng.panel, eng.start, average_schedules([sa, sb]), s)
    members = np.mean([ra, rb], axis=0).sum()
    assert members < -0.01                               # each member is charged its own costs
    assert np.abs(book).max() < 1e-3
    assert abs(book.sum()) < 0.1 * abs(members)


def test_combined_book_equals_mean_of_members_when_nothing_is_charged(panel):
    """With no costs the combined book earns what the members earn on average, so the only
    difference between the two measures is cost."""
    s = neutral_spec(cost_bps=0.0, short_borrow_rate=0.0)
    eng = Engine(s, panel)
    (sa, ra), (sb, rb) = member(eng, F1), member(eng, F2)
    book = book_returns(eng.panel, eng.start, average_schedules([sa, sb]), s)
    mean = np.mean([ra, rb], axis=0)
    assert np.corrcoef(book, mean)[0, 1] > 0.999
    assert abs(book.sum() - mean.sum()) < 0.02           # over 8 years; the two compound differently


def test_combined_book_pays_less_than_the_members(panel):
    s = neutral_spec()
    eng = Engine(s, panel)
    (sa, ra), (sb, rb) = member(eng, F1), member(eng, F2)
    book = book_returns(eng.panel, eng.start, average_schedules([sa, sb]), s)
    assert book.sum() > np.mean([ra, rb], axis=0).sum()


def test_averager_matches_average_schedules():
    a = [_row("2020-01-02", {"A": 0.4, "B": -0.4}), _row("2020-02-03", {"A": 0.1})]
    b = [_row("2020-01-02", {"A": -0.4, "C": 0.2})]
    avg = Averager()
    avg.add(a)
    avg.add(b)
    assert avg.result() == average_schedules([a, b])


def test_book_returns_refuses_unknown_tickers_and_dates(panel):
    s = neutral_spec()
    day = str(panel.dates[300])
    with pytest.raises(ValueError, match="ticker"):
        book_returns(panel, 1, [_row(day, {"NOT_A_TICKER": 0.5})], s)
    with pytest.raises(ValueError, match="trade date"):
        book_returns(panel, 1, [_row("2018-07-04", {panel.tickers[0]: 0.5})], s)


# ------------------------------------------------------------------ which blends a pool gives
from kumori.compose import candidates, member_corr  # noqa: E402


def corr_matrix(n, pairs):
    C = np.eye(n)
    for i, j, c in pairs:
        C[i, j] = C[j, i] = c
    return C


def test_weighted_average_of_schedules():
    a = [_row("2020-01-02", {"A": 0.4, "B": -0.4})]
    b = [_row("2020-01-02", {"A": -0.4, "C": 0.2})]
    out = average_schedules([a, b], [0.75, 0.25])[0]["weights"]
    assert out == {"A": 0.2, "B": -0.3, "C": 0.05}


def test_blends_for_a_pool_with_one_crowded_idea():
    # formulas 0 and 1 are the same idea; 2 and 3 stand alone; formula 1 has the best Sharpe
    C = corr_matrix(4, [(0, 1, 0.9), (0, 2, 0.1), (1, 3, 0.2)])
    out = {b["kind"]: b for b in candidates([10, 11, 12, 13], [0.6, 0.9, 0.7, 0.5], C, ["by_idea", "spread", "all"], 0.5)}
    assert list(out) == ["by_idea", "spread", "all"]
    # three ideas, a third of the book each; the crowded idea's third is split between its two formulas
    assert out["by_idea"]["ids"] == [10, 11, 12, 13]
    assert out["by_idea"]["weights"] == pytest.approx([1 / 6, 1 / 6, 1 / 3, 1 / 3], abs=1e-6)
    # the spread keeps the better of the two alike formulas and both of the others
    assert out["spread"]["ids"] == [11, 12, 13]
    assert out["spread"]["weights"] == pytest.approx([1 / 3] * 3, abs=1e-6)
    assert out["all"]["weights"] == [0.25] * 4
    assert all(abs(sum(b["weights"]) - 1.0) < 1e-5 for b in out.values())


def test_blends_that_come_out_the_same_are_listed_once():
    C = corr_matrix(3, [(0, 1, 0.1), (1, 2, -0.2)])                # three separate ideas
    out = candidates([1, 2, 3], [0.5, 0.6, 0.7], C, ["by_idea", "spread", "all"], 0.5)
    assert [b["kind"] for b in out] == ["by_idea"]                  # spread and all would be the same book
    assert [b["kind"] for b in candidates([1, 2, 3], [0.5, 0.6, 0.7], C, ["all", "by_idea"], 0.5)] == ["all"]


def test_spread_stops_at_its_size_limit_and_needs_two_members():
    n = compose.SPREAD_MAX + 5
    out = candidates(list(range(n)), np.linspace(0.5, 1.0, n), np.eye(n), ["spread"], 0.5)
    assert len(out[0]["ids"]) == compose.SPREAD_MAX and (n - 1) in out[0]["ids"]     # starts from the best Sharpe
    alike = corr_matrix(3, [(0, 1, 0.9), (0, 2, 0.9), (1, 2, 0.9)])                 # one idea only: no spread to build
    assert candidates([1, 2, 3], [0.5, 0.6, 0.7], alike, ["spread"], 0.5) == []
    assert candidates([1], [0.5], np.eye(1), ["all"], 0.5) == []
    with pytest.raises(ValueError):
        candidates([1, 2], [0.5, 0.6], np.eye(2), ["best_of"], 0.5)


def test_member_corr_removes_the_market():
    rng = np.random.default_rng(0)
    mkt = rng.normal(0, 0.01, 2000)
    R = np.column_stack([mkt + rng.normal(0, 0.003, 2000), mkt + rng.normal(0, 0.003, 2000)])
    assert member_corr(R)[0, 1] > 0.8                               # alike only because both follow the market
    assert abs(member_corr(R, mkt)[0, 1]) < 0.1


# ------------------------------------------------------------------ build(): the gates end to end
import json  # noqa: E402
import sqlite3  # noqa: E402

from kumori import compose, qc_cloud  # noqa: E402
from kumori.store import Store  # noqa: E402

F1B = "ts_delta(close,6)*-1"                                        # nearly the same idea as F1


def pool_campaign(tmp_path, monkeypatch, combo_min, val_min, formulas=(F1, F2)):
    """A store whose pool holds the given formulas, on the play data with a validation window.
    Worker processes are replaced by direct calls (the real ones need fork)."""
    s = neutral_spec()
    s.run.workdir = str(tmp_path)
    s.data.in_sample, s.data.validation = ["2012-01-01", "2016-12-31"], ["2017-01-01", "2019-12-31"]
    s.gates.pool, s.gates.combo_sharpe_min, s.gates.val_sharpe_min = True, combo_min, val_min
    monkeypatch.setattr(qc_cloud, "in_child", lambda fn, *args: fn(*args))
    eng = Engine(s)
    store = Store(tmp_path / "kumori.db", s, eng.dates, eng.bench)
    for f in formulas:
        res = eng.run(f)
        tid = store.add_trial(round=1, agent=0, territory="t", formula=f, status="tested",
                              stats=res.stats, returns=res.returns)
        store.board_add(tid, 1, 0.0, state="pool")
    store.commit()
    return s, store, eng


def test_build_scores_the_combined_book_on_both_windows(tmp_path, monkeypatch):
    s, store, eng = pool_campaign(tmp_path, monkeypatch, combo_min=-99.0, val_min=-99.0)
    logs = []
    made = compose.build(s, store, logs.append)
    all_rows = compose.rows(store)
    assert len(all_rows) == 1, "two unrelated formulas give one blend whatever the kind"
    row = all_rows[0]
    assert made == [row["id"]] and row["state"] == "pending_oos"
    assert json.loads(row["weights"]) == [0.5, 0.5]
    extra = json.loads(row["stats"])
    assert extra["scored_as"] == "one combined book"
    # the recorded in-sample number is the one book, computed here independently
    scheds = [eng.schedule(eng.run(f)) for f in (F1, F2)]
    book = book_returns(eng.panel, eng.start, average_schedules(scheds), s)
    assert row["is_sharpe"] == pytest.approx(_sharpe(book), abs=1e-3)
    ids, R = store.returns_matrix()
    assert extra["is_mean_of_members"] == pytest.approx(_sharpe(R.mean(axis=1)), abs=1e-3)
    # the combined book pays less, so it scores above the mean of the members on both windows
    assert row["is_sharpe"] > extra["is_mean_of_members"]
    assert row["val_sharpe"] > extra["val_mean_of_members"]
    assert any("mean of the members" in line for line in logs)
    assert compose.build(s, store, logs.append) == []            # the same blend is not looked at twice


def test_build_stops_before_validation_when_in_sample_fails(tmp_path, monkeypatch):
    s, store, _ = pool_campaign(tmp_path, monkeypatch, combo_min=99.0, val_min=-99.0)
    seen = []
    real = qc_cloud.member_run
    monkeypatch.setattr(qc_cloud, "member_run", lambda spec, f, window="oos": seen.append(window) or real(spec, f, window))
    assert compose.build(s, store, lambda _: None) == []
    row = compose.rows(store)[-1]
    assert row["state"] == "failed_is" and row["val_sharpe"] is None
    assert set(seen) == {"is"}                                   # the validation window was never run


def test_build_checks_several_blends_of_one_pool(tmp_path, monkeypatch):
    """Two alike formulas and one different one: three different books come out of the pool,
    every member is run once per window, and each blend is recorded with its kind and weights."""
    s, store, eng = pool_campaign(tmp_path, monkeypatch, -99.0, -99.0, formulas=(F1, F1B, F2))
    ids, R = store.returns_matrix()
    assert member_corr(R, store.bench())[0, 1] > 0.5, "the test needs F1 and F1B to be one idea"
    runs = []
    real = qc_cloud.member_run
    monkeypatch.setattr(qc_cloud, "member_run", lambda spec, f, window="oos": runs.append((window, f)) or real(spec, f, window))
    made = compose.build(s, store, lambda _: None)
    got = {r["kind"]: r for r in compose.rows(store)}
    assert list(got) == ["by_idea", "spread", "all"] and len(made) == 3
    assert json.loads(got["by_idea"]["weights"]) == [0.25, 0.25, 0.5]
    assert json.loads(got["all"]["weights"]) == pytest.approx([1 / 3] * 3, abs=1e-6)
    assert got["spread"]["n"] == 2 and 3 in json.loads(got["spread"]["members"])
    assert sorted(runs) == sorted((w, f) for w in ("is", "val") for f in (F1, F1B, F2))
    # the by-idea number is the book with those weights, computed here independently
    scheds = [eng.schedule(eng.run(f)) for f in (F1, F1B, F2)]
    book = book_returns(eng.panel, eng.start, average_schedules(scheds, [0.25, 0.25, 0.5]), s)
    assert got["by_idea"]["is_sharpe"] == pytest.approx(_sharpe(book), abs=1e-3)
    assert len({round(r["is_sharpe"], 6) for r in got.values()}) == 3
    assert compose.build(s, store, lambda _: None) == []


def test_build_keeps_to_the_daily_validation_limit(tmp_path, monkeypatch):
    s, store, _ = pool_campaign(tmp_path, monkeypatch, -99.0, -99.0, formulas=(F1, F1B, F2))
    monkeypatch.setattr(compose, "MAX_VALIDATIONS_PER_DAY", 1)
    logs = []
    assert len(compose.build(s, store, logs.append)) == 1
    done = compose.rows(store)
    assert [r["kind"] for r in done] == ["by_idea"]              # first in gates.blends gets the look
    assert any("wait for the next check" in line for line in logs)
    assert compose.build(s, store, logs.append) == [] and len(compose.rows(store)) == 1


def test_blends_setting_limits_what_is_built(tmp_path, monkeypatch):
    s, store, _ = pool_campaign(tmp_path, monkeypatch, -99.0, -99.0, formulas=(F1, F1B, F2))
    s.gates.blends = ["all"]
    compose.build(s, store, lambda _: None)
    assert [r["kind"] for r in compose.rows(store)] == ["all"]


def test_store_from_before_blend_kinds_still_works(tmp_path, monkeypatch):
    """A campaign store written by the older code has no kind or weights columns; its rows are
    equal-weight blends of the whole pool and must not be checked again."""
    s, store, _ = pool_campaign(tmp_path, monkeypatch, -99.0, -99.0)
    store.db.execute("CREATE TABLE composites (id INTEGER PRIMARY KEY, created TEXT, members TEXT, n INTEGER, "
                     "avg_corr REAL, is_sharpe REAL, val_sharpe REAL, state TEXT, oos_sharpe REAL, stats TEXT)")
    store.db.execute("INSERT INTO composites (created, members, n, is_sharpe, val_sharpe, state) "
                     "VALUES ('2026-12-01 10:00:00', '[1, 2]', 2, 1.3, -0.6, 'failed_val')")
    store.commit()
    assert compose.build(s, store, lambda _: None) == []
    rows = compose.rows(store)
    assert len(rows) == 1 and rows[0]["kind"] is None and rows[0]["state"] == "failed_val"


def test_schedules_sent_to_the_cloud_use_the_blend_weights(tmp_path, monkeypatch):
    s, store, eng = pool_campaign(tmp_path, monkeypatch, -99.0, -99.0, formulas=(F1, F1B, F2))
    made = compose.build(s, store, lambda _: None)
    sent = {}

    def fake_backtest(spec, client, name, blob, log=print):
        if name == f"combo_{made[1]}":
            raise RuntimeError("no free backtest node")
        sent[name] = blob
        return {"cloud_sharpe": 1.5 if name == f"combo_{made[0]}" else 0.2, "weight_coverage": 1.0}

    monkeypatch.setattr(qc_cloud, "QCClient", lambda *a, **k: object())
    monkeypatch.setattr(qc_cloud, "cloud_backtest", fake_backtest)
    monkeypatch.setattr(qc_cloud, "pack", lambda spec, sched, window, label: sched)
    logs = []
    out = compose.run_cloud(s, store, logs.append)
    state = {r["id"]: r["state"] for r in compose.rows(store)}
    assert state == {made[0]: "active", made[1]: "pending_oos", made[2]: "failed_oos"}
    assert [o["id"] for o in out] == [made[0], made[2]]
    assert any("left pending" in line for line in logs)          # one failed run does not stop the others
    # the by-idea blend's schedule is the weighted average of its members' out-of-sample books
    oos = Engine(s, window="oos")
    scheds = [oos.schedule(oos.run(f)) for f in (F1, F1B, F2)]
    assert sent[f"combo_{made[0]}"] == average_schedules(scheds, [0.25, 0.25, 0.5])
    stats = json.loads(compose.rows(store)[0]["stats"])
    assert {"engine_sharpe", "engine_mean_of_members", "is_mean_of_members", "val_mean_of_members"} <= set(stats)


# ------------------------------------------------------------------ what a blend costs to run
from kumori.compose import book_report  # noqa: E402


def test_book_report_says_what_costs_take(panel):
    s = neutral_spec()
    eng = Engine(s, panel)
    (sa, _), (sb, _) = member(eng, F1), member(eng, F2)
    sched = average_schedules([sa, sb])
    ret, info = book_report(eng.panel, eng.start, sched, s)
    assert np.array_equal(ret, book_returns(eng.panel, eng.start, sched, s))
    years = len(ret) / 252
    # what is charged: 10 bps on everything traded (two-way) plus 0.5% a year on the short side (half the gross)
    expected = 2 * info["turnover_per_year"] * 0.001 + 0.005 * info["avg_gross"] / 2
    assert info["cost_per_year"] == pytest.approx(expected, rel=0.1)
    assert info["sharpe_before_costs"] > _sharpe(ret)
    assert 0 < info["turnover_per_year"] <= 0.25 * 12 + 1e-6 and 0 < info["avg_gross"] <= 2.0 + 1e-6
    free = neutral_spec(cost_bps=0.0, short_borrow_rate=0.0)
    assert book_report(eng.panel, eng.start, sched, free)[1]["cost_per_year"] == pytest.approx(0.0, abs=1e-12)


def test_build_stores_the_cost_report(tmp_path, monkeypatch):
    s, store, _ = pool_campaign(tmp_path, monkeypatch, -99.0, -99.0)
    logs = []
    compose.build(s, store, logs.append)
    extra = json.loads(compose.rows(store)[0]["stats"])
    for window in ("is_book", "val_book"):
        assert extra[window]["cost_per_year"] > 0 and extra[window]["turnover_per_year"] > 0
    assert sum("costs take" in line for line in logs) == 2
