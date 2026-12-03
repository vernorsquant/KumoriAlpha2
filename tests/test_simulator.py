"""The simulator: hand-computed cases, constraints, and a cross-check against vectorbt."""
import numpy as np
import pytest

from kumori.backtest import Engine
from kumori.data import Panel
from kumori.simulate import _cap, build_targets, perf_stats
from kumori.spec import SpecError, load_spec, validate

from conftest import ROOT


def spec_(**alloc):
    s = load_spec(ROOT / "tests" / "spec_play.toml")
    for k, v in alloc.items():
        setattr(s.allocation, k, v)
    return s


def toy(close, open_=None):
    close = np.asarray(close, dtype=float)
    T, N = close.shape
    open_ = np.vstack([close[:1], close[:-1]]) if open_ is None else np.asarray(open_, dtype=float)
    dates = np.arange("2015-01-01", T, dtype="datetime64[D]")
    return Panel(dates, [f"S{j}" for j in range(N)], open_, np.maximum(open_, close),
                 np.minimum(open_, close), close, np.full((T, N), 1e6), np.full(T, 100.0))


def run_fixed(panel, signal, s, start=1):
    s.data.in_sample = [str(panel.dates[start]), str(panel.dates[-1])]
    return Engine(s, panel).run_signal(np.asarray(signal, dtype=float))


def test_hand_computed_next_close():
    # two stocks; signal always prefers stock 0; one trade, at the close of day 1
    close = [[100, 100], [100, 100], [110, 100], [121, 100]]
    s = spec_(n_long=1, rebalance_days=10, cost_bps=10.0, execution="next_close")
    s.constraints.max_weight = 1.0
    r = run_fixed(toy(close), [[1, 0]] * 4, s).returns
    # day 1: buy 100% at the close, pay 10 bps on 100% traded -> -0.001; then +10% twice
    assert r == pytest.approx([-0.001, 0.10, 0.10], abs=1e-12)


def test_hand_computed_next_open():
    close = [[100, 100], [104, 100], [110, 100]]
    open_ = [[100, 100], [102, 100], [104, 100]]
    s = spec_(n_long=1, rebalance_days=10, cost_bps=0.0, execution="next_open")
    s.constraints.max_weight = 1.0
    r = run_fixed(toy(close, open_), [[1, 0]] * 3, s).returns
    # bought at the open of day 1 (102): earns 104/102 on day 1, not the overnight 100 -> 102
    assert r == pytest.approx([104 / 102 - 1, 110 / 104 - 1], abs=1e-12)


def test_weights_drift_between_rebalances():
    close = [[100, 100], [100, 100], [200, 100], [200, 50]]
    s = spec_(n_long=2, rebalance_days=10, cost_bps=0.0, execution="next_close")
    s.constraints.max_weight = 0.5
    r = run_fixed(toy(close), [[1, 1]] * 4, s).returns
    # 50/50 at day 1; day 2 +50%; then weights are 2/3 and 1/3, so -50% on stock 1 costs 1/6
    assert r == pytest.approx([0.0, 0.5, -1 / 6], abs=1e-12)


def test_market_neutral_and_short_side():
    close = [[100, 100, 100, 100]] * 2 + [[110, 100, 100, 90]]
    s = spec_(mode="market_neutral", n_long=1, n_short=1, gross_long=0.5, gross_short=0.5,
              rebalance_days=10, cost_bps=0.0, execution="next_close")
    s.constraints.max_weight = 0.5
    validate(s)
    res = run_fixed(toy(close), [[4, 3, 2, 1]] * 3, s)
    assert res.sim.weights[0] == pytest.approx([0.5, 0, 0, -0.5])
    assert res.returns == pytest.approx([0.0, 0.5 * 0.10 + 0.5 * 0.10], abs=1e-12)


def test_borrow_costs_are_charged():
    close = [[100.0, 100.0]] * 6
    s = spec_(n_long=1, rebalance_days=10, cost_bps=0.0, gross_long=2.0, margin_rate=0.0504, execution="next_close")
    s.constraints.max_weight, s.constraints.max_gross, s.constraints.net_exposure = 2.0, 2.0, [0.0, 2.0]
    r = run_fixed(toy(close), [[1, 0]] * 6, s).returns
    assert r[0] == pytest.approx(-0.0504 / 252, rel=1e-9)       # 100% borrowed, flat prices
    assert r[1] == pytest.approx(-0.0002 * (2 / 0.9998 - 1), rel=1e-9)   # the loan grows by the interest paid


def test_cap_redistributes():
    assert _cap(np.array([8.0, 1.0, 1.0]), 1.0, 0.5) == pytest.approx([0.5, 0.25, 0.25])
    assert _cap(np.array([1.0, 1.0]), 1.0, 0.25) == pytest.approx([0.25, 0.25])     # cannot fill: stays under


def test_spec_rejects_impossible_settings():
    s = spec_(n_long=2)                                         # 2 names x 25% cannot hold 100%
    with pytest.raises(SpecError):
        validate(s)
    s = spec_(mode="long_short", n_short=3, gross_short=0.5)    # gross 1.5 > max_gross 1.0
    with pytest.raises(SpecError):
        validate(s)
    s = spec_(vol_target=15)                                    # 15 instead of 0.15
    with pytest.raises(SpecError):
        validate(s)


def test_vol_target_and_constraints_hold(panel):
    s = spec_(vol_target=0.10, vol_window=42, vol_cap=3.0, weighting="invvol", rebalance_days=21)
    s.constraints.max_gross, s.constraints.net_exposure, s.constraints.max_weight = 1.5, [0.0, 1.5], 0.3
    eng = Engine(s, panel)
    res = eng.run("rank(-1*ts_std(returns,63))")
    w = res.sim.weights
    assert np.abs(w).max() <= 0.3 + 1e-9
    assert np.abs(w).sum(axis=1).max() <= 1.5 + 1e-9
    assert res.sim.scales.min() >= s.allocation.vol_floor - 1e-12
    assert len(np.unique(np.round(res.sim.scales, 6))) > 3, "vol targeting never changed the scale"
    plain = Engine(spec_(weighting="invvol", rebalance_days=21), panel).run("rank(-1*ts_std(returns,63))")
    assert abs(res.stats["ann_vol"] - 0.10) < abs(plain.stats["ann_vol"] - 0.10)


def test_turnover_cap(panel):
    s = spec_(rebalance_days=5)
    s.constraints.max_turnover = 0.10
    res = Engine(s, panel).run("rank(-1*ts_delta(close,5))")
    assert res.sim.turnover[res.sim.trade_rows[1:]].max() / 2 <= 0.10 + 1e-9


def test_matches_vectorbt(panel):
    vbt = pytest.importorskip("vectorbt")
    import pandas as pd
    s = spec_(execution="next_close", rebalance_days=63)
    eng = Engine(s, panel)
    res = eng.run("rank(ts_mean((log(close/open+1e-9)-log(open/(ts_delay(close,1)+0.001)+1e-9))"
                  "*(1-rank((high-low)/close)),126))")
    T, N = panel.shape
    size = np.full((T, N), np.nan)
    rows, targets = build_targets(eng.signal(res.formula), panel, s, eng.start)
    size[rows + 1] = targets
    pf = vbt.Portfolio.from_orders(pd.DataFrame(panel.close, index=pd.DatetimeIndex(panel.dates)), size=size,
                                   size_type="targetpercent", fees=s.allocation.cost_bps / 1e4, freq="1D",
                                   cash_sharing=True, group_by=True, call_seq="auto")
    theirs = pf.returns().to_numpy()[eng.start:]
    assert np.abs(res.returns - theirs).max() < 2e-4            # fee bookkeeping differs slightly
    a = perf_stats(res.returns, eng.bench)["sharpe"]
    b = perf_stats(theirs, eng.bench)["sharpe"]
    assert abs(a - b) < 0.005
    print(f"\nSharpe: kumori {a:.4f}, vectorbt {b:.4f}; max daily difference {np.abs(res.returns - theirs).max():.2e}")


def test_delisted_position_is_closed():
    """A stock that stops trading must not stay in the book: after DELIST_DAYS days without a
    price its position is closed at the last price, so gross falls back to the live names."""
    import numpy as np
    from kumori.simulate import DELIST_DAYS, _simulate
    T, N = 40, 2
    close = np.full((T, N), 10.0)
    close[10:, 1] = np.nan                                   # stock 1 is delisted on day 10
    open_ = close.copy()
    targets = np.array([[0.5, 0.5]])
    ret, turn, gross, net, applied = _simulate(open_, close, np.array([1], dtype=np.int64), targets,
                                               True, 0.0, 0.0, 0.0, 0.0)
    assert abs(gross[9] - 1.0) < 1e-9                        # both held while both trade
    assert abs(gross[10 + DELIST_DAYS - 2] - 1.0) < 1e-9     # a short gap is not a delisting
    assert abs(gross[10 + DELIST_DAYS - 1] - 0.5) < 1e-9     # closed after DELIST_DAYS missing days
    assert abs(gross[-1] - 0.5) < 1e-9 and np.allclose(ret, 0.0)   # closed at the last price: no gain or loss
