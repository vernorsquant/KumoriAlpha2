"""No look-ahead: nothing computed for day t may change when data after day t changes.

Covered here: every function and field of the language (including extra fields and the group
operators), every universe mode, both allocation styles, vol targeting, both execution
timings, a custom constraint function, and the signal-shuffle permutation.
"""
import numpy as np
import pytest

from kumori.backtest import Engine
from kumori.data import ALL_FIELDS, Panel
from kumori.formula import FUNCTIONS, FormulaError, evaluate, parse
from kumori.selftest import scrambled_future, selftest
from kumori.simulate import build_targets
from kumori.spec import validate
from kumori.universe import universe_mask

from conftest import play_spec

# one expression per function in the language
EXPR = {
    "ts_mean": "ts_mean(returns,20)", "ts_std": "ts_std(returns,20)", "ts_sum": "ts_sum(volume,20)",
    "ts_min": "ts_min(low,20)", "ts_max": "ts_max(high,20)", "ts_argmax": "ts_argmax(close,20)",
    "ts_argmin": "ts_argmin(close,20)", "ts_rank": "ts_rank(close,20)", "ts_delta": "ts_delta(close,5)",
    "ts_delay": "ts_delay(close,5)", "ts_corr": "ts_corr(close,volume,20)", "ts_cov": "ts_cov(close,volume,20)",
    "ts_skew": "ts_skew(returns,20)", "ts_kurt": "ts_kurt(returns,20)", "ts_product": "ts_product(1+returns,20)",
    "decay_linear": "decay_linear(returns,20)", "ts_count": "ts_count(returns,20)",
    "ts_zscore": "ts_zscore(close,20)", "ts_ema": "ts_ema(close,20)", "ts_ir": "ts_ir(returns,20)",
    "ts_downside_std": "ts_downside_std(returns,20)", "ts_max_drawdown": "ts_max_drawdown(close,20)",
    "ts_slope": "ts_slope(close,20)", "ts_r2": "ts_r2(close,20)", "ts_median": "ts_median(returns,20)",
    "ts_quantile": "ts_quantile(returns,20,0.8)", "ts_autocorr": "ts_autocorr(returns,40,1)",
    "ts_mean_if": "ts_mean_if(returns,mkt<0,60)", "ts_beta": "ts_beta(returns,mkt,60)",
    "ts_resid": "ts_resid(returns,mkt,60)", "days_since": "days_since(close>=ts_max(close,60))",
    "hump": "hump(rank(returns),0.2)", "rank": "rank(returns)", "zscore": "zscore(returns)",
    "demean": "demean(returns)", "scale": "scale(returns)", "winsorize": "winsorize(returns,2)",
    "bucket": "bucket(returns,5)", "neutralize": "neutralize(ts_mean(returns,60),ts_beta(returns,mkt,60))",
    "peer_mean": "peer_mean(returns,60,5)", "log": "log(volume)", "abs": "abs(returns)", "sign": "sign(returns)",
    "power": "power(close,2)", "signed_power": "signed_power(returns,0.5)", "clip": "clip(returns,-0.01,0.01)",
    "where": "where(gap>0,intraday,range)", "min": "min(open,close)", "max": "max(amihud,dollar_volume)",
    "group_rank": "group_rank(ts_mean(returns,20),sector)",
    "group_neutralize": "group_neutralize(book_to_price,sector)",
}
FIELD_EXPR = [f for f in ALL_FIELDS] + ["book_to_price", "vix", "in_sp500",
                                         "rank(book_to_price)*rank(-1*ts_zscore(vix,60))"]
CUT = 1500


def test_every_function_is_covered():
    assert set(EXPR) == set(FUNCTIONS)


def _same(a, b):
    return np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("expr", [EXPR[k] for k in sorted(EXPR)] + FIELD_EXPR)
def test_formula_ignores_the_future(expr, dirty_panel):
    p = dirty_panel
    mask = universe_mask(p, play_spec())
    full = evaluate(p, expr, mask)
    assert np.isfinite(full[:CUT]).any(), "expression produced nothing to compare"
    # 1. drop everything after the cut
    cut_p = p.slice(None, p.dates[CUT - 1])
    assert _same(evaluate(cut_p, expr, universe_mask(cut_p, play_spec())), full[:CUT])
    # 2. replace everything after the cut with garbage (prices and extra fields)
    q = scrambled_future(p, CUT)
    assert _same(evaluate(q, expr, universe_mask(q, play_spec()))[:CUT], full[:CUT])


@pytest.mark.parametrize("bad", ["ts_delay(close,-1)", "ts_delay(close,0)", "ts_delta(close,-5)",
                                 "ts_mean(close,0)", "ts_mean(close,2.5)", "ts_mean(close,volume)",
                                 "__import__('os')", "close.shift(-1)", "open[1]", "lambda: 1", "foo(close)",
                                 "ts_mean(clsoe,5)", "ts_delay(close,d=-1)", "rank(sector)", "sector*2",
                                 "group_rank(close,volume)", "group_rank(close,5)"])
def test_language_cannot_reach_forward_or_misuse_labels(bad, panel):
    with pytest.raises(FormulaError):
        parse(bad)
        evaluate(panel, bad)


def _sector_cap(weights, ctx):
    """A custom constraint that uses history, labels and the previous weights."""
    sector = ctx.field("sector")
    longs = weights.clip(min=0)
    for code in np.unique(sector[np.isfinite(sector)]):
        inside = sector == code
        if longs[inside].sum() > 0.3 * longs.sum() > 0:
            weights[inside & (weights > 0)] *= 0.3 * longs.sum() / longs[inside].sum()
    px = ctx.history("close", 21)
    weights[(px[-1] / px[0] - 1) < -0.25] = 0.0
    return 0.7 * weights + 0.3 * ctx.prev_target


def _cheat(weights, ctx):
    """Looks ahead on purpose, by reaching past the context."""
    t = ctx._t
    nxt = ctx._panel.close[min(t + 5, len(ctx._panel.close) - 1)] / ctx._panel.close[t]
    weights[:] = 0.0
    weights[np.argsort(np.nan_to_num(nxt))[-4:]] = 0.25
    return weights


def _configure(s, universe="all", style="top_n", mode="long_only", normalize="rank", hook=None, **alloc):
    s.universe.mode = universe
    s.universe.top_n = 40
    s.data.fields_path = "x" if universe == "index" else ""
    a = s.allocation
    a.style, a.mode, a.normalize, a.rebalance_days = style, mode, normalize, 21
    for k, v in alloc.items():
        setattr(a, k, v)
    if mode != "long_only":
        a.gross_long = a.gross_short = 0.5
        a.n_short = 0 if style == "signal_weighted" else 6
        s.constraints.net_exposure = [-0.2, 0.2]
    if style == "signal_weighted":
        s.constraints.max_weight = 0.08
    s.custom_constraints = hook
    validate(s)
    return s


CASES = {
    "top_n next_open": dict(),
    "top_n next_close + vol target": dict(execution="next_close", vol_target=0.12, vol_window=42),
    "top_n long-short": dict(mode="long_short"),
    "universe: index members": dict(universe="index"),
    "universe: 40 most liquid": dict(universe="top_liquid"),
    "signal-weighted raw, long-short": dict(style="signal_weighted", mode="market_neutral", normalize="raw"),
    "signal-weighted rank, long-only": dict(style="signal_weighted", normalize="rank"),
    "signal-weighted zscore, index universe": dict(style="signal_weighted", mode="long_short", normalize="zscore",
                                                  universe="index"),
    "custom constraint": dict(hook=_sector_cap),
    "custom constraint, signal-weighted": dict(style="signal_weighted", mode="market_neutral", hook=_sector_cap),
}
FORMULA = "rank(ts_mean(intraday-gap,63))*rank(-1*ts_beta(returns,mkt,126))+group_rank(book_to_price,sector)"


@pytest.mark.parametrize("name", list(CASES))
def test_backtest_ignores_the_future(name, dirty_panel):
    spec = _configure(play_spec(), **CASES[name])
    p = dirty_panel
    eng = Engine(spec, p)
    base = eng.run(FORMULA)
    assert base.stats["trades"] > 20 and base.returns.std() > 0
    cut = int(base.sim.decision_rows[30]) + 1          # the day right after a decision day
    other = Engine(spec, scrambled_future(p, cut, seed=3)).run(FORMULA)
    n = cut - eng.start
    assert np.array_equal(base.returns[:n], other.returns[:n]), "returns before the cut changed"
    assert not np.array_equal(base.returns[n:], other.returns[n:]), "the garbage had no effect at all"
    # every decision made before the cut-off is unchanged: the target weights and the scale ...
    o = Engine(spec, scrambled_future(p, cut, seed=3))
    k = int(np.sum(base.sim.decision_rows < cut))
    mine = build_targets(eng.signal(FORMULA), p, spec, eng.start, eng.mask)[1]
    theirs = build_targets(o.signal(FORMULA), o.panel, spec, o.start, o.mask)[1]
    assert np.array_equal(mine[:k], theirs[:k]), "target weights decided before the cut changed"
    assert np.array_equal(base.sim.scales[:k], other.sim.scales[:k])
    # ... and so is every trade that happened before it
    assert np.array_equal(base.sim.weights[:k - 1], other.sim.weights[:k - 1])
    # the engine's own check agrees
    assert selftest(spec, eng, log=lambda *_: None)


def test_selftest_catches_a_constraint_that_looks_ahead(dirty_panel):
    spec = _configure(play_spec(), hook=_cheat)
    spec.constraints.max_weight = 0.25
    lines = []
    assert selftest(spec, Engine(spec, dirty_panel), log=lines.append) is False
    assert any("look-ahead" in line for line in lines), lines


def test_universe_mask_ignores_the_future(dirty_panel):
    for mode in ("all", "index", "top_liquid"):
        s = _configure(play_spec(), universe=mode)
        s.universe.min_price, s.universe.min_dollar_volume = 5.0, 1e6
        full = universe_mask(dirty_panel, s)
        assert np.array_equal(universe_mask(scrambled_future(dirty_panel, CUT), s)[:CUT], full[:CUT])
        assert full[CUT - 1].sum() > 10
        if mode == "top_liquid":
            assert full[300:].sum(axis=1).max() <= 40
        if mode == "index":
            assert not full[dirty_panel.field("in_sp500") < 0.5].any()


def test_signal_shuffle_ignores_the_future(dirty_panel):
    """The signal-shuffle permutation deals out scores on each decision day only among that
    day's universe, so shuffled runs before a cut-off do not depend on later data."""
    from kumori.permutation import shuffle_signal
    spec = _configure(play_spec(), universe="index")
    eng = Engine(spec, dirty_panel)
    sig = eng.signal(FORMULA)
    rows = np.arange(eng.start - 1, sig.shape[0] - 1, 21)
    groups = eng.panel.field("sector")
    a = shuffle_signal(sig, rows, eng.mask, groups, np.random.default_rng(5))
    for t in rows[:20]:
        ok = eng.mask[t] & np.isfinite(sig[t])
        assert np.allclose(np.sort(a[t][ok]), np.sort(sig[t][ok])), "scores were not just re-dealt"
        assert np.array_equal(a[t][~ok], sig[t][~ok], equal_nan=True), "a stock outside the universe was touched"
        for code in np.unique(groups[t][ok & np.isfinite(groups[t])]):
            g = ok & (groups[t] == code)
            assert np.allclose(np.sort(a[t][g]), np.sort(sig[t][g])), "a score crossed sectors"
    assert not np.array_equal(a[rows[5]], sig[rows[5]], equal_nan=True)


def test_a_jump_is_not_captured_on_the_day_it_happens():
    """A stock jumps 50% on day 30. A signal ranking by today's return sees it at that close
    and can only buy the next day, so the jump itself must not be in the portfolio's returns."""
    spec = play_spec(n_long=1, rebalance_days=1, cost_bps=0.0, execution="next_open")
    spec.constraints.max_weight = 1.0
    T, N = 60, 4
    close = np.full((T, N), 100.0)
    close[30:, 2] = 150.0
    open_ = np.vstack([close[:1], close[:-1]])        # opens at the previous close
    dates = np.arange("2015-01-01", T, dtype="datetime64[D]")
    p = Panel(dates, list("ABCD"), open_, close, close, close, np.full((T, N), 1e6), np.full(T, 100.0))
    spec.data.in_sample = ["2015-01-02", "2015-02-28"]
    for style in ("top_n", "signal_weighted"):
        spec.allocation.style, spec.allocation.normalize = style, "raw"
        res = Engine(spec, p).run("returns+rank(returns)")
        assert abs(res.returns).max() < 1e-12, f"{style}: earned a return it could not have known about"
