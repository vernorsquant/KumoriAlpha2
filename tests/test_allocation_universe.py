"""Universe settings, the signal-weighted allocation style, custom constraints, the search
space, and the signal-shuffle permutation method."""
import numpy as np
import pytest

from kumori.backtest import Engine
from kumori.data import Panel
from kumori.formula import FormulaError, evaluate, language_for
from kumori.permutation import permutation_test
from kumori.simulate import build_targets
from kumori.spec import SpecError, validate
from kumori.store import Store
from kumori.universe import universe_mask

from conftest import play_spec


def toy(scores, extra=None, labels=None):
    """Flat prices, one decision; `scores` is the signal row used on every day."""
    scores = np.asarray(scores, dtype=float)
    T, N = 6, len(scores)
    px = np.full((T, N), 100.0)
    dates = np.arange("2015-01-01", T, dtype="datetime64[D]")
    extra = {k: np.repeat(np.asarray(v, dtype=np.float32)[None, :], T, axis=0) for k, v in (extra or {}).items()}
    p = Panel(dates, [f"S{j}" for j in range(N)], px, px, px, px, np.full((T, N), 1e6), np.full(T, 100.0),
              extra, labels or set())
    return p, np.repeat(scores[None, :], T, axis=0)


def weights(spec, scores, extra=None, labels=None):
    p, sig = toy(scores, extra, labels)
    spec.allocation.rebalance_days = 10
    validate(spec)
    return build_targets(sig, p, spec, 1, universe_mask(p, spec))[1][0]


def sw(mode="long_only", normalize="raw", max_weight=1.0, **alloc):
    s = play_spec(style="signal_weighted", mode=mode, normalize=normalize, **alloc)
    if mode != "long_only":
        s.allocation.gross_long = s.allocation.gross_short = 0.5
        s.constraints.net_exposure = [-0.1, 0.1]
    s.constraints.max_weight = max_weight
    return s


# ------------------------------------------------------------ signal-weighted

def test_signal_weighted_long_short_raw():
    w = weights(sw("market_neutral"), [4, 3, 2, 1])
    assert w == pytest.approx([0.375, 0.125, -0.125, -0.375])       # demeaned, |w| sums to 1, sums to zero
    assert w.sum() == pytest.approx(0)


def test_signal_weighted_long_only_raw_and_cap():
    assert weights(sw(), [4, 3, 2, 1]) == pytest.approx([0.5, 1 / 3, 1 / 6, 0.0])   # lowest gets zero
    assert weights(sw(max_weight=0.4), [4, 3, 2, 1]) == pytest.approx([0.4, 0.4, 0.2, 0.0])   # excess redistributed


def test_signal_weighted_rank_ignores_score_size():
    assert weights(sw(normalize="rank"), [10, 0.1, 0.2, -5]) == pytest.approx([0.5, 1 / 6, 1 / 3, 0.0])


def test_signal_weighted_zscore_is_clipped():
    scores = [10, 3, 2, 1, -1, -2, -3, -4]
    w = weights(sw("long_short", "zscore", zscore_clip=1.0), scores)
    assert w[0] == pytest.approx(w.max()) and w.sum() == pytest.approx(0)
    raw = weights(sw("long_short", "raw"), scores)
    assert raw[0] > 0.33 and w[0] < 0.26, "clipping should rein in the outlier's share of the long side"


def test_size_of_score_matters_only_in_raw_and_zscore():
    a, b = [4, 3, 2, 1], [400, 3, 2, 1]
    assert not np.allclose(weights(sw(), a), weights(sw(), b))
    assert np.allclose(weights(sw(normalize="rank"), a), weights(sw(normalize="rank"), b))
    top = play_spec(n_long=2)
    top.constraints.max_weight = 0.5
    assert np.allclose(weights(top, a), weights(top, b))


# ------------------------------------------------------------------- universe

def test_index_universe_excludes_non_members_everywhere():
    s = sw(normalize="rank")
    s.universe.mode, s.data.fields_path = "index", "x"
    member = [1, 1, 0, 1, 1]
    w = weights(s, [1, 2, 99, 3, 4], {"in_sp500": member})
    assert w[2] == 0 and w.sum() == pytest.approx(1)
    assert w == pytest.approx([0.0, 1 / 6, 0.0, 1 / 3, 0.5])        # ranks among the four members only
    # cross-sectional functions see members only
    p, _ = toy([1, 2, 99, 3, 4], {"in_sp500": member})
    r = evaluate(p, "rank(close*0+volume*0+in_sp500*0+1)", universe_mask(p, s))
    assert np.isnan(r[0, 2]) and np.isfinite(r[0, [0, 1, 3, 4]]).all()


def test_top_liquid_and_floors(panel):
    s = play_spec()
    s.universe.mode, s.universe.top_n = "top_liquid", 25
    m = universe_mask(panel, s)
    assert set(m[300:].sum(axis=1)) == {25}
    liq = panel.field("dollar_volume")[240:300].mean(axis=0)
    assert set(np.flatnonzero(m[299])) == set(np.argsort(-liq)[:25])
    s.universe.mode, s.universe.min_price = "all", 60.0
    m = universe_mask(panel, s)
    assert not m[panel.close < 60].any() and m[panel.close >= 60].all()
    eng = Engine(s, panel)
    res = eng.run("rank(-1*close)")                                  # wants the cheapest stocks
    for k, t in enumerate(res.sim.decision_rows):
        held = np.abs(res.sim.weights[k]) > 0
        assert (panel.close[t][held] >= 60).all()


# --------------------------------------------------------- custom constraints

def _triple(weights, ctx):
    return weights * 3.0


def _sector_neutral(weights, ctx):
    sector = ctx.field("sector")
    for code in np.unique(sector[np.isfinite(sector)]):
        inside = sector == code
        weights[inside] -= weights[inside].mean()
    return weights


def test_hard_limits_hold_after_a_custom_constraint():
    s = play_spec(n_long=4)
    s.custom_constraints = _triple
    w = weights(s, [4, 3, 2, 1, 0, -1])
    assert np.abs(w).max() <= 0.25 + 1e-12 and np.abs(w).sum() <= 1.0 + 1e-12


def test_custom_constraint_sees_labels():
    s = sw("market_neutral")
    s.custom_constraints = _sector_neutral
    w = weights(s, [6, 5, 4, 3, 2, 1], {"sector": [1, 1, 1, 2, 2, 2]}, {"sector"})
    assert w[:3].sum() == pytest.approx(0) and w[3:].sum() == pytest.approx(0)
    assert w[0] > 0 > w[2]


def test_bad_custom_constraint_is_reported():
    s = play_spec()
    s.custom_constraints = lambda w, ctx: w[:2]
    with pytest.raises(ValueError, match="one finite weight per stock"):
        weights(s, [4, 3, 2, 1, 0, -1, -2])


def test_changing_universe_or_constraint_is_a_new_campaign(tmp_path):
    s = play_spec()
    Store(tmp_path / "k.db", s).close()
    base = s.fingerprint()
    s.custom_constraints = _triple
    assert s.fingerprint() != base
    with pytest.raises(RuntimeError, match="not be comparable"):
        Store(tmp_path / "k.db", s)
    s.custom_constraints = None
    s.universe.min_price = 5.0
    assert s.fingerprint() != base
    s.universe.min_price = 0.0
    s.gates.dsr_min, s.search.exclude_functions = 0.9, ["ts_rank"]      # gates and search space may change
    assert s.fingerprint() == base


def test_impossible_settings_are_refused():
    s = sw("long_short")
    s.allocation.gross_long, s.allocation.gross_short = 0.7, 0.3
    with pytest.raises(SpecError, match="sum to zero"):
        validate(s)
    s = play_spec()
    s.universe.mode = "index"
    with pytest.raises(SpecError, match="fields_path"):
        validate(s)
    s = play_spec(style="everything")
    with pytest.raises(SpecError):
        validate(s)


# --------------------------------------------------------------- search space

def test_search_space_limits_the_language(panel):
    s = play_spec()
    s.search.exclude_functions, s.search.exclude_fields = ["ts_rank", "peer_mean"], ["vix", "amihud"]
    lang = language_for(s, panel)
    lang.parse("group_rank(book_to_price,sector)*rank(ts_mean(returns,5))")
    for bad in ("ts_rank(close,5)", "rank(vix)", "rank(amihud)", "peer_mean(returns,60,5)"):
        with pytest.raises(FormulaError, match="search space"):
            lang.parse(bad)
    s.search.functions, s.search.exclude_functions = ["rank", "ts_mean"], []
    lang = language_for(s, panel)
    lang.parse("rank(ts_mean(returns,5))")
    with pytest.raises(FormulaError):
        lang.parse("rank(ts_std(returns,5))")
    s.search.functions = ["rnak"]
    with pytest.raises(FormulaError, match="unknown function"):
        language_for(s, panel)
    s = play_spec()
    s.search.max_chars = 60
    with pytest.raises(FormulaError, match="longer than 60"):
        language_for(s, panel).parse("rank(" + "+".join(["close"] * 20) + ")")


def test_group_functions_need_labels():
    p, _ = toy([1, 2, 3])
    with pytest.raises(FormulaError, match="labels"):
        language_for(play_spec(), p).parse("group_rank(close,sector)")


def test_group_operators(panel):
    g = evaluate(panel, "group_rank(returns,sector)")
    n = evaluate(panel, "group_neutralize(returns,sector)")
    sector, r = panel.field("sector")[500], panel.field("returns")[500]
    for code in np.unique(sector[np.isfinite(sector)]):
        inside = sector == code
        assert g[500][inside].max() == pytest.approx(1.0) and g[500][inside].min() == pytest.approx(1 / inside.sum())
        assert n[500][inside].sum() == pytest.approx(0, abs=1e-12)
        assert np.allclose(n[500][inside], r[inside] - r[inside].mean())
    assert np.isnan(g[500][~np.isfinite(sector)]).all()


# ------------------------------------------------------- permutation: signal

def test_signal_shuffle_permutation(panel):
    s = play_spec(rebalance_days=21)
    eng = Engine(s, panel)
    f = "rank(-1*ts_delta(close,5))"
    real = eng.run(f).stats["sharpe"]
    a = permutation_test(eng, f, real, runs=40, seed=1, method="signal")
    b = permutation_test(eng, f, real, runs=40, seed=1, method="signal")
    assert a.method == "signal" and a.finished and a.beaten == b.beaten
    assert a.p == pytest.approx((a.beaten + 1) / 41)
    assert 0.3 < a.null_mean < 1.6, "random picks from this universe should earn roughly the market's Sharpe"
    # a signal that cannot be told from random picks: the real run is one more draw from the null
    assert permutation_test(eng, f, a.null_mean, runs=40, seed=2, method="signal").p > 0.2
    # an impossible bar gives the smallest p; a hopeless one stops early
    assert permutation_test(eng, f, 99.0, runs=40, seed=1, method="signal").p == pytest.approx(1 / 41)
    early = permutation_test(eng, f, -99.0, runs=500, p_max=0.10, seed=1, method="signal")
    assert not early.finished and early.runs == 50
    with pytest.raises(ValueError):
        permutation_test(eng, f, real, runs=20, method="stocks")
