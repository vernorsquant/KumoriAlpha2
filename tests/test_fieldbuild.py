"""Point-in-time rules of the extra-field builder, on made-up filings, and the loader that
reads the result back into the engine. The real Sharadar files are not on this computer."""
import json
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

from kumori import fieldbuild as fb
from kumori.backtest import Engine
from kumori.data import load_fields, load_panel

from conftest import ROOT, play_spec

CAL = pd.bdate_range("2014-01-01", "2018-12-31").to_numpy(dtype="datetime64[D]")
TICKERS = ["AAA", "BBB", "CCC"]


def row(t):
    return int(np.searchsorted(CAL, np.datetime64(t)))


def filing(ticker, dim, period, datekey, **items):
    base = dict(ticker=ticker, dimension=dim, calendardate=period, reportperiod=period, datekey=datekey,
                equity=np.nan, assets=np.nan, debt=np.nan, netinc=np.nan, fcf=np.nan, revenue=np.nan,
                gp=np.nan, ebit=np.nan, ncfo=np.nan)
    base.update(items)
    return base


def sf1_basic():
    rows = []
    quarters = pd.date_range("2014-03-31", "2018-06-30", freq="QE")
    for k, q in enumerate(quarters):
        dk = (q + pd.Timedelta(days=40)).strftime("%Y-%m-%d")
        p = q.strftime("%Y-%m-%d")
        rows.append(filing("AAA", "ARQ", p, dk, equity=100 + k, assets=1000 + 10 * k, debt=200))
        rows.append(filing("AAA", "ART", p, dk, netinc=50 + k, fcf=40, revenue=400 + 20 * k, gp=200, ebit=80, ncfo=60))
    return pd.DataFrame(rows)


def flat(value=1e9):
    return np.full((len(CAL), len(TICKERS)), value), np.full((len(CAL), len(TICKERS)), 100.0)


def test_filing_is_invisible_through_its_datekey_and_visible_the_next_trading_day():
    f = fb.prepare_filings(pd.DataFrame([
        filing("AAA", "ART", "2015-03-31", "2015-05-08", revenue=111.0),      # a Friday
        filing("AAA", "ART", "2015-06-30", "2015-08-05", revenue=222.0)]), "ART", ["revenue"], [])
    rev = fb.expand(f, ["revenue"], CAL, TICKERS)["revenue"][:, 0]
    assert np.isnan(rev[: row("2015-05-11")]).all(), "visible on or before the datekey"
    assert CAL[row("2015-05-11")] == np.datetime64("2015-05-11")               # the Monday after
    assert rev[row("2015-05-11")] == 111.0
    assert rev[row("2015-08-05")] == 111.0 and rev[row("2015-08-06")] == 222.0
    assert np.isnan(fb.expand(f, ["revenue"], CAL, TICKERS)["revenue"][:, 1:]).all()


def test_value_expires_after_200_days_without_a_new_filing():
    f = fb.prepare_filings(pd.DataFrame([filing("AAA", "ART", "2015-03-31", "2015-05-08", revenue=111.0)]),
                           "ART", ["revenue"], [])
    rev = fb.expand(f, ["revenue"], CAL, TICKERS)["revenue"][:, 0]
    last = np.flatnonzero(np.isfinite(rev))[-1]
    assert CAL[last] <= np.datetime64("2015-05-08") + np.timedelta64(200, "D") < CAL[last + 1]


def test_same_datekey_later_report_period_wins():
    f = fb.prepare_filings(pd.DataFrame([
        filing("AAA", "ART", "2015-06-30", "2015-08-05", revenue=2.0),
        filing("AAA", "ART", "2015-03-31", "2015-08-05", revenue=1.0)]), "ART", ["revenue"], [])
    assert fb.expand(f, ["revenue"], CAL, TICKERS)["revenue"][row("2015-08-06"), 0] == 2.0


def test_restated_rows_are_refused():
    bad = pd.DataFrame([filing("AAA", "MRQ", "2015-03-31", "2015-05-08", assets=1.0)])
    with pytest.raises(fb.RestatedDataError, match="MRQ"):
        fb.prepare_filings(bad, "ARQ", ["assets"], [])
    with pytest.raises(fb.RestatedDataError):
        fb.build_fundamentals(pd.concat([sf1_basic(), bad]), *flat(), CAL, TICKERS)


def test_growth_compares_with_the_same_quarter_a_year_ago():
    mcap, close = flat()
    f = fb.build_fundamentals(sf1_basic(), mcap, close, CAL, TICKERS)
    day = row("2016-06-01")                       # the 2016-03-31 filing (k=8) is visible; a year ago was k=4
    assert f["revenue_growth"][day, 0] == pytest.approx((400 + 20 * 8) / (400 + 20 * 4) - 1)
    assert f["asset_growth"][day, 0] == pytest.approx((1000 + 80) / (1000 + 40) - 1)
    assert f["roe"][day, 0] == pytest.approx((50 + 8) / ((108 + 104) / 2))
    assert np.isnan(f["revenue_growth"][row("2014-12-01"), 0]), "no filing a year earlier yet"
    # quarter-on-quarter would have given a different (wrong) number
    assert f["revenue_growth"][day, 0] != pytest.approx(560 / 540 - 1)


def test_prior_year_value_is_used_only_if_it_was_already_public():
    rows = [filing("AAA", "ARQ", "2015-03-31", "2016-09-01", assets=100.0),    # filed very late
            filing("AAA", "ARQ", "2016-03-31", "2016-05-10", assets=150.0)]
    f = fb.prepare_filings(pd.DataFrame(rows), "ARQ", ["assets"], ["assets"])
    now = f[f["calendardate"] == "2016-03-31"].iloc[0]
    assert np.isnan(now["assets_prior"])


def test_ratios_and_their_missing_rules():
    mcap, close = flat(2e9)
    f = fb.build_fundamentals(sf1_basic(), mcap, close, CAL, TICKERS)
    d = row("2016-06-01")
    assert f["earnings_yield"][d, 0] == pytest.approx(58 / 2e9)
    assert f["book_to_price"][d, 0] == pytest.approx(108 / 2e9)
    assert f["gross_margin"][d, 0] == pytest.approx(200 / 560)
    assert f["debt_to_equity"][d, 0] == pytest.approx(200 / 108)
    assert f["accruals"][d, 0] == pytest.approx((58 - 60) / 1080)
    assert f["log_mcap"][d, 0] == pytest.approx(np.log(2e9))
    assert all(np.isnan(v[d, 1]) for v in f.values()), "a ticker with no filings must be empty, including log_mcap"
    assert not any(np.isinf(v).any() for v in f.values())
    neg = sf1_basic()
    neg.loc[neg["dimension"] == "ARQ", "equity"] = -5.0
    g = fb.build_fundamentals(neg, mcap, close, CAL, TICKERS)
    assert np.isnan(g["debt_to_equity"][d, 0]) and np.isnan(g["roe"][d, 0])
    assert g["book_to_price"][d, 0] < 0, "negative book value is kept where it is meaningful"


def test_no_hindsight():
    mcap, close = flat()
    sf1 = sf1_basic()
    full = fb.build_fundamentals(sf1, mcap, close, CAL, TICKERS)
    cutoff = "2016-06-30"
    early = fb.build_fundamentals(sf1[sf1["datekey"] <= cutoff], mcap, close, CAL, TICKERS)
    keep = CAL <= np.datetime64(cutoff)
    for k in fb.FUNDAMENTALS:
        assert np.array_equal(full[k][keep], early[k][keep], equal_nan=True), k


def test_share_issuance_is_blind_to_splits_and_sees_real_issuance():
    mcap, close = flat(1e9)
    close[row("2016-01-04"):, 0] = 100.0           # split-adjusted close is continuous across a split
    mcap[row("2016-11-15"):, 0] = 1.2e9            # the company then issues 20% more shares
    f = fb.build_fundamentals(sf1_basic(), mcap, close, CAL, TICKERS)
    assert f["share_issuance"][row("2016-09-01"), 0] == pytest.approx(0.0)
    assert f["share_issuance"][row("2017-06-01"), 0] == pytest.approx(0.2)


def test_reference_and_market_fields():
    sp = pd.DataFrame({"date": ["2015-03-02", "2016-03-01", "2014-06-02"],
                       "action": ["added", "removed", "removed"], "ticker": ["AAA", "AAA", "BBB"]})
    m = fb.index_membership(sp, CAL, TICKERS)
    assert m[row("2015-02-27"), 0] == 0 and m[row("2015-03-02"), 0] == 1          # visible the day it took effect
    assert m[row("2016-02-29"), 0] == 1 and m[row("2016-03-01"), 0] == 0
    assert m[0, 1] == 1 and m[row("2014-06-02"), 1] == 0, "removed with no earlier add: a member from the start"
    assert m[:, 2].sum() == 0 and set(np.unique(m)) == {0.0, 1.0}

    ev = pd.DataFrame({"ticker": ["AAA", "AAA"], "date": ["2015-05-08", "2015-06-01"], "eventcodes": ["22|34", "13"]})
    e = fb.earnings_days(ev, "22", CAL, TICKERS)
    assert e.sum() == 1 and e[row("2015-05-11"), 0] == 1                            # next trading day, not the day itself

    dates = pd.to_datetime(["2015-01-05", "2015-01-06", "2015-01-07", "2015-01-20"])
    v = fb.market_series(dates, [10.0, 11.0, ".", 20.0], CAL, 3)
    assert v[row("2015-01-06"), 0] == 10.0 and v[row("2015-01-07"), 0] == 11.0     # lagged one trading day
    assert v[row("2015-01-08"), 0] == 11.0, "a short gap is carried forward"
    assert np.isnan(v[row("2015-01-19"), 0]), "a gap of more than 5 days is left empty"
    assert v[row("2015-01-21"), 0] == 20.0 and np.isnan(v[: row("2015-01-06"), 0]).all()

    tk = pd.DataFrame({"ticker": ["AAA", "CCC"], "sector": ["Tech", "Energy"]})
    codes, names = fb.label_codes(tk, "sector", TICKERS, 5)
    assert codes[0].tolist()[0] == 2.0 and np.isnan(codes[0][1]) and codes[0][2] == 1.0
    assert names == {"1": "Energy", "2": "Tech"}


def test_written_fields_load_onto_a_different_grid(tmp_path):
    T, N = len(CAL), len(TICKERS)
    a = np.arange(T * N, dtype=float).reshape(T, N)
    sec = np.repeat(np.array([[1.0, 2.0, np.nan]]), T, axis=0)
    fb.write_fields(tmp_path, CAL, TICKERS, {"book_to_price": a, "sector": sec},
                    {"book_to_price": {"doc": "book / price"}}, ["sector"], {"sector": {"1": "Energy", "2": "Tech"}})
    idx = json.loads((tmp_path / "index.json").read_text())
    assert idx["labels"] == ["sector"] and np.load(tmp_path / "book_to_price.npy").dtype == np.float32
    dates = np.concatenate([CAL[100:200], [np.datetime64("2030-01-01")]])            # a subset plus an unknown day
    extra, labels, docs, names = load_fields(tmp_path, dates, ["CCC", "ZZZ", "AAA"])   # reordered, one unknown
    assert labels == {"sector"} and docs["book_to_price"] == "book / price" and names["sector"]["2"] == "Tech"
    assert np.array_equal(extra["book_to_price"][:100, 0], a[100:200, 2].astype(np.float32))
    assert np.array_equal(extra["book_to_price"][:100, 2], a[100:200, 0].astype(np.float32))
    assert np.isnan(extra["book_to_price"][:, 1]).all() and np.isnan(extra["book_to_price"][100]).all()


def test_build_script_end_to_end(panel, tmp_path):
    """Run tools/build_fields.py on made-up Sharadar-style files laid over the play prices,
    then use the result in the engine (index universe, sector operator, a fundamental field)."""
    names = panel.tickers[:10]
    daily = tmp_path / "prices"
    daily.mkdir()

    def zip_out(name, o, h, l, c, v):
        rows = [f"{str(d).replace('-', '')} 00:00,{int(round(a * 1e4))},{int(round(b * 1e4))},{int(round(e * 1e4))},"
                f"{int(round(f * 1e4))},{int(g)}" for d, a, b, e, f, g in zip(panel.dates, o, h, l, c, v)]
        with zipfile.ZipFile(daily / f"{name.lower()}.zip", "w") as z:
            z.writestr(f"{name.lower()}.csv", "\n".join(rows))
    for j, n in enumerate(names):
        zip_out(n, panel.open[:, j], panel.high[:, j], panel.low[:, j], panel.close[:, j], panel.volume[:, j])
    zip_out("SPY", panel.bench, panel.bench, panel.bench, panel.bench, np.full(len(panel.bench), 1e6))

    rng = np.random.default_rng(0)
    sf1, dly, evs = [], [], []
    for j, n in enumerate(names):
        for k, q in enumerate(pd.date_range("2010-03-31", "2019-09-30", freq="QE")):
            dk, p = (q + pd.Timedelta(days=35 + j)).strftime("%Y-%m-%d"), q.strftime("%Y-%m-%d")
            sf1.append(filing(n, "ARQ", p, dk, equity=500 + 5 * k + 30 * j, assets=2000 + 20 * k, debt=300))
            sf1.append(filing(n, "ART", p, dk, netinc=90 + k + j, fcf=70, revenue=800 + 15 * k, gp=350, ebit=140, ncfo=110))
            sf1.append(filing(n, "MRQ", p, dk, equity=1, assets=1, debt=1))       # restated rows: must be filtered out
            evs.append(dict(ticker=n, date=dk, eventcodes="22|34"))
        cap = panel.close[:, j] * (50 + j)                                        # constant share count, in millions
        dly += [dict(ticker=n, date=str(d), marketcap=m) for d, m in zip(panel.dates, cap) if np.isfinite(m)]
    files = {k: tmp_path / f"{k}.csv" for k in ("sf1", "daily", "tickers", "sp500", "events")}
    pd.DataFrame(sf1).to_csv(files["sf1"], index=False)
    pd.DataFrame(dly).to_csv(files["daily"], index=False)
    pd.DataFrame({"table": "SF1", "ticker": names, "sector": ["Tech", "Energy"] * 5,
                  "industry": [f"I{j % 3}" for j in range(10)]}).to_csv(files["tickers"], index=False)
    pd.DataFrame({"date": ["2011-01-03"] * 8 + ["2015-06-01"], "action": ["added"] * 8 + ["removed"],
                  "ticker": names[:8] + [names[0]]}).to_csv(files["sp500"], index=False)
    pd.DataFrame(evs).to_csv(files["events"], index=False)
    fred = tmp_path / "fred"
    fred.mkdir()
    pd.DataFrame({"DATE": [str(d) for d in panel.dates], "VIXCLS": 15 + rng.normal(0, 1, len(panel.dates))}
                 ).to_csv(fred / "VIXCLS.csv", index=False)

    out = tmp_path / "fields"
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "build_fields.py"), "--prices", str(daily),
                        "--sf1", str(files["sf1"]), "--daily", str(files["daily"]), "--tickers", str(files["tickers"]),
                        "--sp500", str(files["sp500"]), "--events", str(files["events"]), "--fred-dir", str(fred),
                        "--out", str(out), "--split", f"{names[0]}:2014-06-09"], capture_output=True, text=True)
    report = (out / "BUILD_REPORT.md").read_text()
    for check in ("1 grid", "2 filing visibility", "3 no hindsight", "4 restated rows refused",
                  "5 split continuity", "6 market cap follows price", "7 expiry"):
        line = next(ln for ln in report.splitlines() if ln.startswith(f"| {check}"))
        assert "| pass |" in line, line + "\n" + r.stdout + r.stderr
    assert "Coverage" in report and "| earnings_yield |" in report

    # the engine reads it and uses it
    spec = play_spec(n_long=3)
    spec.data.path, spec.data.format, spec.data.fields_path = str(daily), "lean_zip", str(out)
    spec.run.workdir = str(tmp_path / "work")
    spec.universe.mode = "index"
    spec.constraints.max_weight = 0.4
    p = load_panel(spec)
    assert p.labels == {"sector", "industry"} and "earnings_yield" in p.extra and "vix" in p.extra
    eng = Engine(spec, p)
    res = eng.run("group_rank(earnings_yield,sector)+rank(book_to_price)-rank(ts_zscore(vix,60))*0.01")
    assert res.stats["trades"] > 10 and res.returns.std() > 0
    j0 = p.tickers.index(names[0].upper())
    late = res.sim.decision_rows > p.index_of("2015-06-01")
    assert (res.sim.weights[late][:, j0] == 0).all(), "a stock removed from the index was still held"
    outside = [p.tickers.index(n.upper()) for n in names[8:]]
    assert (res.sim.weights[:, outside] == 0).all(), "a stock that was never in the index was held"
