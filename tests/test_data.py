"""Data loading and the day shuffle."""
import zipfile

import numpy as np

from kumori.data import load_panel, sanity_check
from kumori.spec import load_spec

from conftest import ROOT


def test_lean_zip_loader_matches_csv(panel, tmp_path):
    """Write the play data out as LEAN daily zips (prices x 10000) and read it back."""
    daily = tmp_path / "equity" / "usa" / "daily"
    daily.mkdir(parents=True)
    names = panel.tickers[:12]

    def write(name, o, h, l, c, v):
        rows = [f"{str(d).replace('-', '')} 00:00,{int(round(a * 1e4))},{int(round(b * 1e4))},"
                f"{int(round(e * 1e4))},{int(round(f * 1e4))},{int(g)}"
                for d, a, b, e, f, g in zip(panel.dates, o, h, l, c, v)]
        with zipfile.ZipFile(daily / f"{name.lower()}.zip", "w") as z:
            z.writestr(f"{name.lower()}.csv", "\n".join(rows))
    for j, n in enumerate(names):
        write(n, panel.open[:, j], panel.high[:, j], panel.low[:, j], panel.close[:, j], panel.volume[:, j])
    write("SPY", panel.bench, panel.bench, panel.bench, panel.bench, np.full(len(panel.bench), 1e6))

    spec = load_spec(ROOT / "tests" / "spec_play.toml")
    spec.data.path, spec.data.format, spec.data.price_scale = str(daily), "lean_zip", 10000.0
    spec.run.workdir = str(tmp_path / "work")
    got = load_panel(spec)
    assert got.tickers == sorted(names)
    order = [names.index(t) for t in got.tickers]
    assert np.array_equal(got.dates, panel.dates)
    assert np.allclose(got.close, panel.close[:, order], atol=1e-4)
    assert np.allclose(got.open, panel.open[:, order], atol=1e-4)
    assert np.allclose(got.bench, panel.bench, atol=1e-4)
    assert sanity_check(got) == []
    again = load_panel(spec)                                    # second load comes from the cache file
    assert np.array_equal(again.close, got.close) and again.tickers == got.tickers

    spec.data.price_scale = 1.0                                 # wrong scale is called out
    spec.run.workdir = str(tmp_path / "work2")
    assert any("price_scale" in w for w in sanity_check(load_panel(spec)))


def test_shuffle_keeps_days_whole(panel):
    p = panel
    q = p.permuted(np.random.default_rng(0))
    # same set of daily cross-sections of returns, in a different order
    r0, r1 = p.field("returns")[1:], q.field("returns")[1:]
    full = np.isfinite(r0).all(axis=1)
    key = lambda r: np.round(np.nansum(r, axis=1), 10)
    a = np.sort(key(r0[full]))
    b = np.sort(key(r1[np.isfinite(r1).all(axis=1)]))
    assert len(a) > 100 and len(a) == len(b) and np.allclose(a, b)
    assert not np.allclose(key(r0[full])[:50], key(r1[np.isfinite(r1).all(axis=1)])[:50])
    # the benchmark moves with the days: its total return is unchanged
    assert np.isclose(q.bench[-1] / q.bench[0], p.bench[-1] / p.bench[0])
    # intraday shape of each bar is preserved
    assert np.allclose(np.sort(np.nan_to_num(p.field("range")).sum(axis=1)),
                       np.sort(np.nan_to_num(q.field("range")).sum(axis=1)))
