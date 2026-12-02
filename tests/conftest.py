"""Shared fixtures. Tests run on the Yahoo play data in sample_data/.

The play data has no fundamentals or sector labels, so the fixtures attach made-up extra
fields with the right shape and behaviour: a sector label, an index-membership flag that
changes over time, a slow fundamental-like value and a market-wide series.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))          # v1 alpha_engine.py, used as the reference

from kumori.data import Panel, _load_csv_wide  # noqa: E402
from kumori.spec import load_spec  # noqa: E402

warnings.simplefilter("ignore")
V1_RESULTS = ROOT.parent / "KumoriAlpha" / "results"
PLAY = ROOT / "tests" / "spec_play.toml"


def fake_extras(T: int, N: int, seed: int = 7):
    """(extra fields, label names) shaped like the real ones."""
    rng = np.random.default_rng(seed)
    sector = rng.integers(1, 7, N).astype(np.float32)
    sector[rng.choice(N, 3, replace=False)] = np.nan                  # a few stocks with no label
    member = np.ones((T, N), np.float32)
    for j in rng.choice(N, N // 3, replace=False):                    # join late
        member[: rng.integers(300, T - 300), j] = 0.0
    for j in rng.choice(N, N // 8, replace=False):                    # leave early
        member[rng.integers(T // 2, T - 100):, j] = 0.0
    steps = np.repeat(rng.normal(0, 0.15, (T // 63 + 1, N)), 63, axis=0)[:T]     # changes once a quarter
    btp = (0.5 + np.cumsum(np.where(np.arange(T)[:, None] % 63 == 0, steps, 0.0), axis=0)).astype(np.float32)
    btp[:120, : N // 10] = np.nan
    vix = np.repeat((18 + np.cumsum(rng.normal(0, 0.4, T)))[:, None], N, axis=1).astype(np.float32)
    extra = {"sector": np.repeat(sector[None, :], T, axis=0), "in_sp500": member,
             "book_to_price": btp, "vix": vix}
    return extra, {"sector"}


def make_panel(dirty: bool, extras: bool = True, end="2019-12-31") -> Panel:
    dates, tickers, arr, bench = _load_csv_wide(ROOT / "sample_data", "SPY")
    keep = dates <= np.datetime64(end)
    arr = {k: v[keep].copy() for k, v in arr.items()}
    dates, bench = dates[keep], bench[keep]
    T, N = arr["close"].shape
    if dirty:
        rng = np.random.default_rng(1)
        late = rng.choice(N, 8, replace=False)           # stocks that list late
        holes = (rng.random((T, N)) < 0.002)             # scattered missing days
        for j in late:
            holes[: rng.integers(200, 900), j] = True
        for k in arr:
            arr[k][holes] = np.nan
    extra, labels = fake_extras(T, N) if extras else ({}, set())
    return Panel(dates, tickers, arr["open"], arr["high"], arr["low"], arr["close"], arr["volume"], bench,
                 extra, labels, {"book_to_price": "book value / market cap"}, {})


@pytest.fixture(scope="session")
def panel() -> Panel:
    return make_panel(False)


@pytest.fixture(scope="session")
def dirty_panel() -> Panel:
    return make_panel(True)


@pytest.fixture(scope="session")
def full_panel() -> Panel:
    """Play data through 2025, for out-of-sample plumbing."""
    return make_panel(False, end="2025-12-31")


def play_spec(**alloc):
    """The play settings, with allocation keys overridden."""
    s = load_spec(PLAY)
    for k, v in alloc.items():
        setattr(s.allocation, k, v)
    return s


def v1_engine(p: Panel):
    import pandas as pd
    from alpha_engine import AlphaEngine
    idx = pd.DatetimeIndex(p.dates)
    f = lambda a: pd.DataFrame(a, index=idx, columns=p.tickers)
    return AlphaEngine(close=f(p.close), open_=f(p.open), high=f(p.high), low=f(p.low), volume=f(p.volume))
