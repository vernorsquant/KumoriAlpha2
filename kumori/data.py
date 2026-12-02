"""Price panel: days x stocks arrays plus derived fields and optional extra data fields.

Price formats:
  csv_wide : a folder with open.csv, high.csv, low.csv, close.csv, volume.csv
             (rows = dates, columns = tickers). Used by the Yahoo play data.
  lean_zip : a LEAN daily folder (data/equity/usa/daily/<ticker>.zip), each zip holding
             one CSV of date,open,high,low,close,volume with prices scaled by
             `price_scale` (LEAN uses 10000). Used on the research computer.

Extra fields (data.fields_path): a folder with index.json and one <field>.npy per field
(float32, days x tickers, NaN = not available), as produced by tools/build_fields.py.
They must already be point-in-time: the engine uses the value on day t as known on day t.
Fields named in index.json "labels" (sector, industry) hold integer group codes and can
only be used through group_rank / group_neutralize.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np

from . import ops

ADV_WINDOWS = (5, 10, 15, 20, 30, 40, 50, 60, 81, 120, 150, 180)
BASE_FIELDS = ("open", "high", "low", "close", "volume")
DERIVED_FIELDS = ("vwap", "returns", "log_returns", "mkt", "gap", "intraday", "range",
                  "dollar_volume", "amihud", "breadth_200d", "breadth_up", "dispersion") \
    + tuple(f"adv{w}" for w in ADV_WINDOWS)
ALL_FIELDS = BASE_FIELDS + DERIVED_FIELDS
DEFAULT_LABELS = ("sector", "industry")


class Panel:
    def __init__(self, dates, tickers, open_, high, low, close, volume, bench,
                 extra=None, labels=None, field_docs=None, label_names=None):
        self.dates = np.asarray(dates, dtype="datetime64[D]")
        self.tickers = list(tickers)
        self.open = np.ascontiguousarray(open_, dtype=np.float64)
        self.high = np.ascontiguousarray(high, dtype=np.float64)
        self.low = np.ascontiguousarray(low, dtype=np.float64)
        self.close = np.ascontiguousarray(close, dtype=np.float64)
        self.volume = np.ascontiguousarray(volume, dtype=np.float64)
        self.bench = np.asarray(bench, dtype=np.float64)
        T, N = self.close.shape
        if len(self.dates) != T or len(self.tickers) != N or len(self.bench) != T:
            raise ValueError("panel arrays do not line up with dates and tickers")
        self.extra: dict[str, np.ndarray] = dict(extra or {})
        for name, a in self.extra.items():
            if a.shape != (T, N):
                raise ValueError(f"extra field {name} has shape {a.shape}, expected {(T, N)}")
            if name in ALL_FIELDS:
                raise ValueError(f"extra field {name} has the same name as a built-in field")
        self.labels = set(labels or ()) & set(self.extra)
        self.field_docs = dict(field_docs or {})
        self.label_names = dict(label_names or {})
        self._cache: dict[str, np.ndarray] = {}

    @property
    def shape(self):
        return self.close.shape

    def numeric_fields(self) -> list[str]:
        """Every field a formula may use as a number."""
        return list(ALL_FIELDS) + [k for k in self.extra if k not in self.labels]

    # ---------------------------------------------------------------- fields
    def field(self, name: str) -> np.ndarray:
        if name in BASE_FIELDS:
            return getattr(self, name)
        if name not in self._cache:
            if name in self.extra:
                self._cache[name] = np.ascontiguousarray(self.extra[name], dtype=np.float64)
            else:
                self._cache[name] = self._derive(name)
        return self._cache[name]

    def _derive(self, name: str) -> np.ndarray:
        c = self.close
        T, N = c.shape
        wide = lambda v: np.repeat(np.asarray(v, dtype=np.float64)[:, None], N, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            if name in ("returns", "log_returns", "gap"):
                prev = np.full_like(c, np.nan)
                prev[1:] = c[:-1]
                if name == "returns":
                    return c / prev - 1.0
                if name == "log_returns":
                    return np.log(c / prev)
                return self.open / prev - 1.0
            if name == "vwap":
                return (self.high + self.low + c) / 3.0
            if name == "intraday":
                return c / self.open - 1.0
            if name == "range":
                return (self.high - self.low) / c
            if name == "dollar_volume":
                return c * self.volume
            if name == "amihud":
                dv = self.field("dollar_volume")
                return np.abs(self.field("returns")) / np.where(dv > 0, dv, np.nan) * 1e9
            if name == "mkt":
                return wide(self.bench_returns())
            # market-state fields: one value per day from that day's cross-section
            if name in ("breadth_up", "dispersion"):
                r = self.field("returns")
                ok = np.isfinite(r)
                n = ok.sum(axis=1)
                if name == "breadth_up":
                    return wide(np.where(n > 0, (ok & (r > 0)).sum(axis=1) / np.maximum(n, 1), np.nan))
                mean = np.where(ok, r, 0.0).sum(axis=1) / np.maximum(n, 1)
                var = (np.where(ok, r - mean[:, None], 0.0) ** 2).sum(axis=1) / np.maximum(n - 1, 1)
                return wide(np.where(n > 1, np.sqrt(var), np.nan))
            if name == "breadth_200d":
                avg = ops.ts_mean(c, 200)
                ok = np.isfinite(avg) & np.isfinite(c)
                n = ok.sum(axis=1)
                return wide(np.where(n > 0, (ok & (c > avg)).sum(axis=1) / np.maximum(n, 1), np.nan))
            if name.startswith("adv") and name[3:].isdigit():
                return ops.ts_mean(self.volume, int(name[3:]))
        raise KeyError(name)

    def bench_returns(self) -> np.ndarray:
        r = np.full(len(self.bench), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            r[1:] = self.bench[1:] / self.bench[:-1] - 1.0
        return r

    # --------------------------------------------------------------- slicing
    def index_of(self, date, side="left") -> int:
        return int(np.searchsorted(self.dates, np.datetime64(str(date), "D"), side=side))

    def slice(self, start=None, end=None) -> "Panel":
        """Rows with start <= date <= end (either may be None)."""
        a = 0 if start is None else self.index_of(start, "left")
        b = len(self.dates) if end is None else self.index_of(end, "right")
        r = slice(a, b)
        return Panel(self.dates[r], self.tickers, self.open[r], self.high[r], self.low[r], self.close[r],
                     self.volume[r], self.bench[r], {k: v[r] for k, v in self.extra.items()},
                     self.labels, self.field_docs, self.label_names)

    # ------------------------------------------------------------ permutation
    def permuted(self, rng: np.random.Generator) -> "Panel":
        """Shuffle whole days. Every stock's bar for a day (and the benchmark's, and every
        extra field's row) moves together, so cross-stock structure and drift survive and time
        patterns do not. Dates stay in place; the first row is kept as the anchor."""
        T, N = self.shape
        c = self.close
        ok = np.isfinite(c)
        prev = np.vstack([c[:1], c[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(ok & np.isfinite(prev) & (prev > 0), c / prev, 1.0)
            ratio = {k: getattr(self, k) / c for k in ("open", "high", "low")}
            brel = np.ones(T)
            brel[1:] = self.bench[1:] / self.bench[:-1]
            brel = np.where(np.isfinite(brel), brel, 1.0)
        order = np.concatenate([[0], 1 + rng.permutation(T - 1)])
        rel[0] = 1.0
        base = np.full(N, np.nan)
        for j in range(N):
            f = np.flatnonzero(ok[:, j])
            if len(f):
                base[j] = c[f[0], j]
        path = base * np.cumprod(rel[order], axis=0)
        new_c = np.where(ok[order], path, np.nan)
        new = {k: new_c * ratio[k][order] for k in ("open", "high", "low")}
        bench = self.bench[0] * np.cumprod(brel[order])
        return Panel(self.dates, self.tickers, new["open"], new["high"], new["low"], new_c,
                     self.volume[order], bench, {k: v[order] for k, v in self.extra.items()},
                     self.labels, self.field_docs, self.label_names)


# ------------------------------------------------------------------- loaders

def _load_csv_wide(path: Path, benchmark: str):
    import pandas as pd
    frames = {f: pd.read_csv(path / f"{f}.csv", index_col=0, parse_dates=True).sort_index()
              for f in BASE_FIELDS}
    close = frames["close"]
    if benchmark not in close.columns:
        raise ValueError(f"benchmark {benchmark} is not in {path / 'close.csv'}")
    tickers = [t for t in close.columns if t != benchmark]
    arr = {f: frames[f].reindex(index=close.index, columns=tickers).to_numpy(dtype=np.float64)
           for f in BASE_FIELDS}
    return close.index.to_numpy(dtype="datetime64[D]"), tickers, arr, close[benchmark].to_numpy(dtype=np.float64)


def _read_lean_zip(z: Path, scale: float):
    import pandas as pd
    with zipfile.ZipFile(z) as zf:
        raw = zf.read(zf.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), header=None, names=["d", "open", "high", "low", "close", "volume"],
                     dtype={"d": str})
    idx = pd.to_datetime(df["d"].str.slice(0, 8), format="%Y%m%d")
    df = df.drop(columns="d").set_index(idx)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df[["open", "high", "low", "close"]] /= scale
    return df


def _load_lean_zip(path: Path, benchmark: str, scale: float):
    zips = {z.stem.upper(): z for z in sorted(path.glob("*.zip"))}
    if benchmark.upper() not in zips:
        raise ValueError(f"benchmark {benchmark} has no zip in {path}")
    bench = _read_lean_zip(zips[benchmark.upper()], scale)
    cal = bench.index
    tickers, cols = [], {f: [] for f in BASE_FIELDS}
    for name, z in zips.items():
        if name == benchmark.upper():
            continue
        try:
            df = _read_lean_zip(z, scale).reindex(cal)
        except Exception:
            continue
        tickers.append(name)
        for f in BASE_FIELDS:
            cols[f].append(df[f].to_numpy(dtype=np.float64))
    arr = {f: np.column_stack(cols[f]) for f in BASE_FIELDS}
    return cal.to_numpy(dtype="datetime64[D]"), tickers, arr, bench["close"].to_numpy(dtype=np.float64)


def load_fields(path, dates, tickers):
    """Read extra fields and line them up with the price grid.
    Returns (extra, labels, field_docs, label_names)."""
    path = Path(path)
    idx_file = path / "index.json"
    if not idx_file.exists():
        raise FileNotFoundError(f"{idx_file} not found: data.fields_path must hold index.json and <field>.npy files")
    idx = json.loads(idx_file.read_text(encoding="utf-8"))
    f_dates = np.asarray(idx["dates"], dtype="datetime64[D]")
    f_tick = [str(t).upper() for t in idx["tickers"]]
    same = len(f_dates) == len(dates) and np.array_equal(f_dates, dates) and f_tick == [t.upper() for t in tickers]
    if not same:
        pos = {t: j for j, t in enumerate(f_tick)}
        cols = np.array([pos.get(t.upper(), -1) for t in tickers])
        rows = np.searchsorted(f_dates, dates)
        rows_ok = (rows < len(f_dates)) & (f_dates[np.minimum(rows, len(f_dates) - 1)] == dates)
    extra, docs = {}, {}
    fields = idx.get("fields", {})
    for name in fields:
        a = np.load(path / f"{name}.npy", mmap_mode="r")
        if a.shape != (len(f_dates), len(f_tick)):
            raise ValueError(f"{name}.npy has shape {a.shape}, index.json says {(len(f_dates), len(f_tick))}")
        if same:
            a = np.asarray(a, dtype=np.float32)
        else:
            out = np.full((len(dates), len(tickers)), np.nan, dtype=np.float32)
            r, c = np.flatnonzero(rows_ok), np.flatnonzero(cols >= 0)
            out[np.ix_(r, c)] = np.asarray(a)[np.ix_(rows[r], cols[c])]
            a = out
        if np.isinf(a).any():
            a = np.where(np.isinf(a), np.nan, a).astype(np.float32)
        extra[name] = a
        meta = fields[name] if isinstance(fields[name], dict) else {}
        docs[name] = str(meta.get("doc") or meta.get("source") or "")
    labels = set(idx.get("labels", [n for n in DEFAULT_LABELS if n in extra]))
    names = {n: idx.get(f"{n}_names", {}) for n in labels}
    return extra, labels, docs, names


def load_panel(spec, cache: bool = True) -> Panel:
    """Load the full panel described by spec.data (all dates on disk), with extra fields."""
    d = spec.data
    path = Path(d.path)
    if not path.exists():
        raise FileNotFoundError(f"data path {path} does not exist")
    base = None
    cache_file = None
    if cache and d.format == "lean_zip":
        stamp = max((z.stat().st_mtime for z in path.glob("*.zip")), default=0)
        cache_file = Path(spec.workdir) / "cache" / f"panel_{int(stamp)}_{int(d.price_scale)}.npz"
        if cache_file.exists():
            z = np.load(cache_file, allow_pickle=False)
            base = (z["dates"], [str(t) for t in z["tickers"]],
                    {f: z[f] for f in BASE_FIELDS}, z["bench"])
    if base is None:
        if d.format == "csv_wide":
            base = _load_csv_wide(path, d.benchmark)
        elif d.format == "lean_zip":
            base = _load_lean_zip(path, d.benchmark, d.price_scale)
        else:
            raise ValueError(f"unknown data format {d.format!r}")
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_file, dates=base[0], tickers=np.array(base[1]), bench=base[3], **base[2])
    dates, tickers, arr, bench = base
    extra, labels, docs, names = ({}, set(), {}, {})
    if d.fields_path:
        extra, labels, docs, names = load_fields(d.fields_path, np.asarray(dates, dtype="datetime64[D]"), tickers)
    if d.max_tickers and len(tickers) > d.max_tickers:
        keep = slice(0, d.max_tickers)
        tickers, arr = tickers[keep], {f: a[:, keep] for f, a in arr.items()}
        extra = {k: v[:, keep] for k, v in extra.items()}
    return Panel(dates, tickers, arr["open"], arr["high"], arr["low"], arr["close"], arr["volume"], bench,
                 extra, labels, docs, names)


def sanity_check(panel: Panel) -> list[str]:
    """Plain-language warnings about data that looks wrong."""
    warn = []
    med = float(np.nanmedian(panel.close))
    if not 1.0 <= med <= 5000.0:
        warn.append(f"median close is {med:.4g}; check data.price_scale in the settings")
    cover = float(np.isfinite(panel.close).mean())
    if cover < 0.5:
        warn.append(f"only {cover:.0%} of price cells are filled")
    if not np.isfinite(panel.bench).all():
        warn.append("benchmark has missing days")
    for name, a in panel.extra.items():
        if not np.isfinite(a).any():
            warn.append(f"extra field {name} is empty")
    return warn
