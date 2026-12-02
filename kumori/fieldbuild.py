"""Point-in-time construction of the extra data fields (see docs/DATA_BUILD_INSTRUCTIONS.md).

Everything here works on plain pandas tables so it can be tested without the real data.
tools/build_fields.py reads the Sharadar and FRED files and calls these functions.

Rules enforced:
  * Only as-reported fundamentals (dimensions ARQ and ART). A restated row raises an error.
  * A filing becomes visible on the first trading day AFTER its datekey.
  * A value expires 200 calendar days after its datekey unless a newer filing has arrived.
  * "A year ago" means the filing for the same fiscal quarter one year earlier, and only if
    that filing was already public.
  * Ratios are computed from raw items; ready-made ratio columns are never read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESTATED = {"MRQ", "MRY", "MRT"}
ARQ_ITEMS = ["equity", "assets", "debt"]                      # balance sheet, as reported
ART_ITEMS = ["netinc", "fcf", "revenue", "gp", "ebit", "ncfo"]  # trailing twelve months, as reported
EXPIRY_DAYS = 200
FUNDAMENTALS = ["earnings_yield", "book_to_price", "fcf_yield", "sales_to_price", "gross_margin",
                "ebit_to_assets", "roe", "roic", "accruals", "fcf_to_assets", "debt_to_equity",
                "revenue_growth", "asset_growth", "share_issuance", "log_mcap"]


class RestatedDataError(ValueError):
    pass


def check_dimensions(sf1: pd.DataFrame) -> None:
    bad = sorted(set(sf1["dimension"].unique()) & RESTATED)
    if bad:
        raise RestatedDataError(f"restated rows reached the build (dimension {', '.join(bad)}): "
                                f"only ARQ and ART are allowed")
    other = sorted(set(sf1["dimension"].unique()) - {"ARQ", "ART"})
    if other:
        raise RestatedDataError(f"unexpected dimension(s) {', '.join(other)}: only ARQ and ART are allowed")


def first_day_after(calendar: np.ndarray, dates) -> np.ndarray:
    """Row of the first trading day strictly after each date (len(calendar) if none)."""
    return np.searchsorted(calendar, np.asarray(dates, dtype="datetime64[D]"), side="right")


def prepare_filings(sf1: pd.DataFrame, dimension: str, items: list[str], prior: list[str]) -> pd.DataFrame:
    """One dimension's filings with, for each item in `prior`, the value from the filing for
    the same quarter one year earlier (NaN unless that filing was public by this datekey)."""
    check_dimensions(sf1)
    f = sf1[sf1["dimension"] == dimension].copy()
    for c in ("datekey", "calendardate", "reportperiod"):
        f[c] = pd.to_datetime(f[c])
    f["ticker"] = f["ticker"].str.upper()
    # two filings on one datekey: the later report period wins
    f = (f.sort_values(["ticker", "datekey", "reportperiod"])
          .drop_duplicates(["ticker", "datekey"], keep="last"))
    cols = ["ticker", "datekey", "calendardate"] + items
    f = f[cols].reset_index(drop=True)
    if prior:
        old = f[["ticker", "calendardate", "datekey"] + prior].copy()
        old["calendardate"] = old["calendardate"] + pd.DateOffset(years=1)
        old["calendardate"] = old["calendardate"] + pd.offsets.MonthEnd(0)
        old = old.rename(columns={"datekey": "datekey_prior", **{c: f"{c}_prior" for c in prior}})
        # if a period was filed more than once, use the earliest filing (what was known first)
        old = old.sort_values(["ticker", "calendardate", "datekey_prior"]).drop_duplicates(
            ["ticker", "calendardate"], keep="first")
        f["_key"] = f["calendardate"] + pd.offsets.MonthEnd(0)
        f = f.merge(old.rename(columns={"calendardate": "_key"}), on=["ticker", "_key"], how="left").drop(columns="_key")
        late = ~(f["datekey_prior"] <= f["datekey"])
        for c in prior:
            f.loc[late, f"{c}_prior"] = np.nan
    return f.sort_values(["ticker", "datekey"]).reset_index(drop=True)


def expand(filings: pd.DataFrame, cols: list[str], calendar: np.ndarray, tickers: list[str],
           expiry_days: int = EXPIRY_DAYS) -> dict[str, np.ndarray]:
    """Daily panels (days x tickers) from filing rows: each value runs from the first trading
    day after its datekey until the next filing is visible, for at most `expiry_days`."""
    T, N = len(calendar), len(tickers)
    out = {c: np.full((T, N), np.nan) for c in cols}
    col_of = {t: j for j, t in enumerate(tickers)}
    for ticker, g in filings.groupby("ticker", sort=False):
        j = col_of.get(ticker)
        if j is None:
            continue
        dk = g["datekey"].to_numpy(dtype="datetime64[D]")
        start = first_day_after(calendar, dk)
        expire = np.searchsorted(calendar, dk + np.timedelta64(expiry_days, "D"), side="right")
        nxt = np.append(start[1:], T)
        vals = {c: g[c].to_numpy(dtype=float) for c in cols}
        for i in range(len(dk)):
            a, b = start[i], min(nxt[i], expire[i], T)
            if a < b:
                for c in cols:
                    out[c][a:b, j] = vals[c][i]
    return out


def _ratio(num, den, positive_den=True):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / den
    bad = ~np.isfinite(r) | ((den <= 0) if positive_den else (den == 0))
    return np.where(bad, np.nan, r)


def daily_panel(df: pd.DataFrame, value: str, calendar: np.ndarray, tickers: list[str]) -> np.ndarray:
    """Pivot a (ticker, date, value) table onto the price grid."""
    d = df[["ticker", "date", value]].copy()
    d["ticker"] = d["ticker"].str.upper()
    d["date"] = pd.to_datetime(d["date"])
    wide = d.pivot_table(index="date", columns="ticker", values=value, aggfunc="last")
    return wide.reindex(index=pd.DatetimeIndex(calendar), columns=tickers).to_numpy(dtype=float)


def build_fundamentals(sf1: pd.DataFrame, mcap: np.ndarray, close: np.ndarray, calendar: np.ndarray,
                       tickers: list[str]) -> dict[str, np.ndarray]:
    """The 15 fundamental fields. `mcap` is the daily market cap in dollars on the price grid;
    `close` is the split-adjusted close on the same grid."""
    arq = prepare_filings(sf1, "ARQ", ARQ_ITEMS, ["equity", "assets"])
    art = prepare_filings(sf1, "ART", ART_ITEMS, ["revenue"])
    # split-adjusted share count implied by market cap and the split-adjusted close
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = np.where((close > 0) & (mcap > 0), mcap / close, np.nan)
    col_of = {t: j for j, t in enumerate(tickers)}
    T = len(calendar)

    def shares_at(frame, date_col):
        idx = first_day_after(calendar, frame[date_col].to_numpy(dtype="datetime64[D]"))
        cols = frame["ticker"].map(col_of).to_numpy(dtype=float)
        ok = (idx < T) & np.isfinite(cols) & frame[date_col].notna().to_numpy()
        out = np.full(len(frame), np.nan)
        out[ok] = shares[idx[ok], cols[ok].astype(int)]
        return out
    now, before = shares_at(arq, "datekey"), shares_at(arq, "datekey_prior")
    arq["share_issuance"] = np.where(before > 0, now / before - 1.0, np.nan)

    q = expand(arq, ARQ_ITEMS + ["equity_prior", "assets_prior", "share_issuance"], calendar, tickers)
    t = expand(art, ART_ITEMS + ["revenue_prior"], calendar, tickers)
    mc = np.where(mcap > 0, mcap, np.nan)
    avg_eq = (q["equity"] + q["equity_prior"]) / 2.0
    f = {
        "earnings_yield": _ratio(t["netinc"], mc),
        "book_to_price": _ratio(q["equity"], mc),
        "fcf_yield": _ratio(t["fcf"], mc),
        "sales_to_price": _ratio(t["revenue"], mc),
        "gross_margin": _ratio(t["gp"], t["revenue"]),
        "ebit_to_assets": _ratio(t["ebit"], q["assets"]),
        "roe": _ratio(t["netinc"], avg_eq),
        "roic": _ratio(t["ebit"], q["debt"] + q["equity"]),
        "accruals": _ratio(t["netinc"] - t["ncfo"], q["assets"]),
        "fcf_to_assets": _ratio(t["fcf"], q["assets"]),
        "debt_to_equity": _ratio(q["debt"], q["equity"]),
        "revenue_growth": _ratio(t["revenue"], t["revenue_prior"]) - 1.0,
        "asset_growth": _ratio(q["assets"], q["assets_prior"]) - 1.0,
        "share_issuance": q["share_issuance"],
    }
    # a fundamental field needs a live filing: market cap alone must not keep it alive
    live = np.isfinite(q["assets"]) | np.isfinite(t["revenue"])
    with np.errstate(divide="ignore", invalid="ignore"):
        f["log_mcap"] = np.where(live & (mc > 0), np.log(mc), np.nan)
    return {k: np.where(np.isfinite(v), v, np.nan) for k, v in f.items()}


# ------------------------------------------------------------ reference data

def index_membership(sp500: pd.DataFrame, calendar: np.ndarray, tickers: list[str]) -> np.ndarray:
    """1.0 on days a ticker was an index member, else 0.0, from an add/remove history
    (columns: date, action in {added, removed}, ticker)."""
    T, N = len(calendar), len(tickers)
    out = np.zeros((T, N))
    col_of = {t: j for j, t in enumerate(tickers)}
    ev = sp500[sp500["action"].isin(["added", "removed"])].copy()
    ev["ticker"] = ev["ticker"].str.upper()
    ev["date"] = pd.to_datetime(ev["date"])
    for ticker, g in ev.sort_values("date").groupby("ticker", sort=False):
        j = col_of.get(ticker)
        if j is None:
            continue
        member, since = False, 0
        for date, action in zip(g["date"].to_numpy(dtype="datetime64[D]"), g["action"]):
            row = int(np.searchsorted(calendar, date, side="left"))   # visible the day it took effect
            if action == "added" and not member:
                member, since = True, row
            elif action == "removed":
                if member:
                    out[since:row, j] = 1.0
                elif not out[:row, j].any():
                    out[:row, j] = 1.0                                # member since before the history starts
                member = False
        if member:
            out[since:, j] = 1.0
    return out


def label_codes(table: pd.DataFrame, column: str, tickers: list[str], T: int):
    """Integer codes (1..K, alphabetical) for a per-ticker label. Returns (panel, {code: name})."""
    t = table.copy()
    t["ticker"] = t["ticker"].str.upper()
    t = t.dropna(subset=[column]).drop_duplicates("ticker", keep="last").set_index("ticker")
    label = t[column].astype(str).to_dict()
    names = sorted(set(label.values()))
    code = {n: i + 1 for i, n in enumerate(names)}
    row = np.array([code.get(label.get(tk), np.nan) for tk in tickers], dtype=float)
    return np.repeat(row[None, :], T, axis=0), {str(v): k for k, v in code.items()}


def earnings_days(events: pd.DataFrame, code: str, calendar: np.ndarray, tickers: list[str]) -> np.ndarray:
    """1.0 on the first trading day after an earnings-release event, else 0.0
    (columns: ticker, date, eventcodes as codes joined by '|')."""
    T, N = len(calendar), len(tickers)
    out = np.zeros((T, N))
    col_of = {t: j for j, t in enumerate(tickers)}
    e = events.copy()
    e["ticker"] = e["ticker"].str.upper()
    hit = e["eventcodes"].astype(str).str.split("|").apply(lambda xs: str(code) in xs)
    e = e[hit]
    rows = first_day_after(calendar, pd.to_datetime(e["date"]).to_numpy(dtype="datetime64[D]"))
    for r, tk in zip(rows, e["ticker"]):
        j = col_of.get(tk)
        if j is not None and r < T:
            out[r, j] = 1.0
    return out


def market_series(dates, values, calendar: np.ndarray, N: int, max_gap: int = 5) -> np.ndarray:
    """A daily series as a days x tickers panel: lagged one trading day, gaps of up to
    `max_gap` trading days forward-filled."""
    s = pd.Series(pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(dtype=float),
                  index=pd.to_datetime(list(dates)))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    on_cal = s.reindex(pd.DatetimeIndex(calendar)).ffill(limit=max_gap)
    lagged = on_cal.shift(1).to_numpy(dtype=float)
    return np.repeat(lagged[:, None], N, axis=1)


# -------------------------------------------------------------------- output

def write_fields(out_dir, calendar: np.ndarray, tickers: list[str], fields: dict[str, np.ndarray],
                 meta: dict[str, dict], labels: list[str], label_names: dict[str, dict]) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T, N = len(calendar), len(tickers)
    for name, a in fields.items():
        if a.shape != (T, N):
            raise ValueError(f"{name} has shape {a.shape}, expected {(T, N)}")
        a = np.where(np.isfinite(a), a, np.nan).astype(np.float32)
        np.save(out / f"{name}.npy", a)
    index = {"dates": [str(d) for d in calendar], "tickers": list(tickers), "labels": list(labels),
             "fields": {k: meta.get(k, {}) for k in fields}}
    for lab in labels:
        index[f"{lab}_names"] = label_names.get(lab, {})
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    return out


def coverage_by_year(field: np.ndarray, members: np.ndarray, calendar: np.ndarray) -> dict[int, float]:
    """Share of index-member days with a value, per calendar year."""
    years = calendar.astype("datetime64[Y]").astype(int) + 1970
    out = {}
    for y in np.unique(years):
        m = members[years == y] > 0.5
        if m.sum():
            out[int(y)] = float(np.isfinite(field[years == y])[m].mean())
    return out
