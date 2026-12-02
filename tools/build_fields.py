"""Build the extra point-in-time data fields into data/fields/ (see docs/DATA_BUILD_INSTRUCTIONS.md).

    python tools/build_fields.py --prices /path/to/data/equity/usa/daily \\
        --sf1 SHARADAR_SF1.csv --daily SHARADAR_DAILY.csv --tickers SHARADAR_TICKERS.csv \\
        --sp500 SHARADAR_SP500.csv --events SHARADAR_EVENTS.csv --fred-dir fred/ --out data/fields

It writes one <field>.npy per field, index.json and BUILD_REPORT.md, and runs the checks from
the work order on what it wrote.

NOT YET RUN ON THE REAL FILES. The column names below are Sharadar's as remembered, not as
verified. If a column is missing the script stops and names it: fix COLUMNS, say so in the
report, and run again. The point-in-time logic itself is in kumori/fieldbuild.py and is
tested on made-up filings in tests/test_fieldbuild.py.

The three breadth fields (breadth_200d, breadth_up, dispersion) are not written here: the
engine computes them from prices, so they stay consistent when it shuffles days.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kumori import fieldbuild as fb  # noqa: E402
from kumori.data import _load_lean_zip  # noqa: E402

COLUMNS = {
    "sf1": ["ticker", "dimension", "calendardate", "datekey", "reportperiod"] + fb.ARQ_ITEMS + fb.ART_ITEMS,
    "daily": ["ticker", "date", "marketcap"],          # marketcap is in millions of dollars
    "tickers": ["ticker", "sector", "industry"],
    "sp500": ["date", "action", "ticker"],
    "events": ["ticker", "date", "eventcodes"],
}
FRED = {"vix": "VIXCLS", "curve_10y2y": "T10Y2Y", "curve_10y3m": "T10Y3M", "credit_baa10y": "BAA10Y"}
SOURCES = {
    "earnings_yield": "SF1 ART netinc / market cap", "book_to_price": "SF1 ARQ equity / market cap",
    "fcf_yield": "SF1 ART fcf / market cap", "sales_to_price": "SF1 ART revenue / market cap",
    "gross_margin": "SF1 ART gp / revenue", "ebit_to_assets": "SF1 ART ebit / ARQ assets",
    "roe": "SF1 ART netinc / average ARQ equity now and a year ago", "roic": "SF1 ART ebit / (ARQ debt + equity)",
    "accruals": "(SF1 ART netinc - ncfo) / ARQ assets", "fcf_to_assets": "SF1 ART fcf / ARQ assets",
    "debt_to_equity": "SF1 ARQ debt / equity", "revenue_growth": "SF1 ART revenue vs a year ago",
    "asset_growth": "SF1 ARQ assets vs a year ago", "share_issuance": "split-adjusted shares vs a year ago",
    "log_mcap": "log of market cap", "in_sp500": "1 on days the stock was an S&P 500 member",
    "sector": "sector label (today's classification)", "industry": "industry label (today's classification)",
    "earnings_day": "1 on the first trading day after an earnings release",
    "vix": "VIX, lagged one day (same for every stock)", "curve_10y2y": "10y minus 2y Treasury yield, lagged one day",
    "curve_10y3m": "10y minus 3m Treasury yield, lagged one day", "credit_baa10y": "Baa minus 10y Treasury, lagged one day",
}


def read_filtered(path, cols, tickers, where=None, chunk=500_000) -> pd.DataFrame:
    head = pd.read_csv(path, nrows=0).columns
    missing = [c for c in cols if c not in head]
    if missing:
        sys.exit(f"{path}: column(s) not found: {missing}. Columns present: {list(head)[:40]} ... "
                 f"Fix COLUMNS in tools/build_fields.py and note it in the report.")
    parts = []
    want = set(tickers)
    for part in pd.read_csv(path, usecols=cols, chunksize=chunk, low_memory=False):
        part = part[part["ticker"].astype(str).str.upper().isin(want)]
        if where is not None:
            part = part[where(part)]
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def run_checks(fields, sf1, mcap, close, calendar, tickers, splits) -> list[tuple[str, bool, str]]:
    res = []
    T, N = len(calendar), len(tickers)
    res.append(("1 grid", all(a.shape == (T, N) for a in fields.values()), f"{len(fields)} fields, {T} days x {N} tickers"))

    # 2 filing visibility, on a raw item straight from the filings
    art = fb.prepare_filings(sf1, "ART", ["revenue"], [])
    raw = fb.expand(art, ["revenue"], calendar, tickers)["revenue"]
    col_of = {t: j for j, t in enumerate(tickers)}
    rng = np.random.default_rng(0)
    pick = art.dropna(subset=["revenue"]).sample(min(200, len(art)), random_state=0) if len(art) else art
    bad = seen = 0
    for tk, dk, v in zip(pick["ticker"], pick["datekey"].to_numpy(dtype="datetime64[D]"), pick["revenue"]):
        j = col_of.get(tk)
        r = int(fb.first_day_after(calendar, [dk])[0])
        if j is None or r >= T or r == 0:
            continue
        seen += 1
        before, after = raw[r - 1, j], raw[r, j]
        bad += (not np.isclose(after, v, equal_nan=False)) or (np.isclose(before, v) and not np.isclose(raw[max(r - 2, 0), j], v))
    res.append(("2 filing visibility", bad == 0 and seen > 0, f"{seen} filings sampled, {bad} wrong"))

    # 3 no hindsight
    cutoff = np.datetime64("2015-06-30")
    if calendar[0] < cutoff < calendar[-1]:
        early = sf1[pd.to_datetime(sf1["datekey"]) <= pd.Timestamp(str(cutoff))]
        again = fb.build_fundamentals(early, mcap, close, calendar, tickers)
        rows = calendar <= cutoff
        diff = [k for k in fb.FUNDAMENTALS if not np.array_equal(again[k][rows], fields[k][rows], equal_nan=True)]
        res.append(("3 no hindsight", not diff, "identical through 2015-06-30" if not diff else f"differs: {diff}"))

    # 4 restated rows are refused
    try:
        fb.check_dimensions(pd.DataFrame({"dimension": ["ARQ", "MRQ"]}))
        res.append(("4 restated rows refused", False, "MRQ was accepted"))
    except fb.RestatedDataError:
        res.append(("4 restated rows refused", True, "MRQ raises an error"))

    # 5 split continuity and 6 market cap follows price
    with np.errstate(divide="ignore", invalid="ignore"):
        mret = mcap[1:] / mcap[:-1] - 1
        pret = close[1:] / close[:-1] - 1
        gap = np.abs(mret - pret)
    notes, ok5 = [], True
    for tk, day in splits:
        j = col_of.get(tk)
        r = int(np.searchsorted(calendar, np.datetime64(day)))
        if j is None or r == 0 or r >= T or not np.isfinite(gap[r - 1, j]):
            notes.append(f"{tk} {day}: no data")
            continue
        ok5 &= gap[r - 1, j] < 0.02
        notes.append(f"{tk} {day}: cap moved {mret[r - 1, j]:+.2%}, price {pret[r - 1, j]:+.2%}")
    res.append(("5 split continuity", ok5, "; ".join(notes)))
    finite = gap[np.isfinite(gap)]
    share = float((finite < 0.005).mean()) if len(finite) else 0.0
    res.append(("6 market cap follows price", share > 0.97, f"{share:.1%} of days within 0.5% of the price move "
                f"(days with a new share count are expected to differ)"))

    # 7 expiry
    arq = fb.prepare_filings(sf1, "ARQ", ["assets"], [])
    last = arq.groupby("ticker")["datekey"].max()
    stale = 0
    for tk, dk in last.items():
        j = col_of.get(tk)
        if j is None:
            continue
        r = int(np.searchsorted(calendar, np.datetime64(dk, "D") + np.timedelta64(fb.EXPIRY_DAYS + 1, "D")))
        if r < T:
            stale += int(np.isfinite(fields["asset_growth"][r:, j]).any() or np.isfinite(fields["debt_to_equity"][r:, j]).any())
    res.append(("7 expiry", stale == 0, f"{stale} tickers still have values over {fb.EXPIRY_DAYS} days after their last filing"))

    # 9 clean values
    clean = not any(np.isinf(a).any() for a in fields.values())
    flags = all(set(np.unique(fields[k][np.isfinite(fields[k])])) <= {0.0, 1.0} for k in ("in_sp500", "earnings_day") if k in fields)
    count = ""
    members_ok = True
    if "in_sp500" in fields:
        n = fields["in_sp500"][calendar >= np.datetime64("2010-01-01")].sum(axis=1)
        members_ok = bool(len(n) == 0 or (n.min() >= 450 and n.max() <= 520))
        count = f"; members per day {int(n.min()) if len(n) else 0} to {int(n.max()) if len(n) else 0}"
    res.append(("9 clean values", clean and flags and members_ok, f"no inf: {clean}; 0/1 flags: {flags}{count}"))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prices", required=True, help="LEAN daily zip folder (defines the grid)")
    ap.add_argument("--benchmark", default="SPY")
    ap.add_argument("--price-scale", type=float, default=10000.0)
    ap.add_argument("--sf1", required=True)
    ap.add_argument("--daily", required=True)
    ap.add_argument("--tickers")
    ap.add_argument("--sp500")
    ap.add_argument("--events")
    ap.add_argument("--earnings-code", default="22", help="event code of an earnings release (8-K item 2.02): VERIFY")
    ap.add_argument("--fred-dir", help="folder of FRED CSVs named <SERIES>.csv with a date column and a value column")
    ap.add_argument("--mcap-scale", type=float, default=1e6, help="multiply DAILY marketcap by this to get dollars")
    ap.add_argument("--out", default=str(ROOT / "data" / "fields"))
    ap.add_argument("--split", action="append", default=["AAPL:2014-06-09", "AAPL:2020-08-31"],
                    help="TICKER:YYYY-MM-DD split dates to check (repeatable)")
    a = ap.parse_args()
    t0 = time.time()
    calendar, tickers, arr, _ = _load_lean_zip(Path(a.prices), a.benchmark, a.price_scale)
    close = arr["close"]
    T, N = close.shape
    print(f"grid: {T} days x {N} tickers, {calendar[0]} .. {calendar[-1]}")

    sf1 = read_filtered(a.sf1, COLUMNS["sf1"], tickers, lambda d: d["dimension"].isin(["ARQ", "ART"]))
    fb.check_dimensions(sf1)
    daily = read_filtered(a.daily, COLUMNS["daily"], tickers)
    mcap = fb.daily_panel(daily, "marketcap", calendar, tickers) * a.mcap_scale
    fields = fb.build_fundamentals(sf1, mcap, close, calendar, tickers)
    labels, label_names, notes = [], {}, []
    no_match = sorted(set(tickers) - set(sf1["ticker"].str.upper()))
    notes.append(f"{len(no_match)} tickers have no SF1 rows: {', '.join(no_match[:60])}")

    if a.sp500:
        sp = pd.read_csv(a.sp500, usecols=COLUMNS["sp500"])
        fields["in_sp500"] = fb.index_membership(sp, calendar, tickers)
    if a.tickers:
        tk = pd.read_csv(a.tickers, low_memory=False)
        tk = tk[tk["table"] == "SF1"] if "table" in tk.columns else tk
        for lab in ("sector", "industry"):
            fields[lab], label_names[lab] = fb.label_codes(tk, lab, tickers, T)
            labels.append(lab)
        notes.append("sector and industry are today's classification, not history")
    if a.events:
        ev = read_filtered(a.events, COLUMNS["events"], tickers)
        fields["earnings_day"] = fb.earnings_days(ev, a.earnings_code, calendar, tickers)
        per_year = fields["earnings_day"].sum() / max(N * T / 252, 1)
        notes.append(f"earnings_day uses event code {a.earnings_code}: {per_year:.1f} events per ticker-year "
                     f"(about 4 is expected; if not, the code is wrong)")
    if a.fred_dir:
        for name, series in FRED.items():
            f = Path(a.fred_dir) / f"{series}.csv"
            if not f.exists():
                notes.append(f"{name}: {f} not found, skipped")
                continue
            d = pd.read_csv(f)
            panel = fb.market_series(d.iloc[:, 0], d.iloc[:, 1], calendar, N)
            first = calendar[np.isfinite(panel[:, 0])][0] if np.isfinite(panel[:, 0]).any() else None
            if name == "credit_baa10y" and (first is None or first > np.datetime64("2006-12-31")):
                notes.append(f"credit_baa10y: daily history starts {first}, not included")
                continue
            fields[name] = panel

    meta = {k: {"doc": SOURCES.get(k, ""), "source": SOURCES.get(k, ""),
                "kind": "fundamental" if k in fb.FUNDAMENTALS else "label" if k in labels else "reference",
                "built": time.strftime("%Y-%m-%d")} for k in fields}
    out = fb.write_fields(a.out, calendar, tickers, fields, meta, labels, label_names)

    splits = [tuple(s.split(":")) for s in a.split]
    checks = run_checks(fields, sf1, mcap, close, calendar, tickers, splits)
    lines = ["# Field build report", "", f"Built {time.strftime('%Y-%m-%d %H:%M')} in {time.time() - t0:.0f}s. "
             f"Grid {T} days x {N} tickers, {calendar[0]} to {calendar[-1]}. {len(fields)} fields.", "",
             "## Checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {n} | {'pass' if ok else 'FAIL'} | {d} |" for n, ok, d in checks]
    lines += ["", "Check 8 (spot checks against company filings) is manual. Apple's trailing revenue visible in "
              "January 2020 should be about 260 billion dollars.", "", "## Decisions and notes", ""]
    lines += [f"- Market cap: Sharadar DAILY `marketcap` x {a.mcap_scale:g}."] + [f"- {n}" for n in notes]
    if "in_sp500" in fields:
        years = [y for y in range(2010, int(str(calendar[-1])[:4]) + 1)]
        lines += ["", "## Coverage: share of S&P 500 member-days with a value", "",
                  "| Field | " + " | ".join(str(y) for y in years) + " | Flag |", "|---|" + "---|" * (len(years) + 1)]
        for k in fields:
            if k in ("in_sp500",):
                continue
            cov = fb.coverage_by_year(fields[k], fields["in_sp500"], calendar)
            low = [y for y in years if y >= 2012 and cov.get(y, 0.0) < 0.80]
            lines.append(f"| {k} | " + " | ".join(f"{cov.get(y, 0.0):.0%}" for y in years)
                         + f" | {'UNDER 80%: ' + ', '.join(map(str, low)) if low else ''} |")
    (out / "BUILD_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for n, ok, d in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {n}: {d}")
    print(f"wrote {len(fields)} fields and BUILD_REPORT.md to {out}")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
