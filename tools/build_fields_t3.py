"""Add insider-transaction and institutional-holdings fields to an existing fields folder.

    python tools/build_fields_t3.py --base data/fields_r3k --out data/fields_r3k_v2 \\
        --insiders SHARADAR_SF2.csv --holdings SHARADAR_SF3A.csv [--cutoff YYYY-MM-DD]

The output folder holds symlinks to every field of --base plus the new fields, one index.json
and BUILD_REPORT_T3.md. The grid (days x tickers) is the base folder's grid.

Point-in-time rules
  insiders   A Form 4 line counts on the first trading day AFTER its filing date (the day it
             became public), never on the transaction date. Only open-market purchases (code P)
             and sales (code S) of non-derivative securities are used. Before the first filing
             date in the file every insider field is empty (NaN), not zero.
  holdings   A 13F quarter becomes visible on the first trading day after quarter end + 47
             calendar days (the filing deadline is 45 days) and expires 110 days later unless
             the next quarter has arrived. Ownership is the reported value of shares held over
             the market cap on the last trading day of that quarter, so splits cannot distort it.

--cutoff drops every source row dated after the cutoff; the report's hindsight check builds
twice (with and without) and requires identical values up to the cutoff.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kumori import fieldbuild as fb  # noqa: E402

HOLD_LAG_DAYS = 47
HOLD_LIFE_DAYS = 110
DOCS = {
    "insider_buy": "dollars of open-market insider purchases made public that day / market cap (0 on days with none); use ts_sum(insider_buy, N)",
    "insider_sell": "dollars of open-market insider sales made public that day / market cap (0 on days with none); use ts_sum(insider_sell, N)",
    "insider_buyers": "number of different insiders whose open-market purchases were made public that day (0 on days with none)",
    "insider_sellers": "number of different insiders whose open-market sales were made public that day (0 on days with none)",
    "inst_holders": "number of institutions holding the shares in the latest public 13F quarter (empty before Aug 2013)",
    "inst_own": "share of the company held by 13F institutions in the latest public quarter (empty before Aug 2013)",
    "inst_holders_chg": "change in the number of 13F holders versus the quarter before, as a fraction (empty before Nov 2013)",
    "inst_own_chg": "change in the share held by 13F institutions versus the quarter before (empty before Nov 2013)",
    "inst_put_call": "(13F holders of puts - holders of calls) / (holders of puts + calls + 1), latest public quarter",
}


def build_insiders(path, calendar, tickers, mcap, cutoff=None):
    cols = ["ticker", "filingdate", "ownername", "securityadcode", "transactioncode",
            "transactionshares", "transactionpricepershare"]
    want, parts = set(tickers), []
    # keep_default_na=False: the code "NA" (non-derivative, acquired) must not be read as missing
    for c in pd.read_csv(path, usecols=cols, chunksize=1_000_000, low_memory=False, keep_default_na=False):
        c = c[c["ticker"].isin(want) & c["transactioncode"].isin(["P", "S"]) & c["securityadcode"].isin(["NA", "ND"])]
        parts.append(c)
    s = pd.concat(parts, ignore_index=True)
    s["filingdate"] = pd.to_datetime(s["filingdate"])
    if cutoff is not None:
        s = s[s["filingdate"] <= pd.Timestamp(cutoff)]
    first = s["filingdate"].min()
    sh = pd.to_numeric(s["transactionshares"], errors="coerce").abs()
    px = pd.to_numeric(s["transactionpricepershare"], errors="coerce")
    s["value"] = (sh * px).where((px > 0) & (sh > 0))
    s = s.dropna(subset=["value"])
    T, N = len(calendar), len(tickers)
    col_of = {t: j for j, t in enumerate(tickers)}
    s["row"] = fb.first_day_after(calendar, s["filingdate"].to_numpy(dtype="datetime64[D]"))
    s["col"] = s["ticker"].map(col_of)
    s = s[s["row"] < T]
    out = {}
    start = int(fb.first_day_after(calendar, [np.datetime64(first, "D")])[0])
    for code, vname, nname in (("P", "insider_buy", "insider_buyers"), ("S", "insider_sell", "insider_sellers")):
        g = s[s["transactioncode"] == code]
        val = np.zeros((T, N)); cnt = np.zeros((T, N))
        a = g.groupby(["row", "col"])["value"].sum()
        val[a.index.get_level_values(0), a.index.get_level_values(1)] = a.to_numpy()
        b = g.groupby(["row", "col"])["ownername"].nunique()
        cnt[b.index.get_level_values(0), b.index.get_level_values(1)] = b.to_numpy()
        # market cap known the day before the filing became visible
        prev = np.vstack([np.full((1, N), np.nan), mcap[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(prev > 0, val / prev, np.nan)
        ratio = np.clip(ratio, 0.0, 0.10)                 # one day's filings above 10% of the company are data errors
        ratio = np.where(val == 0, 0.0, ratio)
        ratio[~np.isfinite(prev) & (val == 0)] = np.nan   # no market cap, no filing: unknown company-day
        cnt = np.where(np.isfinite(prev), cnt, np.nan)
        ratio[:start] = np.nan; cnt[:start] = np.nan
        out[vname], out[nname] = ratio, cnt
    return out, {"rows": int(len(s)), "first_filing": str(first.date()),
                 "purchases": int((s["transactioncode"] == "P").sum()), "sales": int((s["transactioncode"] == "S").sum())}


def build_holdings(path, calendar, tickers, mcap, cutoff=None):
    cols = ["date", "ticker", "shrholders", "cllholders", "putholders", "shrvalue"]
    h = pd.read_csv(path, usecols=cols)
    h = h[h["ticker"].isin(set(tickers))].copy()
    h["date"] = pd.to_datetime(h["date"])
    h["public"] = h["date"] + pd.Timedelta(days=HOLD_LAG_DAYS)
    if cutoff is not None:
        h = h[h["public"] <= pd.Timestamp(cutoff)]
    T, N = len(calendar), len(tickers)
    col_of = {t: j for j, t in enumerate(tickers)}
    h["col"] = h["ticker"].map(col_of)
    # market cap on the last trading day of the quarter (millions of dollars, like shrvalue)
    qrow = np.searchsorted(calendar, h["date"].to_numpy(dtype="datetime64[D]"), side="right") - 1
    mc = mcap[np.clip(qrow, 0, T - 1), h["col"].to_numpy()] / 1e6
    with np.errstate(divide="ignore", invalid="ignore"):
        own = np.where((mc > 0) & (qrow >= 0), h["shrvalue"].to_numpy(dtype=float) / mc, np.nan)
    h["inst_own"] = np.clip(own, 0.0, 1.5)
    h["inst_holders"] = h["shrholders"].astype(float)
    pc = h["putholders"].astype(float) - h["cllholders"].astype(float)
    h["inst_put_call"] = pc / (h["putholders"].astype(float) + h["cllholders"].astype(float) + 1.0)
    h = h.sort_values(["ticker", "date"]).reset_index(drop=True)
    prev = h.groupby("ticker")[["date", "inst_own", "inst_holders"]].shift(1)
    consecutive = (h["date"] - prev["date"]).dt.days.between(80, 100)     # the quarter before, not an older one
    h["inst_own_chg"] = np.where(consecutive, h["inst_own"] - prev["inst_own"], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        h["inst_holders_chg"] = np.where(consecutive & (prev["inst_holders"] > 0),
                                         h["inst_holders"] / prev["inst_holders"] - 1.0, np.nan)
    names = ["inst_holders", "inst_own", "inst_holders_chg", "inst_own_chg", "inst_put_call"]
    out = {k: np.full((T, N), np.nan) for k in names}
    for _, g in h.groupby("col", sort=False):
        j = int(g["col"].iloc[0])
        pub = g["public"].to_numpy(dtype="datetime64[D]")
        a = fb.first_day_after(calendar, pub)
        e = np.searchsorted(calendar, pub + np.timedelta64(HOLD_LIFE_DAYS, "D"), side="right")
        nxt = np.append(a[1:], T)
        for i in range(len(g)):
            lo, hi = a[i], min(nxt[i], e[i], T)
            if lo < hi:
                for k in names:
                    out[k][lo:hi, j] = g[k].iloc[i]
    return out, {"rows": int(len(h)), "first_quarter": str(h["date"].min().date()), "last_quarter": str(h["date"].max().date())}


def build(a, cutoff=None):
    base = Path(a.base)
    idx = json.loads((base / "index.json").read_text())
    calendar = np.asarray(idx["dates"], dtype="datetime64[D]")
    tickers = [str(t).upper() for t in idx["tickers"]]
    mcap = np.exp(np.load(base / "log_mcap.npy").astype(np.float64))      # dollars; NaN without a live filing
    f1, m1 = build_insiders(a.insiders, calendar, tickers, mcap, cutoff)
    f2, m2 = build_holdings(a.holdings, calendar, tickers, mcap, cutoff)
    return idx, calendar, tickers, {**f1, **f2}, {"insiders": m1, "holdings": m2}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--insiders", required=True)
    ap.add_argument("--holdings", required=True)
    ap.add_argument("--check-cutoff", default="2016-06-30")
    a = ap.parse_args()
    t0 = time.time()
    idx, calendar, tickers, fields, info = build(a)
    T, N = len(calendar), len(tickers)
    checks = []
    checks.append(("1 grid", all(v.shape == (T, N) for v in fields.values()), f"{len(fields)} new fields, {T} days x {N} tickers"))
    _, _, _, early, _ = build(a, cutoff=a.check_cutoff)
    rows = calendar <= np.datetime64(a.check_cutoff)
    diff = [k for k in fields if not np.array_equal(early[k][rows], fields[k][rows], equal_nan=True)]
    checks.append(("2 no hindsight", not diff, f"identical through {a.check_cutoff} when later source rows are removed" if not diff else f"differs: {diff}"))
    del early
    checks.append(("3 clean values", not any(np.isinf(v).any() for v in fields.values()), "no infinite values"))
    y = calendar.astype("datetime64[Y]").astype(int) + 1970
    close_ok = np.isfinite(np.load(Path(a.base) / "log_mcap.npy"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name in idx["fields"]:
        dst = out / f"{name}.npy"
        if not dst.exists():
            os.symlink((Path(a.base) / f"{name}.npy").resolve(), dst)
    for name, v in fields.items():
        np.save(out / f"{name}.npy", np.where(np.isfinite(v), v, np.nan).astype(np.float32))
        idx["fields"][name] = {"doc": DOCS[name], "source": DOCS[name], "kind": "reference", "built": time.strftime("%Y-%m-%d")}
    (out / "index.json").write_text(json.dumps(idx, indent=1), encoding="utf-8")
    years = list(range(2008, int(y.max()) + 1))
    lines = ["# Insider and holdings fields: build report", "",
             f"Built {time.strftime('%Y-%m-%d %H:%M')} in {time.time() - t0:.0f}s on the grid of `{a.base}` ({T} days x {N} tickers).", "",
             f"- Insider file: {info['insiders']['rows']} usable open-market lines ({info['insiders']['purchases']} purchases, "
             f"{info['insiders']['sales']} sales), first filing {info['insiders']['first_filing']}.",
             f"- Holdings file: {info['holdings']['rows']} ticker-quarters, {info['holdings']['first_quarter']} to {info['holdings']['last_quarter']}.",
             "", "## Checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {n} | {'pass' if ok else 'FAIL'} | {d} |" for n, ok, d in checks]
    lines += ["", "## Coverage: share of company-days (with a market cap) that have a value", "",
              "| Field | " + " | ".join(str(v) for v in years) + " |", "|---|" + "---|" * len(years)]
    for k, v in fields.items():
        lines.append(f"| {k} | " + " | ".join(f"{np.isfinite(v[y == yy])[close_ok[y == yy]].mean():.0%}" if close_ok[y == yy].any() else "-" for yy in years) + " |")
    lines += ["", "## Activity: company-days per year with a non-zero value", "",
              "| Field | " + " | ".join(str(v) for v in years) + " |", "|---|" + "---|" * len(years)]
    for k in ("insider_buy", "insider_sell"):
        lines.append(f"| {k} | " + " | ".join(str(int(np.nansum(fields[k][y == yy] > 0))) for yy in years) + " |")
    (out / "BUILD_REPORT_T3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for n, ok, d in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {n}: {d}")
    print(f"wrote {len(fields)} new fields to {out} in {time.time() - t0:.0f}s")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
