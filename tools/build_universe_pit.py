"""Build a point-in-time liquid US stock universe as LEAN daily zips from the Sharadar SEP file.

    python tools/build_universe_pit.py --sep SHARADAR_SEP.csv --tickers SHARADAR_TICKERS.csv \\
        --out data/prices_pit/equity/usa/daily --select 700 [--max-names 1500]

Why: the older price folders were picked once on 2007-2009 trading volume, so they hold no
company listed after 2009 and cannot be used fairly before 2007.

How the list is made (no hindsight in what a campaign may hold on a given day):
  * Candidates: US-listed domestic common stocks (NYSE, NASDAQ, NYSE American), dead or alive.
  * For every half-year from --first-year on, rank candidates by average daily dollar volume in
    that half-year (at least 60 trading days). A ticker is LOADED if it ranks inside --select
    in any half-year. Being loaded does not put a stock in a portfolio: the campaign's
    `universe.mode = "top_liquid"` re-picks the top_n most liquid names every day from trailing
    data only. --select must be comfortably above that top_n so the daily pick is never
    limited by what was loaded.
  * Tickers on the QuantConnect no-data list (--exclude) are left out.

Prices follow the existing folders: open/high/low scaled by closeadj/close, close = closeadj
(split- and dividend-adjusted), volume as given. Plain dollars (price_scale 1).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["ticker", "date", "open", "high", "low", "close", "volume", "closeadj"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sep", required=True)
    ap.add_argument("--tickers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--select", type=int, default=700)
    ap.add_argument("--max-names", type=int, default=1500, help="lower --select until the list fits (memory)")
    ap.add_argument("--first-year", type=int, default=2002)
    ap.add_argument("--date-min", default="2000-01-03")
    ap.add_argument("--exclude", help="JSON file with a 'bad' list of tickers QuantConnect has no data for")
    ap.add_argument("--spy", help="existing spy.zip to link as the benchmark")
    a = ap.parse_args()
    t0 = time.time()
    tk = pd.read_csv(a.tickers, low_memory=False)
    tk = tk[tk["table"].isin(["SEP", "SF1"])]
    ok = tk[tk["category"].astype(str).str.startswith("Domestic Common Stock")
            & tk["exchange"].isin(["NYSE", "NASDAQ", "NYSEMKT"])]
    cand = set(ok["ticker"].astype(str))
    bad = set(json.load(open(a.exclude))["bad"]) if a.exclude else set()
    cand -= bad
    print(f"candidates: {len(cand)} domestic common stocks ({len(bad)} on the no-data list removed)", flush=True)

    # pass 1: average dollar volume per ticker and half-year
    agg = {}
    for ch in pd.read_csv(a.sep, usecols=["ticker", "date", "close", "volume"], chunksize=3_000_000, dtype={"ticker": str}):
        ch = ch[ch["ticker"].isin(cand) & (ch["date"] >= f"{a.first_year}-01-01")].dropna()
        ch = ch[ch["volume"] > 0]
        half = ch["date"].str[:4] + np.where(ch["date"].str[5:7].astype(int) <= 6, "H1", "H2")
        g = (ch["close"] * ch["volume"]).groupby([ch["ticker"], half]).agg(["sum", "count"])
        for (t, h), (s, c) in zip(g.index, g.to_numpy()):
            x = agg.setdefault((t, h), [0.0, 0])
            x[0] += s; x[1] += c
    df = pd.DataFrame([(t, h, s / c, c) for (t, h), (s, c) in agg.items()], columns=["ticker", "half", "adv", "days"])
    df = df[df["days"] >= 60]
    df["rank"] = df.groupby("half")["adv"].rank(ascending=False, method="first")
    best = df.groupby("ticker")["rank"].min()
    sel_n = a.select
    while (best <= sel_n).sum() > a.max_names and sel_n > 100:
        sel_n -= 10
    chosen = sorted(best[best <= sel_n].index)
    halves = sorted(df["half"].unique())
    print(f"pass 1 done in {time.time() - t0:.0f}s: {len(halves)} half-years ({halves[0]}..{halves[-1]}); "
          f"top {sel_n} per half-year gives {len(chosen)} names (asked for top {a.select})", flush=True)

    # pass 2: prices of the chosen names
    want, parts = set(chosen), []
    for ch in pd.read_csv(a.sep, usecols=COLS, chunksize=3_000_000, dtype={"ticker": str}):
        ch = ch[ch["ticker"].isin(want) & (ch["date"] >= a.date_min)].dropna(subset=["close", "closeadj", "volume"])
        parts.append(ch[ch["volume"] > 0])
    px = pd.concat(parts, ignore_index=True); del parts
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for t, g in px.groupby("ticker", sort=True):
        g = g.sort_values("date").drop_duplicates("date")
        fac = g["closeadj"] / g["close"]
        body = pd.DataFrame({"d": g["date"].str.replace("-", "") + " 00:00", "o": g["open"] * fac, "h": g["high"] * fac,
                             "l": g["low"] * fac, "c": g["closeadj"], "v": g["volume"].round().astype("int64")})
        body = body[np.isfinite(body[["o", "h", "l", "c"]]).all(axis=1) & (body["c"] > 0)]
        if len(body) < 60:
            continue
        buf = io.StringIO(); body.to_csv(buf, header=False, index=False, float_format="%.10g")
        name = t.lower()
        with zipfile.ZipFile(out / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"{name}.csv", buf.getvalue())
        manifest.append((t, len(body), g["date"].iloc[0], g["date"].iloc[-1], float(best[t])))
    if a.spy and not (out / "spy.zip").exists():
        os.symlink(Path(a.spy).resolve(), out / "spy.zip")
    root = out.parents[2]
    pd.DataFrame(manifest, columns=["ticker", "rows", "first", "last", "best_half_year_rank"]).to_csv(root / "universe_manifest.csv", index=False)
    m = pd.DataFrame(manifest, columns=["ticker", "rows", "first", "last", "rank"])
    lines = ["# Point-in-time universe build", "",
             f"Built {time.strftime('%Y-%m-%d %H:%M')} in {time.time() - t0:.0f}s. {len(m)} names: every domestic common stock that ranked in the "
             f"top {sel_n} by average dollar volume in at least one half-year, {halves[0]} to {halves[-1]}.", "",
             "| Year | names with prices at the start of the year | first listed that year or later (cumulative) |", "|---|---|---|"]
    for y in range(a.first_year + 1, int(m["last"].max()[:4]) + 1):
        d = f"{y}-01-01"
        lines.append(f"| {y} | {int(((m['first'] <= d) & (m['last'] >= d)).sum())} | {int((m['first'] >= '2010-01-01').sum()) if y == 2010 else int(((m['first'] >= '2010-01-01') & (m['first'] <= d)).sum())} |")
    (root / "UNIVERSE_REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[2:]), flush=True)
    print(f"wrote {len(m)} zips to {out} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
