"""Download play data from Yahoo Finance into sample_data/.

100 large-cap US stocks plus SPY, daily bars 2010-2025, one CSV per field
(dates x tickers). Prices are split- and dividend-adjusted (auto_adjust).

PLAY DATA ONLY: the ticker list is today's survivors, so results on it are
biased upward and must not be used to judge strategies.

Run: .venv/Scripts/python tools/download_sample.py
"""
from pathlib import Path

import yfinance as yf

TICKERS = """AAPL MSFT AMZN GOOGL JPM JNJ XOM PG V UNH HD MA BAC DIS VZ T PFE KO MRK PEP
WMT CVX CSCO INTC ORCL ABT MCD NKE MDT HON UNP IBM AMGN TXN QCOM COST LLY BMY UPS LOW
CAT GS MS AXP BA MMM GE SBUX CVS TMO DHR GILD ADBE CRM NFLX NVDA AVGO ACN LMT RTX
BLK C WFC USB PNC SCHW CB MMC SPGI ICE CL KMB GIS MO PM MDLZ TGT TJX BKNG F
GM DE EMR ITW ETN FDX NSC CSX DUK SO NEE D AEP EXC COP SLB EOG OXY PSX VLO""".split()
BENCH = "SPY"
START, END = "2010-01-01", "2026-01-01"
OUT = Path(__file__).resolve().parents[1] / "sample_data"


def main():
    OUT.mkdir(exist_ok=True)
    df = yf.download(TICKERS + [BENCH], start=START, end=END, auto_adjust=True,
                     progress=False, threads=True)
    kept = None
    for field in ("Open", "High", "Low", "Close", "Volume"):
        x = df[field].sort_index()
        if kept is None:
            # keep tickers with a nearly complete history
            kept = [c for c in x.columns if x[c].notna().mean() > 0.99]
        x = x[kept].ffill()
        x.index.name = "date"
        x.to_csv(OUT / f"{field.lower()}.csv", float_format="%.6g")
    missing = sorted(set(TICKERS + [BENCH]) - set(kept))
    print(f"saved {len(x)} days x {len(kept)} tickers to {OUT}")
    print(f"range {x.index[0].date()} .. {x.index[-1].date()}; dropped: {missing or 'none'}")


if __name__ == "__main__":
    main()
