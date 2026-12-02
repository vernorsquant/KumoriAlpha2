# Work order: build the extra data fields for KumoriAlpha v2

You are building the non-price data for the v2 research pipeline. The v2 engine is being
built separately and will read what you produce. Your job ends at a folder of aligned,
point-in-time data tables plus a report. Do not build or change any backtest code.

## Starting point: a builder already exists, untested on the real files

`tools/build_fields.py` and `kumori/fieldbuild.py` were written on a computer that has none of
the source files. They implement the rules below and pass `tests/test_fieldbuild.py` on made-up
filings. Treat them as a first draft to run and correct, not as verified:

- The Sharadar column names (`COLUMNS` at the top of the script) are from memory. If one is
  missing the script stops and names it. Fix it there and say so in the report.
- Market cap is taken from Sharadar DAILY `marketcap` times 1e6. Confirm the unit and that
  checks 5 and 6 pass on real splits.
- `share_issuance` uses the share count implied by market cap and the split-adjusted close.
- The earnings-release event code defaults to 22 (`--earnings-code`). Check it against the
  event-code list; the report prints events per ticker-year (about 4 is right).
- `breadth_200d`, `breadth_up` and `dispersion` are computed by the engine from prices and are
  not written to `data/fields/`.
- `index.json` also carries `"labels": ["sector", "industry"]` and a `"doc"` line per field,
  which the engine shows to the formula-writing agents.
- The script writes `BUILD_REPORT.md` with checks 1-7 and 9 and the coverage table. Check 8
  (spot checks against filings) is still by hand.

Run it as described at the top of the script, then work through this document against its
output.

## Ground rules

1. **Point-in-time only.** A value on day `t` may use only information that was public by the
   close of day `t`. Every rule below exists to enforce this. When in doubt, lag more.
2. **Same grid as the price data.** Every table uses exactly the tickers and trading days of
   the existing LEAN daily zips (`data/equity/usa/daily/*.zip`, 817 tickers, 2006-06-01 to
   2026-08-14; SPY's dates are the calendar). No extra or missing rows or columns.
3. **Do not evaluate anything on 2020 or later.** Build the data through the last date, but do
   not run backtests, rank strategies or look at how any field predicts returns after
   2019-12-31. That window is reserved.
4. **Leave the running system alone.** Do not edit or restart the v1 loop, its scripts or its
   data. Do not overwrite `fund_panel_sp.pkl` or `fund_panel_sp_portable.pkl`. Write only to a
   new folder: `KumoriAlpha2/data/fields/`.
5. **One reproducible script.** Everything is produced by `KumoriAlpha2/tools/build_fields.py`,
   runnable again from scratch with one command.
6. **Deliver every ticker; do not filter the universe.** Which stocks a campaign may hold
   (index members only, a liquidity floor, the most liquid N) is set later in the spec sheet.
   Your tables cover all 817 tickers on every day, and `in_sp500` is one of the fields.
7. **Ask before deciding.** If a choice here affects what a strategy could hold or how it is
   weighted, it is not yours to make. Put the question in the report and stop on that item.

## What to deliver

```
data/fields/
  index.json        dates, tickers, and one entry per field (see below)
  <field>.npy       float32, shape (days, tickers), NaN = not available
  BUILD_REPORT.md   coverage, test results, anything you dropped and why
```

`index.json`:

```json
{
  "dates": ["2006-06-01", "..."],
  "tickers": ["A", "AAPL", "..."],
  "sector_names": {"1": "Technology", "...": "..."},
  "industry_names": {"1": "Software - Application", "...": "..."},
  "fields": {
    "earnings_yield": {"kind": "fundamental", "source": "SF1 ART netinc / market cap",
                       "lag": "next trading day after datekey", "built": "2026-12-02"}
  }
}
```

Tickers are upper case and in the same order as the sorted zip names (SPY excluded). No `inf`
values anywhere: replace them with NaN.

## Fundamentals (Sharadar SF1)

**Source rows.** Use only the as-reported dimensions: `ARQ` for balance-sheet items, `ART`
(trailing twelve months) for income and cash-flow items. Never load `MRQ`, `MRY` or `MRT`:
they contain restatements.

**Visibility.** A filing becomes visible on the **first trading day after its `datekey`**.
This replaces the 90-day lag in the existing panel, so the 7 existing fields must be rebuilt,
not copied. If two filings share a `datekey`, the one with the later `reportperiod` wins.

**Expiry.** Hold a value until the next filing becomes visible, but for at most 200 calendar
days. After that it is NaN until a new filing arrives.

**Growth is year over year.** Compare with the filing for the same quarter one year earlier
(or ART with ART from four quarters back), never with the prior quarter. Quarter-on-quarter
changes are mostly seasonality. The existing `f_assetgrowth`, `f_revgrowth` and `f_issuance`
use the prior quarter and must be redefined.

**Market cap.** Must be both point-in-time and on the same split basis as the zip closes
(which are split-adjusted). Close times a raw reported share count can be wrong by the split
factor. Use whichever construction passes both tests in the Tests section, and say in the
report which one you used. Sharadar's `daily.csv` `marketcap` is the first thing to try.

**Do not use** the ready-made ratio columns (`pe`, `pb`, `ps`, `evebitda`, ...) from SF1 or
`daily.csv`. Compute ratios from the raw items and the market cap above.

| Field | Definition | NaN when |
|---|---|---|
| `earnings_yield` | ART `netinc` / market cap | |
| `book_to_price` | ARQ `equity` / market cap | |
| `fcf_yield` | ART `fcf` / market cap | |
| `sales_to_price` | ART `revenue` / market cap | |
| `gross_margin` | ART `gp` / ART `revenue` | revenue <= 0 |
| `ebit_to_assets` | ART `ebit` / ARQ `assets` | assets <= 0 |
| `roe` | ART `netinc` / average of ARQ `equity` now and four quarters ago | average <= 0 |
| `roic` | ART `ebit` / (ARQ `debt` + ARQ `equity`) | denominator <= 0 |
| `accruals` | (ART `netinc` - ART `ncfo`) / ARQ `assets` | assets <= 0 |
| `fcf_to_assets` | ART `fcf` / ARQ `assets` | assets <= 0 |
| `debt_to_equity` | ARQ `debt` / ARQ `equity` | equity <= 0 |
| `revenue_growth` | ART `revenue` / ART `revenue` four quarters ago - 1 | prior <= 0 |
| `asset_growth` | ARQ `assets` / ARQ `assets` four quarters ago - 1 | prior <= 0 |
| `share_issuance` | split-adjusted shares / split-adjusted shares four quarters ago - 1 | prior <= 0 |
| `log_mcap` | natural log of market cap | |

Keep negative values where they are meaningful (negative earnings yield, negative book value).
Do not winsorize, rank or standardize: the engine has operators for that.

## Reference data

| Field | Source | Rule |
|---|---|---|
| `in_sp500` | `sp500.csv` add and remove history | 1.0 on days the ticker was a member, else 0.0. A change is visible on the trading day it took effect. |
| `sector` | `tickers.csv` | Integer code per ticker, same on every day. Names go in `index.json`. This is today's classification, not history: say so in the report. |
| `industry` | `tickers.csv` | Same as sector. |
| `earnings_day` | `events.csv`, the earnings-release event (8-K item 2.02; check the event-code list, do not assume the number) | 1.0 on the first trading day **after** the event date, else 0.0. |

## Market-state fields

One value per day, repeated across every ticker.

| Field | Source | Rule |
|---|---|---|
| `vix` | FRED `VIXCLS` | lag one trading day |
| `curve_10y2y` | FRED `T10Y2Y` | lag one trading day |
| `curve_10y3m` | FRED `T10Y3M` | lag one trading day |
| `credit_baa10y` | FRED `BAA10Y` | lag one trading day. Include only if daily history covers 2006 onward. |
| `breadth_200d` | our zips | share of tickers with close above their own 200-day average. No lag. |
| `breadth_up` | our zips | share of tickers with a positive close-to-close return that day. No lag. |
| `dispersion` | our zips | standard deviation of that day's returns across tickers. No lag. |

For the FRED series, forward-fill gaps of up to 5 trading days (holidays), leave longer gaps
NaN. For the three breadth fields, count only tickers with a price on that day. Skip
`BAMLH0A0HYM2`: its free history starts in 2023.

## Not in scope

Analyst estimates, insider and 13F data, `metrics.csv`, and anything dated after 2026-08-14.

## Tests that must pass

Put these in `tools/test_fields.py` and paste the output into the report.

1. **Grid.** `dates` and `tickers` in `index.json` equal the zip calendar and ticker list, and
   every `.npy` has that shape.
2. **Filing visibility.** For 200 randomly chosen filings: the value on `datekey` and every
   earlier day does not reflect the filing; the value on the next trading day does.
3. **No hindsight.** Rebuild with every SF1 row whose `datekey` is after 2015-06-30 deleted.
   Every fundamental field must be identical up to and including 2015-06-30.
4. **No restated data.** The build fails loudly if a row with dimension `MRQ`, `MRY` or `MRT`
   reaches any calculation.
5. **Split continuity.** On AAPL's split dates (2014-06-09 and 2020-08-31) and three other
   splits you pick, market cap moves by less than the day's price change plus 2%, and
   `share_issuance` shows no jump.
6. **Market cap is point-in-time.** On days with no newly visible filing, market cap changes
   by exactly the close-to-close return.
7. **Expiry.** A ticker whose last filing is over 200 days old is NaN in every fundamental
   field.
8. **Spot checks.** Three hand-checked values against the company's own filings, for example
   Apple's trailing-twelve-month revenue visible in January 2020 (about 260 billion dollars).
9. **Clean values.** No `inf`. `in_sp500`, `earnings_day` take only 0 and 1. Between 450 and
   520 tickers have `in_sp500` = 1 on any day from 2010 on.

## Report back

`BUILD_REPORT.md` must contain:

- **Coverage table:** for each field and each year 2010-2026, the share of that year's S&P 500
  members with a value. Flag any field under 80% in any year from 2012 on.
- **Test results:** each test above, pass or fail, with the numbers.
- **Decisions:** how market cap was built, which event code marks earnings, the tickers with
  no fundamentals match, and anything you dropped or could not build.
- **Open questions** you want answered before the fields are used.

If a rule here turns out to be wrong for this data, do not work around it silently. Say what
you found and what you did instead.
