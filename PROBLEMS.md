# Known problems

Last updated 2026-12-03. This is the working list of what is wrong or unproven in KumoriAlpha v2.
Each item says what the problem is, what was measured, and where it stands. Numbers are from the
campaign stores and logs on the research computer; nothing here is estimated unless it says so.

Status words: **open** (not solved), **fixed** (changed and checked), **watch** (being measured),
**accepted** (known limit we work with).

## A. Results

### A1. No strategy has reached QuantConnect — open
`kappa-ford` ran 31 rounds and tested 3,038 formulas. 59 passed the pool rule. Three blends of the
pool (43, 50 and 54 members) cleared the 1.2 bar on 2010-2019 and then scored -0.62, -0.63 and
-0.62 on the held-back 2020-2022 window, where the bar is 0.8. Nothing was sent to the cloud.

By year for the 54-member blend: 2020 -1.57 (6% of members made money), 2021 +0.43, 2022 -0.76.
It lost in the first half of 2020 and the first half of 2022 as well as in the rebound, so the
formulas stopped working in every kind of market after 2019.

### A2. How a formula did in the mining window says nothing about the next three years — open
Across the 54 members, the correlation between the 2010-2019 Sharpe and the 2020-2022 Sharpe is
0.04. Only 24% of members were positive in 2020-2022. Picking formulas by mining-window Sharpe
alone is close to picking at random. The longer mining window in `namazu-drill` (2005-2019, with
the 2008 crash inside it) is the current attempt to do better; whether it works is not known yet.

### A3. The old pool was one bet — open (changed in the new campaign)
In `kappa-ford` the largest common component carried 35% of the pool's variance, and every theme
(low beta, quality, low share issuance, intraday against overnight drift, market-state conditions)
correlated 0.74 to 0.93 with the blend. Adding members did not change the 2020-2022 result.
`namazu-drill` forces every book to be market- and sector-neutral. A stricter version that also
removed volatility, size and profitability left 8 of 62 earlier pool formulas standing, with a
blend of 0.99 against the 1.2 bar, so it was not used.

### A4. Insider and 13F data did not help — open
38 hand-written formulas on the new insider and institutional-holdings fields, tested on
2010-2019 with factor-neutral books: median Sharpe -0.23, none passed the pool rule. "Avoid
stocks insiders are selling" was consistently negative (-0.4 to -0.7). The 13F data only starts
in mid-2013. The fields are built (`tools/build_fields_t3.py`) but the current campaign does not
use them.

### A5. Passing strategies are not corrected for the number of formulas tried — accepted
The deflated-Sharpe gate has been off since 2026-12-02 (user decision; it is still computed and
shown). A new campaign also starts its trial count at zero although the agents and the seed
formulas come from earlier campaigns. The guards that remain are the shuffle test, the stability
rule, the held-back 2020-2022 window and the cloud test.

## B. Simulator

### B1. Positions in delisted stocks were never closed — fixed 2026-12-03
When a stock stopped trading (acquired, delisted), the simulator kept the position at its last
price for the rest of the run. It earned nothing and still counted toward the book's size. On a
2005-2019 run, dead positions were 26% of the book by 2010, 44% by 2015 and 57% by the end of
2019, so later years ran with less than half the intended live book.

Fix: a position with no price for 5 trading days in a row is closed at its last price
(`DELIST_DAYS` in `kumori/simulate.py`, test `test_delisted_position_is_closed`). After the fix
dead positions are 0-1% of the book.

What this means for older results: every v2 campaign before this date (`tanuki-tightrope`,
`kitsune-swarm`, `tengu-chorus`, `kappa-ford`) was simulated with the bug. Their mining-window
numbers are understated in later years by an amount that was not re-measured. The 2020-2022
failures in A1 start from an empty book and run three years, so the effect there is smaller; they
were not re-run either. `namazu-drill` was reset and restarted from round 1 with the fix.

### B2. A closed delisted position gets no delisting return — open
The fix in B1 closes at the last traded price. A takeover is usually close to that price. A
bankruptcy is not: the real loss after the last price is missing, which flatters longs and
penalises shorts in failing companies. Bankrupt tickers (Lehman, Washington Mutual and similar)
are still in the price data up to their last trading day.

### B3. Every window starts from an empty book — open
With the 25% monthly turnover cap, a run needs about four rebalances to be fully invested. On the
2020-2022 window that is January to May 2020. Measured on the failed blend: starting already
invested gives -0.50 against -0.62, so it distorts the number without changing the verdict.

### B4. The turnover cap pins most books — watch
74% of formulas tested in `kappa-ford` sat at the 3.0x a year ceiling (0.25 per rebalance x 12).
Removing the cap made the failed blend slightly worse on 2020-2022 (-0.68 against -0.62), so the
cap stays, but most books hold a lagged version of what the formula asks for.

## C. Data

### C1. The old stock list could not support the test — fixed 2026-12-03
The earlier lists were chosen once on 2007-2009 trading volume, with prices from June 2006. They
held no company listed after 2009 and shrank from 1,248 live names in 2010 to 822 in 2023.
`tools/build_universe_pit.py` builds a list from the full Sharadar history (prices from 2000):
every domestic common stock that ranked in the top 570 by dollar volume in any half-year since
2002, 1,988 names, 487 of them listed in 2010 or later.

### C2. The tradable list is 450 names a day — accepted (memory)
The computer has 11.7 GB shared with the v1 loop. That caps the loaded list near 2,000 names, and
the daily pick must stay well inside what was loaded or it leaks the future. So `namazu-drill`
holds the 450 most liquid stocks each day, against about 1,400 before. Large liquid stocks are
harder to find an edge in.

### C3. Sector and industry labels are today's — open
A company is labelled with its current sector for the whole history. Sector-neutral books and
`group_neutralize` therefore use information that was not available at the time for companies
that changed business.

### C4. Tickers are today's tickers — accepted
Sharadar stores each company under its latest ticker, with a trailing digit for reused symbols.
The cloud algorithm resolves each ticker as of its last trading day. See D2 for what still fails.

### C5. No price floor in the new campaign — accepted
Prices are split-adjusted, so a minimum price would remove later big winners from early years
(Apple is under 3 dollars in 2005 on adjusted prices). `min_price` is 0 and liquidity rank is the
only filter.

### C6. Earnings dates start in August 2004 — accepted
The earnings-day field comes from 8-K item 2.02 filings, which begin then. The mining window
starts in 2005 for that reason; formulas with long earnings windows are still thin in 2005-2006.

## D. QuantConnect cloud

### D1. The agreement test passed only after the B1 fix, and on weak evidence — watch
Before the fix QuantConnect traded 65% of the target weight on 2005-2019 (88% on 2015-2019)
because the schedule was full of dead positions. After the fix: 99.4% traded, no rejected orders,
76,053 orders over 179 rebalances, engine Sharpe -0.16 against QuantConnect 0.04. That is inside
the 0.25 tolerance, but the test formula earns nothing, so it shows the two engines trade the same
book more than it shows they agree on a profitable one. Cloud runs are switched on.

### D2. Some names still cannot be traded on QuantConnect — open
After the fix 96 tickers had untraded weight at some rebalance, mostly bankrupt companies with a
Q suffix. The new stock list was filtered with the 132-ticker no-data list built for the old
universe; the names new to this list were not probed.

### D3. Large cloud backtests return no statistics — accepted
Runs of about 900,000 orders came back complete but empty. Runs of 65,000 to 122,000 orders
return full statistics. Campaigns rebalance monthly to stay in that range. One backtest node, so
cloud runs are serial.

## E. Process

### E1. The 2020-2022 window has been looked at — open
The rule is one look per blend and three a day. On 2026-12-03 the failed `kappa-ford` blend was
broken down by year, half-year, theme and member on that window (162 runs outside the counter) to
find out why it failed. The seed formulas of `namazu-drill` come from the same set. None of that
was used to choose formulas, but a pass on 2020-2022 now means less than it would have. The
2023-2026 cloud window has not been touched.

### E2. The free re-screen was partial and ran before the B1 fix — accepted
1,192 of 3,128 earlier formulas were re-tested on the new setup, best first, before a time limit.
Because the simulator was fixed afterwards, the screen is used only as a coarse filter: the 127
formulas at 0.3 or better were seeded and the loop re-tests them with the fixed engine and the
real gates.

### E3. The shuffle test is slow on the new list — open
About 3 minutes per passing formula on 1,988 loaded names (100 shuffles). A seed round with many
passers takes close to an hour, and a normal round gets longer with every passer.

### E4. The dashboard only changed at the end of a round — fixed 2026-12-03
A round takes 30 to 60 minutes and the page stood still in between; a new campaign showed a
placeholder until its first round ended. `tools/live_status.py` now rewrites a status page every
20 seconds (state, counts, blends checked, the last log lines) with the full dashboard underneath.

### E5. Cost of continuous runs — accepted
Each agent round is 5 Opus sessions, about 180 sessions a day at the current pace. The conductor
stops after 48 hours. To stop sooner: `touch campaigns/namazu-drill/run/STOP`.

### E6. Earlier campaigns were not re-run after the fixes — open
`baku-ledger` was stopped before its first round. `kappa-ford` and older stores keep their
original numbers (see B1). If any of them is quoted again, say it predates the delisting fix.
