# KumoriAlpha v2 plan

## Goal
LEAN runs are the most faithful but scarce. Screen heavily in-sample with a fast local engine, send only the survivors to an out-of-sample LEAN run, and keep a leaderboard of strategies that are real (not luck) and different from each other. The leaderboard is treated as an equal-weight portfolio.

## The loop
0. **Campaign script** (`campaign.py`) is fixed before a campaign starts: settings plus an optional custom constraint function. Everything downstream reads it.
1. **Scheduler** starts each round and picks what the agents should explore, aiming for diversity.
2. **Prompt builder** writes the agent briefs (reused from v1) and adds:
   - the most-used operators so far,
   - the current leaderboard, with the instruction to build something uncorrelated with it,
   - how a formula is used in this campaign (universe, allocation style) and the search space.
3. **Agents** (LLMs) write formulas only, in the formula language. Allocation and constraints come from the campaign script and are the same for every strategy.
4. **Validation:** formulas parse, are inside the search space, and are not repeats.
5. **Backtest** in-sample (2012-2019) on the fast local engine.
6. **Returns store:** one file holding the daily returns of every strategy ever tried, pass or fail.
7. **In-sample gates** (all must pass):
   - Absolute beta to the benchmark < 0.75.
   - Deflated Sharpe Ratio >= 0.95 (N = clusters of all trials, V = Sharpe variance across clusters, bar centered on the average trial).
   - Not a near-copy of a strategy that already failed out of sample.
   - Correlation < 0.75 with every leaderboard strategy (highest pairwise, daily returns).
     - **Replacement rule:** if the candidate collides with exactly one entry and has the higher DSR, it replaces that entry once it passes out of sample.
   - Permutation test p-value < 0.10 (`days`: shuffle whole days and re-run; or `signal`: shuffle which stock gets which score).
8. **Out-of-sample LEAN gate** (2020-2025): OOS Sharpe >= 1.2. Runs on the other computer, which has the LEAN login and data. Not used for anything else.
   - Because this gate decides leaderboard entry, 2020-2025 is a second filter, not a clean test. Safeguards: agents never see OOS numbers, and every OOS run is counted.
9. **Leaderboard** = the portfolio (equal weight). Shows DSR, Sharpe, turnover, beta, correlation, OOS result. Every entry's DSR is recomputed as trials accumulate, so entries can drop off.
10. **Dashboard:** live view of the leaderboard and the correlation matrix.
11. Repeat.

## Keeping agents novel
- **Prompts show a summary, not every model:** one formula per cluster with its size (capped at about 40, framed as "already covered"), the leaderboard formulas to stay uncorrelated with, and the most- and least-used operators. Each agent gets a different random slice of the clusters. No OOS numbers.
- **Enforced in code:**
  - Skeleton check: strip the numbers from a formula and reject any skeleton already tried.
  - Signal check before backtesting: reject a formula whose stock rankings are above 0.9 correlated with a cluster representative's. Rejected formulas do not count as trials.
- **Steering:** a territory per agent (as in v1), at least one new or underused operator per formula, a target per agent (for example "uncorrelated with leaderboard entry 3"), and a one-sentence idea before the formula.
- **Scheduler learns:** tracks how many new clusters each territory produced recently, sends more agents to productive territories and retires exhausted ones.

## The campaign script
One script per campaign. `SETTINGS` has these sections; every key is commented in `campaign.py`.

| Section | Decides |
|---|---|
| `data` | prices, benchmark, in-sample and out-of-sample windows, extra data fields |
| `universe` | every ticker, index members only, or the N most liquid; price and dollar-volume floors |
| `search` | allowed or excluded functions and fields, territories, longest formula |
| `allocation` | `top_n` or `signal_weighted`; long-only, long-short or market-neutral; rebalance, vol target, costs |
| `constraints` | max weight, max gross, net exposure range, turnover cap |
| `gates` | DSR, beta, permutation (method and p), correlation, out-of-sample Sharpe |
| `agents`, `lean`, `novelty`, `run` | how rounds run |

`custom_constraints(weights, ctx)` in the same script is for constraints the settings cannot express. It is written to be edited by the operating agent, sees only the decision day and earlier, and is checked by `python campaign.py selftest`.

Data, universe, allocation, constraints and the custom constraint function are frozen once a campaign starts.

## Engine
Custom numpy/Numba engine in `kumori/`. No look-ahead: a signal from the close of day t trades on day t+1, and tests check that changing later data never changes earlier results. vectorbt is used only as a cross-check in one test.

## Operators and fields
Existing v1 operators stay. Added, all built:
- **Market-aware:** `ts_beta(x, y, d)`, `ts_resid(x, y, d)`; field `mkt` (benchmark return).
- **Cross-sectional:** `neutralize(x, y)`, `winsorize(x, k)`, `bucket(x, n)`, `peer_mean(x, d, k)`, `group_rank(x, sector)`, `group_neutralize(x, sector)` (the last two need sector or industry labels in the data).
- **Time-series:** `ts_zscore`, `ts_ema`, `ts_downside_std`, `ts_slope`, `ts_r2`, `ts_median`, `ts_quantile`, `ts_max_drawdown`, `ts_ir`, `ts_autocorr`, `ts_mean_if(x, cond, d)`, `days_since(cond)`, `hump(x, t)`.
- **Fields from prices:** `gap`, `intraday`, `range`, `dollar_volume`, `amihud`, `breadth_200d`, `breadth_up`, `dispersion`.
- **Extra data fields (loaded from `data.fields_path`):** 15 fundamentals, `in_sp500`, `earnings_day`, `sector`, `industry`, and FRED market-state series. The loader and operators are built; the field files themselves have to be built on the research computer with `tools/build_fields.py`.

## Status (2026-12-01)
Built and tested on Yahoo play data (260 tests): engine, formula language, both allocation styles, universe rules, custom constraints with a self-test, search-space settings, returns store, all gates, both permutation methods, leaderboard rules, novelty checks, briefs, scheduler, mock agent, dashboard, the campaign script, extra-field loader, sector operators, field builder.

Written but never run for real (no LEAN, agents, Sharadar or FRED data on the build PC):
- the LEAN run itself (`kumori/lean_handoff.py`),
- real LLM agents (`agents.mode = "command"`),
- loading the real LEAN zips,
- `tools/build_fields.py` on the real Sharadar and FRED files. Its column names are from memory. Its point-in-time rules are tested on made-up filings only, so there is no coverage table yet.

Measured speed on play data (2,516 days x 97 stocks): a backtest takes 7-57 ms; day-shuffle permutations run at 15-40 per second; the slow v1 operator `ts_rank` went from 4.4 s to 2 ms.

## Decisions made while building
- **DSR bar is centered on the average trial.** The textbook bar assumes a typical trial has Sharpe 0. Long-only books all earn the market's drift, so on play data the textbook bar was 0.5 and rejected 1 of 95. Centered, it is about 1.7.
- **Market removal for clustering** uses a regression on the benchmark, not "drop the top eigenvector", which broke up large clusters of copies.
- **Beta gate uses absolute beta.**
- **Copies of out-of-sample failures are rejected** in-sample (`oos_dead`), so an idea is not retried against the out-of-sample window.
- **Default execution is next open,** because that is how LEAN fills daily orders. `next_close` is also supported.
- **LEAN executes a weight schedule** computed by the same engine that ran in-sample. LEAN does not evaluate formulas.
- **rank() ties:** scores equal up to rounding noise share a rank.
- **Multi-book structures from v1 are gone.** One formula, one book; the leaderboard is the ensemble.
- **Cross-sectional functions only see universe members,** so `rank` in an index-only campaign ranks among index members.
- **Signal-weighted long-short weights sum to zero,** so that style needs `gross_long = gross_short`.
- **A position that cannot be traded** (no price that day) is kept and the rest of the book is shrunk so gross exposure stays on target.
- **The three breadth fields are computed by the engine,** not stored, so they stay consistent when days are shuffled.
- **Market cap for the fundamentals** is Sharadar DAILY `marketcap`; share issuance uses the share count implied by market cap and the split-adjusted close, so splits do not show up as issuance. Both need confirming on the real data.
- **Earnings-release event code** defaults to 22 and is not verified; the build report prints events per ticker-year so a wrong code is obvious.

## Where it runs
Built and tested on this PC with the Yahoo play data. The real loop runs on the other computer, which has the real price data, the agent runner and LEAN. `campaign_research.example.py` is the template for it.

## Not built
- Historical (point-in-time) sector labels; today's classification is used.
- Analyst estimates, insider and holdings data.
- More than one formula per strategy.

## Operating it with an agent
`AGENTS.md` tells an operating agent what to ask the person before a campaign (universe, allocation, constraints, windows, gates, data, search space, agents), how to add a custom constraint, and the rules while a campaign runs.

## Next
- On the research computer: run `tools/build_fields.py`, fix any column names, read `BUILD_REPORT.md` (checks and coverage by year).
- Decide universe, allocation and constraints with the person (AGENTS.md), then the first real round.
- A long-only top-N book has a beta near 1 and mostly fails the 0.75 beta gate (90 of 95 on play data), so the allocation choice and the beta gate have to be settled together.
