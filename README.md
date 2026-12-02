# KumoriAlpha v2

An automated loop that searches for stock-ranking formulas that are real (not luck) and different from each other.

LLM agents write formulas. A fast local engine backtests them in-sample. Survivors of the in-sample gates get one out-of-sample run in LEAN. The ones that clear the out-of-sample floor sit on a leaderboard, which is treated as an equal-weight portfolio.

```
campaign.py  (settings + custom constraints, fixed before a campaign)
   │
   ▼
scheduler ──► briefs ──► agents ──► novelty checks ──► in-sample backtest ──► returns store
                                                                                   │
dashboard ◄── leaderboard ◄── out-of-sample LEAN run ◄── in-sample gates ◄── rescore every trial
```

## Status

| Piece | State |
|---|---|
| Engine, formula language, simulator, both allocation styles, universe rules | Built and tested on Yahoo play data |
| Returns store, gates, both permutation methods, leaderboard rules | Built and tested |
| Novelty checks, briefs, scheduler, search-space settings | Built; run end to end with the mock agent |
| Campaign script with editable `custom_constraints` and a self-test | Built and tested |
| Extra data fields: loader, sector operators, field builder | Built. Tested on **made-up** filings and labels only |
| Dashboard | Built |
| LEAN hand-off | Written. **Never run against LEAN** (no LEAN on the build PC) |
| Real LLM agents | Runner written to match v1's `hermes chat`. **Never run** |
| `lean_zip` price loader | Tested on zips made from the play data, **not on the real Sharadar zips** |
| `tools/build_fields.py` | **Never run on the real Sharadar or FRED files.** Its column names are from memory |

Everything here has only seen Yahoo play data (97 surviving large caps). Numbers from it prove the plumbing, not any strategy.

## Setup

Needs Python 3.10 or newer.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt          # Windows: .venv\Scripts\pip
.venv/bin/pip install -r requirements-dev.txt      # only for tests and the play data
```

On Windows with Smart App Control on, a pandas release that is only days old can be blocked ("An Application Control policy has blocked this file"). Install the previous release, for example `pip install pandas==3.1.1`.

## One script runs a campaign

[campaign.py](campaign.py) holds everything about a campaign: the `SETTINGS` dictionary, an optional `custom_constraints` function, and the command line.

```bash
python campaign.py check                  # validate, and print the whole setup in plain words
python campaign.py selftest               # prove the setup does not look ahead or break a limit
python campaign.py backtest "rank(ts_mean(intraday-gap,126))" --perm 200
python campaign.py loop --rounds 3        # three rounds (this copy uses the mock agent)
python campaign.py status
```

Then open `runs/play/dashboard/index.html` in a browser.

One campaign is one copy of the script. To start another, copy it, change `SETTINGS` (give it a new `workdir`) and run the copy. [campaign_research.example.py](campaign_research.example.py) is the same script pre-filled for the research computer.

| Command | What it does |
|---|---|
| `check` | Validates the settings and data, then prints universe, allocation, constraints, gates and search space in plain words |
| `selftest` | Replaces all data after several cut-off days with garbage and fails if any earlier decision or return changes; also checks every weight against the limits and the universe. Runs automatically before the first round |
| `round` | Runs one round |
| `loop [--rounds N]` | Runs rounds until N are done (`run.max_rounds` if not given; 0 = until stopped) |
| `oos [--limit N]` | Runs the out-of-sample check for every strategy waiting for one |
| `status` | Prints where the campaign stands |
| `dashboard` | Rebuilds the dashboard page |
| `rescore` | Recomputes every DSR and updates the leaderboard |
| `usage` | Prints how often each operator and field has been used |
| `backtest "<formula>" [--perm N]` | Backtests one formula in-sample; `--perm` adds a permutation test |

To hold the loop at the next round boundary, create a file named `PAUSE` in the workdir. Delete it to continue. A file named `STOP` ends the loop.

With the real gates almost nothing passes on play data. `tests/spec_loose.toml` has the same settings as a TOML file with loosened gates, so every stage has something to do:

```bash
python -m kumori loop --rounds 4 --spec tests/spec_loose.toml     # writes to runs/demo
```

## Settings

Every key is commented in `campaign.py`. Unknown keys are an error, and impossible combinations are refused with a message (for example 2 names at 25% each cannot hold 100%).

| Section | Sets |
|---|---|
| `run` | Campaign name, workdir (database, rounds, LEAN jobs, dashboard), `max_rounds` |
| `data` | Price data path and format, benchmark, in-sample and out-of-sample windows, `fields_path` for extra data |
| `universe` | Which stocks may be held: every ticker, index members only, or the N most liquid; minimum price and dollar volume |
| `search` | The search space: allowed or excluded functions and fields, territories, longest formula |
| `allocation` | How scores become a portfolio (two styles, below), rebalance period, vol target, execution, costs |
| `constraints` | Max weight per name, max gross, net exposure range, turnover cap |
| `gates` | All gate thresholds and the permutation method |
| `novelty` | Signal-similarity limit; how many past ideas a brief shows |
| `agents` | Mock or real agents, how many, formulas each, the command to start one |
| `lean` | LEAN launcher paths; `engine_only` for testing without LEAN |

**Frozen once a campaign starts:** `data`, `universe`, `allocation`, `constraints` and the `custom_constraints` function. The store refuses to continue if any of them changes, because old and new trials would not be comparable. Gates, search space and agent settings may change between rounds.

If an agent is operating the pipeline for you, it starts with [AGENTS.md](AGENTS.md): what to ask you before a campaign and the rules while one runs.

### Universe

Decided each day from data up to that day.

- `all`: every ticker with a price.
- `index`: tickers whose `index_field` (for example `in_sp500`) is 1 that day. Needs extra data fields.
- `top_liquid`: the `top_n` tickers by average dollar volume over `liquidity_window` days.
- `min_price` and `min_dollar_volume` apply on top.

Functions that compare stocks (`rank`, `zscore`, `neutralize`, `group_rank` and the like) only look at universe members.

### Allocation: two styles

- **`top_n`.** Buy the `n_long` highest scores; optionally short the `n_short` lowest. Weighting is `equal`, `invvol`, `sqrt_tilt` or `signal` (by rank). Only the order of the scores matters.
- **`signal_weighted`.** Every stock in the universe gets a weight in proportion to its normalized score, so the formula's output is the portfolio. `normalize` is `raw`, `rank` or `zscore` (clipped at `zscore_clip`).
  - Long-short and market-neutral: the day's average is subtracted and the weights sum to zero.
  - Long-only: the lowest score gets zero and the weights sum to `gross_long`.
  - With `raw` and `zscore` the size of a score matters, not just its order. The agents' briefs say which style is in use.

Both styles support `long_only`, `long_short` and `market_neutral`, a rebalance period and an optional volatility target.

### Custom constraints

Simple limits are settings. Anything else goes in the `custom_constraints(weights, ctx)` function at the bottom of the campaign script, which is written to be edited (by you or by an operating agent). It is called at every rebalance after the built-in steps and before the hard limits are applied one last time, so it cannot break `max_weight`, `max_gross` or the net exposure ceiling.

`ctx` exposes only the decision day and earlier: the signal, the eligible stocks, the previous weights, any field's value that day, and any field's recent history. The script's comments include five worked examples (sector cap, crash filter, sector-neutral book, skip a rebalance after a market drop, exclusion list).

After any edit, run `python campaign.py selftest`. It catches a constraint that looks ahead: the test suite includes one that peeks five days forward, and the self-test fails it.

## The gates

In-sample, in this order (cheapest first):

1. **Beta.** Absolute beta to the benchmark below `beta_max` (0.75).
2. **DSR.** Deflated Sharpe Ratio at least `dsr_min` (0.95). See below.
3. **Not a copy of an out-of-sample failure.** A strategy at least `corr_max` correlated with one that already failed out of sample is rejected. This stops the same idea being retried against the out-of-sample window.
4. **Correlation.** Daily returns less than `corr_max` (0.75) correlated with every live leaderboard entry. If it collides with exactly one entry and has the higher DSR, it challenges that entry. If it collides with two or more, it is rejected.
5. **Permutation test.** p-value below `perm_p_max` (0.10), by one of two methods (`perm_method`):
   - `days` (default): shuffle whole days of history, re-evaluate the formula on the shuffled prices and re-run. Tests whether the signal's timing matters.
   - `signal`: keep history as it is and, at every rebalance, shuffle which stock gets which score (within sector when sector labels exist). The formula is not re-evaluated, so it is much faster. Tests whether these stocks beat random ones. This is the right test for slow signals such as value or quality.
   Either way the test stops early once it is certain to fail.

Then one **out-of-sample run** (see the LEAN hand-off). Sharpe at least `oos_sharpe_min` (1.2) puts the strategy on the leaderboard. A challenger that passes replaces the entry it challenged; the incumbent stays until then.

After every round all DSRs are recomputed. A leaderboard entry whose DSR falls below the gate is dropped.

### How DSR is computed

1. Take the daily in-sample returns of every backtested formula.
2. Remove each one's market part (regression on the benchmark) so strategies are not grouped just for moving with the market.
3. Denoise the correlation matrix (Marchenko-Pastur) and cluster it (average linkage, cut at `cluster_corr` = 0.5). **N** is the number of clusters: the distinct ideas tried.
4. **V** is the variance of Sharpe across clusters and **M** their average Sharpe.
5. The luck bar is `SR0 = M + sqrt(V) * E[max of N standard normals]`: the best Sharpe expected from N tries with no skill.
6. DSR is the probability that the strategy's true Sharpe is above SR0, allowing for skew and fat tails.

**Departure from the textbook formula:** the textbook sets M to 0. That is wrong for books that share a drift. Long-only portfolios in a rising market all earn about the market's Sharpe, so with M = 0 nearly everything passes. In a synthetic test with shared drift, the best of 200 skill-less strategies passed 60% of the time with M = 0 and 0% with M set to the average trial.

## Keeping agents novel

- A brief shows one formula per cluster (largest first, capped at `max_clusters_shown`), the leaderboard formulas, and the most-, least- and never-used operators. Each agent gets a different random slice.
- Each agent gets a territory and a target. Territories that keep producing new ideas are picked more often; one whose last three uses produced no new idea is rested.
- Two checks run before a backtest is spent. A formula is rejected if it is an earlier formula with different numbers, or if it ranks stocks nearly the same way as an existing idea (`signal_corr_max` = 0.9). Rejected formulas do not count as trials.
- Agents never see out-of-sample numbers.

## Extra data fields

By default formulas see price and volume only. Extra point-in-time fields come from a folder (`data.fields_path`) holding `index.json` and one `<field>.npy` per field on the same days and tickers as the prices. They are then usable in formulas like `close`.

- **Fundamentals (15):** `earnings_yield book_to_price fcf_yield sales_to_price gross_margin ebit_to_assets roe roic accruals fcf_to_assets debt_to_equity revenue_growth asset_growth share_issuance log_mcap`
- **Reference:** `in_sp500`, `earnings_day`, and the labels `sector` and `industry`
- **Market state from FRED:** `vix curve_10y2y curve_10y3m credit_baa10y`
- **Market state the engine computes from prices (always available):** `breadth_200d breadth_up dispersion`

Labels are not numbers. Formulas use them only through `group_rank(x, sector)` and `group_neutralize(x, sector)`.

`tools/build_fields.py` builds the folder from Sharadar SF1/DAILY/TICKERS/SP500/EVENTS and FRED files. Its rules (in `kumori/fieldbuild.py`):

- Only as-reported rows (ARQ for the balance sheet, ART for trailing-twelve-month items). A restated row (MRQ, MRY, MRT) raises an error.
- A filing becomes visible on the first trading day after its `datekey` and expires 200 calendar days later unless a newer one arrives.
- Growth compares with the same quarter one year earlier, and only if that filing was already public.
- Ratios are computed from raw items and market cap. Ready-made ratio columns are never read.
- It writes `BUILD_REPORT.md` with the work order's checks and a coverage table by year for index members.

**The builder has not been run on the real files.** The Sharadar column names in it are from memory; if one is wrong the script stops and names it. `docs/DATA_BUILD_INSTRUCTIONS.md` is the full work order.

## Out-of-sample: the LEAN hand-off

LEAN does not evaluate formulas. The same engine that ran in-sample computes the strategy's weights over the out-of-sample window, and LEAN executes that schedule with its own fills, fees and slippage. In-sample and out-of-sample therefore trade the same rules, including the universe and any custom constraint.

1. When a strategy passes the in-sample gates, `lean_jobs/trial_<id>/job.json` is written (formula and in-sample stats). No out-of-sample data is read.
2. `python campaign.py oos` (or the loop itself) then, for each waiting strategy:
   - computes the weight schedule over the out-of-sample window and writes `schedule.json`,
   - writes `main.py`, a small LEAN algorithm that only sets those weights on those dates,
   - runs `dotnet <launcher> --config config.json`,
   - reads `Sharpe Ratio` from LEAN's summary, applies the floor, and writes `result.json`.
3. If LEAN fails or times out, the strategy stays waiting and `lean.log` in the job folder has the output.

Every run is recorded in the `oos_runs` table and counted on the dashboard.

`engine_only = True` skips LEAN and uses the fast engine's own out-of-sample Sharpe. It exists for testing the flow. Do not use it for a real campaign.

Timing: a weight decided from the close of day t is set in LEAN when that day's bar arrives, and LEAN fills at the next open. `execution = "next_open"` matches this.

## Moving to the research computer

1. Copy this folder there (or push it to a git remote and clone it).
2. Create the virtual environment and install `requirements.txt`.
3. Copy `campaign_research.example.py` to a new name. It is pre-filled with the paths v1 used. Check every line marked `CHECK`.
4. Optional: build the extra fields with `tools/build_fields.py`, read `BUILD_REPORT.md`, then set `data.fields_path`.
5. Settle universe, allocation and constraints (they are frozen once the campaign starts), then run `python <script>.py check` and read the setup it prints.
6. Run `python <script>.py selftest`.
7. Backtest one known v1 formula and confirm the number is plausible:
   `python <script>.py backtest "rank(ts_mean(log(close/open+1e-9)-log(open/(ts_delay(close,1)+0.001)+1e-9),126))"`
8. Run a single round and read the log: `python <script>.py round`. This is the first time real agents and LEAN are exercised, so expect to fix a path or two.
   - Agents: each one must write `runs/<name>/rounds/rNNNN/agent_<j>.json`. If none deliver, look at `agent_<j>.log` in that folder.
   - LEAN: look at `runs/<name>/lean_jobs/trial_<id>/lean.log` and `result.json`. Compare `lean_sharpe` with `engine_sharpe` in `result.json`; they should be close.
9. Start the loop: `python <script>.py loop`. v1 ran its loop as a systemd service; the same works here.

The first load reads every zip and caches the price panel in `<workdir>/cache`.

## Formula language

A formula scores every stock every day. Higher means more attractive. Only the names below are allowed, and the `search` settings can narrow them.

**Fields:** `open high low close volume vwap returns log_returns adv5..adv180` (v1), `mkt gap intraday range dollar_volume amihud breadth_200d breadth_up dispersion` (new), plus any extra data fields.

**Time series (v1):** `ts_mean ts_std ts_sum ts_min ts_max ts_argmax ts_argmin ts_rank ts_delta ts_delay ts_corr ts_cov ts_skew ts_kurt ts_product decay_linear ts_count`

**Time series (new):** `ts_zscore ts_ema ts_ir ts_downside_std ts_max_drawdown ts_slope ts_r2 ts_median ts_quantile ts_autocorr ts_mean_if ts_beta ts_resid days_since hump`

**Across stocks:** `rank zscore demean scale` (v1) and `winsorize bucket neutralize peer_mean group_rank group_neutralize` (new)

**Element-wise:** `log abs sign power signed_power clip where min max`, arithmetic, comparisons, `&` and `|`.

One-line descriptions of each are in `kumori/prompts.py` (the same text the agents get).

Differences from the v1 engine:
- `rank()` gives tied ranks to scores equal up to rounding noise. pandas let 1e-16 noise split them.
- Windows and thresholds must be plain numbers.

## No look-ahead

- Every operator uses only the current and earlier rows.
- The universe for a day is built from data up to that day.
- A decision on day t uses the signal from the close of day t and trades on day t+1.
- A custom constraint is handed only the decision day and earlier.
- The in-sample engine never loads a row after the in-sample end date.
- `tests/test_lookahead.py` replaces all data after a cut-off with garbage and checks that nothing before it changes: for every function and field (including extra fields), every universe mode, both allocation styles, vol targeting, both execution timings and a custom constraint. `python campaign.py selftest` runs the same check on a campaign's own settings.

## Tests

```bash
python -m pytest tests -q
```

| File | Proves |
|---|---|
| `test_ops_vs_v1.py` | Operators match the v1 pandas engine, one by one and on 200 real v1 formulas |
| `test_lookahead.py` | Nothing before a date changes when later data changes; the language cannot reach forward; the self-test catches a constraint that looks ahead |
| `test_simulator.py` | Hand-computed cases, constraints, and a match with vectorbt |
| `test_allocation_universe.py` | Signal-weighted weights by hand, universe rules, custom constraints, search space, the signal-shuffle permutation |
| `test_fieldbuild.py` | Filing visibility, expiry, year-over-year growth, no hindsight, restated rows refused; the build script end to end on made-up files |
| `test_gates_leaderboard.py` | Gate order, replacement, drop-off and the permutation test, on made-up returns |
| `test_dsr.py` | DSR false-pass rate, cluster counting, the shared-drift fix |
| `test_data.py` | LEAN zip loading and the day shuffle |
| `test_end_to_end.py`, `test_campaign_script.py` | Full rounds with the mock agent, from TOML settings and from the campaign script |

`tools/bench_speed.py` times the engine.

## Layout

```
campaign.py                  the campaign script: settings, custom constraints, command line (play data)
campaign_research.example.py the same script pre-filled for the research computer
AGENTS.md                    instructions for an agent operating the pipeline
kumori/                      the package
  spec.py cli.py selftest.py     settings, command line, self-test
  ops.py formula.py data.py      formula language, price panel, extra fields
  universe.py simulate.py backtest.py   universe, portfolio simulator, engine
  dsr.py permutation.py          statistics
  store.py leaderboard.py        returns store, gates, leaderboard rules
  novelty.py prompts.py scheduler.py agents.py territories.json   agent side
  lean_handoff.py dashboard.py pipeline.py fieldbuild.py
tools/build_fields.py        builds the extra data fields from Sharadar and FRED files
tools/download_sample.py     downloads the Yahoo play data into sample_data/
docs/DATA_BUILD_INSTRUCTIONS.md   the work order for the extra data fields
engine/alpha_engine.py       the v1 engine, kept only as the reference for tests
tests/                       tests, plus the play settings as TOML fixtures
runs/                        campaign output (not in git)
```

Settings can also come from a TOML file with the same sections: `python -m kumori <command> --spec file.toml`. A TOML campaign cannot have a custom constraint function.

## Known limits

- **Universe.** With `mode = "all"` it is whatever tickers are in the data. A list of today's survivors inflates results.
- **Sector and industry are today's classification,** not history.
- **Borrowing costs default to zero.** Set `margin_rate` and `short_borrow_rate` for leveraged or short books.
- **The out-of-sample window is a second filter, not a clean test,** because it decides who gets on the leaderboard. Keep the count of out-of-sample runs in view.
- **The `days` permutation test is hard for long-only books.** Shuffled history keeps the market's drift, so a long-only book earns on it too.
- **A long-only book of a few names has a beta near 1** and mostly fails the default beta gate. On play data 90 of 95 long-only top-6 formulas failed it.
