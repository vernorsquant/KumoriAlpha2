# Plan: get strategies that pass out of sample on QuantConnect cloud

> **For Hermes:** planning only. Nothing here has been run. Execute phase by phase and stop at each decision gate.

**Goal:** at least one strategy with QuantConnect cloud out-of-sample Sharpe >= 1.0 (2020-01-01 to 2026-08-14), found without using out-of-sample results to choose anything.

**Approach in one paragraph:** stop picking single formulas by their peak in-sample Sharpe, because that picks luck. Instead (1) make the cloud number trustworthy, (2) hold back the last 3 in-sample years as a validation window the agents never see, (3) select formulas for stability and low trading cost rather than peak Sharpe, and (4) combine 8-15 stable, weakly correlated formulas into one strategy. Only combined strategies that pass validation get a cloud run.

**Code base:** `/root/workspace/KumoriAlpha2` (package `kumori/`, campaigns in `campaigns/<name>/`), venv `.venv`, cloud runner `kumori/qc_cloud.py`.

---

## Where we are (measured, 2026-12-02 19:30)

| Fact | Number |
|---|---|
| kitsune-swarm formulas backtested | 955 in 10 rounds |
| In-sample Sharpe >= 1.0 | 4 (3 until round 10; all at 1.00-1.13) |
| In-sample 0.8-1.0 | 16 |
| Cloud out-of-sample, trial 123 (in-sample 1.13) | -0.09 (our engine: 0.29) |
| Cloud out-of-sample, trial 130 (in-sample 1.02) | -0.81 (our engine: -0.50) |
| Trial 135 | cloud run in progress |
| Median Sharpe of all formulas | about -0.6; turnover explains most of it (corr -0.75) |

What this says:

1. **Picking the top 0.4% by in-sample Sharpe selects luck.** Both tested passers lost money out of sample on both engines.
2. **Trading cost is the main reason formulas fail in-sample.** Weekly rebalancing at 10 bps: formulas above 25x turnover a year have a median Sharpe below -1.3.
3. **The first two cloud numbers are not exact.** They ran with $100k, so most 0.1% positions were under one share and were skipped (7k-17k orders where about 300k were expected). Cash is now $100M. The fail verdicts stand because our own engine also puts both far below 1.0.
4. **QuantConnect could trade 87-91% of target weight.** The rest is tickers it could not resolve or price.

---

## Phase 0: make the cloud number trustworthy (about 1-2 hours, no agent cost)

A passing strategy is only worth something if the cloud run trades what the engine intended.

**0.1 Agreement test on the in-sample window.** Run one known formula through the cloud on 2010-2019 and compare with the engine's in-sample Sharpe. This uses no out-of-sample data.
- Add an optional `window` argument to `qc_cloud.pack_schedule` / `run_one` (default out-of-sample) and a CLI flag `campaign.py cloudcheck <trial_id>` in `kumori/cli.py` that never writes to the store.
- Pass criterion: cloud Sharpe within 0.25 of the engine's, order count within 30% of (rebalances x names held).
- If it fails, find out why before anything else (fills, fees, margin rejections, missing tickers).

**0.2 Ticker coverage.** Log which tickers the cloud could not trade (`weight_coverage` already recorded; add the list to `result.json`). If more than 5% of weight is lost, build the next campaign's universe from tickers QuantConnect resolves (new symlink price folder, same method as `data/prices_r1500`).

**0.3 Margin and fees check.** Confirm in one cloud log that no orders were rejected for buying power at gross 3x, and note the fee model in use. If rejected, cap `max_gross` at 2 in the next campaign.

**0.4 Memory.** The cloud worker waits for 3 GB free; with kitsune's loop and v1's two LEANs running it waits often. Acceptable; no change unless waits exceed 30 minutes.

**Gate 0:** engine and cloud agree on the in-sample window. Do not continue otherwise.

---

## Phase 1: stop what is not working (5 minutes)

- `touch campaigns/kitsune-swarm/run/STOP` after trial 135 reports. Kitsune costs about 5 Opus sessions per 30-minute round and has produced no validated passer.
- Keep its database: its 955 formulas are the raw material for Phase 3.

---

## Phase 2: new campaign with a validation window and cost-aware selection

New folder `campaigns/<fun-name>/` (allocation and windows change, so it must be a new campaign).

**2.1 Three windows instead of two.**
- Mining window: 2010-01-01 to 2016-12-31. Agents see results from here only.
- Validation window: 2017-01-01 to 2019-12-31. Never shown to agents, used once per candidate.
- Out-of-sample: 2020-01-01 to 2026-08-14 on QuantConnect cloud, as now.
- Code: add `data.validation` to `kumori/spec.py`; `Engine(window="val")` in `kumori/backtest.py`; a `validation` gate in `kumori/leaderboard.py` that runs after the in-sample gates and before `pending_oos`. Tests in `tests/test_gates_leaderboard.py`: a formula that passes mining but fails validation must not reach `pending_oos`; validation results must never appear in `prompts.brief` output.

**2.2 Slower trading.**
- Rebalance every 21 days (was 5) and add `constraints.max_turnover` so one rebalance cannot replace more than about a quarter of the book.
- Preflight on kitsune's top 20 by in-sample Sharpe (mining window only) before any agent round; expect the median to rise because cost drag falls. If it does not, weekly trading was not the problem and the plan needs rethinking.

**2.3 Select for stability, not the peak.** Replace "Sharpe >= 1.0" with a gate a lucky formula rarely passes:
- mining-window Sharpe >= 0.5, and
- positive in at least 3 of the 4 two-year blocks 2010-2016 (new `gates.min_positive_blocks`), and
- shuffle test p < 0.10 (kept), and
- beta and correlation gates (kept).
These formulas go to a **pool**, not to the leaderboard.

**2.4 Briefs.** Tell agents the target is a stable 0.5-0.9 with low turnover, state the cost per trade, and list which data families already have pool members so they write different ones. File: `kumori/prompts.py`.

**Gate 2:** after 5 rounds the pool holds at least 15 formulas from at least 4 different data families. If it holds fewer than 5, stop and go to Phase 4.

---

## Phase 3: combine pool formulas into strategies

This is where v1's results above 1.0 came from, and v2 cannot do it yet.

**3.1 Combiner.** New `kumori/compose.py`:
- input: a list of pool trial ids;
- signal: the average of each formula's cross-sectional z-score (equal weights, no fitted weights);
- output: one signal run through the same allocation, costs and constraints as a single formula.
- Selection of members: greedy, add the pool formula that is least correlated (mining-window daily returns) with those already in, stop at 8-15 members or when the next correlation exceeds 0.5. Deterministic, no out-of-sample or validation data.
- Tests in `tests/test_compose.py`: a combination of one formula reproduces that formula's returns exactly; the self-test (no look-ahead) passes on a combined signal.

**3.2 What to expect.** If members average Sharpe 0.6 with pairwise correlation 0.2, ten of them give about 0.6 x sqrt(10 / 2.8) = 1.1 before the usual out-of-sample decay. With correlation 0.4 it is about 0.9. So low correlation between members matters more than each member's Sharpe. These are arithmetic estimates, not measurements.

**3.3 Gates for a combined strategy.** Mining-window Sharpe >= 1.2, then validation-window Sharpe >= 0.8 (one look), then one cloud out-of-sample run. At most 3 combined strategies per day go to validation, to keep the validation window honest.

**3.4 Immediate dry run from existing data.** Before Phase 2's campaign has produced anything, build a pool from kitsune's 955 formulas using the Phase 2.3 rules restricted to 2010-2016, combine, and check on 2017-2019. This costs no agent sessions and tells us within an hour whether combining works on this universe. It must use kitsune's allocation (weekly), so treat it as a feasibility check, not a candidate.

**Gate 3:** at least one combined strategy passes validation. Then, and only then, cloud out-of-sample.

---

## Phase 4: new information, if Phases 2-3 fall short

Ordered by expected value for the effort.

1. **Fix `earnings_day`** (currently 2.1-2.7 events per stock-year, about 4 expected). Post-earnings drift is one of the few effects known to work in market-neutral books. File: `tools/build_fields.py`, check the event-code list in `sharadar_data/events.csv`.
2. **Insider transactions** (`sharadar_data/insiders.csv`, 1.2 GB, on disk, not built): net insider buying over 3-6 months, visible the day after filing. New builder section plus a look-ahead test like the fundamentals one.
3. **Analyst-free quality/earnings surprise proxies** from SF1: change in margins and in ROE year over year, visible on filing. Cheap, same builder.
4. **13F holdings** (`holdings.csv`, 2.9 GB): ownership breadth changes. Heavier build; only if 1-3 help.

Each new field family gets its own territory in `kumori/territories.json`.

---

## Budget and stop rules

- Phase 0, 1 and 3.4 cost no agent sessions. Do them first.
- Phase 2: cap at 10 rounds (50 Opus sessions) before Gate 2 is judged.
- Cloud: about 4 minutes per run on the one backtest node; cost is negligible next to the $1,106 credit.
- Out-of-sample discipline: every cloud out-of-sample run is counted. If 10 combined strategies fail the cloud floor, stop and review rather than keep drawing.
- A fresh confirmation window exists: QuantConnect has data after 2026-08-14, which nothing here has touched. Use it once, on the final candidate only. It is under 4 months, so it can contradict a result but cannot prove one.

## Risks and open questions

- **It may not be reachable.** A market-neutral Sharpe of 1.0 after 10 bps on liquid US stocks over 2020-2026 is a high bar for price and fundamental data. My rough guess is a 25-40% chance that Phases 0-3 produce one cloud pass; that is a judgement, not a calculation.
- **Validation window is small.** Three years; a Sharpe of 0.8 there has a standard error of about 0.6. It filters the worst luck, it does not prove skill.
- **Sector labels are today's**, so sector-relative formulas carry a little hindsight.
- **No stocks listed after 2009** in the universe.
- **Decision needed from the user before Phase 2:** keep the goal as cloud Sharpe >= 1.0 for a single combined strategy, and accept 21-day rebalancing.

## Files that will change

- `kumori/qc_cloud.py`, `kumori/cli.py` (Phase 0: in-sample agreement check, untraded-ticker list)
- `kumori/spec.py`, `kumori/backtest.py`, `kumori/leaderboard.py`, `kumori/prompts.py`, `kumori/dashboard.py` (Phase 2: validation window, block-stability gate, pool)
- `kumori/compose.py` (new), `tests/test_compose.py` (new) (Phase 3)
- `tools/build_fields.py`, `kumori/fieldbuild.py`, `kumori/territories.json` (Phase 4)
- `campaigns/<new-name>/campaign.py` (new campaign)

## Verification at each step

- `.venv/bin/python -m pytest -q tests/test_gates_leaderboard.py tests/test_end_to_end.py tests/test_campaign_script.py tests/test_compose.py`
- `campaign.py check` and `campaign.py selftest` on the new campaign before round 1
- Phase 0 agreement number, Phase 2 preflight table and Phase 3.4 dry-run table reported to the user before any agent spend
