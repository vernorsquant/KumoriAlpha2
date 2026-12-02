# Operating KumoriAlpha v2: instructions for an agent

You are running this pipeline for a person. Read `README.md` for the commands and how the
pieces fit. This file covers what to settle with them before a campaign, how to add a
constraint, and the rules while a campaign runs.

A campaign is one script: a copy of `campaign.py`. Its `SETTINGS` dictionary holds every
setting and its `custom_constraints` function holds any constraint the settings cannot
express. You edit that script; you do not edit the `kumori/` package to run a campaign.

## Before a campaign: ask, do not assume

A campaign's data, universe, allocation, constraints and `custom_constraints` function are
frozen once its first round has run. So ask the person about each group below before the first
round. Offer the default, say what the choice changes, and wait for an answer. Do not start a
campaign on defaults they have not seen.

If the person asks for something marked **[not built]**, or for anything not listed here, stop
and say so. Never approximate it with a different option without telling them.

### 1. Universe: which stocks may be held (`SETTINGS["universe"]`)

| Option | Setting | Needs |
|---|---|---|
| Every ticker in the data | `mode: "all"` (default) | |
| Index members only, day by day | `mode: "index"`, `index_field: "in_sp500"` | extra data fields |
| The N most liquid stocks, re-picked through time | `mode: "top_liquid"`, `top_n`, `liquidity_window` | |
| Minimum share price | `min_price` | |
| Minimum average dollar volume | `min_dollar_volume` | |
| At most N tickers loaded at all | `SETTINGS["data"]["max_tickers"]` | |

Ask: which of these, and with what numbers? Also ask which benchmark beta is measured against.
Functions that compare stocks (`rank` and the like) only see universe members, so the universe
changes what a formula means, not only what can be held.

### 2. Allocation: how a formula's output becomes a portfolio (`SETTINGS["allocation"]`)

A formula gives every stock a score every day. There are two styles.

**A. `style: "top_n"`.** Buy the `n_long` highest scores; optionally short the `n_short`
lowest. Only the order of the scores matters.

- `weighting` inside each side: `equal`, `invvol`, `sqrt_tilt`, or `signal` (by rank).

**B. `style: "signal_weighted"`.** The WorldQuant style. Every stock in the universe gets a
weight in proportion to its normalized score, so the formula's output is the portfolio.

- `normalize`: `raw` (the score itself), `rank`, or `zscore` (standardized, clipped at
  `zscore_clip`). With `raw` and `zscore` the size of a score matters, not just its order.
- Long-short and market-neutral: the day's average is subtracted, so the weights sum to zero.
  Set `gross_long` equal to `gross_short`.
- Long-only: the lowest score gets zero and the weights sum to `gross_long`.
- It holds most of the universe, so it needs a large one. On the 97-stock play data it proves
  little.

For either style ask:

- `mode`: `long_only`, `long_short` or `market_neutral`, with `gross_long` and `gross_short`.
- `rebalance_days`: how often the portfolio is rebuilt.
- `vol_target`: scale exposure toward a target volatility, or off.
- `execution`: `next_open` (how LEAN fills) or `next_close`.

Tell the person this before they choose: **a long-only book of a few names has a beta near 1
and will mostly fail the default beta gate of 0.75.** On the play data, 90 of 95 long-only
top-6 formulas failed it. If the beta gate stays, a long-short or market-neutral book is the
natural fit; if they want long-only, ask whether to raise `beta_max`.

### 3. Constraints

| Ask | Setting |
|---|---|
| Largest weight in one name (excess is redistributed) | `constraints.max_weight` |
| Largest total exposure, long plus short | `constraints.max_gross` |
| Allowed net exposure, long minus short | `constraints.net_exposure` |
| Turnover cap per rebalance, or off | `constraints.max_turnover` |
| Trading cost per trade | `allocation.cost_bps` |
| Interest on borrowed cash and fee on shorts | `allocation.margin_rate`, `short_borrow_rate` |
| Anything else (sector caps, sector-neutral weights, exclusion lists, crash filters, ...) | the `custom_constraints` function, below |

The settings are checked for impossible combinations (for example 2 names at 25% each cannot
hold 100%). If a check fails, explain the conflict and ask which side to change.

### 4. Windows and gates

- In-sample and out-of-sample dates (`data.in_sample`, `data.out_of_sample`). They must not
  overlap. `check` reports the warm-up before the in-sample start; under a year is too short.
- Gate thresholds (`SETTINGS["gates"]`): DSR 0.95, absolute beta 0.75, permutation p 0.10,
  leaderboard correlation 0.75, out-of-sample Sharpe 1.2. Read them out and confirm each.
- Permutation method (`perm_method`): `days` shuffles whole days and tests timing; `signal`
  shuffles which stock gets which score and tests stock selection. Recommend `signal` when the
  campaign uses slow fields such as fundamentals, and say why.

### 5. Data, search space and agents

- Which fields formulas may use: price and volume only, or also the extra fields in
  `data.fields_path` (fundamentals, sector and industry labels, index membership, market
  state). If the folder does not exist yet, it has to be built first with
  `tools/build_fields.py`; read `BUILD_REPORT.md` to the person before using it.
- Search space (`SETTINGS["search"]`): any functions or fields to allow or exclude, which
  territories to draw from, and the longest formula.
- How many agents per round, how many formulas each, and which model (`SETTINGS["agents"]`).
- How many rounds (`run.max_rounds`, or `loop --rounds N`).

**[not built]:** analyst estimates, insider and holdings data, historical (point-in-time)
sector labels, per-stock borrow costs, more than one formula per strategy.

### Then

1. Copy `campaign.py` (or `campaign_research.example.py` on the research computer) to a new
   name and write the answers into its `SETTINGS`, with its own `workdir`.
2. Run `python <script>.py check` and fix anything it reports.
3. Read the SETUP block that `check` prints back to the person in plain words: universe,
   allocation, constraints, custom constraints, windows, gates, search space.
4. Run `python <script>.py selftest`. It must pass.
5. Start the first round only after the person says yes.

## Adding a constraint the settings cannot express

Edit the `custom_constraints(weights, ctx)` function at the bottom of the campaign script and
set `USE_CUSTOM_CONSTRAINTS = True`. The script's comments explain every input and give five
worked examples to copy from.

1. Ask the person exactly what the constraint should do, including edge cases (what happens
   to the weight that is removed: left in cash, or spread over the rest?).
2. Write it using only `weights` and `ctx`. `ctx` gives the decision day and earlier:
   `ctx.signal`, `ctx.eligible`, `ctx.prev_target`, `ctx.field(name)`, `ctx.history(name, days)`.
   Do not read files, and do not reach for prices or dates outside `ctx`.
3. Return one finite weight per stock. The hard limits (`max_weight`, `max_gross`, the net
   exposure ceiling) are applied again afterwards, so the function cannot break them.
4. Run `python <script>.py selftest`. It replaces all data after several cut-off days with
   garbage and fails if any earlier decision changes. A constraint that looks ahead fails it.
   Do not start a campaign on a failing self-test, and do not edit the self-test to pass.
5. Run `python <script>.py check` and read the "Custom constraints" line and the rest of the
   setup back to the person. Describe in plain words what the function does.
6. The function is part of the campaign's identity. Changing it after the first round means a
   new campaign: copy the script and give it a new `workdir`.

If the constraint needs data the context does not offer (for example a field that is not in
the data), say so and stop. Do not load it from somewhere else.

## Rules while a campaign runs

- **The setup is frozen.** To change data, universe, allocation, constraints or the custom
  constraint function, start a new campaign in a new workdir. The store refuses a changed
  setup; do not work around it.
- **Out-of-sample is reserved.** Never show agents an out-of-sample result. Never use one to
  choose, tune or re-rank anything. One out-of-sample run per in-sample passer, and every run
  is counted. Do not run any backtest of your own on the out-of-sample window.
- **Do not loosen a gate to get passers.** An empty leaderboard is a result. If the person
  wants a threshold changed, that is their call and it is recorded in the script.
- **Do not retry a failed idea.** A formula close to one that failed out of sample is rejected
  in-sample by design.
- **Do not edit the store by hand.** `runs/<name>/kumori.db` is the record of every trial.
- **Leave the v1 loop alone.** Do not edit or restart anything in the v1 repository.
- **Report plainly after each round:** formulas received, rejected as repeats, backtested, how
  many stopped at each gate, leaderboard changes, out-of-sample runs used. Say what was not
  verified.
- **Play data proves plumbing only.** `sample_data/` is 97 surviving large caps from Yahoo.
  Never present a result on it as evidence about a strategy.
