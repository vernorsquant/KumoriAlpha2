"""KumoriAlpha v2 campaign script: the one file that defines and runs a campaign.

    python campaign.py check        print the whole setup in plain words and validate it
    python campaign.py selftest     prove the setup and custom_constraints do not look ahead
    python campaign.py loop         run rounds (see [run] max_rounds), or: round, oos, status,
                                    dashboard, rescore, usage, backtest "<formula>" --perm N

One campaign = one copy of this file. To start a different campaign, copy the file, change
SETTINGS (give it a new workdir) and run the copy.

Once the first round has run, the universe, allocation, constraints and custom_constraints are
frozen: the store refuses to continue if they change, because old and new trials would not be
comparable. Gates, search space and agent settings may be adjusted between rounds.

RESEARCH COMPUTER TEMPLATE. Copy to a new name, check every line marked CHECK, then run
`python <copy>.py check`. The [lean] and data paths are the ones v1 used.
"""

import os as _os
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))   # repo root, for `import kumori`

SETTINGS = {
    "run": {
        "name": "namazu-drill",
        "workdir": "run",                        # database, rounds, LEAN jobs and dashboard go here
        "max_rounds": 0,                   # loop stops after this many rounds; 0 = until a STOP file appears
    },

    # ------------------------------------------------------------------ data
    "data": {
        "path": "/root/workspace/KumoriAlpha2/data/prices_pit/equity/usa/daily",   # 1,988 names: every domestic common stock that was top-570 by dollar volume in some half-year since 2002 (tools/build_universe_pit.py)
        "format": "lean_zip",
        "price_scale": 1,                  # CHECK: `check` warns if prices look wrong
        "benchmark": "SPY",
        "in_sample": ["2005-01-01", "2019-12-31"],     # mining window: includes the 2008 crash and the 2009 rebound, so a formula must have lived through a crisis
        "validation": ["2020-01-01", "2022-12-31"],    # held back; used once per combined strategy
        "out_of_sample": ["2023-01-01", "2026-08-14"],
        "max_tickers": 0,                  # 0 = all
        "fields_path": "/root/workspace/KumoriAlpha2/data/fields_pit",   # fundamentals, labels, market state on the new grid (no insider/13F: they start in 2008/2013 and tested at zero)
    },

    # -------------------------------------------------------------- universe
    # Which stocks may be held and compared, decided each day from data up to that day.
    "universe": {
        "mode": "top_liquid",              # all | index (needs index_field) | top_liquid
        "index_field": "in_sp500",         # index mode: 0/1 extra field, 1 = member that day
        "top_n": 450,                       # re-picked every day from trailing volume; kept below the 570 used to load names so the pick is never limited by what was loaded
        "liquidity_window": 60,            # days of average dollar volume that define "liquid"
        "min_price": 0.0,                  # off: prices are split-adjusted, so a price floor would drop later big winners (Apple was under $3 adjusted in 2005)
        "min_dollar_volume": 0.0,          # average daily dollars; 0 = off
    },

    # ---------------------------------------------------------- search space
    # What the agents may write. Empty list = everything available.
    "search": {
        "functions": [],                   # allow only these functions
        "fields": [],                      # allow only these fields
        "exclude_functions": [],
        "exclude_fields": [],
        "territories": ["hl_relationship", "open_close_struct", "delay_price_shapes", "volprice_corr", "highlow_trend", "liq_improve", "skew_term", "range_percentile", "vp_divergence", "longhorizon_rev", "adv_term", "intra_range_vol", "ret_skew_pairs", "price_path_entropy", "vol_regime_shapes", "gap_decomp_grid", "gap_decomp_cond", "gap_events_v2", "asym_dd_v2", "vr_volshape_v2", "gap_overnight", "variance_ratio", "volume_shape", "range_semivar", "drawdown_geometry", "residual_momentum", "beta_structure", "peer_relative", "event_time", "trend_quality", "downside_risk", "conditional_means", "liquidity_impact", "distribution_shape", "serial_dependence", "neutralized_classics", "smooth_states"],   # all except the three insider/holdings territories (those fields are not in this data)
        "max_chars": 700,                  # longest formula accepted
    },

    # ------------------------------------------------------------ allocation
    # How a formula's scores become a portfolio.
    "allocation": {
        "style": "signal_weighted",                 # top_n: hold the best (and worst) few | signal_weighted: weight every stock by its score
        "mode": "market_neutral",          # long_only | long_short | market_neutral
        "n_long": 50,                       # top_n only
        "n_short": 50,                      # top_n only
        "weighting": "equal",              # top_n only: equal | invvol | sqrt_tilt | signal (by rank)
        "normalize": "zscore",               # signal_weighted only: raw | rank | zscore
        "zscore_clip": 3.0,                # signal_weighted with zscore
        "rebalance_days": 21,
        "gross_long": 1.0,
        "gross_short": 1.0,
        "vol_target": 0.10,                # annualized fraction (0.15 = 15%); 0 = off
        "vol_window": 63,
        "vol_floor": 0.2,
        "vol_cap": 1.4,
        "execution": "next_open",          # score from the close of day t trades at the open of t+1 (how LEAN fills)
        "cost_bps": 10,
        "margin_rate": 0.0,                # annual interest on borrowed cash
        "short_borrow_rate": 0.005,         # annual fee on short value
    },

    # ----------------------------------------------------------- constraints
    # Simple limits. Anything these cannot express goes in custom_constraints below.
    "constraints": {
        "max_weight": 0.02,                # largest absolute weight of one name; excess is redistributed
        "max_gross": 3.0,                  # long + short, after vol targeting
        "net_exposure": [-0.1, 0.1],          # the constraint function below leaves the book dollar-neutral
        "max_turnover": 0.25,              # per rebalance, one-way fraction; 0 = off
    },

    # ----------------------------------------------------------------- gates
    "gates": {
        "dsr_min": 0.0,                    # DSR gate off by user decision 2026-12-02 (goal: Sharpe 1); DSR still computed and shown
        # All gates below are kappa-ford's, unchanged (2026-12-03). Nothing was loosened after its three failed validations.
        "is_sharpe_min": 0.5,              # pool entry: moderate but stable beats a lucky peak
        "min_positive_blocks": 4,          # positive in at least 4 of 5 three-year blocks of the mining window (2005-07, 2008-10, 2011-13, 2014-16, 2017-19)
        "n_blocks": 5,
        "pool": True,                      # passers are combined (kumori/compose.py), never sent out of sample alone
        "combo_sharpe_min": 1.2,
        "val_sharpe_min": 0.8,
        "beta_max": 0.75,                  # absolute beta to the benchmark
        "perm_p_max": 0.10,
        "perm_runs": 100,                   # was 1000; ~1 h per passer on 1,500 names. Threshold p<0.10 unchanged
        "perm_method": "signal",            # days: shuffle whole days | signal: shuffle which stock gets which score
        "corr_max": 0.75,
        "oos_sharpe_min": 1.0,             # user goal: Sharpe 1
        "cluster_corr": 0.5,               # strategies above this correlation count as one idea
        "detone": True,
    },

    "novelty": {
        "signal_corr_max": 0.9,
        "max_clusters_shown": 40,
    },

    # ---------------------------------------------------------------- agents
    "agents": {
        "mode": "command",                 # real LLM agents
        "count": 5,
        "per_agent": 20,
        "model": "claude-opus-5-5",
        "reasoning": "low",
        "command": ('/usr/local/lib/hermes-agent/.hermes/bin/hermes chat --provider anthropic -m {model} --reasoning {reasoning} --ignore-rules '
                    '-q "Read {brief} and follow it exactly. Use the read_file and write_file tools."'),
        "timeout_min": 45,
        "min_delivered": 3,
        "retries": 8,
        "backoff_min": 15,
    },

    # ------------------------------------------------------------------ LEAN
    "lean": {
        "engine_only": False,              # False = a real LEAN run decides the out-of-sample gate
        "launcher": "/root/Lean/Launcher/bin/Release/QuantConnect.Lean.Launcher.dll",   # CHECK
        "python_dll": "/root/.local/share/uv/python/cpython-3.11.15-linux-x86_64-gnu/lib/libpython3.11.so.1.0",   # CHECK
        "python_path": "/root/Lean/Algorithm/bin/Release:/root/workspace/KumoriAlpha/lean_py311/lib/python3.11/site-packages",   # CHECK
        "data_folder": "/root/workspace/KumoriAlpha/data",   # CHECK: LEAN data root (holds equity/usa/daily)
        "cash": 100000000,               # 100M: with 100k, a 0.1% position is under one share and LEAN skips it
        "timeout_s": 1500,
        "parallel": 2,
        "mode": "cloud",                   # out-of-sample on QuantConnect cloud (the final say); "local" = LEAN here
        "cloud_organization": open(_os.path.expanduser("~/.lean/qc_organization")).read().strip(),   # kept out of the repo
        "cloud_credentials": "~/.lean/credentials",
    },
}


# =====================================================================================
# CUSTOM CONSTRAINTS
# Edit this function to add a constraint the settings above cannot express, then set
# USE_CUSTOM_CONSTRAINTS = True and run `python campaign.py selftest`.
#
# It is called at every rebalance, after the universe, allocation style and max_weight have
# produced the target weights, and before the hard limits (max_weight, max_gross, net
# exposure) are applied one last time. So whatever it returns still cannot break those limits.
#
#   weights   numpy array, one target weight per stock (positive = long, negative = short).
#             Same order as ctx.tickers. Change it and return it.
#   ctx       what is known on the decision day. It cannot see the future:
#     ctx.date                 the decision day
#     ctx.tickers              list of ticker names
#     ctx.signal               the formula's score per stock (NaN = no score)
#     ctx.eligible             True where the stock is in the universe and has a score
#     ctx.prev_target          the weights set at the previous rebalance
#     ctx.field("close")       any field's value per stock on the decision day
#                              ("close", "volume", "dollar_volume", "sector", "in_sp500", ...)
#     ctx.history("returns", 60)   the last 60 days of a field, up to the decision day (60 x stocks)
#     ctx.label_names("sector")    code -> name for a label field
#
# RULES
#   - Return one finite number per stock. Use only `weights` and `ctx`.
#   - Do not read files or use dates/prices from outside ctx: that is how look-ahead gets in.
#   - After any edit run `python campaign.py selftest`. It replaces all data after a cut-off
#     day with garbage and fails if any earlier weight changes.
#   - Editing this function after a campaign has started makes it a different campaign: use a
#     copy of this file with a new workdir.
#
# EXAMPLES (copy the body you need into the function)
#
#   # 1. No sector above 30% of the long side
#   sector = ctx.field("sector")
#   longs = weights.clip(min=0)
#   for code in np.unique(sector[np.isfinite(sector)]):
#       inside = sector == code
#       total = longs[inside].sum()
#       cap = 0.30 * longs.sum()
#       if total > cap:
#           weights[inside & (weights > 0)] *= cap / total
#
#   # 2. Never hold a stock that fell more than 30% in the last 20 days
#   crashed = ctx.history("close", 21)
#   weights[(crashed[-1] / crashed[0] - 1) < -0.30] = 0.0
#
#   # 3. Sector-neutral long-short book: each sector's weights sum to zero
#   sector = ctx.field("sector")
#   for code in np.unique(sector[np.isfinite(sector)]):
#       inside = (sector == code) & (weights != 0)
#       if inside.sum() > 1:
#           weights[inside] -= weights[inside].mean()
#
#   # 4. Skip a rebalance when the market fell more than 5% in the past week (keep old weights)
#   if ctx.history("mkt", 5).sum(axis=0)[0] < -0.05:
#       return ctx.prev_target
#
#   # 5. Exclusion list
#   banned = {"XOM", "CVX"}
#   weights[[t in banned for t in ctx.tickers]] = 0.0
# =====================================================================================

import numpy as np  # noqa: E402  (used by custom_constraints)

USE_CUSTOM_CONSTRAINTS = True


def custom_constraints(weights, ctx):
    """Market- and sector-neutral book. On the names held, the weights are regressed on a
    constant, market beta (252-day slope on the market return) and sector membership, and only
    the part those do not explain is kept; the book is then scaled back to the gross it had.
    So the book has no net dollar, market or sector bet. (The stricter version that also removed
    volatility, size and profitability left too little: 8 of 62 earlier pool formulas survived.)
    Everything comes from ctx (decision day and earlier). Books under 50 names are left as is."""
    w = weights.copy()
    live = np.flatnonzero(w != 0)
    if len(live) < 50:
        return w
    r = np.nan_to_num(ctx.history("returns", 252))
    m = ctx.history("mkt", 252)[:, 0]
    mm = m - m.mean()
    beta = ((mm @ (r - r.mean(0))) / (mm @ mm + 1e-12))[live]
    X = [np.ones(len(live)), np.clip((beta - beta.mean()) / (beta.std() + 1e-12), -3, 3)]
    sector = ctx.field("sector")[live]
    codes = np.unique(sector[np.isfinite(sector)])
    for c in codes[1:]:                                   # one sector is covered by the constant
        d = (sector == c).astype(float)
        if d.sum() >= 5:
            X.append(d)
    X = np.column_stack(X)
    g0 = np.abs(w[live]).sum()
    coef, *_ = np.linalg.lstsq(X, w[live], rcond=None)
    wn = w[live] - X @ coef
    g1 = np.abs(wn).sum()
    if g1 > 0:
        wn *= g0 / g1
    w[live] = wn
    return w


# fields the function reads; validation and cloud runs load them next to the formula's own fields
custom_constraints.fields = ["sector"]


if __name__ == "__main__":
    import sys
    from kumori.cli import run_campaign
    sys.exit(run_campaign(SETTINGS, custom_constraints if USE_CUSTOM_CONSTRAINTS else None, script=__file__))
