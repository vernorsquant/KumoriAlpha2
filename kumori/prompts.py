"""Agent briefs and operator usage.

A brief tells one agent: how a formula is used (from the spec sheet), what gets accepted,
its territory and target, the language, which operators are over- and under-used, a slice
of the ideas already covered, and the leaderboard it must stay different from.
Out-of-sample numbers never appear in a brief.
"""
from __future__ import annotations

import collections
import random
from pathlib import Path

from .formula import DEFAULT, FUNCTIONS, NEW_FIELDS, NEW_FUNCTIONS, FormulaError
from .novelty import representatives

DOCS = {
    "ts_mean": "ts_mean(x, d)  average of x over the last d days",
    "ts_std": "ts_std(x, d)  standard deviation over d days",
    "ts_sum": "ts_sum(x, d)  sum over d days",
    "ts_min": "ts_min(x, d)  lowest value in d days",
    "ts_max": "ts_max(x, d)  highest value in d days",
    "ts_argmax": "ts_argmax(x, d)  position of the highest value in the window (1 = oldest day, d = today)",
    "ts_argmin": "ts_argmin(x, d)  position of the lowest value in the window",
    "ts_rank": "ts_rank(x, d)  where today's x sits among its last d values, 0 to 1",
    "ts_delta": "ts_delta(x, d)  x minus x d days ago",
    "ts_delay": "ts_delay(x, d)  x d days ago",
    "ts_corr": "ts_corr(x, y, d)  correlation of x and y over d days",
    "ts_cov": "ts_cov(x, y, d)  covariance over d days",
    "ts_skew": "ts_skew(x, d)  skewness over d days",
    "ts_kurt": "ts_kurt(x, d)  excess kurtosis over d days",
    "ts_product": "ts_product(x, d)  product over d days",
    "decay_linear": "decay_linear(x, d)  weighted average over d days, recent days weigh more",
    "ts_count": "ts_count(x, d)  number of non-missing values in d days",
    "ts_zscore": "ts_zscore(x, d)  (x - its d-day mean) / its d-day standard deviation",
    "ts_ema": "ts_ema(x, d)  exponential moving average with span d",
    "ts_ir": "ts_ir(x, d)  d-day mean divided by d-day standard deviation",
    "ts_downside_std": "ts_downside_std(x, d)  volatility of the negative values only",
    "ts_max_drawdown": "ts_max_drawdown(x, d)  worst peak-to-trough fall of a price-like x in d days (positive number)",
    "ts_slope": "ts_slope(x, d)  slope of the straight trend line through the last d values",
    "ts_r2": "ts_r2(x, d)  how well that trend line fits, 0 to 1",
    "ts_median": "ts_median(x, d)  median over d days",
    "ts_quantile": "ts_quantile(x, d, q)  q-th quantile over d days, q between 0 and 1",
    "ts_autocorr": "ts_autocorr(x, d, lag)  correlation of x with itself lag days earlier, over d days",
    "ts_mean_if": "ts_mean_if(x, cond, d)  average of x over the days in the window where cond is true",
    "ts_beta": "ts_beta(x, y, d)  slope of x on y over d days; ts_beta(returns, mkt, d) is market beta",
    "ts_resid": "ts_resid(x, y, d)  today's x with the part explained by y removed; ts_resid(returns, mkt, d) is the stock-specific return",
    "days_since": "days_since(cond)  days since cond was last true (0 = true today)",
    "hump": "hump(x, t)  keeps its previous value until x moves by more than t",
    "rank": "rank(x)  rank across stocks today, 0 to 1",
    "zscore": "zscore(x)  standardized across stocks today",
    "demean": "demean(x)  x minus today's average across stocks",
    "scale": "scale(x)  x divided by today's sum of absolute values",
    "winsorize": "winsorize(x, k)  clips today's values to k standard deviations across stocks",
    "bucket": "bucket(x, n)  today's bucket 1..n by rank across stocks",
    "neutralize": "neutralize(x, y)  each day, the part of x not explained by y across stocks",
    "peer_mean": "peer_mean(x, d, k)  average of x over the k stocks whose returns moved most like this stock's over the last d days",
    "group_rank": "group_rank(x, sector)  rank among the stocks of the same sector (or industry) today, 0 to 1",
    "group_neutralize": "group_neutralize(x, sector)  x minus today's average of x within the stock's sector (or industry)",
    "log": "log(x)", "abs": "abs(x)", "sign": "sign(x)", "power": "power(x, e)",
    "signed_power": "signed_power(x, e)  sign(x) * abs(x)^e", "clip": "clip(x, lo, hi)",
    "where": "where(cond, a, b)  a where cond is true, else b",
    "min": "min(a, b)", "max": "max(a, b)",
}
FIELD_DOCS = {
    "open": "open", "high": "high", "low": "low", "close": "close", "volume": "shares traded",
    "vwap": "(high + low + close) / 3", "returns": "close-to-close return", "log_returns": "log of that",
    "adv20": "average volume over 20 days (also adv5 adv10 adv15 adv30 adv40 adv50 adv60 adv81 adv120 adv150 adv180)",
    "mkt": "the benchmark's return today (same for every stock; use inside ts_beta, ts_resid, ts_mean_if, where)",
    "gap": "overnight return: open / yesterday's close - 1",
    "intraday": "open-to-close return: close / open - 1",
    "range": "(high - low) / close", "dollar_volume": "close * volume",
    "amihud": "abs(returns) / dollar_volume, scaled: price move per dollar traded",
    "breadth_200d": "share of stocks above their own 200-day average today (same for every stock)",
    "breadth_up": "share of stocks that rose today (same for every stock)",
    "dispersion": "spread of today's returns across stocks (same for every stock)",
}
ADV_OTHERS = {f"adv{w}" for w in (5, 10, 15, 30, 40, 50, 60, 81, 120, 150, 180)}


def operator_usage(store, lang=None) -> dict:
    """How often each function and field of the search space appears in tested formulas."""
    lang = lang or DEFAULT
    rows = store.trials("status='tested'", cols="formula")
    funcs, fields = collections.Counter(), collections.Counter()
    for r in rows:
        try:
            f, d = lang.used(r["formula"])
        except FormulaError:
            continue
        funcs.update(f)
        fields.update(d)
    n = max(len(rows), 1)
    names = sorted((lang.fields | lang.labels) - ADV_OTHERS)
    return {
        "n": len(rows),
        "functions": [(k, funcs.get(k, 0), funcs.get(k, 0) / n)
                      for k in sorted(lang.functions, key=lambda k: (-funcs.get(k, 0), k))],
        "fields": [(k, fields.get(k, 0), fields.get(k, 0) / n)
                   for k in sorted(names, key=lambda k: (-fields.get(k, 0), k))],
    }


def usage_text(usage: dict, lang=None) -> tuple[str, list[str]]:
    """(text block, list of under-used names)."""
    lang = lang or DEFAULT
    items = usage["functions"] + usage["fields"]
    if usage["n"] == 0:
        extra = sorted((lang.fields | lang.labels) - set(FIELD_DOCS) - ADV_OTHERS)
        under = [k for k in NEW_FUNCTIONS + NEW_FIELDS if k in lang.functions or k in lang.fields] + extra
        return ("No formulas have been tested yet. Operators and fields that did not exist in the "
                "previous campaign: " + ", ".join(under) + "."), under
    most = [f"{k} ({share:.0%})" for k, c, share in sorted(items, key=lambda x: -x[1])[:10] if c]
    never = [k for k, c, _ in items if c == 0]
    rare = [f"{k} ({share:.0%})" for k, c, share in sorted(items, key=lambda x: x[1]) if 0 < share < 0.03][:15]
    under = never + [r.split(" ")[0] for r in rare]
    text = (f"Across {usage['n']} tested formulas.\n"
            f"  Most used (avoid leaning on these alone): {', '.join(most) or 'none'}\n"
            f"  Rarely used: {', '.join(rare) or 'none'}\n"
            f"  Never used: {', '.join(never) or 'none'}")
    return text, under


def _universe_text(spec) -> str:
    u = spec.universe
    s = {"all": "every stock in the data", "index": f"index members ({u.index_field}) on that day",
         "top_liquid": f"the {u.top_n} most liquid stocks on that day"}[u.mode]
    floors = []
    if u.min_price > 0:
        floors.append(f"price at least {u.min_price:g}")
    if u.min_dollar_volume > 0:
        floors.append(f"average daily dollar volume at least {u.min_dollar_volume:,.0f}")
    return s + (", with " + " and ".join(floors) if floors else "")


def _allocation_text(spec) -> str:
    a = spec.allocation
    if a.style == "signal_weighted":
        norm = {"raw": "the score itself", "rank": "the score's rank across stocks",
                "zscore": f"the score standardized across stocks and clipped at {a.zscore_clip:g}"}[a.normalize]
        if a.mode == "long_only":
            s = (f"Every {a.rebalance_days} trading days EVERY stock in the universe gets a weight in proportion to "
                 f"{norm}, shifted so the lowest-scored stock gets zero. The portfolio is long only.")
        else:
            s = (f"Every {a.rebalance_days} trading days EVERY stock in the universe gets a weight in proportion to "
                 f"{norm}, minus the day's average. Stocks above average are bought, stocks below are shorted, "
                 f"and the weights sum to zero.")
        s += (" THE SIZE OF A SCORE MATTERS, NOT JUST ITS ORDER: a stock scored twice as far from the average "
              "gets twice the weight. Your formula's output is the portfolio."
              if a.normalize != "rank" else
              " The whole ranking matters, not just the top few: a formula must order ALL stocks well.")
    else:
        how = {"equal": "equally weighted", "invvol": "weighted by 1 / volatility",
               "sqrt_tilt": "weighted by 1 / sqrt(volatility)", "signal": "weighted by rank"}[a.weighting]
        s = f"Every {a.rebalance_days} trading days the portfolio buys the {a.n_long} stocks with the HIGHEST score"
        if a.n_short:
            s += f" and shorts the {a.n_short} with the LOWEST score"
        s += f", {how}. Only the order of the scores matters."
    s += f" Costs are {a.cost_bps:g} bps per trade."
    if a.vol_target > 0:
        s += f" Total exposure is scaled toward {a.vol_target:.0%} annual volatility."
    return s + f" The universe is {_universe_text(spec)}."


def build_brief(spec, store, round: int, agent: int, territory: dict, target: str, out_file: Path,
                state: dict, rng: random.Random) -> str:
    g, d = spec.gates, spec.data
    lang = state.get("lang") or DEFAULT
    usage_block, under = usage_text(state["usage"], lang)
    reps = [r for r in state["reps"]]
    rng.shuffle(reps)
    shown = sorted(reps[:spec.novelty.max_clusters_shown], key=lambda r: -r["size"])
    covered = "\n".join(f"  - tried {r['size']}x: {r['formula']}" for r in shown) or "  (nothing yet)"
    board = "\n".join(f"  #{i + 1}: {e['formula']}" for i, e in enumerate(state["board"])) or "  (empty)"
    funcs = "\n".join(f"  {DOCS[k]}" for k in FUNCTIONS if k in lang.functions)
    docs = {**state.get("field_docs", {}), **FIELD_DOCS}
    names = [k for k in FIELD_DOCS if k in lang.fields] + sorted((lang.fields | lang.labels) - set(FIELD_DOCS) - ADV_OTHERS)
    fields = "\n".join(f"  {k}: {docs.get(k) or k}" + ("  (label: only inside group_rank / group_neutralize)"
                                                         if k in lang.labels else "") for k in names)
    bar = (f"So far {state['n_trials']} formulas covering {state['n_clusters']} distinct ideas have been tested. "
           f"The best in-sample Sharpe expected from that much searching by luck alone is about "
           f"{state['sr0']:.2f} a year, and a formula has to clear that bar with {spec.gates.dsr_min:.0%} confidence."
           if state["n_trials"] else "This is the first round, so the bar starts low and rises with every idea tried.")
    if spec.gates.is_sharpe_min > 0:
        bar = (f"Reach an in-sample Sharpe of at least {spec.gates.is_sharpe_min:g} a year AFTER trading costs "
               f"({spec.allocation.cost_bps:g} bps per trade, rebalanced every {spec.allocation.rebalance_days} trading days). "
               "Costs dominate fast formulas: slow, persistent scores (weeks to months) keep turnover low. "
               "A score that reshuffles most stocks at every rebalance loses its edge to costs."
               + (f" It must also be STABLE: positive in at least {spec.gates.min_positive_blocks} of {spec.gates.n_blocks} "
                  "equal blocks of the in-sample period. A steady moderate Sharpe beats a high one earned in a single stretch."
                  if spec.gates.min_positive_blocks > 0 else "")
               + (" Accepted formulas join a POOL that is combined into one strategy, so a formula that works for a "
                  "different reason than the pool members listed below is worth more than a stronger copy of one of them. "
                  "Use different data families: price path, volume and liquidity, fundamentals (value, quality, growth, "
                  "issuance), earnings days, sector-relative comparisons." if spec.gates.pool else "")
               + (f" The best Sharpe expected from luck alone over the {state['n_clusters']} ideas tried so far is about "
                  f"{state['sr0']:.2f}; the shuffle test below is what separates skill from luck." if state["n_trials"] else ""))
    n = spec.agents.per_agent
    return f"""YOUR TASK: write {n} NEW stock-ranking formulas, each a genuinely different idea.

HOW A FORMULA IS USED
A formula gives every stock a score every day from daily price and volume data. {_allocation_text(spec)}
You write the formula only. Portfolio size, weighting and rebalance period are fixed and are not yours to choose.
A score computed from data up to today's close is traded the next day. The language cannot look ahead.

WHAT GETS A FORMULA ACCEPTED (in-sample {d.in_sample[0]} to {d.in_sample[1]})
1. Beat the luck bar. {bar}
2. Absolute beta to {d.benchmark} below {g.beta_max:g}. A formula that just picks high-beta stocks in a rising market fails.
3. Survive a shuffle test: the same formula on history with the days shuffled must do clearly worse.
4. Daily returns less than {g.corr_max:g} correlated with every strategy on the leaderboard below.
Changing only numbers (windows, thresholds) in an earlier formula counts as the same formula and is rejected
automatically, as is any formula that ranks stocks nearly the same way as an existing idea.

YOUR TERRITORY ({territory['name']})
{territory['text']}

YOUR TARGET
{target}

LANGUAGE
Fields (the only names allowed):
{fields}
Functions (the only calls allowed). x, y are fields or expressions; d is a whole number of days; cond is a comparison:
{funcs}
Also: + - * / ** and comparisons < > <= >= == != and & | for conditions.

OPERATOR USAGE SO FAR
{usage_block}
Every formula you write must use at least one of: {', '.join(under[:25]) or 'any operator'}.

ALREADY COVERED: do not resubmit these or variants of them
{covered}

LEADERBOARD: the current portfolio. Yours must not behave like these
{board}

DESIGN RULES
- Feed rolling operators stationary, dimensionless inputs (ratios, returns, ranks), never raw price or volume levels.
- No hard absolute thresholds inside where() (for example ts_std(returns,21) < 0.02). Compare a stock with its own
  history or with other stocks instead.
- The edge must come from choosing between stocks, not from market exposure or leverage.
- Windows are whole numbers from 1 to 1260. Keep each formula under {lang.max_chars} characters.
- Write the idea first, then the formula that expresses it.

OUTPUT
Write ONE strict JSON file to {out_file}
It must be a JSON array of exactly {n} objects, each with two keys:
  "idea": one sentence saying why this should predict returns and why it is not just market beta
  "formula": the expression
Check that the file parses as JSON with exactly {n} objects before finishing.
"""
