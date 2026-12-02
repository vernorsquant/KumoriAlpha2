"""The universe: which stocks may be held, and compared with each other, on each day.

The mask for day t is built only from data up to day t, so it can be used for a decision
made at that day's close.
  all         every ticker with a price that day
  index       tickers whose index field (for example in_sp500) is 1 that day
  top_liquid  the top_n tickers by average dollar volume over liquidity_window days
Minimum price and minimum average dollar volume apply on top of any mode.
"""
from __future__ import annotations

import numpy as np

from . import ops


def universe_mask(panel, spec) -> np.ndarray:
    """Boolean days x stocks array, True where the stock is in the universe that day."""
    u = spec.universe
    close = panel.close
    with np.errstate(invalid="ignore"):
        m = np.isfinite(close) & (close > 0)
        if u.min_price > 0:
            m &= close >= u.min_price
        liq = None
        if u.min_dollar_volume > 0 or u.mode == "top_liquid":
            liq = ops.ts_mean(panel.field("dollar_volume"), u.liquidity_window)
        if u.min_dollar_volume > 0:
            m &= np.nan_to_num(liq, nan=0.0) >= u.min_dollar_volume
        if u.mode == "index":
            if u.index_field not in panel.extra:
                raise ValueError(f"universe mode 'index' needs the extra field '{u.index_field}', "
                                 f"which is not in the data")
            m &= np.nan_to_num(panel.field(u.index_field), nan=0.0) > 0.5
        elif u.mode == "top_liquid":
            score = np.where(m & np.isfinite(liq), liq, -np.inf)
            n = min(u.top_n, score.shape[1])
            # the n-th largest liquidity on each day is the cut-off for that day
            cut = -np.partition(-score, n - 1, axis=1)[:, n - 1:n]
            m &= (score >= cut) & np.isfinite(score)
    return m
