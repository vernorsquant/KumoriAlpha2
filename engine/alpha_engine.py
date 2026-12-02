"""
Alpha Engine — WorldQuant-Style Formulaic Alpha Library
=======================================================

A standalone library for computing formulaic trading alphas.
Pass in an HDF5 file (or DataFrames) containing OHLCV price matrices,
write one-liner alpha expressions, and get signal matrices back.

Usage:
    from alpha_engine import AlphaEngine

    engine = AlphaEngine.from_hdf("sp500_ohlcv.h5")

    # Evaluate a formula string:
    signal = engine.eval("rank(ts_delta(close, 5))")

    # Or call a pre-built alpha:
    signal = engine.alpha001()

    # Convert continuous signal to boolean entries:
    entries = engine.to_boolean(signal, threshold=0.0)

Dependencies: numpy, pandas, scipy (optional, for rankdata speedup)
"""

from __future__ import annotations

import ast
import operator as _operator
import warnings
from typing import Optional, Union

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 1 — OPERATOR LIBRARY (pure functions on DataFrames)
# ═══════════════════════════════════════════════════════════════════════════════
# Every function takes/returns pd.DataFrame (dates × tickers).
# This is what makes them composable.
# ═══════════════════════════════════════════════════════════════════════════════


# ── Time-Series Operators (per-ticker, along time axis) ──────────────────────

def ts_mean(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling mean over d days."""
    return df.rolling(d, min_periods=d).mean()


def ts_std(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling standard deviation over d days."""
    return df.rolling(d, min_periods=d).std()


def ts_sum(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling sum over d days."""
    return df.rolling(d, min_periods=d).sum()


def ts_min(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling min over d days."""
    return df.rolling(d, min_periods=d).min()


def ts_max(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling max over d days."""
    return df.rolling(d, min_periods=d).max()


def ts_argmax(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Index of rolling max (how many days ago the max occurred)."""
    return df.rolling(d, min_periods=d).apply(np.argmax, raw=True) + 1


def ts_argmin(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Index of rolling min (how many days ago the min occurred)."""
    return df.rolling(d, min_periods=d).apply(np.argmin, raw=True) + 1


def ts_rank(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Percentile rank within rolling window of d days."""
    def _rank_last(x):
        last = x[-1]
        if np.isnan(last):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        # Average rank of the final value among the non-NaN window values
        # (ties averaged, matching scipy.stats.rankdata's default), normalized
        # to (0, 1]. Pure numpy so scipy stays optional as documented.
        return (np.sum(valid < last) + (np.sum(valid == last) + 1) / 2.0) / valid.size
    return df.rolling(d, min_periods=d).apply(_rank_last, raw=True)


def ts_delta(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """df - df.shift(d)"""
    return df.diff(d)


def ts_delay(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """df.shift(d) — lagged values."""
    return df.shift(d)


def ts_corr(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling pairwise correlation between x and y over d days."""
    return x.rolling(d, min_periods=d).corr(y)


def ts_cov(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling pairwise covariance between x and y over d days."""
    return x.rolling(d, min_periods=d).cov(y)


def ts_skew(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling skewness over d days."""
    return df.rolling(d, min_periods=d).skew()


def ts_kurt(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling kurtosis over d days."""
    return df.rolling(d, min_periods=d).kurt()


def ts_product(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling product over d days."""
    return df.rolling(d, min_periods=d).apply(np.prod, raw=True)


def decay_linear(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Linearly-weighted moving average. Weight = [1, 2, ..., d] / sum."""
    weights = np.arange(1, d + 1, dtype=float)
    weights = weights / weights.sum()

    def _wma(x):
        if np.isnan(x).any():
            return np.nan
        return np.dot(x, weights)

    return df.rolling(d, min_periods=d).apply(_wma, raw=True)


def ts_count(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """Count of non-NaN values in rolling window."""
    return df.rolling(d, min_periods=1).count()


# ── Cross-Sectional Operators (per-day, across tickers) ──────────────────────

def rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank (0→1) per day."""
    return df.rank(axis=1, pct=True)


def zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score per day."""
    mean = df.mean(axis=1)
    std = df.std(axis=1)
    return df.sub(mean, axis=0).div(std.replace(0, np.nan), axis=0)


def scale(df: pd.DataFrame, a: float = 1.0) -> pd.DataFrame:
    """Scale so that sum(abs(df)) = a per day."""
    abs_sum = df.abs().sum(axis=1).replace(0, np.nan)
    return df.mul(a).div(abs_sum, axis=0)


def demean(df: pd.DataFrame) -> pd.DataFrame:
    """Subtract cross-sectional mean per day."""
    return df.sub(df.mean(axis=1), axis=0)


# ── Element-wise Operators ───────────────────────────────────────────────────

def log(df: pd.DataFrame) -> pd.DataFrame:
    """Natural log (element-wise)."""
    return np.log(df.replace(0, np.nan))


def abs_(df: pd.DataFrame) -> pd.DataFrame:
    """Absolute value (element-wise)."""
    return df.abs()


def sign(df: pd.DataFrame) -> pd.DataFrame:
    """Sign function (element-wise): -1, 0, or +1."""
    return np.sign(df)


def signed_power(df: pd.DataFrame, e: float) -> pd.DataFrame:
    """sign(df) * abs(df)^e"""
    return np.sign(df) * np.power(df.abs(), e)


def clip(df: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    """Clip values to [lo, hi]."""
    return df.clip(lower=lo, upper=hi)


def where(cond: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Ternary: a where cond is True, else b."""
    a_aligned = a if isinstance(a, (int, float)) else a.reindex_like(cond)
    b_aligned = b if isinstance(b, (int, float)) else b.reindex_like(cond)
    if isinstance(a_aligned, (int, float)):
        result = pd.DataFrame(b_aligned, index=cond.index, columns=cond.columns)
        result[cond] = a_aligned
        return result
    if isinstance(b_aligned, (int, float)):
        result = pd.DataFrame(a_aligned, index=cond.index, columns=cond.columns)
        result[~cond] = b_aligned
        return result
    return a_aligned.where(cond, b_aligned)


def power(df: pd.DataFrame, e: float) -> pd.DataFrame:
    """Element-wise power."""
    return np.power(df, e)


def min_(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Element-wise minimum of two DataFrames."""
    if isinstance(b, (int, float)):
        return a.clip(upper=b)
    return pd.DataFrame(np.minimum(a.values, b.values), index=a.index, columns=a.columns)


def max_(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Element-wise maximum of two DataFrames."""
    if isinstance(b, (int, float)):
        return a.clip(lower=b)
    return pd.DataFrame(np.maximum(a.values, b.values), index=a.index, columns=a.columns)


# Aliases matching the paper's notation
stddev = ts_std
sma = ts_mean
correlation = ts_corr
covariance = ts_cov
delta = ts_delta
delay = ts_delay
product = ts_product


# Whitelist of allowed function names → callables
_ALLOWED_FUNCTIONS = {
    "ts_mean": ts_mean, "sma": ts_mean,
    "ts_std": ts_std, "stddev": ts_std,
    "ts_sum": ts_sum,
    "ts_min": ts_min, "ts_max": ts_max,
    "ts_argmax": ts_argmax, "ts_argmin": ts_argmin,
    "ts_rank": ts_rank,
    "ts_delta": ts_delta, "delta": ts_delta,
    "ts_delay": ts_delay, "delay": ts_delay,
    "ts_corr": ts_corr, "correlation": ts_corr,
    "ts_cov": ts_cov, "covariance": ts_cov,
    "ts_skew": ts_skew, "ts_kurt": ts_kurt,
    "ts_product": ts_product, "product": ts_product,
    "decay_linear": decay_linear,
    "ts_count": ts_count,
    "rank": rank, "zscore": zscore,
    "scale": scale, "demean": demean,
    "log": log, "abs": abs_, "sign": sign,
    "signed_power": signed_power, "power": power,
    "clip": clip,
    "where": where,
    "min": min_, "max": max_,
}

# Whitelist of allowed data field names
_ALLOWED_FIELDS = {
    "close", "open", "high", "low", "volume", "vwap",
    "returns", "log_returns",
    "adv5", "adv10", "adv15", "adv20", "adv30", "adv40",
    "adv50", "adv60", "adv81", "adv120", "adv150", "adv180",
}


# ═══════════════════════════════════════════════════════════════════════════════
# LAYER 2 — AlphaEngine CLASS
# ═══════════════════════════════════════════════════════════════════════════════


class AlphaEngine:
    """
    WorldQuant-style formulaic alpha engine.

    Pass in OHLCV price matrices (HDFStore, HDF5 path, dict, or DataFrames)
    and compute formulaic alphas using composable operators.

    Usage:
        engine = AlphaEngine(h5_store)  # or AlphaEngine.from_hdf("sp500_ohlcv.h5")
        signal = engine.eval("rank(ts_delta(close, 5))")
        entries = engine.to_boolean(signal)
    """

    def __init__(
        self,
        close: Union[pd.DataFrame, pd.HDFStore, dict, str] = None,
        open_: Optional[pd.DataFrame] = None,
        high: Optional[pd.DataFrame] = None,
        low: Optional[pd.DataFrame] = None,
        volume: Optional[pd.DataFrame] = None,
    ):
        from pathlib import Path

        # ── Handle HDFStore, File Path, or Dict input ──
        if isinstance(close, (str, Path)):
            store = pd.HDFStore(str(close), mode="r")
            try:
                self.close = store["close"].astype(float)
                self.open = store["open"].astype(float) if ("open" in store or "/open" in store) else self.close
                self.high = store["high"].astype(float) if ("high" in store or "/high" in store) else self.close
                self.low = store["low"].astype(float) if ("low" in store or "/low" in store) else self.close
                self.volume = store["volume"].astype(float) if ("volume" in store or "/volume" in store) else pd.DataFrame(
                    np.nan, index=self.close.index, columns=self.close.columns
                )
            finally:
                store.close()
        elif isinstance(close, pd.HDFStore):
            store = close
            self.close = store["close"].astype(float)
            self.open = store["open"].astype(float) if ("open" in store or "/open" in store) else self.close
            self.high = store["high"].astype(float) if ("high" in store or "/high" in store) else self.close
            self.low = store["low"].astype(float) if ("low" in store or "/low" in store) else self.close
            self.volume = store["volume"].astype(float) if ("volume" in store or "/volume" in store) else pd.DataFrame(
                np.nan, index=self.close.index, columns=self.close.columns
            )
        elif isinstance(close, dict):
            d = close
            self.close = d["close"].astype(float)
            self.open = d.get("open", self.close).astype(float)
            self.high = d.get("high", self.close).astype(float)
            self.low = d.get("low", self.close).astype(float)
            self.volume = d.get("volume", pd.DataFrame(np.nan, index=self.close.index, columns=self.close.columns)).astype(float)
        elif isinstance(close, pd.DataFrame):
            self.close = close.astype(float)
            self.open = open_.astype(float) if open_ is not None else self.close
            self.high = high.astype(float) if high is not None else self.close
            self.low = low.astype(float) if low is not None else self.close
            self.volume = volume.astype(float) if volume is not None else pd.DataFrame(
                np.nan, index=self.close.index, columns=self.close.columns
            )
        else:
            raise ValueError(f"Invalid input to AlphaEngine: {type(close)}. Expected HDFStore, path, dict, or DataFrame.")

        # ── Derived fields ──
        self.returns = self.close.pct_change()
        self.log_returns = np.log(self.close / self.close.shift(1))
        # Typical price as VWAP approximation (when no true VWAP available)
        self.vwap = (self.high + self.low + self.close) / 3.0
        # Average dollar volume proxies
        self.adv5 = ts_mean(self.volume, 5)
        self.adv10 = ts_mean(self.volume, 10)
        self.adv15 = ts_mean(self.volume, 15)
        self.adv20 = ts_mean(self.volume, 20)
        self.adv30 = ts_mean(self.volume, 30)
        self.adv40 = ts_mean(self.volume, 40)
        self.adv50 = ts_mean(self.volume, 50)
        self.adv60 = ts_mean(self.volume, 60)
        self.adv81 = ts_mean(self.volume, 81)
        self.adv120 = ts_mean(self.volume, 120)
        self.adv150 = ts_mean(self.volume, 150)
        self.adv180 = ts_mean(self.volume, 180)

    # ── Class Methods ────────────────────────────────────────────────────────

    @classmethod
    def from_hdf(cls, path: str) -> "AlphaEngine":
        """Load OHLCV data from an HDF5 file produced by prepare_data.py."""
        return cls(path)

    # ── Operator Methods (delegate to Layer 1) ───────────────────────────────
    # Exposed as methods for programmatic use: engine.rank(engine.ts_delta(...))

    def ts_mean(self, df, d): return ts_mean(df, d)
    def ts_std(self, df, d): return ts_std(df, d)
    def ts_sum(self, df, d): return ts_sum(df, d)
    def ts_min(self, df, d): return ts_min(df, d)
    def ts_max(self, df, d): return ts_max(df, d)
    def ts_argmax(self, df, d): return ts_argmax(df, d)
    def ts_argmin(self, df, d): return ts_argmin(df, d)
    def ts_rank(self, df, d): return ts_rank(df, d)
    def ts_delta(self, df, d): return ts_delta(df, d)
    def ts_delay(self, df, d): return ts_delay(df, d)
    def ts_corr(self, x, y, d): return ts_corr(x, y, d)
    def ts_cov(self, x, y, d): return ts_cov(x, y, d)
    def ts_skew(self, df, d): return ts_skew(df, d)
    def ts_kurt(self, df, d): return ts_kurt(df, d)
    def ts_product(self, df, d): return ts_product(df, d)
    def decay_linear(self, df, d): return decay_linear(df, d)
    def ts_count(self, df, d): return ts_count(df, d)
    def rank(self, df): return rank(df)
    def zscore(self, df): return zscore(df)
    def scale(self, df, a=1.0): return scale(df, a)
    def demean(self, df): return demean(df)
    def log(self, df): return log(df)
    def abs(self, df): return abs_(df)
    def sign(self, df): return sign(df)
    def signed_power(self, df, e): return signed_power(df, e)
    def clip(self, df, lo, hi): return clip(df, lo, hi)
    def where(self, cond, a, b): return where(cond, a, b)
    def power(self, df, e): return power(df, e)
    def min(self, a, b): return min_(a, b)
    def max(self, a, b): return max_(a, b)
    def stddev(self, df, d): return ts_std(df, d)
    def sma(self, df, d): return ts_mean(df, d)
    def correlation(self, x, y, d): return ts_corr(x, y, d)
    def covariance(self, x, y, d): return ts_cov(x, y, d)
    def delta(self, df, d): return ts_delta(df, d)
    def delay(self, df, d): return ts_delay(df, d)
    def product(self, df, d): return ts_product(df, d)

    # ── Signal Selection ─────────────────────────────────────────────────────

    @staticmethod
    def top_n(signal: pd.DataFrame, n: int = 20) -> pd.DataFrame:
        """
        Select the top N highest scoring stocks on each date.
        Returns a boolean DataFrame with True for top N stocks, False otherwise.
        """
        ranks = signal.rank(axis=1, ascending=False, method="first")
        return (ranks <= n) & signal.notna()

    @staticmethod
    def to_boolean(
        signal: pd.DataFrame,
        threshold: float = 0.0,
        method: str = "above",
    ) -> pd.DataFrame:
        """
        Convert a continuous signal matrix to boolean entries.

        Args:
            signal: Continuous signal DataFrame (dates × tickers).
            threshold: Cutoff value.
            method: 'above' (signal > threshold), 'below', 'abs_above',
                     'top_n' (top N stocks per day), 'top_pct' (top X%).

        Returns:
            Boolean DataFrame of the same shape.
        """
        if method == "above":
            return signal > threshold
        elif method == "below":
            return signal < threshold
        elif method == "abs_above":
            return signal.abs() > threshold
        elif method == "top_n":
            return AlphaEngine.top_n(signal, n=int(threshold))
        elif method == "top_pct":
            return signal.rank(axis=1, pct=True) >= (1.0 - threshold)
        else:
            raise ValueError(f"Unknown method: {method}")

    # ═════════════════════════════════════════════════════════════════════════
    # LAYER 3 — EXPRESSION PARSER (safe AST-based eval)
    # ═════════════════════════════════════════════════════════════════════════

    def eval(
        self,
        expr: str,
        normalize: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Parse and evaluate a formulaic alpha expression.

        Args:
            expr: Formula string, e.g. "rank(ts_delta(close, 5))"
            normalize: Optional post-processing: 'rank', 'zscore', 'scale'

        Returns:
            Signal matrix (dates × tickers DataFrame).
        """
        tree = ast.parse(expr, mode="eval")
        result = self._eval_node(tree.body)

        # Ensure result is a DataFrame
        if isinstance(result, (int, float)):
            result = pd.DataFrame(result, index=self.close.index, columns=self.close.columns)

        # Optional normalization
        if normalize == "rank":
            result = rank(result)
        elif normalize == "zscore":
            result = zscore(result)
        elif normalize == "scale":
            result = scale(result)

        return result

    def _eval_node(self, node: ast.AST):
        """Recursively evaluate an AST node (safe — whitelist only)."""

        # Numeric literals: 5, 0.5, -1
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Unsupported constant type: {type(node.value)}")

        # Negative numbers: -5, -0.5
        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            if isinstance(node.op, ast.USub):
                return -operand
            elif isinstance(node.op, ast.UAdd):
                return operand
            elif isinstance(node.op, ast.Invert):
                return ~operand
            elif isinstance(node.op, ast.Not):
                return ~operand
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")

        # Variable names: close, returns, volume, etc.
        if isinstance(node, ast.Name):
            name = node.id
            if name in _ALLOWED_FIELDS:
                return getattr(self, name)
            # Check for True/False
            if name == "True":
                return True
            if name == "False":
                return False
            raise ValueError(
                f"Unknown variable '{name}'. Allowed: {sorted(_ALLOWED_FIELDS)}"
            )

        # Function calls: rank(...), ts_delta(..., 5)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only simple function calls allowed (no methods or chained calls)")
            func_name = node.func.id
            if func_name not in _ALLOWED_FUNCTIONS:
                raise ValueError(
                    f"Unknown function '{func_name}'. Allowed: {sorted(_ALLOWED_FUNCTIONS.keys())}"
                )
            func = _ALLOWED_FUNCTIONS[func_name]
            args = [self._eval_node(arg) for arg in node.args]
            kwargs = {kw.arg: self._eval_node(kw.value) for kw in node.keywords}
            return func(*args, **kwargs)

        # Binary operations: +, -, *, /, **, <, >, etc.
        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            ops = {
                ast.Add: _operator.add,
                ast.Sub: _operator.sub,
                ast.Mult: _operator.mul,
                ast.Div: _operator.truediv,
                ast.FloorDiv: _operator.floordiv,
                ast.Mod: _operator.mod,
                ast.Pow: _operator.pow,
            }
            op_func = ops.get(type(node.op))
            if op_func is None:
                raise ValueError(f"Unsupported binary op: {type(node.op).__name__}")
            return op_func(left, right)

        # Comparisons: <, >, <=, >=, ==, !=
        if isinstance(node, ast.Compare):
            left = self._eval_node(node.left)
            ops = {
                ast.Lt: _operator.lt,
                ast.LtE: _operator.le,
                ast.Gt: _operator.gt,
                ast.GtE: _operator.ge,
                ast.Eq: _operator.eq,
                ast.NotEq: _operator.ne,
            }
            # Handle chained comparisons: a < b < c
            result = None
            current = left
            for op, comparator_node in zip(node.ops, node.comparators):
                comparator = self._eval_node(comparator_node)
                op_func = ops.get(type(op))
                if op_func is None:
                    raise ValueError(f"Unsupported comparison: {type(op).__name__}")
                comp_result = op_func(current, comparator)
                result = comp_result if result is None else (result & comp_result)
                current = comparator
            return result

        # Boolean operations: and, or
        if isinstance(node, ast.BoolOp):
            values = [self._eval_node(v) for v in node.values]
            if isinstance(node.op, ast.And):
                result = values[0]
                for v in values[1:]:
                    result = result & v
                return result
            elif isinstance(node.op, ast.Or):
                result = values[0]
                for v in values[1:]:
                    result = result | v
                return result

        # Ternary: a if cond else b  →  where(cond, a, b)
        if isinstance(node, ast.IfExp):
            cond = self._eval_node(node.test)
            a = self._eval_node(node.body)
            b = self._eval_node(node.orelse)
            return where(cond, a, b)

        raise ValueError(f"Unsupported expression: {ast.dump(node)}")

    # ═════════════════════════════════════════════════════════════════════════
    # 101 FORMULAIC ALPHAS (Kakushadze, 2015)
    # ═════════════════════════════════════════════════════════════════════════
    # Each method returns a continuous signal DataFrame (dates × tickers).
    # Formulas from: arXiv:1601.00991
    # ═════════════════════════════════════════════════════════════════════════

    def alpha001(self) -> pd.DataFrame:
        """rank(Ts_ArgMax(SignedPower(((returns < 0) ? stddev(returns, 20) : close), 2.), 5)) - 0.5"""
        cond = self.returns < 0
        inner = where(cond, ts_std(self.returns, 20), self.close)
        return rank(ts_argmax(signed_power(inner, 2.0), 5)) - 0.5

    def alpha002(self) -> pd.DataFrame:
        """-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6)"""
        return -1 * ts_corr(rank(ts_delta(log(self.volume), 2)), rank((self.close - self.open) / self.open), 6)

    def alpha003(self) -> pd.DataFrame:
        """-1 * correlation(rank(open), rank(volume), 10)"""
        return -1 * ts_corr(rank(self.open), rank(self.volume), 10)

    def alpha004(self) -> pd.DataFrame:
        """-1 * Ts_Rank(rank(low), 9)"""
        return -1 * ts_rank(rank(self.low), 9)

    def alpha005(self) -> pd.DataFrame:
        """rank((open - (sum(vwap, 10) / 10))) * (-1 * abs(rank((close - vwap))))"""
        return rank(self.open - ts_mean(self.vwap, 10)) * (-1 * abs_(rank(self.close - self.vwap)))

    def alpha006(self) -> pd.DataFrame:
        """-1 * correlation(open, volume, 10)"""
        return -1 * ts_corr(self.open, self.volume, 10)

    def alpha007(self) -> pd.DataFrame:
        """((adv20 < volume) ? ((-1 * ts_rank(abs(delta(close, 7)), 60)) * sign(delta(close, 7))) : (-1))"""
        cond = self.adv20 < self.volume
        true_val = -1 * ts_rank(abs_(ts_delta(self.close, 7)), 60) * sign(ts_delta(self.close, 7))
        false_val = -1.0
        return where(cond, true_val, pd.DataFrame(false_val, index=self.close.index, columns=self.close.columns))

    def alpha008(self) -> pd.DataFrame:
        """-1 * rank(((sum(open, 5) * sum(returns, 5)) - delay((sum(open, 5) * sum(returns, 5)), 10)))"""
        inner = ts_sum(self.open, 5) * ts_sum(self.returns, 5)
        return -1 * rank(inner - ts_delay(inner, 10))

    def alpha009(self) -> pd.DataFrame:
        """((0 < ts_min(delta(close, 1), 5)) ? delta(close, 1) :
           ((ts_max(delta(close, 1), 5) < 0) ? delta(close, 1) : (-1 * delta(close, 1))))"""
        d = ts_delta(self.close, 1)
        cond1 = ts_min(d, 5) > 0
        cond2 = ts_max(d, 5) < 0
        inner = where(cond2, d, -1 * d)
        return where(cond1, d, inner)

    def alpha010(self) -> pd.DataFrame:
        """rank(((0 < ts_min(delta(close, 1), 4)) ? delta(close, 1) :
                ((ts_max(delta(close, 1), 4) < 0) ? delta(close, 1) : (-1 * delta(close, 1)))))"""
        d = ts_delta(self.close, 1)
        cond1 = ts_min(d, 4) > 0
        cond2 = ts_max(d, 4) < 0
        inner = where(cond2, d, -1 * d)
        return rank(where(cond1, d, inner))

    def alpha011(self) -> pd.DataFrame:
        """((rank(ts_max((vwap - close), 3)) + rank(ts_min((vwap - close), 3))) * rank(delta(volume, 3)))"""
        diff = self.vwap - self.close
        return (rank(ts_max(diff, 3)) + rank(ts_min(diff, 3))) * rank(ts_delta(self.volume, 3))

    def alpha012(self) -> pd.DataFrame:
        """sign(delta(volume, 1)) * (-1 * delta(close, 1))"""
        return sign(ts_delta(self.volume, 1)) * (-1 * ts_delta(self.close, 1))

    def alpha013(self) -> pd.DataFrame:
        """-1 * rank(covariance(rank(close), rank(volume), 5))"""
        return -1 * rank(ts_cov(rank(self.close), rank(self.volume), 5))

    def alpha014(self) -> pd.DataFrame:
        """((-1 * rank(delta(returns, 3))) * correlation(open, volume, 10))"""
        return -1 * rank(ts_delta(self.returns, 3)) * ts_corr(self.open, self.volume, 10)

    def alpha015(self) -> pd.DataFrame:
        """-1 * sum(rank(correlation(rank(high), rank(volume), 3)), 3)"""
        return -1 * ts_sum(rank(ts_corr(rank(self.high), rank(self.volume), 3)), 3)

    def alpha016(self) -> pd.DataFrame:
        """-1 * rank(covariance(rank(high), rank(volume), 5))"""
        return -1 * rank(ts_cov(rank(self.high), rank(self.volume), 5))

    def alpha017(self) -> pd.DataFrame:
        """(((-1 * rank(ts_rank(close, 10))) * rank(delta(delta(close, 1), 1))) * rank(ts_rank((volume / adv20), 5)))"""
        return (-1 * rank(ts_rank(self.close, 10))) * rank(ts_delta(ts_delta(self.close, 1), 1)) * rank(ts_rank(self.volume / self.adv20, 5))

    def alpha018(self) -> pd.DataFrame:
        """-1 * rank(((stddev(abs((close - open)), 5) + (close - open)) + correlation(close, open, 10)))"""
        return -1 * rank(ts_std(abs_(self.close - self.open), 5) + (self.close - self.open) + ts_corr(self.close, self.open, 10))

    def alpha019(self) -> pd.DataFrame:
        """((-1 * sign(((close - delay(close, 7)) + delta(close, 7)))) * (1 + rank((1 + sum(returns, 250)))))"""
        return -1 * sign((self.close - ts_delay(self.close, 7)) + ts_delta(self.close, 7)) * (1 + rank(1 + ts_sum(self.returns, 250)))

    def alpha020(self) -> pd.DataFrame:
        """(((-1 * rank((open - delay(high, 1)))) * rank((open - delay(close, 1)))) * rank((open - delay(low, 1))))"""
        return (-1 * rank(self.open - ts_delay(self.high, 1))) * rank(self.open - ts_delay(self.close, 1)) * rank(self.open - ts_delay(self.low, 1))

    def alpha021(self) -> pd.DataFrame:
        """((mean(close,8)+stddev(close,8)) < mean(close,2)) ? -1 :
           ((mean(close,2) < (mean(close,8)-stddev(close,8))) ? 1 :
           ((1 < (volume/adv20)) | ((volume/adv20)==1)) ? 1 : -1)"""
        m8 = ts_mean(self.close, 8)
        s8 = ts_std(self.close, 8)
        m2 = ts_mean(self.close, 2)
        vol_ratio = self.volume / self.adv20

        ones = pd.DataFrame(1.0, index=self.close.index, columns=self.close.columns)
        neg_ones = pd.DataFrame(-1.0, index=self.close.index, columns=self.close.columns)

        cond1 = (m8 + s8) < m2
        cond2 = m2 < (m8 - s8)
        cond3 = (vol_ratio > 1) | (vol_ratio == 1)

        inner = where(cond3, ones, neg_ones)
        inner2 = where(cond2, ones, inner)
        return where(cond1, neg_ones, inner2)

    def alpha022(self) -> pd.DataFrame:
        """-1 * (delta(correlation(high, volume, 5), 5) * rank(stddev(close, 20)))"""
        return -1 * ts_delta(ts_corr(self.high, self.volume, 5), 5) * rank(ts_std(self.close, 20))

    def alpha023(self) -> pd.DataFrame:
        """((mean(high,20) < high) ? (-1 * delta(high, 2)) : 0)"""
        cond = ts_mean(self.high, 20) < self.high
        zeros = pd.DataFrame(0.0, index=self.close.index, columns=self.close.columns)
        return where(cond, -1 * ts_delta(self.high, 2), zeros)

    def alpha024(self) -> pd.DataFrame:
        """((((delta(mean(close,100),100)/delay(close,100)) <= 0.05) ? (-1*(close-ts_min(close,100))) : (-1*delta(close,3)))"""
        m100 = ts_mean(self.close, 100)
        cond = (ts_delta(m100, 100) / ts_delay(self.close, 100)) <= 0.05
        return where(cond, -1 * (self.close - ts_min(self.close, 100)), -1 * ts_delta(self.close, 3))

    def alpha025(self) -> pd.DataFrame:
        """rank(((((-1 * returns) * adv20) * vwap) * (high - close)))"""
        return rank(-1 * self.returns * self.adv20 * self.vwap * (self.high - self.close))

    def alpha026(self) -> pd.DataFrame:
        """-1 * ts_max(correlation(ts_rank(volume, 5), ts_rank(high, 5), 5), 3)"""
        return -1 * ts_max(ts_corr(ts_rank(self.volume, 5), ts_rank(self.high, 5), 5), 3)

    def alpha027(self) -> pd.DataFrame:
        """((0.5 < rank((sum(correlation(rank(volume), rank(vwap), 6), 2) / 2.0))) ? (-1) : 1)"""
        inner = rank(ts_sum(ts_corr(rank(self.volume), rank(self.vwap), 6), 2) / 2.0)
        ones = pd.DataFrame(1.0, index=self.close.index, columns=self.close.columns)
        neg_ones = pd.DataFrame(-1.0, index=self.close.index, columns=self.close.columns)
        return where(inner > 0.5, neg_ones, ones)

    def alpha028(self) -> pd.DataFrame:
        """scale(((correlation(adv20, low, 5) + ((high + low) / 2)) - close))"""
        return scale(ts_corr(self.adv20, self.low, 5) + (self.high + self.low) / 2 - self.close)

    def alpha029(self) -> pd.DataFrame:
        """(min(product(rank(rank(scale(log(sum(ts_min(rank(rank((-1*rank(delta((close-1),5))))),2),1))))),1),5)
         + ts_rank(delay((-1*returns),6),5))"""
        inner = rank(rank(scale(log(ts_sum(ts_min(rank(rank(-1 * rank(ts_delta(self.close - 1, 5)))), 2), 1)))))
        return min_(ts_product(inner, 1), pd.DataFrame(5.0, index=self.close.index, columns=self.close.columns)) + ts_rank(ts_delay(-1 * self.returns, 6), 5)

    def alpha030(self) -> pd.DataFrame:
        """(1/count(close,5)) * sum(sign(delta(close,1)) * volume * ((close - delay(close, 1)) / delay(close, 1)), 5) (simplified)"""
        d = ts_delta(self.close, 1)
        ret = d / ts_delay(self.close, 1)
        return (1.0 / 5.0) * ts_sum(sign(d) * self.volume * ret, 5)

    def alpha031(self) -> pd.DataFrame:
        """((rank(rank(rank(decay_linear((-1 * rank(rank(delta(close, 10)))), 10)))) +
          rank((-1 * delta(close, 3)))) + sign(scale(correlation(adv20, low, 12))))"""
        return (rank(rank(rank(decay_linear(-1 * rank(rank(ts_delta(self.close, 10))), 10))))
                + rank(-1 * ts_delta(self.close, 3))
                + sign(scale(ts_corr(self.adv20, self.low, 12))))

    def alpha032(self) -> pd.DataFrame:
        """scale(((sum(close, 7) / 7) - close)) + (20 * scale(correlation(vwap, delay(close, 5), 230)))"""
        return scale(ts_mean(self.close, 7) - self.close) + 20 * scale(ts_corr(self.vwap, ts_delay(self.close, 5), 230))

    def alpha033(self) -> pd.DataFrame:
        """rank((-1 * ((1 - (open / close))^1)))"""
        return rank(-1 * (1 - self.open / self.close))

    def alpha034(self) -> pd.DataFrame:
        """rank(((1 - rank((stddev(returns, 2) / stddev(returns, 5)))) + (1 - rank(delta(close, 1)))))"""
        return rank(1 - rank(ts_std(self.returns, 2) / ts_std(self.returns, 5)) + (1 - rank(ts_delta(self.close, 1))))

    def alpha035(self) -> pd.DataFrame:
        """((Ts_Rank(volume, 32) * (1 - Ts_Rank(((close + high) - low), 16))) * (1 - Ts_Rank(returns, 32)))"""
        return ts_rank(self.volume, 32) * (1 - ts_rank(self.close + self.high - self.low, 16)) * (1 - ts_rank(self.returns, 32))

    def alpha036(self) -> pd.DataFrame:
        """2.21 * rank(correlation((close - open), delay(volume, 1), 15)) +
          0.7 * rank((open - close)) + 0.73 * rank(Ts_Rank(delay((-1 * returns), 6), 5)) +
          rank(abs(correlation(vwap, adv20, 6))) + (0.6 * rank((((sum(close, 200) / 200) - open) * (close - open))))"""
        return (2.21 * rank(ts_corr(self.close - self.open, ts_delay(self.volume, 1), 15))
                + 0.7 * rank(self.open - self.close)
                + 0.73 * rank(ts_rank(ts_delay(-1 * self.returns, 6), 5))
                + rank(abs_(ts_corr(self.vwap, self.adv20, 6)))
                + 0.6 * rank((ts_mean(self.close, 200) - self.open) * (self.close - self.open)))

    def alpha037(self) -> pd.DataFrame:
        """rank(correlation(delay((open - close), 1), close, 200)) + rank((open - close))"""
        return rank(ts_corr(ts_delay(self.open - self.close, 1), self.close, 200)) + rank(self.open - self.close)

    def alpha038(self) -> pd.DataFrame:
        """((-1 * rank(Ts_Rank(close, 10))) * rank((close / open)))"""
        return -1 * rank(ts_rank(self.close, 10)) * rank(self.close / self.open)

    def alpha039(self) -> pd.DataFrame:
        """((-1 * rank((delta(close, 7) * (1 - rank(decay_linear((volume / adv20), 9)))))) * (1 + rank(sum(returns, 250))))"""
        return (-1 * rank(ts_delta(self.close, 7) * (1 - rank(decay_linear(self.volume / self.adv20, 9))))
                * (1 + rank(ts_sum(self.returns, 250))))

    def alpha040(self) -> pd.DataFrame:
        """((-1 * rank(stddev(high, 10))) * correlation(high, volume, 10))"""
        return -1 * rank(ts_std(self.high, 10)) * ts_corr(self.high, self.volume, 10)

    def alpha041(self) -> pd.DataFrame:
        """(((high * low)^0.5) - vwap)"""
        return np.power(self.high * self.low, 0.5) - self.vwap

    def alpha042(self) -> pd.DataFrame:
        """(rank((vwap - close)) / rank((vwap + close)))"""
        return rank(self.vwap - self.close) / rank(self.vwap + self.close)

    def alpha043(self) -> pd.DataFrame:
        """ts_rank((volume / adv20), 20) * ts_rank((-1 * delta(close, 7)), 8)"""
        return ts_rank(self.volume / self.adv20, 20) * ts_rank(-1 * ts_delta(self.close, 7), 8)

    def alpha044(self) -> pd.DataFrame:
        """(-1 * correlation(high, rank(volume), 5))"""
        return -1 * ts_corr(self.high, rank(self.volume), 5)

    def alpha045(self) -> pd.DataFrame:
        """-1 * (rank((sum(delay(close, 5), 20) / 20)) * correlation(close, volume, 2) * rank(correlation(sum(close, 5), sum(close, 20), 2)))"""
        return (-1 * rank(ts_mean(ts_delay(self.close, 5), 20))
                * ts_corr(self.close, self.volume, 2)
                * rank(ts_corr(ts_sum(self.close, 5), ts_sum(self.close, 20), 2)))

    def alpha046(self) -> pd.DataFrame:
        """((0.25 < (((delay(close,20)-delay(close,10))/10)-((delay(close,10)-close)/10))) ?
           (-1) : (((((delay(close,20)-delay(close,10))/10)-((delay(close,10)-close)/10)) < 0) ? 1 : ((-1)*delta(close,1))))"""
        d20 = ts_delay(self.close, 20)
        d10 = ts_delay(self.close, 10)
        inner = (d20 - d10) / 10 - (d10 - self.close) / 10
        ones = pd.DataFrame(1.0, index=self.close.index, columns=self.close.columns)
        neg_ones = pd.DataFrame(-1.0, index=self.close.index, columns=self.close.columns)
        cond1 = inner > 0.25
        cond2 = inner < 0
        return where(cond1, neg_ones, where(cond2, ones, -1 * ts_delta(self.close, 1)))

    def alpha047(self) -> pd.DataFrame:
        """((((rank((1 / close)) * volume) / adv20) * ((high * rank((high - close))) / (sum(high, 5) / 5))) - rank((vwap - delay(vwap, 5))))"""
        return ((rank(1.0 / self.close) * self.volume / self.adv20
                 * (self.high * rank(self.high - self.close) / ts_mean(self.high, 5)))
                - rank(self.vwap - ts_delay(self.vwap, 5)))

    def alpha048(self) -> pd.DataFrame:
        """(indneutralize — skipped, uses industry grouping not available)
        Simplified: rank(correlation(delta(close,1), delta(delay(close,1),1), 250) * delta(close,1)) / (close * ts_sum(close, 250))"""
        # Note: Original requires IndNeutralize (industry neutralization).
        # This is a simplified version without industry grouping.
        d1 = ts_delta(self.close, 1)
        return -1 * rank(ts_corr(d1, ts_delta(ts_delay(self.close, 1), 1), 250) * d1) / (self.close * ts_sum(self.close, 250))

    def alpha049(self) -> pd.DataFrame:
        """(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < (-1 * 0.1)) ?
            1 : ((-1 * 1) * delta(close, 1)))"""
        d20 = ts_delay(self.close, 20)
        d10 = ts_delay(self.close, 10)
        inner = (d20 - d10) / 10 - (d10 - self.close) / 10
        cond = inner < -0.1
        ones = pd.DataFrame(1.0, index=self.close.index, columns=self.close.columns)
        return where(cond, ones, -1 * ts_delta(self.close, 1))

    def alpha050(self) -> pd.DataFrame:
        """-1 * ts_max(rank(correlation(rank(volume), rank(vwap), 5)), 5)"""
        return -1 * ts_max(rank(ts_corr(rank(self.volume), rank(self.vwap), 5)), 5)

    def alpha051(self) -> pd.DataFrame:
        """(((((delay(close, 20) - delay(close, 10)) / 10) - ((delay(close, 10) - close) / 10)) < (-1 * 0.05)) ?
            1 : ((-1 * 1) * delta(close, 1)))"""
        d20 = ts_delay(self.close, 20)
        d10 = ts_delay(self.close, 10)
        inner = (d20 - d10) / 10 - (d10 - self.close) / 10
        cond = inner < -0.05
        ones = pd.DataFrame(1.0, index=self.close.index, columns=self.close.columns)
        return where(cond, ones, -1 * ts_delta(self.close, 1))

    def alpha052(self) -> pd.DataFrame:
        """((((-1 * ts_min(low, 5)) + delay(ts_min(low, 5), 5)) * rank(((sum(returns, 240) - sum(returns, 20)) / 220))) * ts_rank(volume, 5))"""
        tmin_low = ts_min(self.low, 5)
        return ((-1 * tmin_low + ts_delay(tmin_low, 5))
                * rank((ts_sum(self.returns, 240) - ts_sum(self.returns, 20)) / 220)
                * ts_rank(self.volume, 5))

    def alpha053(self) -> pd.DataFrame:
        """-1 * delta((((close - low) - (high - close)) / (close - low)), 9)"""
        cl = self.close - self.low
        hc = self.high - self.close
        ratio = (cl - hc) / cl.replace(0, np.nan)
        return -1 * ts_delta(ratio, 9)

    def alpha054(self) -> pd.DataFrame:
        """((-1 * ((low - close) * (open^5))) / ((low - high) * (close^5)))"""
        return -1 * ((self.low - self.close) * power(self.open, 5)) / ((self.low - self.high).replace(0, np.nan) * power(self.close, 5))

    def alpha055(self) -> pd.DataFrame:
        """-1 * correlation(rank((close - ts_min(low, 12)) / (ts_max(high, 12) - ts_min(low, 12))), rank(volume), 6)"""
        tmin = ts_min(self.low, 12)
        tmax = ts_max(self.high, 12)
        inner = (self.close - tmin) / (tmax - tmin).replace(0, np.nan)
        return -1 * ts_corr(rank(inner), rank(self.volume), 6)

    def alpha056(self) -> pd.DataFrame:
        """(0 - (1 * (rank((sum(returns, 10) / sum(sum(returns, 2), 3))) * rank((returns * cap)))))
        Note: cap (market cap) not available, using volume as proxy."""
        return -1 * rank(ts_sum(self.returns, 10) / ts_sum(ts_sum(self.returns, 2), 3)) * rank(self.returns * self.volume)

    def alpha057(self) -> pd.DataFrame:
        """(0 - (1 * ((close - vwap) / decay_linear(rank(ts_argmax(close, 30)), 2))))"""
        return -1 * (self.close - self.vwap) / decay_linear(rank(ts_argmax(self.close, 30)), 2)

    def alpha058(self) -> pd.DataFrame:
        """(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.sector), volume, 3), 7), 5))
        Simplified without industry neutralization."""
        return -1 * ts_rank(decay_linear(ts_corr(self.vwap, self.volume, 3), 7), 5)

    def alpha059(self) -> pd.DataFrame:
        """(-1 * Ts_Rank(decay_linear(correlation(IndNeutralize(((vwap * 0.728317) + (vwap * (1 - 0.728317))), IndClass.industry), volume, 4), 16), 8))
        Simplified without industry neutralization."""
        return -1 * ts_rank(decay_linear(ts_corr(self.vwap, self.volume, 4), 16), 8)

    def alpha060(self) -> pd.DataFrame:
        """(0 - (1 * ((2 * scale(rank(((((close - low) - (high - close)) / (high - low)) * volume)))) - scale(rank(ts_argmax(close, 10))))))"""
        hl = (self.high - self.low).replace(0, np.nan)
        inner = ((self.close - self.low) - (self.high - self.close)) / hl * self.volume
        return -1 * (2 * scale(rank(inner)) - scale(rank(ts_argmax(self.close, 10))))

    def alpha061(self) -> pd.DataFrame:
        """rank((vwap - ts_min(vwap, 16))) < rank(correlation(vwap, adv180, 17))
        Returns 1 where true, 0 where false."""
        cond = rank(self.vwap - ts_min(self.vwap, 16)) < rank(ts_corr(self.vwap, self.adv180, 17))
        return cond.astype(float)

    def alpha062(self) -> pd.DataFrame:
        """((rank(correlation(vwap, sum(adv20, 22), 9)) < rank(((rank(open) + rank(open)) < (rank(((high + low) / 2)) + rank(high))))) * -1)"""
        cond = rank(ts_corr(self.vwap, ts_sum(self.adv20, 22), 9)) < rank(((rank(self.open) + rank(self.open)) < (rank((self.high + self.low) / 2) + rank(self.high))).astype(float))
        return -1 * cond.astype(float)

    def alpha063(self) -> pd.DataFrame:
        """((rank(decay_linear(delta(IndNeutralize(close, IndClass.industry), 2), 8)) -
          rank(decay_linear(correlation(((vwap * 0.318108) + (open * (1 - 0.318108))), sum(adv180, 37), 13), 12))) * -1)
        Simplified without industry neutralization."""
        return -1 * (rank(decay_linear(ts_delta(self.close, 2), 8))
                     - rank(decay_linear(ts_corr(self.vwap * 0.318108 + self.open * 0.681892, ts_sum(self.adv180, 37), 13), 12)))

    def alpha064(self) -> pd.DataFrame:
        """((rank(correlation(sum(((open * 0.178404) + (low * (1 - 0.178404))), 12), sum(adv120, 12), 16)) <
          rank(delta(((((high + low) / 2) * 0.178404) + (vwap * (1 - 0.178404))), 3))) * -1)"""
        weighted_price = self.open * 0.178404 + self.low * 0.821596
        weighted_mid = ((self.high + self.low) / 2) * 0.178404 + self.vwap * 0.821596
        cond = rank(ts_corr(ts_sum(weighted_price, 12), ts_sum(self.adv120, 12), 16)) < rank(ts_delta(weighted_mid, 3))
        return -1 * cond.astype(float)

    def alpha065(self) -> pd.DataFrame:
        """((rank(correlation(((open * 0.00817205) + (vwap * (1 - 0.00817205))), sum(adv60, 8), 6)) < rank((open - ts_min(open, 13)))) * -1)"""
        weighted = self.open * 0.00817205 + self.vwap * 0.99182795
        cond = rank(ts_corr(weighted, ts_sum(self.adv60, 8), 6)) < rank(self.open - ts_min(self.open, 13))
        return -1 * cond.astype(float)

    def alpha066(self) -> pd.DataFrame:
        """((rank(decay_linear(delta(vwap, 3), 7)) + Ts_Rank(decay_linear(((((low * 0.96633) + (low * (1 - 0.96633))) - vwap) /
          (open - ((high + low) / 2))), 11), 6)) * -1)"""
        numer = self.low - self.vwap
        denom = (self.open - (self.high + self.low) / 2).replace(0, np.nan)
        return -1 * (rank(decay_linear(ts_delta(self.vwap, 3), 7))
                     + ts_rank(decay_linear(numer / denom, 11), 6))

    def alpha067(self) -> pd.DataFrame:
        """((rank((high - ts_min(high, 2)))^rank(correlation(IndNeutralize(vwap, IndClass.sector), adv20, 6))) * -1)
        Simplified without industry neutralization."""
        return -1 * power(rank(self.high - ts_min(self.high, 2)), rank(ts_corr(self.vwap, self.adv20, 6)))

    def alpha068(self) -> pd.DataFrame:
        """((Ts_Rank(correlation(rank(high), rank(adv15), 8), 13) < rank(delta(((close * 0.518371) + (low * (1 - 0.518371))), 1))) * -1)"""
        weighted = self.close * 0.518371 + self.low * 0.481629
        cond = ts_rank(ts_corr(rank(self.high), rank(self.adv15), 8), 13) < rank(ts_delta(weighted, 1))
        return -1 * cond.astype(float)

    def alpha069(self) -> pd.DataFrame:
        """((rank(ts_max(delta(IndNeutralize(vwap, IndClass.industry), 2), 4))^
          Ts_Rank(correlation(((close * 0.490655) + (vwap * (1 - 0.490655))), adv20, 4), 9)) * -1)
        Simplified without industry neutralization."""
        weighted = self.close * 0.490655 + self.vwap * 0.509345
        return -1 * power(rank(ts_max(ts_delta(self.vwap, 2), 4)), ts_rank(ts_corr(weighted, self.adv20, 4), 9))

    def alpha070(self) -> pd.DataFrame:
        """((rank(delta(vwap, 1))^Ts_Rank(correlation(IndNeutralize(close, IndClass.industry), adv50, 17), 17)) * -1)
        Simplified without industry neutralization."""
        return -1 * power(rank(ts_delta(self.vwap, 1)), ts_rank(ts_corr(self.close, self.adv50, 17), 17))

    def alpha071(self) -> pd.DataFrame:
        """max(Ts_Rank(decay_linear(correlation(Ts_Rank(close, 3), Ts_Rank(adv180, 12), 18), 4), 15),
              Ts_Rank(decay_linear((rank(((low + open) - (vwap + vwap)))^2), 16), 4))"""
        a = ts_rank(decay_linear(ts_corr(ts_rank(self.close, 3), ts_rank(self.adv180, 12), 18), 4), 15)
        b = ts_rank(decay_linear(power(rank((self.low + self.open) - 2 * self.vwap), 2), 16), 4)
        return max_(a, b)

    def alpha072(self) -> pd.DataFrame:
        """(rank(decay_linear(correlation(((high + low) / 2), adv40, 8), 10)) /
          rank(decay_linear(correlation(Ts_Rank(vwap, 3), Ts_Rank(volume, 18), 6), 2)))"""
        numer = rank(decay_linear(ts_corr((self.high + self.low) / 2, self.adv40, 8), 10))
        denom = rank(decay_linear(ts_corr(ts_rank(self.vwap, 3), ts_rank(self.volume, 18), 6), 2))
        return numer / denom.replace(0, np.nan)

    def alpha073(self) -> pd.DataFrame:
        """(max(rank(decay_linear(delta(vwap, 4), 3)),
              Ts_Rank(decay_linear(((delta(((open*0.147155)+(low*(1-0.147155))),2)/(((open*0.147155)+(low*(1-0.147155)))))*-1),3),16)) * -1)"""
        weighted = self.open * 0.147155 + self.low * 0.852845
        a = rank(decay_linear(ts_delta(self.vwap, 4), 3))
        b = ts_rank(decay_linear(-1 * ts_delta(weighted, 2) / weighted.replace(0, np.nan), 3), 16)
        return -1 * max_(a, b)

    def alpha074(self) -> pd.DataFrame:
        """((rank(correlation(close, sum(adv30, 37), 15)) < rank(correlation(rank(((high * 0.0261661) + (vwap * (1 - 0.0261661)))), rank(volume), 11))) * -1)"""
        weighted = self.high * 0.0261661 + self.vwap * 0.9738339
        cond = rank(ts_corr(self.close, ts_sum(self.adv30, 37), 15)) < rank(ts_corr(rank(weighted), rank(self.volume), 11))
        return -1 * cond.astype(float)

    def alpha075(self) -> pd.DataFrame:
        """(rank(correlation(vwap, volume, 4)) < rank(correlation(rank(low), rank(adv50), 12)))
        Returns 1.0 where true, 0.0 where false."""
        cond = rank(ts_corr(self.vwap, self.volume, 4)) < rank(ts_corr(rank(self.low), rank(self.adv50), 12))
        return cond.astype(float)

    def alpha076(self) -> pd.DataFrame:
        """(max(rank(decay_linear(delta(vwap, 1), 11)),
              Ts_Rank(decay_linear(Ts_Rank(correlation(IndNeutralize(low, IndClass.sector), adv81, 8), 19), 17), 19)) * -1)
        Simplified without industry neutralization."""
        a = rank(decay_linear(ts_delta(self.vwap, 1), 11))
        b = ts_rank(decay_linear(ts_rank(ts_corr(self.low, self.adv81, 8), 19), 17), 19)
        return -1 * max_(a, b)

    def alpha077(self) -> pd.DataFrame:
        """min(rank(decay_linear(((((high+low)/2)+(high-(vwap+high)))/(close-low+0.0001)),20)),
              rank(decay_linear(correlation(((high+low)/2),adv40,3),5)))"""
        numer = ((self.high + self.low) / 2 + self.high - self.vwap - self.high)
        denom = (self.close - self.low).replace(0, np.nan) + 0.0001
        a = rank(decay_linear(numer / denom, 20))
        b = rank(decay_linear(ts_corr((self.high + self.low) / 2, self.adv40, 3), 5))
        return min_(a, b)

    def alpha078(self) -> pd.DataFrame:
        """(rank(correlation(sum(((low * 0.352233) + (vwap * (1 - 0.352233))), 19), sum(adv40, 19), 6))^
          rank(correlation(rank(vwap), rank(volume), 5)))"""
        weighted = self.low * 0.352233 + self.vwap * 0.647767
        return power(rank(ts_corr(ts_sum(weighted, 19), ts_sum(self.adv40, 19), 6)),
                     rank(ts_corr(rank(self.vwap), rank(self.volume), 5)))

    def alpha079(self) -> pd.DataFrame:
        """(rank(delta(IndNeutralize(((close * 0.60733) + (open * (1 - 0.60733))), IndClass.sector), 1)) <
          rank(correlation(Ts_Rank(vwap, 3), Ts_Rank(adv150, 9), 14))) * -1
        Simplified without industry neutralization."""
        weighted = self.close * 0.60733 + self.open * 0.39267
        cond = rank(ts_delta(weighted, 1)) < rank(ts_corr(ts_rank(self.vwap, 3), ts_rank(self.adv150, 9), 14))
        return -1 * cond.astype(float)

    def alpha080(self) -> pd.DataFrame:
        """((rank(Sign(delta(IndNeutralize(((open * 0.868128) + (high * (1 - 0.868128))), IndClass.industry), 4)))^
          Ts_Rank(correlation(high, adv10, 5), 5)) * -1)
        Simplified without industry neutralization."""
        weighted = self.open * 0.868128 + self.high * 0.131872
        return -1 * power(rank(sign(ts_delta(weighted, 4))), ts_rank(ts_corr(self.high, self.adv10, 5), 5))

    def alpha081(self) -> pd.DataFrame:
        """((rank(Log(product(rank((rank(correlation(vwap, sum(adv10, 49), 8))^4)), 14))) <
          rank(correlation(rank(vwap), rank(volume), 5))) * -1)"""
        inner = rank(log(ts_product(rank(power(rank(ts_corr(self.vwap, ts_sum(self.adv10, 49), 8)), 4)), 14)))
        cond = inner < rank(ts_corr(rank(self.vwap), rank(self.volume), 5))
        return -1 * cond.astype(float)

    def alpha082(self) -> pd.DataFrame:
        """(min(rank(decay_linear(delta(open, 1), 14)),
              Ts_Rank(decay_linear(correlation(IndNeutralize(volume, IndClass.sector), ((open*0.634196)+(open*(1-0.634196))), 17), 6), 13)) * -1)
        Simplified without industry neutralization."""
        a = rank(decay_linear(ts_delta(self.open, 1), 14))
        b = ts_rank(decay_linear(ts_corr(self.volume, self.open, 17), 6), 13)
        return -1 * min_(a, b)

    def alpha083(self) -> pd.DataFrame:
        """((rank(delay(((high - low) / (sum(close, 5) / 5)), 2)) * rank(rank(volume))) /
          (((high - low) / (sum(close, 5) / 5)) / (vwap - close)))"""
        hl_ratio = (self.high - self.low) / ts_mean(self.close, 5)
        numer = rank(ts_delay(hl_ratio, 2)) * rank(rank(self.volume))
        denom = hl_ratio / (self.vwap - self.close).replace(0, np.nan)
        return numer / denom.replace(0, np.nan)

    def alpha084(self) -> pd.DataFrame:
        """SignedPower(Ts_Rank((vwap - ts_max(vwap, 15)), 20), delta(close, 4))"""
        return signed_power(ts_rank(self.vwap - ts_max(self.vwap, 15), 20), ts_delta(self.close, 4))

    def alpha085(self) -> pd.DataFrame:
        """(rank(correlation(((high * 0.876703) + (close * (1 - 0.876703))), adv30, 9))^
          rank(correlation(Ts_Rank(((high + low) / 2), 3), Ts_Rank(volume, 10), 7)))"""
        weighted = self.high * 0.876703 + self.close * 0.123297
        return power(rank(ts_corr(weighted, self.adv30, 9)),
                     rank(ts_corr(ts_rank((self.high + self.low) / 2, 3), ts_rank(self.volume, 10), 7)))

    def alpha086(self) -> pd.DataFrame:
        """((Ts_Rank(correlation(close, sum(adv20, 14), 6), 20) < rank(((open + close) - (vwap + open)))) * -1)"""
        cond = ts_rank(ts_corr(self.close, ts_sum(self.adv20, 14), 6), 20) < rank(self.close - self.vwap)
        return -1 * cond.astype(float)

    def alpha087(self) -> pd.DataFrame:
        """(max(rank(decay_linear(delta(((close * 0.369701) + (vwap * (1 - 0.369701))), 1), 2)),
              Ts_Rank(decay_linear(abs(correlation(IndNeutralize(adv81, IndClass.industry), close, 13)), 4), 14)) * -1)
        Simplified without industry neutralization."""
        weighted = self.close * 0.369701 + self.vwap * 0.630299
        a = rank(decay_linear(ts_delta(weighted, 1), 2))
        b = ts_rank(decay_linear(abs_(ts_corr(self.adv81, self.close, 13)), 4), 14)
        return -1 * max_(a, b)

    def alpha088(self) -> pd.DataFrame:
        """min(rank(decay_linear(((rank(open) + rank(low)) - (rank(high) + rank(close))), 8)),
              Ts_Rank(decay_linear(correlation(Ts_Rank(close, 8), Ts_Rank(adv60, 20), 8), 6), 2))"""
        a = rank(decay_linear(rank(self.open) + rank(self.low) - rank(self.high) - rank(self.close), 8))
        b = ts_rank(decay_linear(ts_corr(ts_rank(self.close, 8), ts_rank(self.adv60, 20), 8), 6), 2)
        return min_(a, b)

    def alpha089(self) -> pd.DataFrame:
        """(Ts_Rank(decay_linear(correlation(((low * 0.967285) + (low * (1 - 0.967285))), adv10, 6), 5), 3) -
          Ts_Rank(decay_linear(delta(IndNeutralize(vwap, IndClass.industry), 3), 10), 15))
        Simplified without industry neutralization."""
        return (ts_rank(decay_linear(ts_corr(self.low, self.adv10, 6), 5), 3)
                - ts_rank(decay_linear(ts_delta(self.vwap, 3), 10), 15))

    def alpha090(self) -> pd.DataFrame:
        """((rank((close - ts_max(close, 4)))^Ts_Rank(correlation(IndNeutralize(adv40, IndClass.subindustry), low, 5), 3)) * -1)
        Simplified without industry neutralization."""
        return -1 * power(rank(self.close - ts_max(self.close, 4)), ts_rank(ts_corr(self.adv40, self.low, 5), 3))

    def alpha091(self) -> pd.DataFrame:
        """((Ts_Rank(decay_linear(decay_linear(correlation(IndNeutralize(close, IndClass.industry), volume, 9), 7), 3), 15) -
          rank(decay_linear(correlation(vwap, adv30, 4), 3))) * -1)
        Simplified without industry neutralization."""
        return -1 * (ts_rank(decay_linear(decay_linear(ts_corr(self.close, self.volume, 9), 7), 3), 15)
                     - rank(decay_linear(ts_corr(self.vwap, self.adv30, 4), 3)))

    def alpha092(self) -> pd.DataFrame:
        """min(Ts_Rank(decay_linear(((((high + low) / 2) + close) < (low + open)), 14), 18),
              Ts_Rank(decay_linear(correlation(rank(low), rank(adv30), 7), 6), 6))"""
        cond = (((self.high + self.low) / 2 + self.close) < (self.low + self.open)).astype(float)
        a = ts_rank(decay_linear(cond, 14), 18)
        b = ts_rank(decay_linear(ts_corr(rank(self.low), rank(self.adv30), 7), 6), 6)
        return min_(a, b)

    def alpha093(self) -> pd.DataFrame:
        """(Ts_Rank(decay_linear(correlation(IndNeutralize(vwap, IndClass.industry), adv81, 17), 19), 7) /
          rank(decay_linear(delta(((close * 0.524434) + (vwap * (1 - 0.524434))), 2), 16)))
        Simplified without industry neutralization."""
        weighted = self.close * 0.524434 + self.vwap * 0.475566
        numer = ts_rank(decay_linear(ts_corr(self.vwap, self.adv81, 17), 19), 7)
        denom = rank(decay_linear(ts_delta(weighted, 2), 16))
        return numer / denom.replace(0, np.nan)

    def alpha094(self) -> pd.DataFrame:
        """((rank((vwap - ts_min(vwap, 11)))^Ts_Rank(correlation(Ts_Rank(close, 19), Ts_Rank(adv60, 4), 18), 2)) * -1)"""
        return -1 * power(rank(self.vwap - ts_min(self.vwap, 11)),
                          ts_rank(ts_corr(ts_rank(self.close, 19), ts_rank(self.adv60, 4), 18), 2))

    def alpha095(self) -> pd.DataFrame:
        """(rank((open - ts_min(open, 12))) < Ts_Rank((rank(correlation(sum(((high + low) / 2), 19), sum(adv40, 19), 12))^5), 11))
        Returns 1.0 where true."""
        a = rank(self.open - ts_min(self.open, 12))
        b = ts_rank(power(rank(ts_corr(ts_sum((self.high + self.low) / 2, 19), ts_sum(self.adv40, 19), 12)), 5), 11)
        return (a < b).astype(float)

    def alpha096(self) -> pd.DataFrame:
        """(max(Ts_Rank(decay_linear(correlation(rank(vwap), rank(volume), 3), 7), 3),
              Ts_Rank(decay_linear(Ts_ArgMax(correlation(Ts_Rank(close, 7), Ts_Rank(adv60, 4), 3), 12), 14), 13)) * -1)"""
        a = ts_rank(decay_linear(ts_corr(rank(self.vwap), rank(self.volume), 3), 7), 3)
        b = ts_rank(decay_linear(ts_argmax(ts_corr(ts_rank(self.close, 7), ts_rank(self.adv60, 4), 3), 12), 14), 13)
        return -1 * max_(a, b)

    def alpha097(self) -> pd.DataFrame:
        """((rank(decay_linear(delta(IndNeutralize(((low * 0.721001) + (vwap * (1 - 0.721001))), IndClass.industry), 3), 20)) -
          Ts_Rank(decay_linear(Ts_Rank(correlation(Ts_Rank(low, 7), Ts_Rank(adv60, 4), 3), 8), 6), 2)) * -1)
        Simplified without industry neutralization."""
        weighted = self.low * 0.721001 + self.vwap * 0.278999
        return -1 * (rank(decay_linear(ts_delta(weighted, 3), 20))
                     - ts_rank(decay_linear(ts_rank(ts_corr(ts_rank(self.low, 7), ts_rank(self.adv60, 4), 3), 8), 6), 2))

    def alpha098(self) -> pd.DataFrame:
        """(rank(decay_linear(correlation(vwap, sum(adv5, 26), 4), 7)) -
          rank(decay_linear(Ts_Rank(Ts_ArgMin(correlation(rank(open), rank(adv15), 20), 8), 6), 8)))"""
        return (rank(decay_linear(ts_corr(self.vwap, ts_sum(self.adv5, 26), 4), 7))
                - rank(decay_linear(ts_rank(ts_argmin(ts_corr(rank(self.open), rank(self.adv15), 20), 8), 6), 8)))

    def alpha099(self) -> pd.DataFrame:
        """((rank(correlation(sum(((high + low) / 2), 19), sum(adv60, 19), 8)) <
          rank(correlation(low, volume, 6))) * -1)"""
        a = rank(ts_corr(ts_sum((self.high + self.low) / 2, 19), ts_sum(self.adv60, 19), 8))
        b = rank(ts_corr(self.low, self.volume, 6))
        return -1 * (a < b).astype(float)

    def alpha100(self) -> pd.DataFrame:
        """(0 - (1 * (((1.5 * scale(indneutralize(indneutralize(rank(((((close - low) - (high - close)) /
          (high - low)) * volume)), IndClass.subindustry), IndClass.subindustry))) -
          scale(indneutralize((correlation(close, rank(adv20), 5) - rank(ts_argmin(close, 30))),
          IndClass.subindustry))) * (volume / adv20))))
        Simplified without industry neutralization."""
        hl = (self.high - self.low).replace(0, np.nan)
        inner = ((self.close - self.low) - (self.high - self.close)) / hl * self.volume
        return -1 * (1.5 * scale(rank(inner)) - scale(ts_corr(self.close, rank(self.adv20), 5) - rank(ts_argmin(self.close, 30)))) * (self.volume / self.adv20)

    def alpha101(self) -> pd.DataFrame:
        """((close - open) / ((high - low) + .001))"""
        return (self.close - self.open) / (self.high - self.low + 0.001)

    # ── Convenience: run all alphas ──────────────────────────────────────────

    def run_all(self, alphas: Optional[list[int]] = None) -> dict[str, pd.DataFrame]:
        """
        Run all (or specified) alphas and return a dict of signal matrices.

        Args:
            alphas: Optional list of alpha numbers (e.g., [1, 2, 3]).
                    If None, runs all 101.

        Returns:
            Dict mapping alpha name (e.g., 'alpha001') to signal DataFrame.
        """
        if alphas is None:
            alphas = list(range(1, 102))

        results = {}
        for num in alphas:
            name = f"alpha{num:03d}"
            method = getattr(self, name, None)
            if method is None:
                continue
            try:
                results[name] = method()
            except Exception as e:
                warnings.warn(f"{name} failed: {e}")
        return results


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL CONVENIENCE
# ═══════════════════════════════════════════════════════════════════════════════

def from_hdf(path: str) -> AlphaEngine:
    """Shortcut: alpha_engine.from_hdf('file.h5')"""
    return AlphaEngine.from_hdf(path)
