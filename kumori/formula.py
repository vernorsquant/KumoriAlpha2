"""Formula language: parse, check and evaluate one-line alpha expressions.

    rank(ts_mean(intraday - gap, 126)) * rank(-1 * ts_beta(returns, mkt, 126))

Only whitelisted functions and fields are allowed; nothing else in Python is reachable.
Repeated sub-expressions are computed once per evaluation.

A Language is the set of functions and fields a campaign allows (the search space). The
default Language has every built-in function and price/volume field. Extra data fields and
label fields (sector, industry) are added from the data; label fields may only appear as the
group argument of group_rank / group_neutralize.
"""
from __future__ import annotations

import ast

import numpy as np

from . import ops
from .data import ALL_FIELDS, Panel


class FormulaError(ValueError):
    pass


# Argument kinds: x array, a array or number, d whole-number constant, f number constant,
#                 c condition, g label field (sector, industry)
FUNCTIONS = {
    # time series (v1)
    "ts_mean": (ops.ts_mean, "xd"), "ts_std": (ops.ts_std, "xd"), "ts_sum": (ops.ts_sum, "xd"),
    "ts_min": (ops.ts_min, "xd"), "ts_max": (ops.ts_max, "xd"),
    "ts_argmax": (ops.ts_argmax, "xd"), "ts_argmin": (ops.ts_argmin, "xd"),
    "ts_rank": (ops.ts_rank, "xd"), "ts_delta": (ops.ts_delta, "xd"), "ts_delay": (ops.ts_delay, "xd"),
    "ts_corr": (ops.ts_corr, "xxd"), "ts_cov": (ops.ts_cov, "xxd"),
    "ts_skew": (ops.ts_skew, "xd"), "ts_kurt": (ops.ts_kurt, "xd"),
    "ts_product": (ops.ts_product, "xd"), "decay_linear": (ops.decay_linear, "xd"),
    "ts_count": (ops.ts_count, "xd"),
    # time series (new)
    "ts_zscore": (ops.ts_zscore, "xd"), "ts_ema": (ops.ts_ema, "xd"), "ts_ir": (ops.ts_ir, "xd"),
    "ts_downside_std": (ops.ts_downside_std, "xd"), "ts_max_drawdown": (ops.ts_max_drawdown, "xd"),
    "ts_slope": (ops.ts_slope, "xd"), "ts_r2": (ops.ts_r2, "xd"),
    "ts_median": (ops.ts_median, "xd"), "ts_quantile": (ops.ts_quantile, "xdf"),
    "ts_autocorr": (ops.ts_autocorr, "xdd"), "ts_mean_if": (ops.ts_mean_if, "xcd"),
    "ts_beta": (ops.ts_beta, "xxd"), "ts_resid": (ops.ts_resid, "xxd"),
    "days_since": (ops.days_since, "c"), "hump": (ops.hump, "xf"),
    # cross-sectional
    "rank": (ops.rank, "x"), "zscore": (ops.zscore, "x"), "demean": (ops.demean, "x"),
    "scale": (ops.scale, "xf"), "winsorize": (ops.winsorize, "xf"), "bucket": (ops.bucket, "xd"),
    "neutralize": (ops.neutralize, "xx"), "peer_mean": (None, "xdd"),
    "group_rank": (ops.group_rank, "xg"), "group_neutralize": (ops.group_neutralize, "xg"),
    # element-wise
    "log": (ops.log, "a"), "abs": (ops.abs_, "a"), "sign": (ops.sign, "a"),
    "power": (ops.power, "af"), "signed_power": (ops.signed_power, "af"),
    "clip": (ops.clip, "aff"), "where": (ops.where, "caa"),
    "min": (ops.min_, "aa"), "max": (ops.max_, "aa"),
}
ALIASES = {"sma": "ts_mean", "stddev": "ts_std", "delta": "ts_delta", "delay": "ts_delay",
           "correlation": "ts_corr", "covariance": "ts_cov", "product": "ts_product"}
# Functions that compare stocks with each other on one day. They only look at universe members.
CROSS_SECTIONAL = {"rank", "zscore", "demean", "scale", "winsorize", "bucket", "neutralize",
                   "group_rank", "group_neutralize"}
GROUP_FUNCTIONS = {"group_rank", "group_neutralize"}
V1_FUNCTIONS = ("ts_mean ts_std ts_sum ts_min ts_max ts_argmax ts_argmin ts_rank ts_delta ts_delay "
                "ts_corr ts_cov ts_skew ts_kurt ts_product decay_linear ts_count rank zscore demean scale "
                "log abs sign power signed_power clip where min max").split()
NEW_FUNCTIONS = [f for f in FUNCTIONS if f not in V1_FUNCTIONS]
V1_FIELDS = ("close open high low volume vwap returns log_returns "
             "adv5 adv10 adv15 adv20 adv30 adv40 adv50 adv60 adv81 adv120 adv150 adv180").split()
NEW_FIELDS = [f for f in ALL_FIELDS if f not in V1_FIELDS]

MAX_CHARS, MAX_NODES, MAX_DEPTH = 700, 250, 30

_BIN = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.true_divide,
        ast.FloorDiv: np.floor_divide, ast.Mod: np.mod, ast.Pow: np.power}
_CMP = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal,
        ast.Eq: np.equal, ast.NotEq: np.not_equal}


def _depth(node, d=0):
    return max([d] + [_depth(c, d + 1) for c in ast.iter_child_nodes(node)])


def _is_number(node) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_number(node.operand)
    return (isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool))


class _Normalize(ast.NodeTransformer):
    def __init__(self, strip_numbers):
        self.strip = strip_numbers

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name):
            node.func.id = ALIASES.get(node.func.id, node.func.id)
        return node

    def visit_Constant(self, node):
        if self.strip:
            return ast.copy_location(ast.Name(id="_", ctx=ast.Load()), node)
        if isinstance(node.value, float) and node.value == int(node.value) and abs(node.value) < 1e15:
            return ast.copy_location(ast.Constant(value=int(node.value)), node)
        return node

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if self.strip and isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Name) \
                and node.operand.id == "_":
            return node.operand
        return node


class Language:
    """The functions and fields a campaign allows."""

    def __init__(self, fields=None, labels=(), functions=None, max_chars: int = MAX_CHARS, known=()):
        self.fields = set(ALL_FIELDS if fields is None else fields)
        self.labels = set(labels)
        self.known = set(ALL_FIELDS) | set(known)             # names that exist, allowed or not
        self.functions = set(FUNCTIONS if functions is None else functions)
        unknown = self.functions - set(FUNCTIONS)
        if unknown:
            raise FormulaError(f"unknown function(s) in the search space: {', '.join(sorted(unknown))}")
        if not self.labels:
            self.functions -= GROUP_FUNCTIONS                 # nothing to group by
        self.max_chars = int(max_chars)

    # ------------------------------------------------------------------ parse
    def parse(self, expr: str) -> ast.AST:
        """Parse and statically check a formula. Raises FormulaError with a plain message."""
        if not isinstance(expr, str) or not expr.strip():
            raise FormulaError("formula is empty")
        if len(expr) > self.max_chars:
            raise FormulaError(f"formula is longer than {self.max_chars} characters")
        try:
            tree = ast.parse(expr.strip(), mode="eval").body
        except SyntaxError as e:
            raise FormulaError(f"syntax error: {e.msg}") from None
        if sum(1 for _ in ast.walk(tree)) > MAX_NODES or _depth(tree) > MAX_DEPTH:
            raise FormulaError("formula is too complex")
        self._check(tree)
        return tree

    def _check(self, node, as_group=False):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise FormulaError(f"unsupported constant {node.value!r}")
        elif isinstance(node, ast.Name):
            if node.id in self.labels:
                if not as_group:
                    raise FormulaError(f"'{node.id}' is a label, not a number: use it only as "
                                       f"group_rank(x, {node.id}) or group_neutralize(x, {node.id})")
            elif node.id in self.known and node.id not in self.fields:
                raise FormulaError(f"field '{node.id}' is not in this campaign's search space")
            elif node.id not in self.fields:
                raise FormulaError(f"unknown field '{node.id}'")
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise FormulaError("only plain function calls are allowed")
            name = ALIASES.get(node.func.id, node.func.id)
            if name not in FUNCTIONS:
                raise FormulaError(f"unknown function '{node.func.id}'")
            if name not in self.functions:
                why = "needs sector or industry labels, which this data does not have" \
                    if name in GROUP_FUNCTIONS and not self.labels else "is not in this campaign's search space"
                raise FormulaError(f"function '{name}' {why}")
            if node.keywords:
                raise FormulaError(f"{name}: keyword arguments are not supported")
            kinds = FUNCTIONS[name][1]
            if len(node.args) != len(kinds) and not (name == "scale" and len(node.args) == 1):
                raise FormulaError(f"{name} takes {len(kinds)} argument(s), got {len(node.args)}")
            for arg, kind in zip(node.args, kinds):
                if kind in "df" and not _is_number(arg):
                    raise FormulaError(f"{name}: window and threshold arguments must be plain numbers")
                if kind == "g" and not (isinstance(arg, ast.Name) and arg.id in self.labels):
                    raise FormulaError(f"{name}: the second argument must be a label field "
                                       f"({', '.join(sorted(self.labels))})")
                self._check(arg, as_group=kind == "g")
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.USub, ast.UAdd, ast.Invert, ast.Not)):
                raise FormulaError("unsupported unary operator")
            self._check(node.operand)
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _BIN:
                raise FormulaError("unsupported operator")
            self._check(node.left)
            self._check(node.right)
        elif isinstance(node, ast.Compare):
            if any(type(o) not in _CMP for o in node.ops):
                raise FormulaError("unsupported comparison")
            self._check(node.left)
            for c in node.comparators:
                self._check(c)
        elif isinstance(node, ast.BoolOp):
            for v in node.values:
                self._check(v)
        elif isinstance(node, ast.IfExp):
            self._check(node.test)
            self._check(node.body)
            self._check(node.orelse)
        else:
            raise FormulaError(f"unsupported expression: {type(node).__name__}")

    # ----------------------------------------------------------- text helpers
    def canonical(self, expr: str) -> str:
        """Whitespace- and alias-normalized text, for exact-duplicate checks."""
        return ast.unparse(_Normalize(False).visit(self.parse(expr)))

    def skeleton(self, expr: str) -> str:
        """The formula with every number replaced by '_': same idea, any windows."""
        return ast.unparse(_Normalize(True).visit(self.parse(expr)))

    def used(self, expr: str) -> tuple[set[str], set[str]]:
        """(functions, fields) a formula uses."""
        funcs, fields = set(), set()
        for n in ast.walk(self.parse(expr)):
            if isinstance(n, ast.Call):
                funcs.add(ALIASES.get(n.func.id, n.func.id))
            elif isinstance(n, ast.Name) and (n.id in self.fields or n.id in self.labels):
                fields.add(n.id)
        return funcs, fields


DEFAULT = Language()


def language_for(spec, panel: Panel) -> Language:
    """The campaign's search space: built-ins plus the data's extra fields, narrowed by the
    [search] settings."""
    s = spec.search
    fields = set(panel.numeric_fields())
    labels = set(panel.labels)
    known = fields | labels
    functions = set(FUNCTIONS)
    for name, have, kind in ((s.fields, fields | labels, "field"), (s.exclude_fields, fields | labels, "field"),
                             (s.functions, functions, "function"), (s.exclude_functions, functions, "function")):
        missing = sorted(set(name) - have)
        if missing:
            raise FormulaError(f"[search] names unknown {kind}(s): {', '.join(missing)}")
    if s.fields:
        fields &= set(s.fields)
        labels &= set(s.fields)
    if s.functions:
        functions &= set(s.functions)
    fields -= set(s.exclude_fields)
    labels -= set(s.exclude_fields)
    functions -= set(s.exclude_functions)
    return Language(fields, labels, functions, s.max_chars, known)


# Module-level shortcuts on the default language (built-in functions and fields only).
def parse(expr: str, lang: Language | None = None) -> ast.AST:
    return (lang or DEFAULT).parse(expr)


def canonical(expr: str, lang: Language | None = None) -> str:
    return (lang or DEFAULT).canonical(expr)


def skeleton(expr: str, lang: Language | None = None) -> str:
    return (lang or DEFAULT).skeleton(expr)


def used(expr: str, lang: Language | None = None) -> tuple[set[str], set[str]]:
    return (lang or DEFAULT).used(expr)


# ------------------------------------------------------------------ evaluator

def _num(node) -> float:
    if isinstance(node, ast.UnaryOp):
        v = _num(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    return node.value


class Evaluator:
    """Evaluates formulas on one panel.

    `mask` (days x stocks, True = in the universe that day) limits cross-sectional functions
    to universe members: a stock outside the universe neither gets a rank nor affects one."""

    def __init__(self, panel: Panel, mask: np.ndarray | None = None, lang: Language | None = None):
        self.panel = panel
        self.mask = mask
        self.lang = lang or Language(panel.numeric_fields(), panel.labels)
        self._cache: dict[str, object] = {}

    def eval(self, expr: str) -> np.ndarray:
        """Signal matrix (days x stocks, float64). Higher = more attractive."""
        out = self._node(self.lang.parse(expr))
        if np.ndim(out) != 2:
            raise FormulaError("formula gives the same value for every stock")
        if out.dtype != np.float64:
            out = out.astype(np.float64)
        return out

    def _node(self, node):
        key = ast.dump(node)
        if key not in self._cache:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                self._cache[key] = self._compute(node)
        return self._cache[key]

    def _compute(self, node):
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return self.panel.field(node.id)
        if isinstance(node, ast.Call):
            name = ALIASES.get(node.func.id, node.func.id)
            fn, kinds = FUNCTIONS[name]
            args = [_num(a) if k in "df" else self._node(a) for a, k in zip(node.args, kinds)]
            for a, k in zip(args, kinds):
                if k in "xcg" and np.ndim(a) != 2:
                    raise FormulaError(f"{name}: expected a field or expression, got a plain number")
            if self.mask is not None and name in CROSS_SECTIONAL:
                args = [np.where(self.mask, ops.as_float(a), np.nan) if k == "x" else a
                        for a, k in zip(args, kinds)]
            try:
                if name == "peer_mean":
                    return ops.peer_mean(args[0], self.panel.field("returns"), args[1], args[2])
                return fn(*args)
            except ValueError as e:
                raise FormulaError(f"{name}: {e}") from None
        if isinstance(node, ast.UnaryOp):
            v = self._node(node.operand)
            if isinstance(node.op, ast.USub):
                return np.negative(_arith(v))
            if isinstance(node.op, ast.UAdd):
                return v
            return np.logical_not(_cond(v))
        if isinstance(node, ast.BinOp):
            left, right = self._node(node.left), self._node(node.right)
            if _is_bool(left) and _is_bool(right) and isinstance(node.op, (ast.Add, ast.Mult)):
                return (left | right) if isinstance(node.op, ast.Add) else (left & right)
            return _BIN[type(node.op)](_arith(left), _arith(right))
        if isinstance(node, ast.Compare):
            result, cur = None, self._node(node.left)
            for op, comp in zip(node.ops, node.comparators):
                nxt = self._node(comp)
                r = _CMP[type(op)](_arith(cur), _arith(nxt))
                result = r if result is None else (result & r)
                cur = nxt
            return result
        if isinstance(node, ast.BoolOp):
            vals = [_cond(self._node(v)) for v in node.values]
            out = vals[0]
            for v in vals[1:]:
                out = (out & v) if isinstance(node.op, ast.And) else (out | v)
            return out
        if isinstance(node, ast.IfExp):
            return ops.where(self._node(node.test), self._node(node.body), self._node(node.orelse))
        raise FormulaError(f"unsupported expression: {type(node).__name__}")


def _is_bool(v) -> bool:
    return isinstance(v, np.ndarray) and v.dtype == np.bool_


def _arith(v):
    return v.astype(np.float64) if _is_bool(v) else v


def _cond(v):
    if _is_bool(v) or isinstance(v, (bool, np.bool_)):
        return v
    if np.ndim(v) == 2:
        return ops.as_bool(v)
    return bool(v)


def evaluate(panel: Panel, expr: str, mask: np.ndarray | None = None) -> np.ndarray:
    return Evaluator(panel, mask).eval(expr)
