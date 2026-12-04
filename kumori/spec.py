"""Campaign settings: everything that fixes a campaign before it runs.

Settings come from the SETTINGS dictionary at the top of a campaign script (campaign.py),
or from a TOML file with the same sections. Sections: run, data, universe, search,
allocation, constraints, gates, novelty, agents, lean.
Unknown keys are an error, so a typo cannot silently fall back to a default.

A campaign script may also supply `custom_constraints`, a function that adjusts the target
weights at every rebalance (see campaign.py). Its source code is part of the fingerprint.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable

try:
    import tomllib
except ImportError:                 # Python 3.10: pip install tomli
    import tomli as tomllib


class SpecError(ValueError):
    pass


@dataclass
class Run:
    name: str = "campaign"
    workdir: str = "."
    max_rounds: int = 0                       # loop: stop after this many rounds; 0 = until a STOP file


@dataclass
class Data:
    path: str = "sample_data"
    format: str = "csv_wide"                  # csv_wide | lean_zip
    price_scale: float = 10000.0              # lean_zip only: stored price / price_scale = dollars
    benchmark: str = "SPY"
    in_sample: list = field(default_factory=lambda: ["2012-01-01", "2019-12-31"])
    out_of_sample: list = field(default_factory=lambda: ["2020-01-01", "2025-12-31"])
    validation: list = field(default_factory=list)   # optional held-back window between in_sample and out_of_sample; agents never see it
    max_tickers: int = 0                      # 0 = all
    fields_path: str = ""                     # folder of extra point-in-time fields; "" = none


@dataclass
class Universe:
    mode: str = "all"                         # all | index | top_liquid
    index_field: str = "in_sp500"             # index mode: a 0/1 extra field, 1 = member that day
    top_n: int = 500                          # top_liquid mode: how many stocks
    liquidity_window: int = 60                # days of average dollar volume used for liquidity
    min_price: float = 0.0
    min_dollar_volume: float = 0.0            # average daily dollars over liquidity_window; 0 = off


@dataclass
class Search:
    functions: list = field(default_factory=list)          # allowed functions; empty = all
    fields: list = field(default_factory=list)             # allowed fields; empty = all in the data
    exclude_functions: list = field(default_factory=list)
    exclude_fields: list = field(default_factory=list)
    territories: list = field(default_factory=list)        # territory names to draw from; empty = all
    max_chars: int = 700                                   # longest formula accepted


@dataclass
class Allocation:
    style: str = "top_n"                      # top_n | signal_weighted
    mode: str = "long_only"                   # long_only | long_short | market_neutral
    n_long: int = 6                           # top_n: names bought
    n_short: int = 0                          # top_n: names shorted
    weighting: str = "equal"                  # top_n: equal | invvol | sqrt_tilt | signal
    normalize: str = "rank"                   # signal_weighted: raw | rank | zscore
    zscore_clip: float = 3.0                  # signal_weighted with zscore: clip at +/- this
    rebalance_days: int = 63
    gross_long: float = 1.0
    gross_short: float = 0.0
    vol_target: float = 0.0                   # annualized, as a fraction (0.15 = 15%); 0 = off
    vol_window: int = 63
    vol_floor: float = 0.2
    vol_cap: float = 2.0
    execution: str = "next_open"              # next_open | next_close (signal is from the prior close)
    cost_bps: float = 5.0
    margin_rate: float = 0.0                  # annual interest on borrowed cash (gross long above 1)
    short_borrow_rate: float = 0.0            # annual fee on short value


@dataclass
class Constraints:
    max_weight: float = 0.25                  # largest absolute weight of one name (excess is redistributed)
    max_gross: float = 1.0                    # long + short, after vol targeting
    net_exposure: list = field(default_factory=lambda: [0.0, 1.0])
    max_turnover: float = 0.0                 # per rebalance, one-way fraction; 0 = off


@dataclass
class Gates:
    dsr_min: float = 0.95                     # 0 = DSR gate off (DSR still computed and shown)
    is_sharpe_min: float = 0.0                # in-sample Sharpe floor; 0 = off
    min_positive_blocks: int = 0              # in-sample return must be positive in at least this many of n_blocks equal blocks; 0 = off
    n_blocks: int = 4
    pool: bool = False                        # true = in-sample passers go to a pool to be combined, not straight to out-of-sample
    combo_sharpe_min: float = 1.2             # combined strategy: in-sample Sharpe floor
    val_sharpe_min: float = 0.8               # combined strategy: validation-window Sharpe floor
    blends: list = field(default_factory=lambda: ["by_idea", "spread", "all"])   # pool mode: which blends each check builds, in the order they get validation looks (see kumori/compose.py)
    beta_max: float = 0.75                    # absolute value of beta to the benchmark
    perm_p_max: float = 0.10
    perm_runs: int = 1000
    perm_method: str = "days"                 # days: shuffle whole days | signal: shuffle which stock gets which score
    corr_max: float = 0.75
    oos_sharpe_min: float = 1.2
    cluster_corr: float = 0.5                 # strategies above this correlation are one idea
    detone: bool = True


@dataclass
class Novelty:
    signal_corr_max: float = 0.9
    max_clusters_shown: int = 40


@dataclass
class Agents:
    mode: str = "command"                     # command | mock
    count: int = 5
    per_agent: int = 20
    model: str = "claude-opus-5-5"
    reasoning: str = "low"
    command: str = ('hermes chat --provider anthropic -m {model} --reasoning {reasoning} --ignore-rules '
                    '-q "Read {brief} and follow it exactly. Use the read_file and write_file tools."')
    timeout_min: int = 45
    min_delivered: int = 3
    retries: int = 8
    backoff_min: int = 15


@dataclass
class Lean:
    launcher: str = "/root/Lean/Launcher/bin/Release/QuantConnect.Lean.Launcher.dll"
    python_dll: str = ""
    python_path: str = "/root/Lean/Algorithm/bin/Release"
    data_folder: str = "data"                 # LEAN data root (holds equity/usa/daily)
    cash: float = 100000.0
    timeout_s: int = 1500
    parallel: int = 2
    engine_only: bool = False                 # true = score OOS with the fast engine (no LEAN; for testing)
    mode: str = "local"                       # local: LEAN on this computer | cloud: QuantConnect cloud backtests
    cloud_organization: str = ""              # QuantConnect organization id (cloud mode)
    cloud_credentials: str = "~/.lean/credentials"   # LEAN CLI credentials file: user-id, api-token


SECTIONS = {"run": Run, "data": Data, "universe": Universe, "search": Search, "allocation": Allocation,
            "constraints": Constraints, "gates": Gates, "novelty": Novelty, "agents": Agents, "lean": Lean}


@dataclass
class Spec:
    run: Run
    data: Data
    universe: Universe
    search: Search
    allocation: Allocation
    constraints: Constraints
    gates: Gates
    novelty: Novelty
    agents: Agents
    lean: Lean
    path: str = ""
    custom_constraints: Callable | None = None

    @property
    def workdir(self) -> Path:
        return Path(self.run.workdir)

    def hook_source(self) -> str:
        """Source of the custom constraint function, or '' when it is absent or does nothing."""
        fn = self.custom_constraints
        if fn is None:
            return ""
        try:
            return inspect.getsource(fn)
        except (OSError, TypeError):
            return repr(fn)

    def fingerprint(self) -> str:
        """Hash of everything that changes what a backtest returns. A campaign's trials are
        only comparable under one fingerprint."""
        d = asdict(self.data)
        d.pop("out_of_sample")
        d.pop("validation", None)
        d["path"] = Path(d["path"]).name
        d["fields_path"] = Path(d["fields_path"]).name if d["fields_path"] else ""
        blob = json.dumps({"data": d, "universe": asdict(self.universe), "allocation": asdict(self.allocation),
                           "constraints": asdict(self.constraints), "hook": self.hook_source()}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _build(cls, raw: dict, section: str):
    if not isinstance(raw, dict):
        raise SpecError(f"[{section}] must be a group of settings")
    known = {f.name: f for f in fields(cls)}
    extra = sorted(set(raw) - set(known))
    if extra:
        raise SpecError(f"[{section}] unknown key(s): {', '.join(extra)}. Allowed: {', '.join(known)}")
    obj = cls(**raw)
    for name, f in known.items():
        v, default = getattr(obj, name), f.default
        if isinstance(default, bool) and not isinstance(v, bool):
            raise SpecError(f"[{section}] {name} must be true or false")
        if isinstance(default, (int, float)) and not isinstance(default, bool):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise SpecError(f"[{section}] {name} must be a number")
            if isinstance(default, int) and float(v) != int(v):
                raise SpecError(f"[{section}] {name} must be a whole number")
            setattr(obj, name, type(default)(v))
        if isinstance(default, str) and not isinstance(v, str):
            raise SpecError(f"[{section}] {name} must be text")
        if isinstance(v, (list, tuple)):
            setattr(obj, name, list(v))
    return obj


def validate(s: Spec) -> None:
    a, c, g, d, u = s.allocation, s.constraints, s.gates, s.data, s.universe

    def need(ok, msg):
        if not ok:
            raise SpecError(msg)

    need(d.format in ("csv_wide", "lean_zip"), "[data] format must be csv_wide or lean_zip")
    for key in ("in_sample", "out_of_sample"):
        w = getattr(d, key)
        need(isinstance(w, list) and len(w) == 2 and str(w[0]) < str(w[1]), f"[data] {key} must be [start, end]")
        setattr(d, key, [str(w[0]), str(w[1])])
    need(d.in_sample[1] < d.out_of_sample[0], "[data] out_of_sample must start after in_sample ends")
    if d.validation:
        need(len(d.validation) == 2 and d.in_sample[1] < d.validation[0] <= d.validation[1] < d.out_of_sample[0],
             "[data] validation must lie between in_sample and out_of_sample")
    need(0 <= g.min_positive_blocks <= g.n_blocks and g.n_blocks >= 1, "[gates] need 0 <= min_positive_blocks <= n_blocks")
    need(not g.pool or bool(d.validation), "[gates] pool mode needs a [data] validation window")
    need(len(g.blends) >= 1 and len(set(g.blends)) == len(g.blends) and all(k in ("by_idea", "spread", "all") for k in g.blends),
         "[gates] blends must list one or more of by_idea, spread, all (each once)")

    need(u.mode in ("all", "index", "top_liquid"), "[universe] mode must be all, index or top_liquid")
    need(u.mode != "index" or d.fields_path,
         f"[universe] mode = index needs the '{u.index_field}' field: set [data] fields_path")
    need(u.top_n >= 1 and u.liquidity_window >= 1, "[universe] top_n and liquidity_window must be at least 1")
    need(u.min_price >= 0 and u.min_dollar_volume >= 0, "[universe] floors cannot be negative")
    for key in ("functions", "fields", "exclude_functions", "exclude_fields", "territories"):
        need(all(isinstance(x, str) for x in getattr(s.search, key)), f"[search] {key} must be a list of names")
    need(50 <= s.search.max_chars <= 5000, "[search] max_chars must be between 50 and 5000")

    need(a.style in ("top_n", "signal_weighted"), "[allocation] style must be top_n or signal_weighted")
    need(a.mode in ("long_only", "long_short", "market_neutral"), "[allocation] unknown mode")
    need(a.weighting in ("equal", "invvol", "sqrt_tilt", "signal"), "[allocation] unknown weighting")
    need(a.normalize in ("raw", "rank", "zscore"), "[allocation] normalize must be raw, rank or zscore")
    need(a.zscore_clip > 0, "[allocation] zscore_clip must be positive")
    need(a.execution in ("next_open", "next_close"), "[allocation] execution must be next_open or next_close")
    need(a.rebalance_days >= 1, "[allocation] rebalance_days must be at least 1")
    need(a.gross_long > 0, "[allocation] gross_long must be positive")
    need(0 <= a.vol_target < 3, "[allocation] vol_target is a fraction, e.g. 0.15 for 15%")
    need(0 < a.vol_floor <= 1 <= a.vol_cap, "[allocation] need vol_floor <= 1 <= vol_cap")
    need(a.vol_window >= 5, "[allocation] vol_window must be at least 5 days")
    need(a.cost_bps >= 0 and a.margin_rate >= 0 and a.short_borrow_rate >= 0, "[allocation] costs cannot be negative")
    if a.mode == "long_only":
        need(a.gross_short == 0, "[allocation] long_only needs gross_short = 0")
    else:
        need(a.gross_short > 0, f"[allocation] {a.mode} needs gross_short > 0")
    if a.mode == "market_neutral" or (a.style == "signal_weighted" and a.mode == "long_short"):
        need(abs(a.gross_long - a.gross_short) < 1e-9,
             "[allocation] this style and mode has weights that sum to zero: set gross_long = gross_short")
    if a.style == "top_n":
        need(a.n_long >= 1, "[allocation] n_long must be at least 1")
        need((a.n_short == 0) == (a.mode == "long_only"),
             "[allocation] long_only needs n_short = 0; long_short and market_neutral need n_short >= 1")

    need(isinstance(c.net_exposure, list) and len(c.net_exposure) == 2 and c.net_exposure[0] <= c.net_exposure[1],
         "[constraints] net_exposure must be [low, high]")
    gross, net = a.gross_long + a.gross_short, a.gross_long - a.gross_short
    need(gross <= c.max_gross + 1e-9, f"[constraints] gross {gross:g} exceeds max_gross {c.max_gross:g}")
    need(c.net_exposure[0] - 1e-9 <= net <= c.net_exposure[1] + 1e-9,
         f"[constraints] net exposure {net:g} is outside {c.net_exposure}")
    need(0 < c.max_weight <= max(c.max_gross, 1.0), "[constraints] max_weight must be positive")
    if a.style == "top_n":
        need(a.n_long * c.max_weight >= a.gross_long - 1e-9,
             f"[constraints] {a.n_long} names at max_weight {c.max_weight:g} cannot hold gross_long {a.gross_long:g}")
        if a.n_short:
            need(a.n_short * c.max_weight >= a.gross_short - 1e-9,
                 f"[constraints] {a.n_short} names at max_weight {c.max_weight:g} cannot hold gross_short {a.gross_short:g}")
    need(c.max_turnover >= 0, "[constraints] max_turnover cannot be negative")

    need(0 <= g.dsr_min < 1 and 0 < g.perm_p_max < 1, "[gates] dsr_min and perm_p_max are probabilities")
    need(g.is_sharpe_min >= 0, "[gates] is_sharpe_min cannot be negative")
    need(g.dsr_min > 0 or g.is_sharpe_min > 0, "[gates] turn on at least one of dsr_min or is_sharpe_min")
    need(0 < g.corr_max <= 1 and 0 < g.cluster_corr < 1, "[gates] correlations must be between 0 and 1")
    need(g.perm_runs >= 19, "[gates] perm_runs must be at least 19")
    need(s.lean.mode in ("local", "cloud"), "[lean] mode must be local or cloud")
    need(s.lean.mode != "cloud" or bool(s.lean.cloud_organization), "[lean] cloud mode needs cloud_organization")
    need(g.perm_method in ("days", "signal"), "[gates] perm_method must be days or signal")
    need(s.agents.mode in ("command", "mock"), "[agents] mode must be command or mock")
    need(s.agents.count >= 1 and s.agents.per_agent >= 1, "[agents] count and per_agent must be at least 1")
    need(s.custom_constraints is None or callable(s.custom_constraints), "custom_constraints must be a function")


def spec_from_dict(raw: dict, base_dir=".", custom_constraints: Callable | None = None, path: str = "") -> Spec:
    """Build and validate settings from a dictionary of sections. Relative paths are taken
    from base_dir (the folder of the campaign script or TOML file)."""
    if not isinstance(raw, dict):
        raise SpecError("settings must be a dictionary of sections")
    extra = sorted(set(raw) - set(SECTIONS))
    if extra:
        raise SpecError(f"unknown section(s): {', '.join(extra)}. Allowed: {', '.join(SECTIONS)}")
    parts = {name: _build(cls, dict(raw.get(name, {})), name) for name, cls in SECTIONS.items()}
    spec = Spec(**parts, path=path, custom_constraints=custom_constraints)
    base = Path(base_dir).resolve()

    def absolute(p):
        return str(p) if Path(p).is_absolute() else str((base / p).resolve())
    spec.run.workdir = absolute(spec.run.workdir)
    spec.data.path = absolute(spec.data.path)
    if spec.data.fields_path:
        spec.data.fields_path = absolute(spec.data.fields_path)
    if spec.lean.data_folder:
        spec.lean.data_folder = absolute(spec.lean.data_folder)
    validate(spec)
    return spec


def load_spec(path="spec.toml") -> Spec:
    """Settings from a TOML file."""
    p = Path(path)
    if not p.exists():
        raise SpecError(f"settings file {p} not found")
    with open(p, "rb") as f:
        raw = tomllib.load(f)
    return spec_from_dict(raw, p.resolve().parent, path=str(p.resolve()))
