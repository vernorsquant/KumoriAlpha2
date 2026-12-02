"""Self-test for a campaign's own settings and custom_constraints function.

Run with `python campaign.py selftest`. It also runs automatically before the first round.
It answers two questions about the campaign exactly as configured:

  1. Look-ahead: if everything after a cut-off day is replaced with garbage, do the weights
     and returns before the cut-off stay exactly the same? (They must.)
  2. Limits: is every weight inside max_weight, max_gross and the net exposure range, and
     only on stocks that were in the universe on the decision day?

An agent that edits custom_constraints must run this before starting a campaign.
"""
from __future__ import annotations

import numpy as np

from .backtest import Engine
from .data import Panel
from .formula import FormulaError
from .simulate import build_targets

PROBES = ["rank(-1*ts_delta(close,5))",
          "rank(ts_mean(returns,63))*rank(-1*ts_std(returns,21))",
          "rank(volume/(adv20+1))-rank(ts_std(returns,63))",
          "ts_mean(returns,21)"]


def scrambled_future(panel: Panel, cut: int, seed: int = 0) -> Panel:
    """The same panel with every row from `cut` on replaced by garbage."""
    rng = np.random.default_rng(seed)
    T, N = panel.shape

    def junk(a):
        b = np.array(a, dtype=np.float64, copy=True)
        b[cut:] = b[cut:] * rng.uniform(0.2, 5.0, (T - cut, N))
        return b
    bench = panel.bench.copy()
    bench[cut:] *= rng.uniform(0.5, 2.0, T - cut)
    extra = {}
    for name, a in panel.extra.items():
        b = np.array(a, copy=True)
        tail = b[cut:]
        if name in panel.labels or set(np.unique(tail[np.isfinite(tail)])) <= {0.0, 1.0}:
            b[cut:] = rng.permuted(tail, axis=1)              # labels and 0/1 flags: deal them out again
        else:
            b[cut:] = tail * rng.uniform(0.2, 5.0, tail.shape).astype(b.dtype)
        extra[name] = b
    return Panel(panel.dates, panel.tickers, junk(panel.open), junk(panel.high), junk(panel.low),
                 junk(panel.close), junk(panel.volume), bench, extra, panel.labels,
                 panel.field_docs, panel.label_names)


def probes_for(engine: Engine) -> list[str]:
    out = []
    extra = [f for f in sorted(engine.lang.fields) if f in engine.panel.extra]
    cands = PROBES + [f"rank({f})" for f in extra[:2]]
    if engine.lang.labels and "group_rank" in engine.lang.functions:
        cands.append(f"group_rank(ts_mean(returns,63),{sorted(engine.lang.labels)[0]})")
    for f in cands:
        try:
            engine.lang.parse(f)
            out.append(f)
        except FormulaError:
            continue
    return out[:5]


def selftest(spec, engine: Engine | None = None, log=print) -> bool:
    engine = engine or Engine(spec)
    c = spec.constraints
    T = engine.panel.shape[0]
    formulas = probes_for(engine)
    if not formulas:
        log("selftest: no probe formula fits this search space; nothing was checked")
        return False
    # Cut-offs sit on the day right after a decision day, so that even a one-day peek ahead at
    # that decision changes the result. Several are tried, spread across the window.
    decisions = np.arange(max(engine.start - 1, 0), T - 1, spec.allocation.rebalance_days)
    usable = decisions[(decisions > engine.start + 5) & (decisions < T - 3)]
    if len(usable) == 0:
        usable = decisions[-1:]
    picks = usable[np.unique(np.linspace(0, len(usable) - 1, min(5, len(usable))).astype(int))]
    others = [(int(t) + 1, Engine(spec, scrambled_future(engine.panel, int(t) + 1, seed=int(t)))) for t in picks]
    ok = True
    worst = {"weight": 0.0, "gross": 0.0, "net_hi": -9.0}
    for f in formulas:
        try:
            a = engine.run(f)
            rows, targets = build_targets(engine.signal(f), engine.panel, spec, engine.start, engine.mask)
            runs = [(cut, o.run(f), build_targets(o.signal(f), o.panel, spec, o.start, o.mask)[1])
                    for cut, o in others]
        except Exception as e:
            log(f"  FAIL  {f}: {type(e).__name__}: {e}")
            ok = False
            continue
        for cut, b, b_targets in runs:
            n = cut - engine.start
            k = int(np.sum(rows < cut))
            # what was DECIDED on each day up to the cut-off: target weights and the vol-target scale
            same = [np.array_equal(targets[i], b_targets[i]) and a.sim.scales[i] == b.sim.scales[i] for i in range(k)]
            if not all(same):
                log(f"  FAIL  look-ahead: the weights decided on {engine.panel.dates[rows[same.index(False)]]} "
                    f"changed when data after {engine.panel.dates[cut - 1]} changed ({f})")
                ok = False
                break
            if not np.array_equal(a.returns[:n], b.returns[:n]):
                log(f"  FAIL  look-ahead: returns up to {engine.panel.dates[cut - 1]} changed when later data "
                    f"changed ({f})")
                ok = False
                break
        # limits are checked on the targets (a stock with no price that day cannot be traded,
        # so a held position may drift a little past max_weight until it can be)
        scaled = targets * a.sim.scales[:, None]
        worst["weight"] = max(worst["weight"], float(np.abs(scaled).max(initial=0.0)))
        worst["gross"] = max(worst["gross"], float(np.abs(a.sim.weights).sum(axis=1).max(initial=0.0)),
                             float(np.abs(scaled).sum(axis=1).max(initial=0.0)))
        worst["net_hi"] = max(worst["net_hi"], float(scaled.sum(axis=1).max(initial=-9.0)))
        outside = sum(int(np.sum((np.abs(targets[i]) > 1e-9) & ~engine.mask[t])) for i, t in enumerate(rows))
        if outside:
            log(f"  FAIL  {outside} target position(s) are in stocks outside the universe on the decision day ({f})")
            ok = False
    tol = 1e-6
    if worst["weight"] > c.max_weight + tol:
        log(f"  FAIL  a weight of {worst['weight']:.4f} exceeds max_weight {c.max_weight:g}")
        ok = False
    if worst["gross"] > c.max_gross + tol:
        log(f"  FAIL  gross exposure {worst['gross']:.4f} exceeds max_gross {c.max_gross:g}")
        ok = False
    if worst["net_hi"] > c.net_exposure[1] + tol:
        log(f"  FAIL  net exposure {worst['net_hi']:.4f} exceeds {c.net_exposure[1]:g}")
        ok = False
    hook = "with custom_constraints" if spec.custom_constraints is not None else "no custom_constraints"
    log(f"selftest {'PASSED' if ok else 'FAILED'}: {len(formulas)} probe formulas, {hook}; "
        f"largest weight {worst['weight']:.3f}, largest gross {worst['gross']:.3f}")
    return ok
