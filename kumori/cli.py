"""Command line for a campaign.

    python campaign.py <command>            settings come from the campaign script
    python -m kumori <command> --spec x.toml   settings come from a TOML file

Commands:
  check       validate the settings and the data, and print the whole setup in plain words
  selftest    prove the settings and custom_constraints do not look ahead or break a limit
  round       run one round
  loop        run rounds until stopped (--rounds N for a fixed number)
  oos         run the out-of-sample check for every waiting strategy
  status      print where the campaign stands
  dashboard   rebuild the dashboard page
  rescore     recompute every DSR and update the leaderboard
  usage       print operator usage
  backtest    backtest one formula in-sample (--perm N adds a permutation test)
"""
from __future__ import annotations

import argparse
import sys
import time

from .spec import SpecError, load_spec

COMMANDS = ["check", "selftest", "round", "loop", "oos", "cloud", "compose", "status", "dashboard", "rescore", "usage", "backtest"]


def log(msg=""):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def describe(spec, engine=None) -> list[str]:
    """The whole setup in plain words, for a person to confirm before a campaign starts."""
    d, u, a, c, g, s = spec.data, spec.universe, spec.allocation, spec.constraints, spec.gates, spec.search
    from .prompts import _allocation_text, _universe_text
    out = [f"Campaign '{spec.run.name}', output in {spec.workdir}",
           f"Data: {d.path} ({d.format}), benchmark {d.benchmark}"
           + (f", extra fields from {d.fields_path}" if d.fields_path else ", price and volume only"),
           f"In-sample {d.in_sample[0]} to {d.in_sample[1]}; " + (f"validation (held back, never shown to agents) {d.validation[0]} to {d.validation[1]}; " if d.validation else "") + f"out-of-sample {d.out_of_sample[0]} to {d.out_of_sample[1]}",
           f"Universe: {_universe_text(spec)}",
           f"Allocation ({a.style}, {a.mode.replace('_', ' ')}): {_allocation_text(spec)}",
           f"Execution: {'next open' if a.execution == 'next_open' else 'next close'}; "
           f"interest on borrowed cash {a.margin_rate:.2%}/yr; fee on shorts {a.short_borrow_rate:.2%}/yr",
           f"Constraints: no name above {c.max_weight:.0%}; gross at most {c.max_gross:g}; net exposure "
           f"{c.net_exposure[0]:g} to {c.net_exposure[1]:g}; "
           + (f"turnover at most {c.max_turnover:.0%} per rebalance" if c.max_turnover else "no turnover cap"),
           "Custom constraints: " + ("YES, the custom_constraints function in the campaign script is active"
                                     if spec.custom_constraints is not None else "none"),
           f"Gates: " + (f"in-sample Sharpe >= {g.is_sharpe_min:g}; " if g.is_sharpe_min > 0 else "") + (f"positive in >= {g.min_positive_blocks} of {g.n_blocks} in-sample blocks; " if g.min_positive_blocks else "") + (f"POOL mode: passers are combined (combined in-sample Sharpe >= {g.combo_sharpe_min:g}, validation Sharpe >= {g.val_sharpe_min:g}; blends built per check: {', '.join(g.blends)}) before any out-of-sample run; " if g.pool else "") + (f"DSR >= {g.dsr_min:g}; " if g.dsr_min > 0 else "DSR gate off (still computed); ") + f"|beta| < {g.beta_max:g}; permutation p < {g.perm_p_max:g} "
           f"({g.perm_runs} runs, shuffling {'whole days' if g.perm_method == 'days' else 'which stock gets which score'}); "
           f"correlation with leaderboard < {g.corr_max:g}; out-of-sample Sharpe >= {g.oos_sharpe_min:g}",
           f"Agents: {spec.agents.count} per round, {spec.agents.per_agent} formulas each, "
           + ("mock agent (testing)" if spec.agents.mode == "mock" else f"model {spec.agents.model}"),
           "Out-of-sample: " + ("fast engine only (TESTING, not LEAN)" if spec.lean.engine_only else
                                 (f"QuantConnect cloud backtest (organization {spec.lean.cloud_organization[:6]}...), the final say"
                                  if spec.lean.mode == "cloud" else "LEAN on this computer"))]
    if engine is not None:
        lang = engine.lang
        extra = sorted(f for f in lang.fields | lang.labels if f in engine.panel.extra)
        out.append(f"Search space: {len(lang.functions)} functions, {len(lang.fields) + len(lang.labels)} fields"
                   + (f" (extra: {', '.join(extra)})" if extra else "")
                   + (f"; territories: {', '.join(s.territories)}" if s.territories else "; all territories")
                   + f"; formulas up to {lang.max_chars} characters")
        m = engine.mask[engine.start:]
        out.append(f"Universe size in-sample: {int(m.sum(axis=1).min())} to {int(m.sum(axis=1).max())} stocks a day "
                   f"(median {int(np_median(m.sum(axis=1)))})")
    return out


def np_median(x):
    import numpy as np
    return float(np.median(x))


def main(argv=None, spec=None) -> int:
    ap = argparse.ArgumentParser(prog="kumori", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("formula", nargs="?", help="formula for the backtest command")
    if spec is None:
        ap.add_argument("--spec", default="spec.toml", help="TOML settings file")
    ap.add_argument("--rounds", type=int, default=None, help="loop: number of rounds (0 = until a STOP file appears)")
    ap.add_argument("--perm", type=int, default=0, help="backtest: number of permutation runs")
    ap.add_argument("--limit", type=int, default=0, help="oos: run at most this many")
    args = ap.parse_args(argv)
    if spec is None:
        try:
            spec = load_spec(args.spec)
        except SpecError as e:
            print(f"settings problem: {e}", file=sys.stderr)
            return 2

    from .backtest import Engine
    from .data import sanity_check
    from .formula import FormulaError

    if args.command in ("check", "selftest", "backtest"):
        try:
            eng = Engine(spec)
        except (FormulaError, ValueError, FileNotFoundError) as e:
            print(f"settings problem: {e}", file=sys.stderr)
            return 2

    if args.command == "check":
        panel = eng.panel
        T, N = panel.shape
        print(f"settings OK; fingerprint {spec.fingerprint()}")
        print(f"data: {N} stocks, {T} days up to the in-sample end, {panel.dates[0]} .. {panel.dates[-1]}")
        warm = eng.start
        print(f"  in-sample days: {T - warm}; warm-up before in-sample: {warm} days"
              + ("" if warm >= 252 else "   <-- under a year; long windows start empty"))
        for w in sanity_check(panel):
            print(f"  WARNING: {w}")
        print("\nSETUP")
        for line in describe(spec, eng):
            print("  " + line)
        return 0

    if args.command == "selftest":
        from .selftest import selftest
        return 0 if selftest(spec, eng, print) else 1

    if args.command == "backtest":
        if not args.formula:
            ap.error("backtest needs a formula")
        t0 = time.time()
        try:
            res = eng.run(args.formula)
        except FormulaError as e:
            print(f"formula problem: {e}", file=sys.stderr)
            return 2
        s = res.stats
        print(f"in-sample {spec.data.in_sample[0]} .. {spec.data.in_sample[1]} ({time.time() - t0:.2f}s)")
        print(f"  Sharpe {s['sharpe']:.3f}   return {s['ann_return']:.1%}   vol {s['ann_vol']:.1%}   "
              f"max drawdown {s['max_drawdown']:.1%}")
        print(f"  beta {s['beta']:.2f}   Sharpe after removing beta {s['alpha_sharpe']:.3f}   "
              f"turnover {s['turnover']:.1f}x/yr   trades {s['trades']}   names held {s['avg_names']:.0f}")
        if args.perm:
            from .permutation import permutation_test
            t0 = time.time()
            p = permutation_test(eng, args.formula, s["sharpe"], args.perm, method=spec.gates.perm_method)
            print(f"  permutation test ({p.method}): p = {p.p:.3f} ({p.beaten} of {p.runs} shuffled runs did at least "
                  f"as well; shuffled mean Sharpe {p.null_mean:.2f}, 95th pct {p.null_p95:.2f}; {time.time() - t0:.0f}s)")
        return 0

    if args.command == "compose":
        # combine the pool, apply the in-sample and validation gates, then the cloud out-of-sample run
        from . import compose
        from .store import Store
        store = Store(spec.workdir / "kumori.db", spec)
        compose.build(spec, store, log)
        if spec.lean.mode == "cloud":
            compose.run_cloud(spec, store, log)
        return 0

    if args.command == "cloud" or (args.command == "oos" and spec.lean.mode == "cloud"):
        # QuantConnect cloud out-of-sample: needs only the store, never the in-sample engine
        if spec.lean.mode != "cloud":
            print("the cloud command needs lean.mode = cloud", file=sys.stderr)
            return 2
        from . import qc_cloud
        from .store import Store
        store = Store(spec.workdir / "kumori.db", spec)
        if args.command == "cloud":
            qc_cloud.watch(spec, store, log)
        else:
            done = qc_cloud.run_pending_cloud(spec, store, log, limit=args.limit)
            if not done:
                log("nothing finished an out-of-sample cloud run")
        return 0

    from .pipeline import Campaign
    try:
        camp = Campaign(spec, log)
    except (FormulaError, ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"cannot start: {e}", file=sys.stderr)
        return 2
    store = camp.store

    if args.command == "round":
        camp.run_round()
    elif args.command == "loop":
        camp.loop(spec.run.max_rounds if args.rounds is None else args.rounds)
    elif args.command == "oos":
        from . import dashboard, lean_handoff
        lean_handoff.export_pending(spec, store, log)
        done = lean_handoff.run_pending(spec, store, log, limit=args.limit)
        if not done:
            log("nothing is waiting for an out-of-sample run")
        dashboard.build(spec, store, camp.engine)
    elif args.command == "rescore":
        from . import dashboard, leaderboard
        scores = leaderboard.rescore(store, spec, max(store.next_round() - 1, 0), log)
        if scores.est:
            log(f"{len(scores.ids)} trials in {scores.est.n_clusters} ideas; luck bar is Sharpe {scores.sr0_annual:.2f}")
        dashboard.build(spec, store, camp.engine)
    elif args.command == "dashboard":
        from . import dashboard
        print(dashboard.build(spec, store, camp.engine))
    elif args.command == "usage":
        from .prompts import operator_usage
        u = operator_usage(store, camp.engine.lang)
        print(f"{u['n']} backtested formulas")
        for k, c, share in sorted(u["functions"] + u["fields"], key=lambda x: -x[1]):
            print(f"  {k:<18} {c:>6}  {share:6.1%}")
    elif args.command == "status":
        rounds = store.rounds()
        last = rounds[-1] if rounds else None
        n_tested = store.count("status='tested'")
        print(f"campaign {spec.run.name} in {spec.workdir}")
        print(f"  rounds finished: {len(rounds)}")
        print(f"  formulas: {store.count()} received, {n_tested} backtested")
        if last:
            print(f"  distinct ideas: {last['n_clusters']}; luck bar: Sharpe {last['sr0_annual']:.2f}")
        for state in ("active", "pending_oos", "failed_oos", "dropped", "replaced"):
            print(f"  leaderboard {state}: {len(store.board((state,)))}")
        print(f"  out-of-sample runs used: {store.oos_run_count()}")
        for e in store.board(("active",)):
            print(f"    #{e['trial_id']}  DSR {e['dsr']:.3f}  Sharpe {e['sharpe']:.2f}  OOS {e['oos_sharpe']:.2f}  {e['formula'][:80]}")
    return 0


def run_campaign(settings: dict, custom_constraints=None, script: str = "", argv=None) -> int:
    """Entry point for a campaign script: build the settings from its SETTINGS dictionary and
    its custom_constraints function, then run the command given on the command line."""
    from pathlib import Path
    from .spec import spec_from_dict
    base = Path(script).resolve().parent if script else Path.cwd()
    try:
        spec = spec_from_dict(settings, base, custom_constraints, path=str(Path(script).resolve()) if script else "")
    except SpecError as e:
        print(f"settings problem: {e}", file=sys.stderr)
        return 2
    return main(argv, spec)
