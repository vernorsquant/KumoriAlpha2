"""Speed benchmark for the engine, on whatever data the spec sheet points at.

Times signal evaluation, a full backtest and the permutation test for three formulas
(cheap, typical, heavy), and compares signal time with the v1 pandas engine.

Run: python tools/bench_speed.py [settings.toml] [permutations]
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))
warnings.simplefilter("ignore")

from kumori.backtest import Engine  # noqa: E402
from kumori.permutation import permutation_test  # noqa: E402
from kumori.spec import load_spec  # noqa: E402

FORMULAS = {
    "cheap": "rank(-1*ts_delta(close,5))",
    "typical": "rank(ts_mean((log(close/open+1e-9)-log(open/(ts_delay(close,1)+0.001)+1e-9))"
               "*(1-rank((high-low)/close)),126))",
    "heavy": "rank(decay_linear(ts_rank(log(close/open+1e-9)-log(open/(ts_delay(close,1)+0.001)+1e-9),21),63))"
             "*rank(-1*ts_mean(log((high+.001)/(open+.001))*log((high+.001)/(close+.001))"
             "+log((low+.001)/(open+.001))*log((low+.001)/(close+.001)),63))",
    "new operators": "rank(neutralize(ts_slope(log(close),126)*ts_r2(log(close),126),ts_beta(returns,mkt,126)))"
                     "*rank(-1*ts_downside_std(ts_resid(returns,mkt,63),63))",
}


def best(fn, n=3):
    t = np.inf
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        t = min(t, time.perf_counter() - t0)
    return out, t


def v1_engine(panel):
    try:
        import pandas as pd
        from alpha_engine import AlphaEngine
    except Exception:
        return None
    idx = pd.DatetimeIndex(panel.dates)
    f = lambda a: pd.DataFrame(a, index=idx, columns=panel.tickers)
    return AlphaEngine(close=f(panel.close), open_=f(panel.open), high=f(panel.high), low=f(panel.low),
                       volume=f(panel.volume))


def main():
    spec = load_spec(sys.argv[1] if len(sys.argv) > 1 else ROOT / "tests" / "spec_play.toml")
    n_perm = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    eng = Engine(spec)
    T, N = eng.panel.shape
    print(f"data: {T} days x {N} stocks, in-sample from row {eng.start}\n")
    for f in FORMULAS.values():                                   # compile everything once
        eng.run(f)
    old = v1_engine(eng.panel)
    print(f"{'formula':<15}{'signal ms':>10}{'v1 signal ms':>14}{'speed-up':>10}{'backtest ms':>13}"
          f"{'perms / s':>11}{'Sharpe':>8}")
    for name, f in FORMULAS.items():
        _, t_sig = best(lambda: eng.signal(f))
        res, t_bt = best(lambda: eng.run(f))
        t_old = None
        if old is not None and name != "new operators":
            _, t_old = best(lambda: old.eval(f), 1)
        t0 = time.perf_counter()
        permutation_test(eng, f, 99.0, runs=n_perm, seed=0)
        per_s = n_perm / (time.perf_counter() - t0)
        print(f"{name:<15}{t_sig * 1e3:>10.1f}"
              + (f"{t_old * 1e3:>14.0f}{t_old / t_sig:>9.0f}x" if t_old else f"{'n/a':>14}{'':>10}")
              + f"{t_bt * 1e3:>13.1f}{per_s:>11.1f}{res.stats['sharpe']:>8.2f}")
    print(f"\nA {spec.gates.perm_runs}-run permutation test takes about "
          f"{spec.gates.perm_runs / per_s:.0f}s at the last rate; it stops early when the verdict is certain.")


if __name__ == "__main__":
    main()
