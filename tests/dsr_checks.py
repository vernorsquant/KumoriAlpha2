"""Synthetic tests for kumori/dsr.py. Run: python tests/dsr_checks.py

Each test builds fake strategy returns where the right answer is known, then
checks the cluster count and the DSR verdict. No market data needed.
"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from kumori.dsr import (  # noqa: E402
    deflated_sharpe,
    effective_trials,
    expected_max_sharpe,
    sharpe,
)

DAYS = 252
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def noise(rng, T, N, vol=0.01, df=None):
    """Zero-mean daily returns; df gives Student-t fat tails scaled to the same vol."""
    if df is None:
        return rng.normal(0, vol, (T, N))
    x = rng.standard_t(df, (T, N))
    return x / np.sqrt(df / (df - 2)) * vol


def clustered(rng, T, k, per, rho=0.9, vol=0.01, market=0.0):
    """k independent ideas, `per` near-copies each (within-cluster corr ~rho),
    plus an optional common market factor loading."""
    base = rng.normal(0, 1, (T, k))
    mkt = rng.normal(0, 1, (T, 1))
    cols = []
    for j in range(k):
        idio = rng.normal(0, 1, (T, per))
        x = np.sqrt(rho) * base[:, [j]] + np.sqrt(1 - rho) * idio
        x = np.sqrt(1 - market ** 2) * x + market * mkt
        cols.append(x)
    return np.hstack(cols) * vol


# ----------------------------------------------------------------------- tests

def test_expected_max_formula(rng):
    """SR0 formula vs Monte Carlo maximum of N standard normals."""
    worst = 0.0
    for n in (10, 100, 1000, 5000):
        mc = rng.standard_normal((4000, n)).max(axis=1).mean()
        approx = expected_max_sharpe(n, 1.0)
        worst = max(worst, abs(approx - mc) / mc)
    check("expected-max formula", worst < 0.05, f"worst relative error {worst:.3%}")


def test_independent_noise(rng):
    T, N = 2000, 300
    est = effective_trials(noise(rng, T, N))
    check("independent noise -> N ~ raw count", est.n_clusters >= 0.95 * N,
          f"{est.n_clusters} clusters from {N} independent trials")


def test_near_copies(rng):
    T, k, per = 2000, 20, 25
    est = effective_trials(clustered(rng, T, k, per, rho=0.9))
    check("20 ideas x 25 copies -> N ~ 20", abs(est.n_clusters - k) <= 2,
          f"{est.n_clusters} clusters from {k*per} trials")


def test_market_factor(rng):
    """Long-biased books share a market mode. Without detoning they merge into one blob."""
    T, k, per = 2000, 20, 25
    R = clustered(rng, T, k, per, rho=0.9, market=0.75)
    raw = effective_trials(R, detone_market=False)
    det = effective_trials(R, detone_market=True)
    check("market factor, detoned -> N ~ 20", abs(det.n_clusters - k) <= 2,
          f"no detone: {raw.n_clusters} clusters, detoned: {det.n_clusters} clusters")


def test_big_cluster_is_not_mistaken_for_the_market(rng):
    """One idea copied 150 times among 150 unrelated ones. Its common factor is the largest
    eigenvector, but it is a cluster, not the market, and must stay one idea."""
    T = 2000
    R = np.hstack([clustered(rng, T, 1, 150, rho=0.9), noise(rng, T, 150)])
    est = effective_trials(R)
    check("a large cluster is kept whole", 148 <= est.n_clusters <= 153,
          f"{est.n_clusters} clusters from 150 copies of one idea plus 150 unrelated ideas")


def test_market_removed_by_regression(rng):
    """With the benchmark's returns supplied, the market part is regressed out directly."""
    T, k, per = 2000, 20, 25
    mkt = rng.normal(0, 0.01, T)
    R = clustered(rng, T, k, per, rho=0.9) + 1.2 * mkt[:, None]
    est = effective_trials(R, market=mkt)
    check("benchmark regression -> N ~ 20", abs(est.n_clusters - k) <= 2,
          f"{est.n_clusters} clusters with the benchmark supplied")


def false_pass_rate(rng, reps, T, N, df=None, n_override=None):
    """Search N pure-noise strategies, pick the best, count how often DSR > 0.95."""
    hits = 0
    for _ in range(reps):
        R = noise(rng, T, N, df=df)
        est = effective_trials(R)
        best = int(np.argmax(sharpe(R)))
        n_used = est.n_clusters if n_override is None else n_override
        if deflated_sharpe(R[:, best], n_used, est.var_sharpe, est.mean_sharpe)["dsr"] > 0.95:
            hits += 1
    return hits / reps


def test_false_positive_rate(rng):
    rate = false_pass_rate(rng, reps=300, T=1000, N=200)
    check("best of 200 noise strategies rarely passes", rate <= 0.08,
          f"false pass rate {rate:.1%} (target ~5% or less)")


def test_false_positive_fat_tails(rng):
    rate = false_pass_rate(rng, reps=300, T=1000, N=200, df=4)
    check("same, Student-t(4) fat tails", rate <= 0.08, f"false pass rate {rate:.1%}")


def test_undercounted_n(rng):
    """Using a tiny N (e.g. eigenvalues above the MP edge) lets luck through."""
    right = false_pass_rate(rng, reps=300, T=1000, N=200)
    wrong = false_pass_rate(rng, reps=300, T=1000, N=200, n_override=3)
    check("undercounting N inflates false passes", wrong > 3 * max(right, 0.01),
          f"N=clusters: {right:.1%}   N=3: {wrong:.1%}")


def test_shared_drift(rng):
    """Long-only books: every trial earns the same market drift (annual Sharpe about 1).
    Without centering the bar on the average trial, nearly every best-of-N passes."""
    T, N, reps = 1000, 200, 200
    naive = centered = 0
    for _ in range(reps):
        mkt = rng.normal(0.0006, 0.009, (T, 1))                 # market: annual Sharpe about 1.06
        R = mkt + noise(rng, T, N, vol=0.006)
        est = effective_trials(R)
        best = R[:, int(np.argmax(sharpe(R)))]
        naive += deflated_sharpe(best, est.n_clusters, est.var_sharpe)["dsr"] > 0.95
        centered += deflated_sharpe(best, est.n_clusters, est.var_sharpe, est.mean_sharpe)["dsr"] > 0.95
    check("shared market drift does not fool the gate", centered / reps <= 0.08 and naive / reps > 0.5,
          f"false pass rate {centered / reps:.1%} with the bar centered on the average trial, "
          f"{naive / reps:.1%} with the textbook zero-mean bar")


def test_real_edge_detected(rng):
    """One strategy with a true annual Sharpe of 2.5 hidden among 200 noise trials."""
    T, N = 2000, 200
    detected = 0
    for _ in range(50):
        R = noise(rng, T, N)
        R[:, 0] += 2.5 / np.sqrt(DAYS) * 0.01
        est = effective_trials(R)
        if deflated_sharpe(R[:, 0], est.n_clusters, est.var_sharpe, est.mean_sharpe)["dsr"] > 0.95:
            detected += 1
    check("true annual Sharpe 2.5 among 200 trials is found", detected >= 45,
          f"detected in {detected}/50 runs")


def test_weak_edge_report(rng):
    """Not a pass/fail: how DSR treats a true annual Sharpe of 1.0 over 8 years."""
    T, N = 2016, 200
    R = noise(rng, T, N)
    R[:, 0] += 1.0 / np.sqrt(DAYS) * 0.01
    est = effective_trials(R)
    d = deflated_sharpe(R[:, 0], est.n_clusters, est.var_sharpe, est.mean_sharpe)
    print(f"[INFO] true annual Sharpe 1.0, 200 trials: measured {d['sr']*np.sqrt(DAYS):.2f}, "
          f"bar SR0 {d['sr0']*np.sqrt(DAYS):.2f} annualized, DSR {d['dsr']:.3f}")


def main():
    rng = np.random.default_rng(7)
    t0 = time.time()
    for fn in (
        test_expected_max_formula,
        test_independent_noise,
        test_near_copies,
        test_market_factor,
        test_big_cluster_is_not_mistaken_for_the_market,
        test_market_removed_by_regression,
        test_false_positive_rate,
        test_false_positive_fat_tails,
        test_undercounted_n,
        test_shared_drift,
        test_real_edge_detected,
        test_weak_edge_report,
    ):
        fn(rng)
    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed in {time.time() - t0:.1f}s")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
