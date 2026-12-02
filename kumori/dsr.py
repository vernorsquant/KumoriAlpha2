"""Deflated Sharpe Ratio with an effective number of trials from clustering.

Pipeline:
    returns (T x N, one column per tried strategy)
      -> correlation matrix
      -> optional detoning (remove the market mode shared by long-biased books)
      -> optional Marchenko-Pastur denoising
      -> hierarchical clustering, cut at a correlation threshold
      -> N = number of clusters, V = variance of per-cluster Sharpe ratios
      -> DSR of the candidate against the expected max Sharpe of N noise trials

All Sharpe ratios are PER-PERIOD (daily if returns are daily). Never mix an
annualized Sharpe with a daily T.

References: Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio", JPM.
Dependencies: numpy, scipy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------- Sharpe

def sharpe(r: np.ndarray, axis: int = 0) -> np.ndarray:
    """Per-period Sharpe ratio (mean / std, ddof=1)."""
    r = np.asarray(r, dtype=float)
    return r.mean(axis=axis) / r.std(axis=axis, ddof=1)


def expected_max_sharpe(n_trials: float, var_sharpe: float, mean_sharpe: float = 0.0) -> float:
    """Expected best Sharpe among n_trials strategies with no skill (the DSR benchmark SR0).

    SR0 = M + sqrt(V) * [ (1-g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e)) ]

    M is the Sharpe a typical skill-less trial earns. The textbook formula takes M = 0. That
    is wrong for books that all carry the same drift (long-only stock portfolios in a rising
    market all earn roughly the market's Sharpe), so M is passed in: the average Sharpe
    across the ideas tried, never below 0.
    """
    m = max(float(mean_sharpe), 0.0)
    if n_trials < 2:
        return m
    n = float(n_trials)
    z = (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * np.e))
    return float(m + np.sqrt(var_sharpe) * z)


def psr(sr: float, sr_benchmark: float, T: int, skewness: float, kurt: float) -> float:
    """Probability the true Sharpe exceeds sr_benchmark (kurt is non-excess, normal = 3)."""
    denom = 1 - skewness * sr + (kurt - 1) / 4 * sr ** 2
    if denom <= 0:
        return float("nan")
    return float(norm.cdf((sr - sr_benchmark) * np.sqrt(T - 1) / np.sqrt(denom)))


def deflated_sharpe(r: np.ndarray, n_trials: float, var_sharpe: float, mean_sharpe: float = 0.0) -> dict:
    """DSR of one return series given the effective number of trials, the Sharpe variance
    across them and their average Sharpe."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    sr = float(sharpe(r))
    sr0 = expected_max_sharpe(n_trials, var_sharpe, mean_sharpe)
    return {
        "sr": sr,
        "sr0": sr0,
        "T": len(r),
        "skew": float(skew(r)),
        "kurt": float(kurtosis(r, fisher=False)),
        "dsr": psr(sr, sr0, len(r), float(skew(r)), float(kurtosis(r, fisher=False))),
    }


# -------------------------------------------------------- correlation helpers

def _fix_diag(C: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    C = C / np.outer(d, d)
    np.fill_diagonal(C, 1.0)
    return np.clip(C, -1.0, 1.0)


def detone(C: np.ndarray, n_modes: int = 1) -> np.ndarray:
    """Remove the top n_modes eigen-directions (the market mode) and re-normalize."""
    ev, V = np.linalg.eigh(C)
    idx = np.argsort(ev)[::-1]
    ev, V = ev[idx], V[:, idx]
    C2 = C - V[:, :n_modes] @ np.diag(ev[:n_modes]) @ V[:, :n_modes].T
    return _fix_diag(C2)


def mp_denoise(C: np.ndarray, T: int, max_iter: int = 20) -> tuple[np.ndarray, dict]:
    """Constant-residual Marchenko-Pastur denoising.

    The noise variance sigma^2 is fitted iteratively as the share of variance not
    explained by the eigenvalues above the MP edge, instead of assuming 1.
    """
    N = C.shape[0]
    q = N / float(T)
    ev, V = np.linalg.eigh(C)
    idx = np.argsort(ev)[::-1]
    ev, V = ev[idx], V[:, idx]
    sigma2 = 1.0
    for _ in range(max_iter):
        lam_plus = sigma2 * (1 + np.sqrt(q)) ** 2
        signal = ev > lam_plus
        new_sigma2 = max(1.0 - ev[signal].sum() / N, 1e-6)
        if abs(new_sigma2 - sigma2) < 1e-8:
            break
        sigma2 = new_sigma2
    lam_plus = sigma2 * (1 + np.sqrt(q)) ** 2
    signal = ev > lam_plus
    ev2 = ev.copy()
    if (~signal).any():
        ev2[~signal] = ev[~signal].mean()
    C2 = _fix_diag(V @ np.diag(ev2) @ V.T)
    return C2, {"sigma2": sigma2, "lam_plus": lam_plus, "n_above_edge": int(signal.sum())}


# ------------------------------------------------------------------ clustering

def cluster_strategies(
    C: np.ndarray,
    corr_threshold: float = 0.5,
    method: str = "average",
) -> np.ndarray:
    """Hierarchical clustering on correlation distance d = sqrt((1 - rho) / 2).

    Strategies end up in one cluster when they are (on average, for 'average'
    linkage) correlated above corr_threshold. Returns integer labels.
    """
    D = np.sqrt(np.clip((1 - C) / 2, 0, None))
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method=method)
    cut = np.sqrt((1 - corr_threshold) / 2)
    return fcluster(Z, t=cut, criterion="distance")


@dataclass
class TrialEstimate:
    n_raw: int
    n_clusters: int
    var_sharpe: float          # variance of per-cluster mean Sharpe (per-period units)
    labels: np.ndarray         # cluster id of every trial
    mp_info: dict | None
    mean_sharpe: float = 0.0   # average per-cluster Sharpe: what a typical trial earns

    @property
    def sr0(self) -> float:
        """The bar: expected best per-period Sharpe from n_clusters skill-less tries."""
        return expected_max_sharpe(self.n_clusters, self.var_sharpe, self.mean_sharpe)


MAX_FULL = 2500    # above this many trials, near-identical ones are merged before clustering


def _premerge(R: np.ndarray, threshold: float, chunk: int = 400) -> np.ndarray:
    """Greedy grouping of near-identical return series (correlation >= threshold).
    Returns a group id per column. Keeps the full clustering affordable for many trials."""
    T, n = R.shape
    Z = R - R.mean(axis=0)
    sd = Z.std(axis=0)
    Z = Z / np.where(sd > 0, sd, 1.0) / np.sqrt(T)
    group = np.full(n, -1)
    leaders: list[int] = []
    for a in range(0, n, chunk):
        idx = np.arange(a, min(a + chunk, n))
        if leaders:
            c = Z[:, leaders].T @ Z[:, idx]
            best = c.argmax(axis=0)
            hit = c[best, np.arange(len(idx))] >= threshold
            group[idx[hit]] = best[hit]
            idx = idx[~hit]
        for j in idx:                                  # the rest: compare within the chunk
            assigned = False
            for g in range(len(leaders) - 1, -1, -1):
                if leaders[g] < a:
                    break
                if float(Z[:, leaders[g]] @ Z[:, j]) >= threshold:
                    group[j] = g
                    assigned = True
                    break
            if not assigned:
                leaders.append(int(j))
                group[j] = len(leaders) - 1
    return group


def remove_market(R: np.ndarray, market: np.ndarray) -> np.ndarray:
    """Each column of R with its market part (beta x market return) taken out."""
    m = np.asarray(market, dtype=float)
    ok = np.isfinite(m)
    mc = np.where(ok, m - m[ok].mean(), 0.0)
    var = float(mc @ mc)
    if var <= 0:
        return R
    beta = (mc @ (R - R.mean(axis=0))) / var
    return R - np.outer(mc, beta)


def _is_broad(C: np.ndarray) -> bool:
    """True when the top eigenvector loads on most of the series (a market-like mode), not on
    one large cluster. Removing a cluster's own factor would wrongly break that cluster up."""
    ev, V = np.linalg.eigh(C)
    v = V[:, -1]
    return 1.0 / float(np.sum(v ** 4)) >= 0.7 * len(v)


def effective_trials(
    R: np.ndarray,
    corr_threshold: float = 0.5,
    method: str = "average",
    denoise: bool = True,
    detone_market: bool = True,
    market: np.ndarray | None = None,
) -> TrialEstimate:
    """Estimate N (number of clusters), V and the average Sharpe for DSR from a T x N matrix
    of trial returns.

    The market's part is removed before strategies are compared, so books are not lumped
    together just for moving with the market: by regression on `market` (the benchmark's
    returns) when it is given, otherwise by dropping the top eigenvector when it is broad."""
    R = np.asarray(R, dtype=float)
    T, N = R.shape
    srs = sharpe(R)
    if market is not None and detone_market:
        Rc = remove_market(R, market)
        detone_market = False
    else:
        Rc = R
    if N < 3:
        v = float(srs.var(ddof=1)) if N > 1 else 0.0
        return TrialEstimate(N, N, v, np.arange(1, N + 1), None, float(srs.mean()) if N else 0.0)
    group = np.arange(N)
    M = Rc
    if N > MAX_FULL:
        for thr in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
            group = _premerge(Rc, max(thr, corr_threshold))
            if group.max() + 1 <= MAX_FULL or thr <= corr_threshold:
                break
        M = np.column_stack([Rc[:, group == g].mean(axis=1) for g in range(group.max() + 1)])
    n = M.shape[1]
    C = np.corrcoef(M, rowvar=False)
    info = None
    if n >= 10:
        if detone_market and _is_broad(C):
            C = detone(C, 1)
        if denoise:
            C, info = mp_denoise(C, T)
    labels = cluster_strategies(C, corr_threshold, method)[group]
    cluster_sr = np.array([srs[labels == k].mean() for k in np.unique(labels)])
    # V: spread of Sharpe across independent ideas. With a single cluster fall back
    # to the spread across raw trials so SR0 is not silently zero.
    var_sr = float(cluster_sr.var(ddof=1)) if len(cluster_sr) > 1 else float(srs.var(ddof=1))
    return TrialEstimate(N, len(cluster_sr), var_sr, labels, info, float(cluster_sr.mean()))


def deflated_sharpe_all(R: np.ndarray, n_trials: float, var_sharpe: float, mean_sharpe: float = 0.0) -> np.ndarray:
    """DSR of every column of R at once."""
    R = np.asarray(R, dtype=float)
    T = R.shape[0]
    sr = sharpe(R)
    sk = skew(R, axis=0)
    ku = kurtosis(R, axis=0, fisher=False)
    sr0 = expected_max_sharpe(n_trials, var_sharpe, mean_sharpe)
    denom = 1 - sk * sr + (ku - 1) / 4 * sr ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(denom)
    return np.where(denom > 0, norm.cdf(z), np.nan)
