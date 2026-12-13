"""
paper_research/src/stat_tests.py
================================================================================
Formal econometric inference & anti-data-snooping suite (pure NumPy / SciPy):
  1. Newey-West (1987) HAC t-statistic & two-sided p-value (Bartlett kernel)
  2. Ledoit & Wolf (2008) Studentized Circular Block Bootstrap Sharpe diff test
  3. Hansen (2005) Superior Predictive Ability (SPA) & White (2000) RC test
  4. Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR) & PSR(0)
"""

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


# ==============================================================================
# 1. Newey-West (1987) HAC t-test on Daily Excess Returns
# ==============================================================================
def newey_west_t_test(
    returns: np.ndarray,
    max_lags: Optional[int] = None,
    ann_factor: float = 244.0,
) -> dict:
    """
    Compute Newey-West (1987) heteroskedasticity and autocorrelation consistent
    (HAC) t-statistic for H0: E[r_t] = 0 with Bartlett kernel weights.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = int(len(r))

    if t_len < 5 or float(np.std(r, ddof=1)) < 1e-15:
        return {
            "n_obs": t_len,
            "lags": 0,
            "mean_daily": 0.0,
            "ann_ret_pct": 0.0,
            "se_ols": 0.0,
            "se_nw": 0.0,
            "t_stat_ols": 0.0,
            "t_stat": 0.0,
            "p_val": 1.0,
        }

    mu = float(np.mean(r))
    u = r - mu
    sd_ols = float(np.std(u, ddof=1))
    se_ols = sd_ols / math.sqrt(t_len)
    t_ols = mu / se_ols if se_ols > 1e-18 else 0.0

    lags = int(math.floor(4.0 * ((t_len / 100.0) ** (2.0 / 9.0)))) if max_lags is None else max(int(max_lags), 0)
    lags = min(lags, t_len - 2)

    gamma0 = float(np.dot(u, u) / t_len)
    omega = gamma0
    for j in range(1, lags + 1):
        w = 1.0 - (j / (lags + 1.0))
        gamma_j = float(np.dot(u[j:], u[:-j]) / t_len)
        omega += 2.0 * w * gamma_j

    if omega <= 0.0 or not np.isfinite(omega):
        omega = gamma0

    se_nw = math.sqrt(max(omega, 1e-30) / max(t_len - 1, 1))
    t_nw = mu / se_nw if se_nw > 1e-18 else 0.0
    p_val = float(2.0 * stats.t.sf(abs(t_nw), df=max(t_len - 1, 1)))

    return {
        "n_obs": t_len,
        "lags": int(lags),
        "mean_daily": mu,
        "ann_ret_pct": mu * ann_factor * 100.0,
        "se_ols": se_ols,
        "se_nw": se_nw,
        "t_stat_ols": t_ols,
        "t_stat": float(t_nw),
        "p_val": float(np.clip(p_val, 0.0, 1.0)),
    }


# ==============================================================================
# 2. Ledoit & Wolf (2008) Studentized Circular Block Bootstrap Sharpe Diff Test
# ==============================================================================
def _bartlett_hac_var(y: np.ndarray, lags: int) -> float:
    t_len = len(y)
    yc = y - float(np.mean(y))
    g0 = float(np.dot(yc, yc) / t_len)
    omega = g0
    for j in range(1, min(lags, t_len - 1) + 1):
        w = 1.0 - j / (lags + 1.0)
        omega += 2.0 * w * float(np.dot(yc[j:], yc[:-j]) / t_len)
    return float(omega if omega > 0.0 else g0)


def _compute_sharpe_grad_and_diff(
    mu1: np.ndarray,
    gam1: np.ndarray,
    mu2: np.ndarray,
    gam2: np.ndarray,
    single_sample: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sig1_sq = np.maximum(gam1 - mu1 * mu1, 1e-20)
    sig1 = np.sqrt(sig1_sq)
    sr1 = mu1 / sig1
    grad_mu1 = gam1 / (sig1 * sig1_sq)
    grad_g1 = -0.5 * mu1 / (sig1 * sig1_sq)

    if single_sample:
        sr2 = np.zeros_like(sr1)
        grad_mu2 = np.zeros_like(mu1)
        grad_g2 = np.zeros_like(mu1)
    else:
        sig2_sq = np.maximum(gam2 - mu2 * mu2, 1e-20)
        sig2 = np.sqrt(sig2_sq)
        sr2 = mu2 / sig2
        grad_mu2 = -gam2 / (sig2 * sig2_sq)
        grad_g2 = 0.5 * mu2 / (sig2 * sig2_sq)

    diff = sr1 - sr2
    return diff, grad_mu1, grad_g1, grad_mu2, grad_g2


def ledoit_wolf_sharpe_diff_test(
    r1: np.ndarray,
    r2: np.ndarray,
    n_boot: int = 5000,
    block_size: Optional[int] = None,
    ann_factor: float = 244.0,
    seed: int = 20261125,
) -> dict:
    """
    Ledoit & Wolf (2008, J. Empirical Finance) Studentized Circular Block Bootstrap
    test for equality of two Sharpe ratios: H0: SR(r1) = SR(r2).
    Gracefully handles zero-variance benchmark r2 == 0 as a 1-sample CBB SR test.
    """
    a1 = np.asarray(r1, dtype=np.float64)
    a2 = np.asarray(r2, dtype=np.float64)
    if len(a1) != len(a2):
        raise ValueError(f"Length mismatch in Sharpe diff test: {len(a1)} vs {len(a2)}")

    mask = np.isfinite(a1) & np.isfinite(a2)
    a1, a2 = a1[mask], a2[mask]
    t_len = int(len(a1))

    if t_len < 15:
        return {
            "n_obs": t_len,
            "block_size": 0,
            "n_boot": 0,
            "sr1_ann": 0.0,
            "sr2_ann": 0.0,
            "sr_diff_ann": 0.0,
            "se_diff_ann": 0.0,
            "z_stat": 0.0,
            "p_val": 1.0,
        }

    sd1 = float(np.std(a1, ddof=1))
    sd2 = float(np.std(a2, ddof=1))
    if (sd1 < 1e-15 and sd2 < 1e-15) or float(np.max(np.abs(a1 - a2))) < 1e-15:
        sr_both = float(np.mean(a1) / sd1 * math.sqrt(ann_factor)) if sd1 >= 1e-15 else 0.0
        return {
            "n_obs": t_len,
            "block_size": 0,
            "n_boot": n_boot,
            "sr1_ann": sr_both,
            "sr2_ann": sr_both,
            "sr_diff_ann": 0.0,
            "se_diff_ann": 0.0,
            "z_stat": 0.0,
            "p_val": 1.0,
        }

    sign_flip = 1.0
    if sd1 < 1e-15 and sd2 >= 1e-15:
        a1, a2 = a2, a1
        sd1, sd2 = sd2, sd1
        sign_flip = -1.0

    single_sample = sd2 < 1e-15
    b = max(5, int(round(t_len ** (1.0 / 3.0)))) if block_size is None else max(2, int(block_size))
    k_blocks = int(math.ceil(t_len / b))
    t_cbb = k_blocks * b

    mu1 = np.array([float(np.mean(a1))])
    gam1 = np.array([float(np.mean(a1 * a1))])
    mu2 = np.array([float(np.mean(a2))])
    gam2 = np.array([float(np.mean(a2 * a2))])

    diff_obs_arr, gm1, gg1, gm2, gg2 = _compute_sharpe_grad_and_diff(
        mu1, gam1, mu2, gam2, single_sample=single_sample
    )
    diff_obs = float(diff_obs_arr[0])
    y_obs = (
        gm1[0] * (a1 - mu1[0])
        + gg1[0] * (a1 * a1 - gam1[0])
        + gm2[0] * (a2 - mu2[0])
        + gg2[0] * (a2 * a2 - gam2[0])
    )
    psi_obs = max(_bartlett_hac_var(y_obs, lags=b), 1e-24)
    se_obs = math.sqrt(psi_obs / t_len)
    z_obs = abs(diff_obs) / max(se_obs, 1e-15)

    sr1_ann = float(mu1[0] / math.sqrt(max(gam1[0] - mu1[0] ** 2, 1e-20)) * math.sqrt(ann_factor))
    sr2_ann = 0.0 if single_sample else float(mu2[0] / math.sqrt(max(gam2[0] - mu2[0] ** 2, 1e-20)) * math.sqrt(ann_factor))
    if sign_flip < 0:
        sr1_ann, sr2_ann = sr2_ann, sr1_ann

    rng = np.random.default_rng(seed)
    offsets = np.arange(b, dtype=np.int64)[None, :]
    z_ge_count = 0
    chunk_sz = 500
    a1_sq = a1 * a1
    a2_sq = a2 * a2

    done = 0
    while done < n_boot:
        m = min(chunk_sz, n_boot - done)
        starts = rng.integers(0, t_len, size=(m, k_blocks), dtype=np.int64)
        idx = (starts[:, :, None] + offsets[None, :, :]) % t_len  # (m, k_blocks, b)

        b1 = a1[idx]
        b1_sq = a1_sq[idx]
        mu1_b = b1.mean(axis=(1, 2))
        gam1_b = b1_sq.mean(axis=(1, 2))

        if single_sample:
            b2 = None
            mu2_b = np.zeros(m, dtype=np.float64)
            gam2_b = np.zeros(m, dtype=np.float64)
        else:
            b2 = a2[idx]
            b2_sq = a2_sq[idx]
            mu2_b = b2.mean(axis=(1, 2))
            gam2_b = b2_sq.mean(axis=(1, 2))

        diff_b, bgm1, bgg1, bgm2, bgg2 = _compute_sharpe_grad_and_diff(
            mu1_b, gam1_b, mu2_b, gam2_b, single_sample=single_sample
        )

        # Sum influence scores within each length-b block directly: (m, k_blocks)
        blk_y = (
            bgm1[:, None] * (b1.sum(axis=2) - b * mu1_b[:, None])
            + bgg1[:, None] * (b1_sq.sum(axis=2) - b * gam1_b[:, None])
        )
        if not single_sample and b2 is not None:
            blk_y = blk_y + (
                bgm2[:, None] * (b2.sum(axis=2) - b * mu2_b[:, None])
                + bgg2[:, None] * (b2_sq.sum(axis=2) - b * gam2_b[:, None])
            )

        psi_b = np.sum(blk_y * blk_y, axis=1) / float(t_cbb)
        se_b = np.sqrt(np.maximum(psi_b, 1e-24) / float(t_cbb))
        z_b = np.abs(diff_b - diff_obs) / np.maximum(se_b, 1e-15)
        z_ge_count += int(np.sum(z_b >= z_obs))
        done += m

    p_val = float((z_ge_count + 1) / (n_boot + 1))
    return {
        "n_obs": t_len,
        "block_size": int(b),
        "n_boot": int(n_boot),
        "sr1_ann": float(sr1_ann),
        "sr2_ann": float(sr2_ann),
        "sr_diff_ann": float((sr1_ann - sr2_ann)),
        "se_diff_ann": float(se_obs * math.sqrt(ann_factor)),
        "z_stat": float(z_obs),
        "p_val": float(np.clip(p_val, 0.0, 1.0)),
    }


# ==============================================================================
# 3. Hansen (2005) SPA & White (2000) Reality Check
# ==============================================================================
def hansen_spa_test(
    candidate_returns_matrix: np.ndarray,
    benchmark_returns: Optional[np.ndarray] = None,
    n_boot: int = 5000,
    avg_block_size: Optional[float] = None,
    seed: int = 20261125,
) -> dict:
    """
    Hansen (2005, JBES) Superior Predictive Ability test across M candidate models
    versus a benchmark return series (default: zero risk-free excess benchmark).

    H0: max_{k=1..M} E[r_{t,k} - r_{t,0}] <= 0.
    Computes Hansen consistent SPA p-value, lower-bound p-value, and White RC p-value.
    """
    cand = np.asarray(candidate_returns_matrix, dtype=np.float64)
    if cand.ndim == 1:
        cand = cand[:, None]
    t_len, n_models = cand.shape

    if benchmark_returns is not None:
        bench = np.asarray(benchmark_returns, dtype=np.float64).reshape(-1, 1)
        if len(bench) != t_len:
            raise ValueError(f"Benchmark length {len(bench)} != candidate rows {t_len}")
        d_mat = cand - bench
    else:
        d_mat = cand.copy()

    valid_rows = np.all(np.isfinite(d_mat), axis=1)
    d_mat = d_mat[valid_rows]
    t_len = int(len(d_mat))

    if t_len < 15 or n_models < 1:
        return {
            "n_obs": t_len,
            "n_models": int(n_models),
            "avg_block_size": 0.0,
            "t_spa": 0.0,
            "p_spa_lower": 1.0,
            "p_spa_consistent": 1.0,
            "p_white_rc": 1.0,
        }

    b = max(5.0, float(t_len ** (1.0 / 3.0))) if avg_block_size is None else max(2.0, float(avg_block_size))
    q = 1.0 / b

    d_bar = np.mean(d_mat, axis=0)  # (M,)
    u = d_mat - d_bar[None, :]
    g0 = np.sum(u * u, axis=0) / float(t_len)
    omega_sq = g0.copy()
    max_j = min(t_len - 1, int(math.ceil(12.0 * b)))
    for j in range(1, max_j + 1):
        kappa_j = ((t_len - j) / float(t_len)) * ((1.0 - q) ** j) + (j / float(t_len)) * ((1.0 - q) ** (t_len - j))
        gj = np.sum(u[j:] * u[:-j], axis=0) / float(t_len)
        omega_sq += 2.0 * kappa_j * gj

    omega_sq = np.where(omega_sq > 1e-20, omega_sq, np.maximum(g0, 1e-20))
    omega = np.sqrt(omega_sq)

    t_vals = math.sqrt(t_len) * d_bar / omega
    t_spa = float(max(np.max(t_vals), 0.0))

    # Hansen (2005) consistent threshold: -sqrt(2 * ln(ln(T)))
    thresh = -math.sqrt(2.0 * math.log(max(math.log(max(t_len, 16)), 1.0001)))
    g_lower = np.maximum(d_bar, 0.0)
    g_cons = np.where(t_vals >= thresh, d_bar, 0.0)
    g_upper = d_bar.copy()

    rng = np.random.default_rng(seed)
    c_low = c_cons = c_upp = 0

    chunk_sz = 200
    done = 0
    while done < n_boot:
        m = min(chunk_sz, n_boot - done)
        idx = np.empty((m, t_len), dtype=np.int64)
        idx[:, 0] = rng.integers(0, t_len, size=m, dtype=np.int64)
        restarts = rng.random((m, t_len)) < q
        fresh = rng.integers(0, t_len, size=(m, t_len), dtype=np.int64)
        for t in range(1, t_len):
            r_t = restarts[:, t]
            idx[:, t] = np.where(r_t, fresh[:, t], (idx[:, t - 1] + 1) % t_len)

        d_star_bar = d_mat[idx].mean(axis=1)  # (m, M)
        t_low = np.maximum(np.max(math.sqrt(t_len) * (d_star_bar - g_lower[None, :]) / omega[None, :], axis=1), 0.0)
        t_cons = np.maximum(np.max(math.sqrt(t_len) * (d_star_bar - g_cons[None, :]) / omega[None, :], axis=1), 0.0)
        t_upp = np.maximum(np.max(math.sqrt(t_len) * (d_star_bar - g_upper[None, :]) / omega[None, :], axis=1), 0.0)

        c_low += int(np.sum(t_low >= t_spa))
        c_cons += int(np.sum(t_cons >= t_spa))
        c_upp += int(np.sum(t_upp >= t_spa))
        done += m

    return {
        "n_obs": t_len,
        "n_models": int(n_models),
        "avg_block_size": round(float(b), 2),
        "t_spa": float(t_spa),
        "p_spa_lower": float((c_low + 1) / (n_boot + 1)),
        "p_spa_consistent": float((c_cons + 1) / (n_boot + 1)),
        "p_white_rc": float((c_upp + 1) / (n_boot + 1)),
    }


# ==============================================================================
# 4. Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR) & PSR(0)
# ==============================================================================
def _dsr_value(
    sr_daily: float,
    t_len: int,
    denom: float,
    sigma_0: float,
    n_trials: float,
) -> float:
    euler_gamma = 0.5772156649015329
    if n_trials <= 1.0:
        sr0 = 0.0
    else:
        z1 = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        sr0 = sigma_0 * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
    z_stat = (sr_daily - sr0) * math.sqrt(max(t_len - 1, 1)) / denom
    return float(stats.norm.cdf(z_stat))


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials_list: Sequence[int] = (10, 50, 200, 1000, 5000),
    ann_factor: float = 244.0,
    sr_std_nonann: Optional[float] = None,
) -> dict:
    """
    Bailey & López de Prado (2014) Probabilistic Sharpe Ratio PSR(0) and
    Deflated Sharpe Ratio DSR(N) computed strictly on daily non-annualized returns
    and raw (non-Fisher) kurtosis.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    t_len = int(len(r))

    if t_len < 15 or float(np.std(r, ddof=1)) < 1e-15:
        return {
            "n_obs": t_len,
            "sr_daily": 0.0,
            "sr_ann": 0.0,
            "skew": 0.0,
            "kurtosis_raw": 3.0,
            "sigma_0_daily": 0.0,
            "psr_zero": 0.5,
            "dsr_by_n": {int(n): 0.0 for n in n_trials_list},
            "critical_n_95": 0,
            "critical_n_50": 0,
        }

    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    sr_daily = mu / sd
    sr_ann = sr_daily * math.sqrt(ann_factor)
    skew = float(stats.skew(r, bias=False))
    kurt_raw = float(stats.kurtosis(r, fisher=False, bias=False))

    denom_sq = 1.0 - skew * sr_daily + ((kurt_raw - 1.0) / 4.0) * (sr_daily ** 2)
    denom = math.sqrt(max(denom_sq, 1e-8))
    sigma_0 = float(sr_std_nonann) if (sr_std_nonann is not None and sr_std_nonann > 0.0) else 1.0 / math.sqrt(max(t_len - 1, 1))

    psr_zero = _dsr_value(sr_daily, t_len, denom, sigma_0, n_trials=1.0)
    dsr_by_n = {int(n): _dsr_value(sr_daily, t_len, denom, sigma_0, float(n)) for n in n_trials_list}

    def _find_critical_n(target_prob: float) -> int:
        if psr_zero < target_prob:
            return 0
        lo, hi = 1, 10_000_000
        if _dsr_value(sr_daily, t_len, denom, sigma_0, float(hi)) >= target_prob:
            return hi
        ans = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            val = _dsr_value(sr_daily, t_len, denom, sigma_0, float(mid))
            if val >= target_prob:
                ans = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return int(ans)

    return {
        "n_obs": t_len,
        "sr_daily": float(sr_daily),
        "sr_ann": float(sr_ann),
        "skew": float(skew),
        "kurtosis_raw": float(kurt_raw),
        "sigma_0_daily": float(sigma_0),
        "psr_zero": float(psr_zero),
        "dsr_by_n": dsr_by_n,
        "critical_n_95": _find_critical_n(0.95),
        "critical_n_50": _find_critical_n(0.50),
    }
