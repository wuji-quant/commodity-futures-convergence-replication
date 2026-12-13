"""
paper_research/src/noarb_boundary.py
================================================================================
Direct econometric estimation of the *empirical no-arbitrage boundary* in the
cross-market divergence panel: piecewise-binned panel fixed-effects regressions
(Driscoll--Kraay 1998 HAC inference), Hansen (1999, 2000) panel threshold
regressions with a fixed-regressor bootstrap and likelihood-ratio confidence
intervals, and a transaction-cost-shifted boundary map.

Design contract
---------------
* Strictly causal regressors: every right-hand-side variable at bar t uses
  information available at the close of bar t (the macro synchronization ratio
  itself is a strictly D-1 object, see `align_daily_macro_to_intraday`).
* Forward returns are single-contract, rollover-gap-free percentage returns
  built from the causal ratio-adjusted price track; inside a contract epoch the
  adjusted ratio is numerically identical to the raw-contract ratio, so the
  dependent variable is "un-adjusted within contract, gap-free across rolls".
* No post-hoc trading rule, stop-loss, take-profit, volatility gate, open
  interest gate, holiday filter or candle-confirmation filter is applied to the
  primary binned specification.  Such filters are used only in the explicitly
  labelled *decomposition* table, never in the headline estimates.
* Nothing outside `paper_research/` is touched.

Notation
--------
    y_{i,t}(h)   reversal-aligned directional forward return over `h` bars,
                 in percent:  y = -sign(mz_{i,t}) * (P_{i,t+h}/P_{i,t} - 1)*100
    q_{i,t}      |mz_{i,t}|, the deviation strength used for binning / thresholds
    Z_{i,t}      baseline controls (lagged returns, realized vol, relative
                 volume, open-interest change)
    alpha_i      commodity fixed effects
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from paper_research.src.academic_engine import CONTRACT_SPECS, calc_commission

# ==============================================================================
# 0. Fixed design constants
# ==============================================================================
BIN_EDGES: np.ndarray = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, np.inf], dtype=np.float64)
BIN_LABELS_PLAIN: Tuple[str, ...] = (
    "[0,0.5)",
    "[0.5,1.0)",
    "[1.0,1.5)",
    "[1.5,2.0)",
    "[2.0,2.5)",
    "[2.5,+inf)",
)
N_BINS: int = len(BIN_LABELS_PLAIN)

# LR critical values for the threshold confidence interval (Hansen 2000, Thm 1):
# c_alpha = -2 ln(1 - sqrt(alpha)).
LR_CV_95: float = float(-2.0 * math.log(1.0 - math.sqrt(0.95)))
LR_CV_90: float = float(-2.0 * math.log(1.0 - math.sqrt(0.90)))
LR_CV_99: float = float(-2.0 * math.log(1.0 - math.sqrt(0.99)))


# ==============================================================================
# 1. Driscoll--Kraay (1998) panel OLS with an explicit design matrix
# ==============================================================================
def dk_lag_rule(t_periods: int, horizon_h: int) -> int:
    """Bartlett bandwidth rule used throughout the manuscript (Hoechle 2007 + overlap)."""
    auto = int(math.floor(4.0 * ((t_periods / 100.0) ** (2.0 / 9.0))))
    return int(max(horizon_h, auto))


def dk_panel_fit(
    y: np.ndarray,
    X: np.ndarray,
    time_codes: np.ndarray,
    horizon_h: int = 1,
    dk_lags: Optional[int] = None,
) -> Dict[str, object]:
    """
    OLS on `y = X beta + e` with a Driscoll--Kraay (1998) HAC covariance.

    The covariance aggregates entity-level scores into period-level scores
    h_t = sum_i x_{it} e_{it} and applies a Bartlett kernel, so it is robust to
    both arbitrary serial correlation (including the mechanical overlap induced
    by h-step forward returns) and cross-entity contemporaneous correlation.
    """
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n, k = X.shape
    if n <= k + 10:
        raise ValueError(f"Insufficient observations ({n}) for K={k}")

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    ssr = float(resid @ resid)
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ssr / max(tss, 1e-30)

    uniq_t, t_inv = np.unique(np.asarray(time_codes, dtype=np.int64), return_inverse=True)
    T_len = int(len(uniq_t))
    scores = X * resid[:, None]
    h_t = np.zeros((T_len, k), dtype=np.float64)
    np.add.at(h_t, t_inv, scores)

    L = dk_lag_rule(T_len, horizon_h) if dk_lags is None else max(int(dk_lags), 0)
    L = int(min(L, max(T_len - 2, 0)))
    S_dk = h_t.T @ h_t
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma_l = h_t[lag:].T @ h_t[:-lag]
        S_dk = S_dk + w * (gamma_l + gamma_l.T)

    dof_scale = ((n - 1.0) / max(n - k, 1.0)) * (T_len / max(T_len - 1.0, 1.0))
    V = dof_scale * (XtX_inv @ S_dk @ XtX_inv)
    V = 0.5 * (V + V.T)
    se = np.sqrt(np.maximum(np.diag(V), 1e-24))

    df_t = max(T_len - 1, 1)
    t_stat = beta / se
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=df_t)
    crit = float(stats.t.ppf(0.975, df=df_t))

    return {
        "beta": beta,
        "V": V,
        "se": se,
        "t": t_stat,
        "p": p_val,
        "ci_lo": beta - crit * se,
        "ci_hi": beta + crit * se,
        "resid": resid,
        "ssr": ssr,
        "r2": float(r2),
        "n_obs": int(n),
        "k": int(k),
        "t_periods": T_len,
        "dk_lags": L,
        "df_t": df_t,
        "crit_95": crit,
    }


def lin_comb(beta: np.ndarray, V: np.ndarray, c: np.ndarray, df_t: int, label: str = "") -> Dict[str, float]:
    """Estimate c'beta with a DK-based t test and a 95% CI."""
    c = np.asarray(c, dtype=np.float64)
    est = float(c @ beta)
    var = float(c @ V @ c)
    se = math.sqrt(max(var, 1e-24))
    t_stat = est / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_t))
    crit = float(stats.t.ppf(0.975, df=df_t))
    return {
        "label": label,
        "est": est,
        "se": se,
        "t": float(t_stat),
        "p": p_val,
        "ci_lo": est - crit * se,
        "ci_hi": est + crit * se,
    }


def wald_joint(beta: np.ndarray, V: np.ndarray, C: np.ndarray, df_t: int) -> Dict[str, float]:
    """Joint Wald/F test of H0: C beta = 0 with q restrictions."""
    C = np.atleast_2d(np.asarray(C, dtype=np.float64))
    q = C.shape[0]
    theta = C @ beta
    middle = 0.5 * (C @ V @ C.T + (C @ V @ C.T).T)
    try:
        w = float(theta @ np.linalg.solve(middle, theta))
    except np.linalg.LinAlgError:
        w = float(theta @ np.linalg.pinv(middle) @ theta)
    f_stat = w / q
    return {
        "q": int(q),
        "wald_chi2": w,
        "p_chi2": float(stats.chi2.sf(w, df=q)),
        "f_stat": float(f_stat),
        "p_f": float(stats.f.sf(f_stat, q, df_t)),
    }


# ==============================================================================
# 2. Panel assembly helpers (bins, alignment, cost)
# ==============================================================================
def assign_bins(q: np.ndarray) -> np.ndarray:
    """Map |mz| to the 6 mutually exclusive bins; -1 where q is not finite."""
    q = np.asarray(q, dtype=np.float64)
    out = np.full(q.shape, -1, dtype=np.int64)
    ok = np.isfinite(q) & (q >= 0.0)
    out[ok] = np.digitize(q[ok], BIN_EDGES[1:-1], right=False).astype(np.int64)
    return out


def aligned_forward_return(mz: np.ndarray, fwd_ret: np.ndarray) -> np.ndarray:
    """Reversal-aligned directional return in percent: -sign(mz) * fwd_ret."""
    sgn = np.sign(np.asarray(mz, dtype=np.float64))
    return -sgn * np.asarray(fwd_ret, dtype=np.float64)


def round_trip_cost_pct(product: str, ref_px: float, slip_ticks: float, comm_mult: float = 1.0) -> float:
    """
    Round-trip (entry + exit) friction as a percentage of contract notional:
    [2 * commission(px) + 2 * slip_ticks * tick * multiplier] / (px * multiplier).
    """
    spec = CONTRACT_SPECS[product]
    if not np.isfinite(ref_px) or ref_px <= 0:
        return float("nan")
    notional = float(ref_px) * float(spec["mult"])
    comm_rt = 2.0 * calc_commission(product, float(ref_px), lots=1, comm_mult=comm_mult)
    slip_rt = 2.0 * float(slip_ticks) * float(spec["tick"]) * float(spec["mult"])
    return float(100.0 * (comm_rt + slip_rt) / notional)


def make_balanced_panel(df: pd.DataFrame, entity_col: str = "product", time_col: str = "time_idx") -> pd.DataFrame:
    """Keep only periods with the complete entity set, sorted by (time, entity)."""
    n_ent = df[entity_col].nunique()
    counts = df.groupby(time_col, observed=True)[entity_col].transform("nunique")
    out = df[counts == n_ent].copy()
    return out.sort_values([time_col, entity_col]).reset_index(drop=True)


def build_fe_control_matrix(
    df: pd.DataFrame,
    control_cols: Sequence[str] = (),
    entity_col: str = "product",
) -> Tuple[np.ndarray, List[str]]:
    """
    Fixed part for the threshold models: [1, e_1..e_{I-1}, Z...] with centred
    entity dummies e_i = 1{entity=i} - 1/I, i.e. an intercept plus commodity
    fixed effects normalised to sum to zero (so the intercept is the
    equal-weighted average commodity effect).
    """
    n = len(df)
    entities = sorted(df[entity_col].unique())
    I = len(entities)
    ent_arr = df[entity_col].to_numpy()
    cols = [np.ones(n, dtype=np.float64)]
    names = ["const"]
    for ent in entities[:-1]:
        cols.append((ent_arr == ent).astype(np.float64) - 1.0 / I)
        names.append(f"ent_{ent}")
    for c in control_cols:
        cols.append(df[c].to_numpy(dtype=np.float64))
        names.append(c)
    return np.column_stack(cols), names


def build_binned_design(
    df: pd.DataFrame,
    bin_col: str = "bin",
    control_cols: Sequence[str] = (),
    entity_col: str = "product",
    center_controls: bool = True,
) -> Tuple[np.ndarray, List[str], Dict[str, object]]:
    """
    Design matrix for the 6-bin piecewise panel FE regression.

    Parameterisation: [D_1..D_6, e_1..e_{I-1}, Z...] where D_k are the mutually
    exclusive bin indicators and e_i are centred entity dummies.  Because
    sum_k D_k = 1 spans the constant while sum_i e_i = 0, the six bin
    coefficients are directly identified as the equal-weighted-average-entity
    conditional means at average controls -- not merely differences relative to
    an omitted reference bin.  The fitted model is exactly the within-demeaned
    fixed-effects model; only the parameterisation differs.

    `center_controls` demeans each control over the estimation sample so that a
    bin coefficient reads "expected return in bin k for the average commodity at
    average control values" rather than the out-of-sample extrapolation at
    X = 0.  Centring leaves the fit and every contrast unchanged.
    """
    bins = df[bin_col].to_numpy(dtype=np.int64)
    if (bins < 0).any():
        raise ValueError("Unassigned bins present in the design sample")

    n = len(df)
    D = np.zeros((n, N_BINS), dtype=np.float64)
    D[np.arange(n), bins] = 1.0

    entities = sorted(df[entity_col].unique())
    I = len(entities)
    ent_arr = df[entity_col].to_numpy()
    E = np.empty((n, max(I - 1, 0)), dtype=np.float64)
    for j, ent in enumerate(entities[:-1]):
        E[:, j] = (ent_arr == ent).astype(np.float64) - 1.0 / I

    Z = np.empty((n, len(control_cols)), dtype=np.float64)
    ctrl_means: Dict[str, float] = {}
    for j, c in enumerate(control_cols):
        col = df[c].to_numpy(dtype=np.float64)
        mu = float(np.mean(col)) if center_controls else 0.0
        Z[:, j] = col - mu
        ctrl_means[c] = mu

    X = np.column_stack([D, E, Z]) if Z.shape[1] else np.column_stack([D, E])
    names = [f"bin_{k+1}" for k in range(N_BINS)]
    names += [f"ent_{ent}" for ent in entities[:-1]]
    names += list(control_cols)
    meta = {
        "entities": entities,
        "n_entities": I,
        "bin_counts": np.bincount(bins, minlength=N_BINS),
        "control_means": ctrl_means,
    }
    return X, names, meta


# ==============================================================================
# 3. Piecewise binned panel FE estimation + contrasts
# ==============================================================================
def estimate_piecewise_panel(
    df: pd.DataFrame,
    y_col: str,
    control_cols: Sequence[str] = (),
    bin_col: str = "bin",
    entity_col: str = "product",
    time_col: str = "time_idx",
    horizon_h: int = 1,
    dk_lags: Optional[int] = None,
    base_bin: int = 0,
) -> Dict[str, object]:
    """Estimate the 6-bin piecewise panel FE model plus the contrast battery."""
    sub = df.dropna(subset=[y_col] + list(control_cols) + [bin_col]).copy()
    X, names, meta = build_binned_design(sub, bin_col=bin_col, control_cols=control_cols, entity_col=entity_col)
    y = sub[y_col].to_numpy(dtype=np.float64)
    time_codes = sub[time_col].to_numpy(dtype=np.int64)
    fit = dk_panel_fit(y, X, time_codes, horizon_h=horizon_h, dk_lags=dk_lags)

    beta, V, df_t = fit["beta"], fit["V"], fit["df_t"]
    levels: List[Dict[str, float]] = []
    for k in range(N_BINS):
        c = np.zeros(len(names))
        c[k] = 1.0
        r = lin_comb(beta, V, c, df_t, label=BIN_LABELS_PLAIN[k])
        r["bin"] = k
        r["n_obs"] = int(meta["bin_counts"][k])
        levels.append(r)

    rels: List[Dict[str, float]] = []
    for k in range(N_BINS):
        c = np.zeros(len(names))
        c[k] = 1.0
        c[base_bin] -= 1.0
        r = lin_comb(beta, V, c, df_t, label=f"{BIN_LABELS_PLAIN[k]} - {BIN_LABELS_PLAIN[base_bin]}")
        r["bin"] = k
        rels.append(r)

    contrasts: List[Dict[str, float]] = []

    def add(c: np.ndarray, label: str) -> None:
        contrasts.append(lin_comb(beta, V, c, df_t, label=label))

    for k in range(1, N_BINS):
        c = np.zeros(len(names))
        c[k] = 1.0
        c[base_bin] -= 1.0
        add(c, f"bin{k+1} - bin{base_bin+1}")

    c = np.zeros(len(names))
    c[4] = 0.5
    c[5] = 0.5
    for k in range(4):
        c[k] -= 0.25
    add(c, "exterior (bins 5-6) - interior (bins 1-4)")

    scores = np.arange(N_BINS, dtype=np.float64) - (N_BINS - 1) / 2.0
    c = np.zeros(len(names))
    c[:N_BINS] = scores
    add(c, "linear bin-index trend")

    c = np.zeros(len(names))
    c[4] = 1.0
    c[3] -= 1.0
    add(c, "step bin4 -> bin5 (|mz| = 2.0)")

    C_all = np.zeros((N_BINS - 1, len(names)))
    for k in range(1, N_BINS):
        C_all[k - 1, k] = 1.0
        C_all[k - 1, base_bin] = -1.0
    joint_all = wald_joint(beta, V, C_all, df_t)

    C_ext = np.zeros((2, len(names)))
    C_ext[0, 4] = 1.0
    C_ext[1, 5] = 1.0
    joint_ext = wald_joint(beta, V, C_ext, df_t)

    C_int = np.zeros((4, len(names)))
    for k in range(4):
        C_int[k, k] = 1.0
    joint_int = wald_joint(beta, V, C_int, df_t)

    trend = contrasts[-2]
    if trend["t"] > 0:
        p_one = float(0.5 * stats.t.sf(trend["t"], df=df_t))
    else:
        p_one = float(1.0 - 0.5 * stats.t.sf(abs(trend["t"]), df=df_t))

    return {
        "levels": levels,
        "rels": rels,
        "contrasts": contrasts,
        "joint_all_diffs": joint_all,
        "joint_exterior_zero": joint_ext,
        "joint_interior_zero": joint_int,
        "trend_one_sided_p": p_one,
        "beta": beta,
        "V": V,
        "names": names,
        "bin_counts": meta["bin_counts"],
        "n_obs": fit["n_obs"],
        "t_periods": fit["t_periods"],
        "dk_lags": fit["dk_lags"],
        "r2": fit["r2"],
        "df_t": df_t,
    }


def cumulative_outside_mean(est: Dict[str, object], boundary: float) -> Dict[str, float]:
    """
    Model-implied adjusted mean of the dependent variable conditional on
    |mz| >= boundary: the observation-weighted average of the estimated bin
    levels.  It is a linear combination of beta, so the DK covariance gives an
    exact conditional CI (the weights are deterministic sample shares).
    """
    counts = np.asarray(est["bin_counts"], dtype=np.float64)
    thr = float(boundary)
    include = BIN_EDGES[:-1] >= (thr - 1e-12)
    if not include.any():
        include[-1] = True
    w = counts * include.astype(np.float64)
    if w.sum() <= 0:
        raise ValueError(f"No observations at or above |mz| = {boundary}")
    c = np.zeros(len(est["names"]))
    c[:N_BINS] = w / w.sum()
    r = lin_comb(est["beta"], est["V"], c, est["df_t"], label=f"E[y | |mz| >= {boundary:g}]")
    r["boundary"] = thr
    r["n_obs"] = int(w.sum())
    r["share"] = float(w.sum() / counts.sum())
    return r


# ==============================================================================
# 4. Hansen (1999, 2000) panel threshold regression
# ==============================================================================
def threshold_grid(q: np.ndarray, trim: float = 0.05, max_grid: int = 320) -> np.ndarray:
    """Candidate thresholds: interior order statistics of q between trim bounds."""
    q = np.asarray(q, dtype=np.float64)
    lo, hi = np.quantile(q, [trim, 1.0 - trim])
    cand = np.unique(q[(q >= lo) & (q <= hi)])
    if len(cand) > max_grid:
        idx = np.linspace(0, len(cand) - 1, max_grid).round().astype(int)
        cand = cand[idx]
    return cand


def varying_regressor(q: np.ndarray, taus: np.ndarray, mode: str) -> np.ndarray:
    """Regressor(s) that vary with the candidate threshold."""
    q = np.asarray(q, dtype=np.float64)
    if mode == "level":
        return (q[:, None] > np.asarray(taus)[None, :]).astype(np.float64)
    if mode == "slope":
        return q[:, None] * (q[:, None] <= np.asarray(taus)[None, :]).astype(np.float64)
    raise ValueError(f"Unknown threshold mode: {mode}")


def _mode_keep(q: np.ndarray, taus: np.ndarray, mode: str, min_share: float) -> np.ndarray:
    """
    Admissible grid points: each regime must retain at least `min_share` of the
    sample.  A relative slack of 0.1% avoids discarding the extreme grid points
    when the trim quantile and the achieved share differ by floating-point dust.
    """
    q = np.asarray(q, dtype=np.float64)
    if mode == "level":
        share = (q[:, None] > np.asarray(taus)[None, :]).mean(axis=0)
    else:
        share = (q[:, None] <= np.asarray(taus)[None, :]).mean(axis=0)
    lo = min_share * (1.0 - 1e-3)
    hi = 1.0 - lo
    return (share >= lo) & (share <= hi)


def threshold_search_single(
    y: np.ndarray,
    M: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray,
    mode: str = "level",
    min_share: float = 0.05,
) -> Dict[str, object]:
    """
    Grid-search single-threshold estimator with the profile-SSR shortcut.

    mode = "level": varying regressor 1{q > tau}, i.e. a jump in the mean at the
                    boundary (the economic object of interest);
    mode = "slope": varying regressor q * 1{q <= tau} with q included in M,
                    i.e. Hansen's canonical kink specification.
    """
    y = np.asarray(y, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    n = len(y)
    VARY = varying_regressor(q, taus, mode)
    keep = _mode_keep(q, taus, mode, min_share)

    MtM_inv = np.linalg.pinv(M.T @ M)
    beta0 = MtM_inv @ (M.T @ y)
    resid0 = y - M @ beta0
    ssr0 = float(resid0 @ resid0)

    G_res = VARY - M @ (MtM_inv @ (M.T @ VARY))
    den = np.einsum("ij,ij->j", G_res, G_res)
    num = G_res.T @ resid0
    usable = keep & (den > 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = np.where(usable, num / np.maximum(den, 1e-24), np.nan)
    ssr = np.where(usable, ssr0 - np.where(usable, num ** 2 / np.maximum(den, 1e-24), 0.0), np.nan)

    if not np.isfinite(ssr).any():
        raise ValueError("Empty threshold grid after the minimum-share restriction")
    j = int(np.nanargmin(ssr))
    ssr_min = float(ssr[j])
    k_total = M.shape[1] + 1
    f_stat = float((ssr0 - ssr_min) / max(ssr_min / (n - k_total), 1e-30))
    lr = n * (ssr - ssr_min) / max(ssr_min, 1e-30)

    return {
        "mode": mode,
        "taus": np.asarray(taus, dtype=np.float64),
        "ssr": ssr,
        "theta": theta,
        "ssr0": ssr0,
        "ssr_min": ssr_min,
        "tau_hat": float(taus[j]),
        "theta_hat": float(theta[j]),
        "f_stat": f_stat,
        "lr": lr,
        "idx_hat": j,
        "usable": usable,
        "k_total": k_total,
        "n_obs": n,
        "bic0": float(n * math.log(ssr0 / n) + M.shape[1] * math.log(n)),
        "bic1": float(n * math.log(ssr_min / n) + k_total * math.log(n)),
    }


def lr_confidence_interval(lr: np.ndarray, taus: np.ndarray, idx_hat: int, cv: float = LR_CV_95) -> Dict[str, float]:
    """Invert the LR statistic to obtain the threshold confidence interval."""
    lr = np.asarray(lr, dtype=np.float64)
    taus = np.asarray(taus, dtype=np.float64)
    inside = np.isfinite(lr) & (lr <= cv)
    out: Dict[str, float] = {"cv": float(cv)}
    if not inside.any():
        out.update({"lo": float("nan"), "hi": float("nan"), "contiguous_lo": float("nan"),
                    "contiguous_hi": float("nan"), "n_grid_in": 0, "spans_grid": float("nan")})
        return out
    lo_i = idx_hat
    while lo_i - 1 >= 0 and bool(inside[lo_i - 1]):
        lo_i -= 1
    hi_i = idx_hat
    while hi_i + 1 < len(inside) and bool(inside[hi_i + 1]):
        hi_i += 1
    out.update(
        {
            "lo": float(taus[inside].min()),
            "hi": float(taus[inside].max()),
            "contiguous_lo": float(taus[lo_i]),
            "contiguous_hi": float(taus[hi_i]),
            "n_grid_in": int(inside.sum()),
            "n_grid": int(np.isfinite(lr).sum()),
            "spans_grid": float(bool(inside[np.isfinite(lr)].all())),
        }
    )
    return out


def fixed_regressor_bootstrap_single(
    y: np.ndarray,
    M: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray,
    mode: str,
    n_boot: int = 1000,
    seed: int = 20261211,
    n_entities: int = 4,
    min_share: float = 0.05,
    chunk: int = 50,
) -> Dict[str, object]:
    """
    Hansen (1996) fixed-regressor bootstrap p-value for H0: no threshold.

    The panel must be sorted by (period, entity) with a complete entity set per
    period.  Residual vectors of *entire periods* are resampled with replacement
    (all entities of a drawn period move together), which preserves the
    contemporaneous cross-commodity correlation targeted by the Driscoll--Kraay
    covariance.  The threshold variable and the design are held fixed.

    Only periods hold, so the vectorised implementation below is the exact
    analogue of the loop: for each draw, y* = M beta0 + e*, and the sup-F is
    recomputed over the same grid.
    """
    y = np.asarray(y, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    n = len(y)
    n_periods = n // n_entities
    if n_periods * n_entities != n:
        raise ValueError("Bootstrap requires a balanced panel sorted by (period, entity)")

    rng = np.random.default_rng(seed)
    MtM_inv = np.linalg.pinv(M.T @ M)
    beta0 = MtM_inv @ (M.T @ y)
    resid0 = y - M @ beta0
    ssr0 = float(resid0 @ resid0)

    VARY = varying_regressor(q, taus, mode)
    keep = _mode_keep(q, taus, mode, min_share)
    G_res = VARY - M @ (MtM_inv @ (M.T @ VARY))
    den = np.einsum("ij,ij->j", G_res, G_res)
    usable = keep & (den > 1e-12)
    den_safe = np.maximum(den, 1e-12)

    resid_mat = resid0.reshape(n_periods, n_entities)
    G_mat = G_res.reshape(n_periods, n_entities, -1)
    k_total = M.shape[1] + 1
    dof = max(n - k_total, 1)

    f_boot = np.empty(n_boot, dtype=np.float64)
    done = 0
    while done < n_boot:
        bsz = min(chunk, n_boot - done)
        draws = rng.integers(0, n_periods, size=(bsz, n_periods))
        # (bsz, n_periods, n_entities) -> (bsz, n)
        e_star = resid_mat[draws].reshape(bsz, n)
        # residualise the bootstrap sample on the fixed part
        beta_star = e_star @ M @ MtM_inv.T  # (bsz, kM)
        r_star = e_star - beta_star @ M.T   # (bsz, n)
        # profile scores: (bsz, G)
        t_star = r_star @ G_res
        ssr_star = np.einsum("ij,ij->i", r_star, r_star)[:, None] - (t_star ** 2) / den_safe[None, :]
        ssr_star = np.where(usable[None, :], ssr_star, np.inf)
        ssr_min = ssr_star.min(axis=1)
        rss = np.einsum("ij,ij->i", r_star, r_star)
        f_boot[done:done + bsz] = (rss - ssr_min) / np.maximum(ssr_min / dof, 1e-30)
        done += bsz

    # observed sup-F
    num = G_res.T @ resid0
    ssr = ssr0 - np.where(usable, num ** 2 / den_safe, 0.0)
    ssr = np.where(usable, ssr, np.inf)
    obs_min = float(ssr.min())
    obs_f = float((ssr0 - obs_min) / max(obs_min / dof, 1e-30))

    return {
        "f_boot": f_boot,
        "observed_f": obs_f,
        "p_boot": float((1.0 + np.sum(f_boot >= obs_f)) / (n_boot + 1.0)),
        "n_boot": int(n_boot),
        "q95": float(np.quantile(f_boot, 0.95)),
        "q90": float(np.quantile(f_boot, 0.90)),
        "mean": float(f_boot.mean()),
        "sd": float(f_boot.std(ddof=1)),
    }


def _double_usable(q: np.ndarray, taus: np.ndarray, tau1: float, min_share: float) -> np.ndarray:
    """Three-regime occupancy restriction for the second threshold."""
    lo = np.minimum(np.asarray(taus, dtype=np.float64), tau1)
    hi = np.maximum(np.asarray(taus, dtype=np.float64), tau1)
    n = len(q)
    n_below = (q[:, None] <= lo[None, :]).sum(axis=0)
    n_mid = ((q[:, None] > lo[None, :]) & (q[:, None] <= hi[None, :])).sum(axis=0)
    n_above = (q[:, None] > hi[None, :]).sum(axis=0)
    need = min_share * (1.0 - 1e-3) * n
    return (n_below >= need) & (n_mid >= need) & (n_above >= need)


def _double_profile(
    y: np.ndarray,
    M: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray,
    tau1: float,
    min_share: float = 0.05,
) -> Dict[str, object]:
    """
    Profile of the SSR of the two-threshold model as a function of tau2, with
    tau1 held fixed.  The restricted model is the *single*-threshold model at
    tau1, so the resulting F statistic tests one threshold against two
    (Bai 1997; Hansen 1999 sequential estimation).
    """
    y = np.asarray(y, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    taus = np.asarray(taus, dtype=np.float64)
    n = len(y)

    d1 = (q > float(tau1)).astype(np.float64)
    M2 = np.column_stack([M, d1])
    M2tM2_inv = np.linalg.pinv(M2.T @ M2)
    beta_r = M2tM2_inv @ (M2.T @ y)
    resid_r = y - M2 @ beta_r
    ssr_r = float(resid_r @ resid_r)

    VARY2 = (q[:, None] > taus[None, :]).astype(np.float64)
    G2 = VARY2 - M2 @ (M2tM2_inv @ (M2.T @ VARY2))
    den = np.einsum("ij,ij->j", G2, G2)
    num = G2.T @ resid_r
    usable = _double_usable(q, taus, tau1, min_share) & (den > 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = np.where(usable, num / np.maximum(den, 1e-24), np.nan)
    ssr = np.where(usable, ssr_r - np.where(usable, num ** 2 / np.maximum(den, 1e-24), 0.0), np.nan)

    if not np.isfinite(ssr).any():
        raise ValueError("Empty second-threshold grid after occupancy restrictions")
    j = int(np.nanargmin(ssr))
    ssr_min = float(ssr[j])
    k_total = M2.shape[1] + 1
    dof = max(n - k_total, 1)
    f_stat = float((ssr_r - ssr_min) / max(ssr_min / dof, 1e-30))

    return {
        "tau1": float(tau1),
        "taus": taus,
        "ssr": ssr,
        "theta": theta,
        "ssr_restricted": ssr_r,
        "ssr_min": ssr_min,
        "tau2_hat": float(taus[j]),
        "theta2_hat": float(theta[j]),
        "f_stat": f_stat,
        "idx_hat": j,
        "usable": usable,
        "k_total": k_total,
        "dof": dof,
        "n_obs": n,
        "bic_r": float(n * math.log(ssr_r / n) + M2.shape[1] * math.log(n)),
        "bic_u": float(n * math.log(ssr_min / n) + k_total * math.log(n)),
        "resid_restricted": resid_r,
    }


def threshold_search_double(
    y: np.ndarray,
    M: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray,
    tau1: float,
    min_share: float = 0.05,
) -> Dict[str, object]:
    """Second-threshold grid search conditional on a fixed first threshold."""
    out = _double_profile(y, M, q, taus, tau1, min_share=min_share)
    out.pop("resid_restricted", None)
    return out


def threshold_refine_first(
    y: np.ndarray,
    M: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray,
    tau2: float,
    min_share: float = 0.05,
) -> Dict[str, object]:
    """Re-estimate the first threshold conditional on tau2 (Bai's refinement)."""
    out = _double_profile(y, M, q, taus, tau2, min_share=min_share)
    out.pop("resid_restricted", None)
    return out


def fixed_regressor_bootstrap_double(
    y: np.ndarray,
    M: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray,
    tau1: float,
    n_boot: int = 1000,
    seed: int = 20261212,
    n_entities: int = 4,
    min_share: float = 0.05,
    chunk: int = 40,
) -> Dict[str, object]:
    """
    Bootstrap p-value for H0: one threshold versus H1: two thresholds, with the
    first threshold held at its estimate (sequential Bai--Hansen testing).
    Residuals of the *restricted* single-threshold model are resampled by
    period, exactly as in `fixed_regressor_bootstrap_single`.
    """
    y = np.asarray(y, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    taus = np.asarray(taus, dtype=np.float64)
    n = len(y)
    n_periods = n // n_entities
    if n_periods * n_entities != n:
        raise ValueError("Bootstrap requires a balanced panel sorted by (period, entity)")
    rng = np.random.default_rng(seed)

    d1 = (q > float(tau1)).astype(np.float64)
    M2 = np.column_stack([M, d1])
    M2tM2_inv = np.linalg.pinv(M2.T @ M2)
    beta_r = M2tM2_inv @ (M2.T @ y)
    resid_r = y - M2 @ beta_r
    ssr_r = float(resid_r @ resid_r)

    VARY2 = (q[:, None] > taus[None, :]).astype(np.float64)
    G2 = VARY2 - M2 @ (M2tM2_inv @ (M2.T @ VARY2))
    den = np.einsum("ij,ij->j", G2, G2)
    num = G2.T @ resid_r
    usable = _double_usable(q, taus, tau1, min_share) & (den > 1e-12)
    den_safe = np.maximum(den, 1e-12)
    ssr_obs = ssr_r - np.where(usable, num ** 2 / den_safe, 0.0)
    ssr_obs = np.where(usable, ssr_obs, np.inf)
    obs_min = float(ssr_obs.min())
    dof = max(n - (M2.shape[1] + 1), 1)
    obs_f = float((ssr_r - obs_min) / max(obs_min / dof, 1e-30))

    resid_mat = resid_r.reshape(n_periods, n_entities)
    f_boot = np.empty(n_boot, dtype=np.float64)
    done = 0
    while done < n_boot:
        bsz = min(chunk, n_boot - done)
        draws = rng.integers(0, n_periods, size=(bsz, n_periods))
        e_star = resid_mat[draws].reshape(bsz, n)
        r_star = e_star - (e_star @ M2 @ M2tM2_inv.T) @ M2.T
        t_star = r_star @ G2
        ssr_star = np.einsum("ij,ij->i", r_star, r_star)[:, None] - (t_star ** 2) / den_safe[None, :]
        ssr_star = np.where(usable[None, :], ssr_star, np.inf)
        ssr_min = ssr_star.min(axis=1)
        rss = np.einsum("ij,ij->i", r_star, r_star)
        f_boot[done:done + bsz] = (rss - ssr_min) / np.maximum(ssr_min / dof, 1e-30)
        done += bsz

    return {
        "f_boot": f_boot,
        "observed_f": obs_f,
        "p_boot": float((1.0 + np.sum(f_boot >= obs_f)) / (n_boot + 1.0)),
        "n_boot": int(n_boot),
        "q95": float(np.quantile(f_boot, 0.95)),
        "q90": float(np.quantile(f_boot, 0.90)),
    }


# ==============================================================================
# 5. Threshold model fit at a given threshold set (for reporting delta and CIs)
# ==============================================================================
def fit_threshold_model(
    df: pd.DataFrame,
    y_col: str,
    q_col: str,
    taus: Sequence[float],
    control_cols: Sequence[str] = (),
    entity_col: str = "product",
    time_col: str = "time_idx",
    horizon_h: int = 1,
) -> Dict[str, object]:
    """
    OLS with DK covariance of the threshold model at fixed thresholds:
        y = alpha_i + sum_j delta_j 1{q > tau_j} + Z'gamma + e
    """
    M, names = build_fe_control_matrix(df, control_cols=control_cols, entity_col=entity_col)
    q = df[q_col].to_numpy(dtype=np.float64)
    extra = []
    extra_names = []
    for j, tau in enumerate(taus):
        extra.append((q > float(tau)).astype(np.float64))
        extra_names.append(f"jump_{j+1}_q_gt_{tau:.4f}")
    X = np.column_stack([M] + extra)
    all_names = names + extra_names
    y = df[y_col].to_numpy(dtype=np.float64)
    fit = dk_panel_fit(y, X, df[time_col].to_numpy(dtype=np.int64), horizon_h=horizon_h)
    coefs = {}
    for j, nm in enumerate(all_names):
        c = np.zeros(len(all_names))
        c[j] = 1.0
        coefs[nm] = lin_comb(fit["beta"], fit["V"], c, fit["df_t"], label=nm)
    return {
        "names": all_names,
        "coefs": coefs,
        "jump_names": extra_names,
        "n_obs": fit["n_obs"],
        "t_periods": fit["t_periods"],
        "dk_lags": fit["dk_lags"],
        "ssr": fit["ssr"],
        "r2": fit["r2"],
        "df_t": fit["df_t"],
        "k": fit["k"],
    }
