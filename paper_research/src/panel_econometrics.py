"""
paper_research/src/panel_econometrics.py
================================================================================
Formal Panel Predictive Regression Engine with Driscoll-Kraay (1998) HAC,
Newey-West HAC, and Two-Way Clustered Standard Errors (pure NumPy / SciPy).

Designed for Table E (Economic Mechanism Test) on the 4-commodity tradable panel
(MA, M, RB, FU) over 2018-12-10 ~ 2026-11-23 at both 4H and Daily frequencies:

    r_{i, t -> t+h}^{ex} = alpha_i
                           + beta_1 * DivSignal_{i,t}
                           + beta_2 * ResSignal_{i,t}
                           + gamma' * Controls_{i,t}
                           + eps_{i, t+h}

Zero lookahead and zero rollover-gap pollution:
  - All regressors at time t depend strictly on information available <= t close.
  - Multi-horizon forward excess returns compound single-contract ratio-adjusted
    prices: r_{i, t -> t+h}^{ex} = (adj_close_{i, t+h} / adj_close_{i, t}) - 1,
    which equals exact single-contract returns within each contract epoch and
    strips mechanical rollover gaps on contract-switch bars.
  - Overlapping h-step serial correlation and cross-commodity spatial correlation
    are jointly handled by Driscoll & Kraay (1998) HAC with Bartlett bandwidth
    L = max(h, floor(4 * (T / 100)^(2/9))).
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from paper_research.src.academic_engine import TRADABLE_UNIVERSE
from paper_research.src.strategies_academic import gen_d3_signals_academic


# ==============================================================================
# 1. Pure NumPy / SciPy Panel Fixed-Effects OLS + Driscoll-Kraay / NW / 2-Way SE
# ==============================================================================
def _within_demean(
    y: np.ndarray,
    X: np.ndarray,
    entity_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Demean y and X within each entity group (exact entity fixed-effects projection)."""
    uniq = np.unique(entity_ids)
    y_dm = np.empty_like(y, dtype=np.float64)
    X_dm = np.empty_like(X, dtype=np.float64)
    for g in uniq:
        m = entity_ids == g
        y_dm[m] = y[m] - float(np.mean(y[m]))
        X_dm[m] = X[m] - np.mean(X[m], axis=0, keepdims=True)
    return y_dm, X_dm, int(len(uniq))


def panel_fe_ols_dk_nw(
    df_panel: pd.DataFrame,
    y_col: str,
    x_cols: Sequence[str],
    entity_col: str = "product",
    time_col: str = "time_idx",
    horizon_h: int = 1,
    dk_lags: Optional[int] = None,
    diff_test_pair: Optional[Tuple[str, str]] = None,
) -> dict:
    """
    Estimate entity fixed-effects panel OLS and compute:
      1. Driscoll & Kraay (1998) HAC standard errors (spatial + serial correlation)
      2. Newey-West entity-HAC standard errors (serial correlation within entity)
      3. Two-way clustered (entity & time) standard errors (Cameron-Gelbach-Miller 2011)
      4. Optional Wald test of H0: beta[col_a] - beta[col_b] = 0 under DK covariance
    """
    cols_needed = [entity_col, time_col, y_col] + list(x_cols)
    sub = df_panel[cols_needed].dropna().copy()
    sub = sub.sort_values([time_col, entity_col]).reset_index(drop=True)

    y = sub[y_col].to_numpy(dtype=np.float64)
    X = sub[list(x_cols)].to_numpy(dtype=np.float64)
    ent = sub[entity_col].to_numpy()
    t_raw = sub[time_col].to_numpy()

    n_obs = int(len(y))
    k_reg = int(X.shape[1])
    if n_obs <= k_reg + 10:
        raise ValueError(f"Insufficient panel observations ({n_obs}) for K={k_reg}")

    y_dm, X_dm, n_entities = _within_demean(y, X, ent)

    XtX = X_dm.T @ X_dm
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X_dm.T @ y_dm)
    resid = y_dm - X_dm @ beta

    tss_within = float(np.dot(y_dm, y_dm))
    rss = float(np.dot(resid, resid))
    r2_within = 1.0 - (rss / max(tss_within, 1e-30))

    # Map time_col onto dense 0..T-1 indices
    uniq_t, t_inv = np.unique(t_raw, return_inverse=True)
    T_len = int(len(uniq_t))

    # Lag truncation L >= horizon_h (covers MA(h-1) overlapping returns + Hoechle 2007 rule)
    auto_lag = int(math.floor(4.0 * ((T_len / 100.0) ** (2.0 / 9.0))))
    L = max(int(horizon_h), auto_lag) if dk_lags is None else max(int(dk_lags), 0)
    L = min(L, max(T_len - 2, 0))

    # --- 1. Driscoll-Kraay (1998) HAC Covariance ---
    # Cross-sectionally aggregate score vectors h_t = sum_{i in I_t} x_dm_{i,t} * e_{i,t}
    scores = X_dm * resid[:, None]  # (N, K)
    h_t = np.zeros((T_len, k_reg), dtype=np.float64)
    np.add.at(h_t, t_inv, scores)

    S_dk = h_t.T @ h_t
    for lag in range(1, L + 1):
        w = 1.0 - (lag / (L + 1.0))
        gamma_l = h_t[lag:].T @ h_t[:-lag]
        S_dk = S_dk + w * (gamma_l + gamma_l.T)

    # Small-sample DOF adjustment matching Stata xtscc / Hoechle (2007)
    dof_scale_dk = ((n_obs - 1.0) / max(n_obs - k_reg - n_entities, 1.0)) * (
        T_len / max(T_len - 1.0, 1.0)
    )
    V_dk = dof_scale_dk * (XtX_inv @ S_dk @ XtX_inv)
    # Guard against numerical negative tiny diagonals
    se_dk = np.sqrt(np.maximum(np.diag(V_dk), 1e-30))
    df_dk = max(T_len - 1, 1)
    t_dk = beta / se_dk
    p_dk = 2.0 * stats.t.sf(np.abs(t_dk), df=df_dk)

    # --- 2. Newey-West Entity-HAC Covariance (within-commodity Bartlett HAC) ---
    S_nw = np.zeros((k_reg, k_reg), dtype=np.float64)
    for g in np.unique(ent):
        mg = ent == g
        sg = scores[mg]  # already sorted by time_col
        tg = len(sg)
        S_g = sg.T @ sg
        lag_g = min(L, max(tg - 2, 0))
        for lag in range(1, lag_g + 1):
            w = 1.0 - (lag / (lag_g + 1.0))
            gl = sg[lag:].T @ sg[:-lag]
            S_g = S_g + w * (gl + gl.T)
        S_nw += S_g
    dof_scale_nw = float(n_obs) / max(n_obs - k_reg - n_entities, 1.0)
    V_nw = dof_scale_nw * (XtX_inv @ S_nw @ XtX_inv)
    se_nw = np.sqrt(np.maximum(np.diag(V_nw), 1e-30))
    df_nw = max(n_obs - k_reg - n_entities, 1)
    t_nw = beta / se_nw
    p_nw = 2.0 * stats.t.sf(np.abs(t_nw), df=df_nw)

    # --- 3. Time-Clustered (Date/Bar Clustered) SE (spatial only, L=0) ---
    S_time = h_t.T @ h_t
    V_time = dof_scale_dk * (XtX_inv @ S_time @ XtX_inv)
    se_time = np.sqrt(np.maximum(np.diag(V_time), 1e-30))
    t_time = beta / se_time
    p_time = 2.0 * stats.t.sf(np.abs(t_time), df=df_dk)

    # --- 4. Two-Way Clustered SE (Entity + Time - Intersection, CGM 2011) ---
    S_ent = np.zeros((k_reg, k_reg), dtype=np.float64)
    for g in np.unique(ent):
        sg_sum = np.sum(scores[ent == g], axis=0, keepdims=True)
        S_ent += sg_sum.T @ sg_sum
    S_inter = scores.T @ scores
    dof_e = (n_entities / max(n_entities - 1.0, 1.0)) * ((n_obs - 1.0) / max(n_obs - k_reg - n_entities, 1.0))
    dof_t = dof_scale_dk
    dof_i = (n_obs / max(n_obs - 1.0, 1.0)) * ((n_obs - 1.0) / max(n_obs - k_reg - n_entities, 1.0))
    V_2w = dof_e * (XtX_inv @ S_ent @ XtX_inv) + dof_t * (XtX_inv @ S_time @ XtX_inv) - dof_i * (XtX_inv @ S_inter @ XtX_inv)
    # PSD projection per Cameron-Gelbach-Miller (2011) when G is small (G=4)
    evals, evecs = np.linalg.eigh(0.5 * (V_2w + V_2w.T))
    V_2w_psd = (evecs * np.maximum(evals, 1e-30)) @ evecs.T
    se_2w = np.sqrt(np.maximum(np.diag(V_2w_psd), 1e-30))
    t_2w = beta / se_2w
    p_2w = 2.0 * stats.t.sf(np.abs(t_2w), df=max(n_entities - 1, 1))

    coef_table: Dict[str, dict] = {}
    for j, cname in enumerate(x_cols):
        b_j = float(beta[j])
        sdk_j = float(se_dk[j])
        crit_95 = float(stats.t.ppf(0.975, df=df_dk))
        coef_table[cname] = {
            "coef": b_j,
            "se_dk": sdk_j,
            "t_dk": float(t_dk[j]),
            "p_dk": float(np.clip(p_dk[j], 0.0, 1.0)),
            "ci95_lo_dk": b_j - crit_95 * sdk_j,
            "ci95_hi_dk": b_j + crit_95 * sdk_j,
            "se_nw": float(se_nw[j]),
            "t_nw": float(t_nw[j]),
            "p_nw": float(np.clip(p_nw[j], 0.0, 1.0)),
            "se_time": float(se_time[j]),
            "t_time": float(t_time[j]),
            "p_time": float(np.clip(p_time[j], 0.0, 1.0)),
            "se_2way": float(se_2w[j]),
            "t_2way": float(t_2w[j]),
            "p_2way": float(np.clip(p_2w[j], 0.0, 1.0)),
        }

    diff_test = None
    if diff_test_pair is not None:
        ca, cb = diff_test_pair
        ia = list(x_cols).index(ca)
        ib = list(x_cols).index(cb)
        c_vec = np.zeros(k_reg, dtype=np.float64)
        c_vec[ia] = 1.0
        c_vec[ib] = -1.0
        diff_val = float(c_vec @ beta)
        diff_se = math.sqrt(max(float(c_vec @ V_dk @ c_vec), 1e-30))
        diff_t = diff_val / diff_se
        diff_p = float(2.0 * stats.t.sf(abs(diff_t), df=df_dk))
        diff_test = {
            "diff": diff_val,
            "se_dk": diff_se,
            "t_dk": diff_t,
            "p_dk": float(np.clip(diff_p, 0.0, 1.0)),
        }

    return {
        "n_obs": n_obs,
        "t_periods": T_len,
        "n_entities": n_entities,
        "dk_lags": int(L),
        "r2_within": float(r2_within),
        "coefs": coef_table,
        "diff_test": diff_test,
    }


# ==============================================================================
# 2. Causal 4H & 1D Panel Dataset Builders (Zero Lookahead, Zero Rollover Bias)
# ==============================================================================
def build_4h_panel_dataset(
    universe: dict,
    feats_4h: dict,
    sync_th: float = 0.46,
    z_th: float = 2.15,
    weight_scheme: str = "prior",
    horizons: Sequence[int] = (1, 2, 4, 8),
) -> pd.DataFrame:
    """
    Construct the synchronized 4H commodity panel across TRADABLE_UNIVERSE
    (2018-12-10 ~ 2026-11-23) with:
      - Exact D3 discrete directional triggers (`div_sig`, `res_sig` in {-1, 0, +1})
      - Continuous regime-conditional factor scores (`div_score`, `res_score`)
      - Lagged return, volatility, relative volume, and OI change controls
      - Rollover-clean multi-horizon forward excess returns (in percentage points `%`)
    """
    base_params = {"sync_th": float(sync_th), "z_th": float(z_th), "tp_yz": 5.4}
    sig_diff = gen_d3_signals_academic(
        feats_4h, base_params, mode="diff_only", weight_scheme=weight_scheme, holiday_mode="objective"
    )
    sig_res = gen_d3_signals_academic(
        feats_4h, base_params, mode="res_only", weight_scheme=weight_scheme, holiday_mode="objective"
    )

    frames: List[pd.DataFrame] = []
    for p in TRADABLE_UNIVERSE:
        df = universe["4H"][p]
        f = feats_4h[p]
        n = f["n"]
        ac = f["ac"].astype(np.float64)
        sync = f["sync_ratio"].astype(np.float64)
        pc1 = f["pc1_imp5"].astype(np.float64)
        pc1_load = f["pc1_load"].astype(np.float64)
        mz = (f["mz24_prior"] if weight_scheme == "prior" else f["mz24_equal"]).astype(np.float64)

        # Discrete D3 directional triggers (zero parameter tuning; exact rule outputs)
        div_sig = sig_diff[p]["entry_dir"].astype(np.float64)
        res_sig = sig_res[p]["entry_dir"].astype(np.float64)

        # Continuous regime-conditional economic factor exposures
        # Positive div_score = oversold relative to industrial-chain basket in low-sync regime
        # Positive res_score = positive macro impulse * loading in high-sync regime
        div_score = np.where((sync < sync_th) & np.isfinite(mz), -np.clip(mz, -4.0, 4.0), 0.0)
        res_raw = np.where((sync >= sync_th) & np.isfinite(pc1) & np.isfinite(pc1_load), pc1 * pc1_load, 0.0)

        # Strictly causal controls known <= t close
        s_ac = pd.Series(ac)
        ret_lag1 = ((s_ac / s_ac.shift(1)) - 1.0).to_numpy(dtype=np.float64) * 100.0
        ret_lag4 = ((s_ac / s_ac.shift(4)) - 1.0).to_numpy(dtype=np.float64) * 100.0
        yz_vol_pct = f["yz_vol"].astype(np.float64) * 100.0
        log_rel_vol = np.log1p(np.clip(np.nan_to_num(f["rel_vol"], nan=1.0), 0.0, 20.0))
        oi_chg5_pct = df[f"{p}_d1_oi_chg5"].to_numpy(dtype=np.float64) * 100.0

        row_dict = {
            "product": p,
            "time_idx": np.arange(n, dtype=np.int64),
            "trading_date": df["trading_date"].to_numpy(),
            "half_id": df["half_id"].to_numpy(dtype=np.int64),
            "datetime": df["datetime"].to_numpy(),
            "div_sig": div_sig,
            "res_sig": res_sig,
            "div_score": div_score,
            "res_score_raw": res_raw,
            "mz": mz,
            "sync_ratio": sync,
            "ret_lag1": ret_lag1,
            "ret_lag4": ret_lag4,
            "yz_vol": yz_vol_pct,
            "log_rel_vol": log_rel_vol,
            "oi_chg5": oi_chg5_pct,
        }

        # Forward excess returns in percentage points (%): strictly future [t -> t+h]
        for h in horizons:
            fwd = np.full(n, np.nan, dtype=np.float64)
            if h < n:
                fwd[:-h] = (ac[h:] / np.maximum(ac[:-h], 1e-9) - 1.0) * 100.0
            row_dict[f"fwd_ret_h{h}"] = fwd

        # Drop initial warmup rows where mz24 / ret_lag4 / yz_vol are undefined
        df_p = pd.DataFrame(row_dict)
        df_p = df_p[np.isfinite(df_p["mz"]) & np.isfinite(df_p["ret_lag4"]) & np.isfinite(df_p["yz_vol"])].copy()
        frames.append(df_p)

    panel = pd.concat(frames, ignore_index=True)
    # Normalize continuous scores by their active-regime SD so 1 unit = 1 SD impulse
    active_div = panel.loc[panel["div_score"] != 0.0, "div_score"]
    active_res = panel.loc[panel["res_score_raw"] != 0.0, "res_score_raw"]
    sd_div = float(active_div.std(ddof=1)) if len(active_div) > 10 else 1.0
    sd_res = float(active_res.std(ddof=1)) if len(active_res) > 10 else 1.0
    panel["div_score_std"] = panel["div_score"] / max(sd_div, 1e-9)
    panel["res_score_std"] = panel["res_score_raw"] / max(sd_res, 1e-9)
    return panel.sort_values(["time_idx", "product"]).reset_index(drop=True)


def build_1d_panel_dataset(
    universe: dict,
    feats_4h: dict,
    sync_th: float = 0.46,
    z_th: float = 2.15,
    weight_scheme: str = "prior",
    horizons: Sequence[int] = (1, 3, 5),
) -> pd.DataFrame:
    """
    Construct the Daily-aggregated commodity panel across TRADABLE_UNIVERSE
    (2018-12-10 ~ 2026-11-23).
      - Discrete daily signal = sign(sum of 4H triggers occurring on trading_date d),
        strictly known by trading_date d close (15:00) before day d+1 opens.
      - Continuous daily score = end-of-day (closing 4H bar) regime-conditional score.
      - Daily forward excess return = (d1_adj_close_{d+h} / d1_adj_close_d - 1) * 100.
      - Controls: lagged 1-day & 5-day return, 20-day realized vol, daily log rel vol, OI chg5.
    """
    p4 = build_4h_panel_dataset(
        universe, feats_4h, sync_th=sync_th, z_th=z_th, weight_scheme=weight_scheme, horizons=(1,)
    )
    macro_d1 = universe["macro_d1"]

    frames: List[pd.DataFrame] = []
    for p in TRADABLE_UNIVERSE:
        sub4 = p4[p4["product"] == p].sort_values(["trading_date", "half_id"]).copy()
        df4_raw = universe["4H"][p][["trading_date", "half_id", "adj_close", "volume"]].copy()
        sub4 = sub4.merge(df4_raw, on=["trading_date", "half_id"], how="left")

        # Aggregate intraday 4H bars strictly up to trading_date close
        agg = sub4.groupby("trading_date", sort=True).agg(
            div_sig_sum=("div_sig", "sum"),
            res_sig_sum=("res_sig", "sum"),
            div_score=("div_score", "last"),
            res_score_raw=("res_score_raw", "last"),
            mz=("mz", "last"),
            sync_ratio=("sync_ratio", "last"),
            d1_adj_close=("adj_close", "last"),
            d1_volume=("volume", "sum"),
            yz_vol=("yz_vol", "last"),
            oi_chg5=("oi_chg5", "last"),
        ).reset_index()

        agg["div_sig"] = np.sign(agg["div_sig_sum"].to_numpy(dtype=np.float64))
        agg["res_sig"] = np.sign(agg["res_sig_sum"].to_numpy(dtype=np.float64))

        # Attach strictly same-day close daily realized volatility (d1_vol20 from macro_d1, known at d close)
        m_sub = macro_d1[["trading_date", f"{p}_d1_vol20"]].rename(columns={f"{p}_d1_vol20": "d1_vol20"})
        agg = agg.merge(m_sub, on="trading_date", how="left")

        n_d = len(agg)
        ac_d = agg["d1_adj_close"].to_numpy(dtype=np.float64)
        s_ac = pd.Series(ac_d)
        agg["ret_lag1"] = ((s_ac / s_ac.shift(1)) - 1.0).to_numpy(dtype=np.float64) * 100.0
        agg["ret_lag5"] = ((s_ac / s_ac.shift(5)) - 1.0).to_numpy(dtype=np.float64) * 100.0
        agg["realized_vol"] = agg["d1_vol20"].to_numpy(dtype=np.float64) * 100.0

        vol_ma20_lag1 = agg["d1_volume"].rolling(20, min_periods=5).mean().shift(1)
        rel_vol_d = agg["d1_volume"] / (vol_ma20_lag1 + 1.0)
        agg["log_rel_vol"] = np.log1p(np.clip(rel_vol_d.fillna(1.0).to_numpy(dtype=np.float64), 0.0, 20.0))

        for h in horizons:
            fwd = np.full(n_d, np.nan, dtype=np.float64)
            if h < n_d:
                fwd[:-h] = (ac_d[h:] / np.maximum(ac_d[:-h], 1e-9) - 1.0) * 100.0
            agg[f"fwd_ret_h{h}"] = fwd

        agg["product"] = p
        agg = agg[np.isfinite(agg["ret_lag5"]) & np.isfinite(agg["realized_vol"])].copy()
        frames.append(agg)

    panel = pd.concat(frames, ignore_index=True)
    # Assign shared integer trading-day time index
    uniq_tds = np.sort(panel["trading_date"].unique())
    td_map = {td: i for i, td in enumerate(uniq_tds)}
    panel["time_idx"] = panel["trading_date"].map(td_map).astype(np.int64)

    active_div = panel.loc[panel["div_score"] != 0.0, "div_score"]
    active_res = panel.loc[panel["res_score_raw"] != 0.0, "res_score_raw"]
    sd_div = float(active_div.std(ddof=1)) if len(active_div) > 10 else 1.0
    sd_res = float(active_res.std(ddof=1)) if len(active_res) > 10 else 1.0
    panel["div_score_std"] = panel["div_score"] / max(sd_div, 1e-9)
    panel["res_score_std"] = panel["res_score_raw"] / max(sd_res, 1e-9)
    return panel.sort_values(["time_idx", "product"]).reset_index(drop=True)


# ==============================================================================
# 3. Full Table E Suite Runner (4H & 1D x Discrete & Continuous x Sensitivity)
# ==============================================================================
def run_table_e_panel_regressions(universe: dict, feats_4h: dict) -> pd.DataFrame:
    """
    Execute the complete Table E panel predictive regression suite:
      - Panel A (Primary): Exact D3 Discrete Triggers (Prior Weights, sync<0.46, |z|>=2.15)
          * 4H horizons h in {1, 2, 4, 8} bars
          * 1D horizons h in {1, 3, 5} trading days
      - Panel B (Mechanism): Continuous Regime-Conditional Factor Scores (1-SD scaled, no discrete Z cutoff)
          * 4H horizons h in {1, 2, 4, 8} bars
          * 1D horizons h in {1, 3, 5} trading days
      - Panel C (Robustness): Equal-Weight Basket (Discrete & Continuous) + Alt Grid Corner (sync=0.42, z=1.90)
    """
    rows: List[dict] = []

    specs = [
        # (panel_group, spec_label, weight_scheme, sync_th, z_th, div_col, res_col)
        ("Panel_A_Discrete_Triggers", "Prior_Triggers_s046_z215", "prior", 0.46, 2.15, "div_sig", "res_sig"),
        ("Panel_B_Continuous_Scores", "Prior_ContScore_s046", "prior", 0.46, 2.15, "div_score_std", "res_score_std"),
        ("Panel_C_Robustness", "EqualWt_Triggers_s046_z215", "equal", 0.46, 2.15, "div_sig", "res_sig"),
        ("Panel_C_Robustness", "EqualWt_ContScore_s046", "equal", 0.46, 2.15, "div_score_std", "res_score_std"),
        ("Panel_C_Robustness", "Prior_Triggers_s042_z190", "prior", 0.42, 1.90, "div_sig", "res_sig"),
    ]

    cache_4h: Dict[Tuple[str, float, float], pd.DataFrame] = {}
    cache_1d: Dict[Tuple[str, float, float], pd.DataFrame] = {}

    for p_grp, s_lbl, ws, sth, zth, d_col, r_col in specs:
        key = (ws, sth, zth)
        if key not in cache_4h:
            cache_4h[key] = build_4h_panel_dataset(universe, feats_4h, sync_th=sth, z_th=zth, weight_scheme=ws)
            cache_1d[key] = build_1d_panel_dataset(universe, feats_4h, sync_th=sth, z_th=zth, weight_scheme=ws)

        # 4H horizons: h in {1, 2, 4, 8}
        p4 = cache_4h[key]
        ctrl_4h = ["ret_lag1", "ret_lag4", "yz_vol", "log_rel_vol", "oi_chg5"]
        for h in (1, 2, 4, 8):
            res = panel_fe_ols_dk_nw(
                p4,
                y_col=f"fwd_ret_h{h}",
                x_cols=[d_col, r_col] + ctrl_4h,
                horizon_h=h,
                diff_test_pair=(d_col, r_col),
            )
            c1 = res["coefs"][d_col]
            c2 = res["coefs"][r_col]
            dt = res["diff_test"]
            sub_valid = p4[[f"fwd_ret_h{h}", d_col, r_col] + ctrl_4h].dropna()
            rows.append(
                {
                    "panel_group": p_grp,
                    "spec": s_lbl,
                    "frequency": "4H",
                    "horizon_h": h,
                    "horizon_label": {1: "h=1 (4H / 0.5d)", 2: "h=2 (8H / 1d)", 4: "h=4 (2d)", 8: "h=8 (4d)"}[h],
                    "n_obs": res["n_obs"],
                    "t_periods": res["t_periods"],
                    "dk_lags": res["dk_lags"],
                    "n_div_nonzero": int((sub_valid[d_col] != 0.0).sum()),
                    "n_res_nonzero": int((sub_valid[r_col] != 0.0).sum()),
                    "beta1_div": round(c1["coef"], 4),
                    "se1_dk": round(c1["se_dk"], 4),
                    "t1_dk": round(c1["t_dk"], 3),
                    "p1_dk": round(c1["p_dk"], 4),
                    "ci1_lo_dk": round(c1["ci95_lo_dk"], 4),
                    "ci1_hi_dk": round(c1["ci95_hi_dk"], 4),
                    "se1_nw": round(c1["se_nw"], 4),
                    "t1_nw": round(c1["t_nw"], 3),
                    "p1_nw": round(c1["p_nw"], 4),
                    "se1_2way": round(c1["se_2way"], 4),
                    "t1_2way": round(c1["t_2way"], 3),
                    "beta2_res": round(c2["coef"], 4),
                    "se2_dk": round(c2["se_dk"], 4),
                    "t2_dk": round(c2["t_dk"], 3),
                    "p2_dk": round(c2["p_dk"], 4),
                    "ci2_lo_dk": round(c2["ci95_lo_dk"], 4),
                    "ci2_hi_dk": round(c2["ci95_hi_dk"], 4),
                    "se2_nw": round(c2["se_nw"], 4),
                    "t2_nw": round(c2["t_nw"], 3),
                    "p2_nw": round(c2["p_nw"], 4),
                    "se2_2way": round(c2["se_2way"], 4),
                    "t2_2way": round(c2["t_2way"], 3),
                    "diff_b1_minus_b2": round(dt["diff"], 4),
                    "diff_t_dk": round(dt["t_dk"], 3),
                    "diff_p_dk": round(dt["p_dk"], 4),
                    "r2_within_pct": round(res["r2_within"] * 100.0, 4),
                    "date_start": str(p4["trading_date"].min()),
                    "date_end": str(p4["trading_date"].max()),
                }
            )

        # 1D horizons: h in {1, 3, 5}
        p1 = cache_1d[key]
        ctrl_1d = ["ret_lag1", "ret_lag5", "realized_vol", "log_rel_vol", "oi_chg5"]
        for h in (1, 3, 5):
            res = panel_fe_ols_dk_nw(
                p1,
                y_col=f"fwd_ret_h{h}",
                x_cols=[d_col, r_col] + ctrl_1d,
                horizon_h=h,
                diff_test_pair=(d_col, r_col),
            )
            c1 = res["coefs"][d_col]
            c2 = res["coefs"][r_col]
            dt = res["diff_test"]
            sub_valid = p1[[f"fwd_ret_h{h}", d_col, r_col] + ctrl_1d].dropna()
            rows.append(
                {
                    "panel_group": p_grp,
                    "spec": s_lbl,
                    "frequency": "1D",
                    "horizon_h": h,
                    "horizon_label": f"h={h}d",
                    "n_obs": res["n_obs"],
                    "t_periods": res["t_periods"],
                    "dk_lags": res["dk_lags"],
                    "n_div_nonzero": int((sub_valid[d_col] != 0.0).sum()),
                    "n_res_nonzero": int((sub_valid[r_col] != 0.0).sum()),
                    "beta1_div": round(c1["coef"], 4),
                    "se1_dk": round(c1["se_dk"], 4),
                    "t1_dk": round(c1["t_dk"], 3),
                    "p1_dk": round(c1["p_dk"], 4),
                    "ci1_lo_dk": round(c1["ci95_lo_dk"], 4),
                    "ci1_hi_dk": round(c1["ci95_hi_dk"], 4),
                    "se1_nw": round(c1["se_nw"], 4),
                    "t1_nw": round(c1["t_nw"], 3),
                    "p1_nw": round(c1["p_nw"], 4),
                    "se1_2way": round(c1["se_2way"], 4),
                    "t1_2way": round(c1["t_2way"], 3),
                    "beta2_res": round(c2["coef"], 4),
                    "se2_dk": round(c2["se_dk"], 4),
                    "t2_dk": round(c2["t_dk"], 3),
                    "p2_dk": round(c2["p_dk"], 4),
                    "ci2_lo_dk": round(c2["ci95_lo_dk"], 4),
                    "ci2_hi_dk": round(c2["ci95_hi_dk"], 4),
                    "se2_nw": round(c2["se_nw"], 4),
                    "t2_nw": round(c2["t_nw"], 3),
                    "p2_nw": round(c2["p_nw"], 4),
                    "se2_2way": round(c2["se_2way"], 4),
                    "t2_2way": round(c2["t_2way"], 3),
                    "diff_b1_minus_b2": round(dt["diff"], 4),
                    "diff_t_dk": round(dt["t_dk"], 3),
                    "diff_p_dk": round(dt["p_dk"], 4),
                    "r2_within_pct": round(res["r2_within"] * 100.0, 4),
                    "date_start": str(p1["trading_date"].min()),
                    "date_end": str(p1["trading_date"].max()),
                }
            )

    return pd.DataFrame(rows)
