"""
paper_research/src/strategies_academic.py
================================================================================
Unified strategy, weight-scheme, module-ablation, and academic-benchmark library.

Implements strictly zero-lookahead 1H/4H/15m features and signal generators:
  - Proposed Macro-Synchronized Industrial-Chain Models:
      * D3_Full      : Differentiation MR (Sync < sync_th) + Resonance (Sync >= sync_th)
      * D3_DiffOnly  : Pruned Pure Differentiation Mean-Reversion (Sync < sync_th)
      * D3_ResOnly   : Isolated Resonance Momentum (Sync >= sync_th)
  - Weight-Scheme Counterfactuals for D3:
      * prior        : Legacy economic prior weights + seasonal weights
      * equal        : Parameter-free equal weights (1/3 across 3 sectors, w_seas=1)
      * rolling_ols  : Per-fold IS OLS on leave-self-out sector factor returns
      * rolling_ridge: Per-fold IS L2 Ridge on leave-self-out sector factor returns
      * rolling_pca  : Per-fold IS 2-PC Principal Component Regression across 8 peers
  - Module Ablations:
      * w/o Macro Sync Gate, w/o All Macro/Cross-Commodity, w/o Objective Holiday,
        Legacy Hardcoded Calendar, w/o Yang-Zhang VFR Gate
  - Academic Benchmarks & ML Competitors:
      * BM_BuyHold_EW, BM_TSMOM_12M, BM_XSMOM_3M, BM_Naive_Boll_4H,
        BM_Naive_Trend_4H, BM_S7_MA_1H, D1_Kalman_OU, D2_Nonlinear_Regime,
        D4_Micro_Tail_Flow, D5_Rolling_ML_Meta, HF_BollRSI_15m
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from paper_research.src.academic_engine import (
    ALL_9_PRODUCTS,
    CONTRACT_SPECS,
    TRADABLE_UNIVERSE,
    calc_commission,
    round_trip_friction_rmb,
)


# ==============================================================================
# 1. Causal Math & State-Space Feature Primitives (No-Lookahead)
# ==============================================================================
def causal_kalman_coint_residual(
    y: np.ndarray,
    x: np.ndarray,
    q_var: float = 1e-6,
    r_var: float = 4e-3,
) -> np.ndarray:
    n = len(y)
    sp = np.zeros(n, dtype=np.float64)
    theta = np.array([0.0, 1.0], dtype=np.float64)
    P = np.eye(2, dtype=np.float64) * 0.1
    Q = np.eye(2, dtype=np.float64) * q_var

    for t in range(1, n):
        if not (np.isfinite(y[t]) and np.isfinite(x[t])):
            sp[t] = sp[t - 1]
            continue
        H = np.array([1.0, float(x[t])], dtype=np.float64)
        P_pred = P + Q
        e_t = float(y[t] - (theta[0] + theta[1] * x[t]))
        sp[t] = e_t
        S_t = max(float(H @ P_pred @ H + r_var), 1e-8)
        K = (P_pred @ H) / S_t
        theta = theta + K * e_t
        IKH = np.eye(2) - np.outer(K, H)
        P = 0.5 * (IKH @ P_pred @ IKH.T + np.outer(K, K) * r_var + (IKH @ P_pred @ IKH.T + np.outer(K, K) * r_var).T)
    return sp


def causal_ou_halflife(spread: np.ndarray, window: int = 72) -> np.ndarray:
    n = len(spread)
    tau = np.full(n, np.inf, dtype=np.float64)
    s_cur = pd.Series(spread)
    s_prev = s_cur.shift(1)
    ds = s_cur - s_prev
    cov_xy = s_prev.rolling(window, min_periods=window).cov(ds).to_numpy()
    var_x = s_prev.rolling(window, min_periods=window).var(ddof=1).to_numpy()
    valid = np.isfinite(cov_xy) & np.isfinite(var_x) & (var_x > 1e-12)
    kappa = np.zeros(n, dtype=np.float64)
    kappa[valid] = cov_xy[valid] / var_x[valid]
    mr_mask = valid & (kappa < -0.005) & (kappa > -0.98)
    tau[mr_mask] = -np.log(2.0) / np.log(1.0 + kappa[mr_mask])
    return tau


def causal_hurst_multiscale(adj_close: np.ndarray, window: int = 28) -> np.ndarray:
    log_c = pd.Series(np.log(np.maximum(adj_close, 1e-9)))
    lags = np.array([1, 2, 4, 8], dtype=np.float64)
    log_q = np.log(lags)
    x_dm = log_q - np.mean(log_q)
    denom = float(np.sum(x_dm ** 2))
    lvars = []
    for q in (1, 2, 4, 8):
        diff_q = log_c - log_c.shift(q)
        vq = diff_q.rolling(window, min_periods=window).var(ddof=1).to_numpy()
        lvars.append(np.log(np.maximum(vq, 1e-14)))
    mat = np.vstack(lvars)
    y_dm = mat - np.mean(mat, axis=0, keepdims=True)
    slope = np.sum(x_dm[:, None] * y_dm, axis=0) / denom
    H = np.clip(0.5 * slope, 0.05, 0.95)
    H[: window + 10] = 0.5
    return np.nan_to_num(H, nan=0.5)


def causal_permutation_entropy(adj_close: np.ndarray, window: int = 24) -> np.ndarray:
    n = len(adj_close)
    pe = np.ones(n, dtype=np.float64)
    if n < window + 5:
        return pe
    x0 = np.roll(adj_close, 2)
    x1 = np.roll(adj_close, 1)
    x2 = adj_close
    code_raw = (x0 > x1).astype(np.int32) * 4 + (x0 > x2).astype(np.int32) * 2 + (x1 > x2).astype(np.int32)
    map_arr = np.array([0, 1, 0, 2, 3, 4, 4, 5], dtype=np.int32)
    pat = map_arr[code_raw]
    pat[:2] = 0
    inv_ln6 = 1.0 / math.log(6.0)
    cs = np.zeros((6, n + 1), dtype=np.int32)
    for k in range(6):
        cs[k, 1:] = np.cumsum((pat == k).astype(np.int32))
    idx_end = np.arange(window + 2, n)
    counts = cs[:, idx_end + 1] - cs[:, idx_end + 1 - window]
    probs = counts.astype(np.float64) / float(window)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.sum(np.where(probs > 0, probs * np.log(probs), 0.0), axis=0) * inv_ln6
    pe[idx_end] = np.clip(ent, 0.0, 1.0)
    return pe


def ehlers_supersmoother(price: np.ndarray, period: float = 28.0) -> np.ndarray:
    n = len(price)
    ss = np.copy(price).astype(np.float64)
    a1 = math.exp(-math.sqrt(2.0) * math.pi / period)
    b1 = 2.0 * a1 * math.cos(math.sqrt(2.0) * math.pi / period)
    c2 = b1
    c3 = -(a1 * a1)
    c1 = 1.0 - c2 - c3
    for i in range(2, n):
        ss[i] = c1 * 0.5 * (price[i] + price[i - 1]) + c2 * ss[i - 1] + c3 * ss[i - 2]
    return ss


def _causal_dlog_from_price(px: np.ndarray) -> np.ndarray:
    n = len(px)
    dlr = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return dlr
    valid = np.isfinite(px[1:]) & np.isfinite(px[:-1]) & (px[1:] > 0) & (px[:-1] > 0)
    dlr[1:][valid] = np.log(px[1:][valid] / px[:-1][valid])
    return dlr


def _chain_sector_basket(dlr_list: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Causally chain a multi-commodity sector log index by averaging bar-level log
    returns over available active constituents (zero level jump at late IPOs like SA).
    """
    mat = np.column_stack(dlr_list)
    n = len(mat)
    b_dlr = np.zeros(n, dtype=np.float64)
    valid_rows = np.any(np.isfinite(mat), axis=1)
    if np.any(valid_rows):
        sub = mat[valid_rows]
        cnt = np.sum(np.isfinite(sub), axis=1)
        s = np.nansum(sub, axis=1)
        b_dlr[valid_rows] = s / np.maximum(cnt, 1)
    b_lvl = np.cumsum(b_dlr)
    return b_lvl, b_dlr


# ==============================================================================
# 2. Multi-Timeframe Causal Feature Builder
# ==============================================================================
def build_features_for_timeframe_v2(u_tf: Dict[str, pd.DataFrame], tf: str) -> dict:
    """
    Construct full causal feature dictionaries for TRADABLE_UNIVERSE at `tf` ("1H" or "4H").
    Each commodity's peer prices (`peer_{q}_adj_close` & `{q}_d1_adj_close`) were already
    strictly aligned in `academic_engine.py` with zero lookahead.
    """
    feats: Dict[str, dict] = {}
    for p in TRADABLE_UNIVERSE:
        df = u_tf[p]
        n = len(df)
        ao = df["adj_open"].to_numpy(dtype=np.float64)
        ac = df["adj_close"].to_numpy(dtype=np.float64)
        rc = df["close"].to_numpy(dtype=np.float64)
        yz_adj = df["yz_adj"].to_numpy(dtype=np.float64)
        yz_raw = df["yz_raw"].to_numpy(dtype=np.float64)
        yz_rmb = df["yz_rmb"].to_numpy(dtype=np.float64)
        yz_vol = df["yz_vol"].to_numpy(dtype=np.float64)
        rel_vol = df["rel_vol"].to_numpy(dtype=np.float64)
        clv = df["clv"].to_numpy(dtype=np.float64)
        mult = float(CONTRACT_SPECS[p]["mult"])
        rt_fric_2t = np.array([round_trip_friction_rmb(p, float(px), slippage_ticks=2.0, comm_mult=1.0) for px in rc], dtype=np.float64)

        # Peer step log-returns on this commodity's exact bar clock
        peer_dlr: Dict[str, np.ndarray] = {}
        peer_lvl: Dict[str, np.ndarray] = {}
        for q in ("MA", "EG", "M", "RB", "FU", "FG", "SA"):
            arr_q = df[f"peer_{q}_adj_close"].to_numpy(dtype=np.float64)
            dlr_q = _causal_dlog_from_price(arr_q)
            peer_dlr[q] = dlr_q
            peer_lvl[q] = np.cumsum(np.nan_to_num(dlr_q, nan=0.0))
        for q_d1 in ("SC", "JM"):
            arr_q = df[f"{q_d1}_d1_adj_close"].to_numpy(dtype=np.float64)
            dlr_q = _causal_dlog_from_price(arr_q)
            peer_dlr[q_d1] = dlr_q
            peer_lvl[q_d1] = np.cumsum(np.nan_to_num(dlr_q, nan=0.0))

        y_dlr = _causal_dlog_from_price(ac)
        y_log = np.cumsum(np.nan_to_num(y_dlr, nan=0.0))

        # Sector log-return chained baskets (full & leave-self-out)
        b_dom, d_b_dom = _chain_sector_basket([peer_dlr["RB"], peer_dlr["JM"], peer_dlr["FG"]])
        b_glob, d_b_glob = _chain_sector_basket([peer_dlr["SC"], peer_dlr["FU"]])
        b_chem, d_b_chem = _chain_sector_basket([peer_dlr["MA"], peer_dlr["EG"], peer_dlr["SA"]])

        b_dom_ex_rb, d_b_dom_ex_rb = _chain_sector_basket([peer_dlr["JM"], peer_dlr["FG"]])
        b_glob_ex_fu, d_b_glob_ex_fu = _chain_sector_basket([peer_dlr["SC"]])
        b_chem_ex_ma, d_b_chem_ex_ma = _chain_sector_basket([peer_dlr["EG"], peer_dlr["SA"]])

        # S7 peer spread (MA / EG)
        eg_px = np.maximum(df["peer_EG_adj_close"].to_numpy(dtype=np.float64), 1e-9)
        ma_px = np.maximum(df["peer_MA_adj_close"].to_numpy(dtype=np.float64), 1e-9)
        s_pe = pd.Series(np.log(ma_px / eg_px))
        pz_28 = ((s_pe - s_pe.rolling(28, min_periods=28).mean()) / (s_pe.rolling(28, min_periods=28).std() + 1e-9)).to_numpy()

        # D1: Slow Kalman cointegration residual + OU half-life
        if p == "MA":
            anchor_coint = peer_lvl["EG"]
        elif p == "FU":
            anchor_coint = peer_lvl["SC"]
        elif p == "RB":
            anchor_coint = peer_lvl["FG"]
        else:
            anchor_coint = peer_lvl["RB"]
        sp_kf = causal_kalman_coint_residual(y_log, anchor_coint, q_var=1e-6 if tf == "1H" else 3e-6, r_var=4e-3)
        s_sp = pd.Series(sp_kf)
        zs_by_w = {
            wk: ((s_sp - s_sp.rolling(wk, min_periods=wk).mean()) / (s_sp.rolling(wk, min_periods=wk).std() + 1e-9)).to_numpy()
            for wk in (24, 28, 36)
        }
        tau_ou = causal_ou_halflife(sp_kf, window=72 if tf == "1H" else 36)

        # D2: Multiscale Hurst Z-score + Bandt-Pompe PE + Ehlers SuperSmoother
        wh = 48 if tf == "1H" else 28
        wp = 36 if tf == "1H" else 24
        H_raw = causal_hurst_multiscale(ac, window=wh)
        s_H = pd.Series(H_raw)
        H_z = ((s_H - s_H.rolling(90, min_periods=30).mean()) / (s_H.rolling(90, min_periods=30).std() + 1e-6)).fillna(0.0).to_numpy()
        pe_val = causal_permutation_entropy(ac, window=wp)
        ss_by_p = {per: ehlers_supersmoother(ac, period=float(per)) for per in (26, 34)}

        # D3 seasonal prior multipliers + OI gate + objective & legacy holiday masks
        dt_month = df["datetime"].str[5:7].astype(int).to_numpy()
        if p == "M":
            w_seas = np.where((dt_month >= 6) & (dt_month <= 8), 1.20, np.where((dt_month >= 3) & (dt_month <= 4), 1.15, 0.95))
        elif p == "RB":
            w_seas = np.where(((dt_month >= 3) & (dt_month <= 4)) | ((dt_month >= 9) & (dt_month <= 10)), 1.20, np.where((dt_month == 12) | (dt_month == 1), 1.10, 0.95))
        elif p == "FU":
            w_seas = np.where((dt_month >= 10) | (dt_month == 1), 1.15, 1.00)
        else:
            w_seas = np.where((dt_month >= 9) & (dt_month <= 12), 1.10, 1.00)

        oi_chg5 = df[f"{p}_d1_oi_chg5"].to_numpy(dtype=np.float64)
        oi_ok = oi_chg5 > -0.18

        # Precompute Prior and Equal-Weighted mz_24
        macro_idx_prior = 0.40 * b_dom + 0.35 * b_glob + 0.25 * b_chem
        if p == "RB":
            ref_prior = 0.70 * b_dom + 0.30 * macro_idx_prior
        elif p == "FU":
            ref_prior = 0.75 * b_glob + 0.25 * macro_idx_prior
        elif p == "MA":
            ref_prior = 0.60 * b_chem + 0.20 * b_dom + 0.20 * b_glob
        else:
            ref_prior = macro_idx_prior

        ref_equal = (b_dom + b_glob + b_chem) / 3.0

        def _rolling_z(series_arr: np.ndarray, wk: int = 24) -> np.ndarray:
            s = pd.Series(series_arr)
            return ((s - s.rolling(wk, min_periods=wk).mean()) / (s.rolling(wk, min_periods=wk).std() + 1e-9)).to_numpy()

        mz24_prior = _rolling_z(y_log - ref_prior, 24)
        mz24_equal = _rolling_z(y_log - ref_equal, 24)
        mz24_own = _rolling_z(y_log, 24)

        # D4: Overnight/midday gap vs intraday smart-flow divergence + Amihud + vol-weighted skew
        prev_c = np.empty(n, dtype=np.float64)
        prev_c[0] = ao[0]
        prev_c[1:] = ac[:-1]
        rj = np.log(np.maximum(ao, 1e-9) / np.maximum(prev_c, 1e-9))
        ri = np.log(np.maximum(ac, 1e-9) / np.maximum(ao, 1e-9))
        rtot = np.log(np.maximum(ac, 1e-9) / np.maximum(prev_c, 1e-9))

        rv_clip = np.clip(rel_vol, 0.1, 6.0)
        amihud_raw = np.abs(rtot) / (rv_clip + 0.15)
        amihud_med = pd.Series(amihud_raw).rolling(60, min_periods=20).median().fillna(1e-4).to_numpy()
        amihud_ratio = amihud_raw / np.maximum(amihud_med, 1e-8)

        s_ri = pd.Series(ri)
        s_rj = pd.Series(rj)
        s_rv = pd.Series(rv_clip)
        sf_by_win, vw_skew_by_win = {}, {}
        for L in (8, 10, 12):
            f_inst = (s_ri * s_rv).rolling(L, min_periods=L).sum().to_numpy() / (np.maximum(yz_vol, 1e-5) * math.sqrt(L))
            f_gap = s_rj.rolling(L, min_periods=L).sum().to_numpy() / (np.maximum(yz_vol, 1e-5) * math.sqrt(L))
            sf_by_win[L] = np.nan_to_num(f_inst - 0.60 * f_gap, nan=0.0)
            sd_ri = s_ri.rolling(L, min_periods=L).std().fillna(1e-4)
            u3 = (s_ri / np.maximum(sd_ri, 1e-5)) ** 3
            vw_skew_by_win[L] = np.nan_to_num(np.clip((s_rv * u3).rolling(L, min_periods=L).mean().to_numpy(), -4.0, 4.0), nan=0.0)

        s_ac = pd.Series(ac)
        mom8 = (np.log(np.maximum(ac, 1e-9) / np.maximum(s_ac.shift(8).fillna(ac[0]).to_numpy(), 1e-9))) / (np.maximum(yz_vol, 1e-5) * math.sqrt(8.0))

        # Naive rolling Bollinger & Donchian bounds for unfiltered benchmarks
        boll_ma24 = s_ac.rolling(24, min_periods=24).mean().to_numpy()
        boll_sd24 = s_ac.rolling(24, min_periods=24).std().to_numpy()
        donch_hi24 = s_ac.rolling(24, min_periods=24).max().shift(1).to_numpy()
        donch_lo24 = s_ac.rolling(24, min_periods=24).min().shift(1).to_numpy()

        # Ex-self factor returns & levels for Rolling OLS / Ridge
        if p == "RB":
            ex_d_factors = (d_b_dom_ex_rb, d_b_glob, d_b_chem)
            ex_l_factors = (b_dom_ex_rb, b_glob, b_chem)
        elif p == "FU":
            ex_d_factors = (d_b_dom, d_b_glob_ex_fu, d_b_chem)
            ex_l_factors = (b_dom, b_glob_ex_fu, b_chem)
        elif p == "MA":
            ex_d_factors = (d_b_dom, d_b_glob, d_b_chem_ex_ma)
            ex_l_factors = (b_dom, b_glob, b_chem_ex_ma)
        else:
            ex_d_factors = (d_b_dom, d_b_glob, d_b_chem)
            ex_l_factors = (b_dom, b_glob, b_chem)

        peers_ex_self = [q for q in ALL_9_PRODUCTS if q != p]
        ex_peer_dlr = np.column_stack([peer_dlr[q] for q in peers_ex_self])
        ex_peer_lvl = np.column_stack([peer_lvl[q] for q in peers_ex_self])

        feats[p] = {
            "n": n,
            "mult": mult,
            "datetime_ns": df["datetime_ns"].to_numpy(dtype=np.int64),
            "trading_date": df["trading_date"].to_numpy(),
            "will_roll": df["will_roll_next"].to_numpy(dtype=bool),
            "ao": ao,
            "ac": ac,
            "rc": rc,
            "y_dlr": y_dlr,
            "y_log": y_log,
            "yz_vol": yz_vol,
            "yz_adj": yz_adj,
            "yz_raw": yz_raw,
            "yz_rmb": yz_rmb,
            "atr14_raw": df["atr14_raw"].to_numpy(dtype=np.float64),
            "atr14_rmb": df["atr14_rmb"].to_numpy(dtype=np.float64),
            "rel_vol": rel_vol,
            "clv": clv,
            "rt_fric_2t": rt_fric_2t,
            "oi_ok": oi_ok,
            "obj_pre_block": df["obj_pre_holiday_block"].to_numpy(dtype=bool),
            "obj_force_exit": df["obj_force_holiday_exit"].to_numpy(dtype=bool),
            "leg_pre_block": df["legacy_pre_holiday_block"].to_numpy(dtype=bool),
            "leg_force_exit": df["legacy_force_holiday_exit"].to_numpy(dtype=bool),
            "w_seas": w_seas,
            "mz24_prior": mz24_prior,
            "mz24_equal": mz24_equal,
            "mz24_own": mz24_own,
            "ex_d_factors": np.column_stack(ex_d_factors),
            "ex_l_factors": np.column_stack(ex_l_factors),
            "ex_peer_dlr": ex_peer_dlr,
            "ex_peer_lvl": ex_peer_lvl,
            "pz_28": pz_28,
            "zs_by_w": zs_by_w,
            "tau_ou": tau_ou,
            "hurst_z": H_z,
            "pe_val": pe_val,
            "ss_by_p": ss_by_p,
            "sync_ratio": df["macro_sync_ratio"].to_numpy(dtype=np.float64),
            "pc1_imp5": df["macro_pc1_imp5"].to_numpy(dtype=np.float64),
            "pc1_load": df[f"{p}_pc1_load"].to_numpy(dtype=np.float64),
            "amihud_ratio": amihud_ratio,
            "sf_by_win": sf_by_win,
            "vw_skew_by_win": vw_skew_by_win,
            "mom8": np.nan_to_num(mom8, nan=0.0),
            "boll_ma24": boll_ma24,
            "boll_sd24": boll_sd24,
            "donch_hi24": donch_hi24,
            "donch_lo24": donch_lo24,
            "ret12m_d1": df[f"{p}_d1_ret12m"].to_numpy(dtype=np.float64),
            "ret3m_d1": df[f"{p}_d1_ret3m"].to_numpy(dtype=np.float64),
        }
    return feats


def build_features_15m_v2(u_15m: Dict[str, pd.DataFrame]) -> Dict[str, dict]:
    """Build strictly causal V12.2 15m features on TRADABLE_UNIVERSE."""
    feats: Dict[str, dict] = {}
    for p in TRADABLE_UNIVERSE:
        df = u_15m[p]
        n = len(df)
        ac = df["adj_close"].to_numpy(dtype=np.float64)
        s_ac = pd.Series(ac)
        ma20 = s_ac.rolling(20, min_periods=20).mean().to_numpy()
        sd20 = s_ac.rolling(20, min_periods=20).std().to_numpy()
        delta = s_ac.diff()
        gain = delta.clip(lower=0.0).rolling(14, min_periods=14).mean()
        loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=14).mean()
        rsi = (100.0 - (100.0 / (1.0 + (gain / (loss + 1e-9))))).to_numpy()

        next_dt_ns = df["datetime_ns"].shift(-1)
        cross_break_after = ((next_dt_ns - df["datetime_ns"]) > np.int64(3600 * 1_000_000_000)).fillna(False).to_numpy(dtype=bool)
        warmed = np.arange(n) >= 85

        feats[p] = {
            "n": n,
            "mult": float(CONTRACT_SPECS[p]["mult"]),
            "ac": ac,
            "ma20": ma20,
            "boll_dn": ma20 - 0.75 * sd20,
            "boll_up": ma20 + 1.15 * sd20,
            "rsi": rsi,
            "cross_break_after": cross_break_after,
            "warmed": warmed,
            "sc_bull_ma5": df["SC_d1_bull_ma5"].to_numpy(dtype=bool),
            "sc_bull_ma20": df["SC_d1_bull_ma20"].to_numpy(dtype=bool),
            "d1_bear_ma20": df[f"{p}_d1_bear_ma20"].to_numpy(dtype=bool),
            "d1_hv20": df[f"{p}_d1_hv20"].to_numpy(dtype=np.float64),
            "d1_hv_ratio": df[f"{p}_d1_hv_ratio"].to_numpy(dtype=np.float64),
            "h1_allow_long": df["h1_allow_long"].to_numpy(dtype=bool),
        }
    return feats


def build_all_academic_features(universe: dict) -> dict:
    out = {
        "4H": build_features_for_timeframe_v2(universe["4H"], "4H"),
        "1H": build_features_for_timeframe_v2(universe["1H"], "1H"),
    }
    if universe.get("15m"):
        out["15m"] = build_features_15m_v2(universe["15m"])
    return out


# ==============================================================================
# 3. Rolling Econometric Factor Weight Estimation (Per-Fold Strictly Causal)
# ==============================================================================
def estimate_d3_rolling_weights_and_mz(
    feats_4h: dict,
    weight_scheme: str,
    train_start_td: Optional[str] = None,
    train_end_td: Optional[str] = None,
    ridge_alpha: float = 0.25,
) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
    """
    Compute 24-bar D3 residual Z-score under one of:
      - "prior": predefined macro/sector prior weights
      - "equal": parameter-free 1/3 equal sector weights
      - "rolling_ols": IS OLS of d_y on leave-self-out sector factor returns
      - "rolling_ridge": IS L2 Ridge on standardized leave-self-out factor returns
      - "rolling_pca": IS 2-PC Principal Component Regression across 8 peer returns
    """
    if weight_scheme == "prior":
        return {p: feats_4h[p]["mz24_prior"] for p in TRADABLE_UNIVERSE}, {}
    if weight_scheme == "equal":
        return {p: feats_4h[p]["mz24_equal"] for p in TRADABLE_UNIVERSE}, {}

    if train_start_td is None or train_end_td is None:
        raise ValueError(f"{weight_scheme} requires explicit [train_start_td, train_end_td]")

    mz_map: Dict[str, np.ndarray] = {}
    weight_info: Dict[str, dict] = {}

    for p in TRADABLE_UNIVERSE:
        f = feats_4h[p]
        td = f["trading_date"]
        tr_mask = (td >= train_start_td) & (td <= train_end_td)

        y_dlr = f["y_dlr"]
        y_log = f["y_log"]

        if weight_scheme in ("rolling_ols", "rolling_ridge"):
            X_d = f["ex_d_factors"]
            X_l = f["ex_l_factors"]
            ok = tr_mask & np.isfinite(y_dlr) & np.all(np.isfinite(X_d), axis=1)
            if int(np.sum(ok)) < 30:
                beta = np.full(X_d.shape[1], 1.0 / X_d.shape[1], dtype=np.float64)
            else:
                yt = y_dlr[ok] - np.mean(y_dlr[ok])
                Xt = X_d[ok] - np.mean(X_d[ok], axis=0, keepdims=True)
                if weight_scheme == "rolling_ols":
                    beta, _, _, _ = np.linalg.lstsq(Xt, yt, rcond=None)
                else:
                    sd_x = np.maximum(np.std(Xt, axis=0), 1e-8)
                    Xs = Xt / sd_x[None, :]
                    lam = ridge_alpha * float(len(yt))
                    b_s = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ yt)
                    beta = b_s / sd_x
            ref_b = X_l @ beta
            weight_info[p] = {"scheme": weight_scheme, "weights": [round(float(x), 4) for x in beta]}

        elif weight_scheme == "rolling_pca":
            Xp_d = f["ex_peer_dlr"]
            Xp_l = f["ex_peer_lvl"]
            # Require at least all 8 peers listed & finite on training rows (SA starts 2019-12-06)
            ok = tr_mask & np.isfinite(y_dlr) & np.all(np.isfinite(Xp_d), axis=1)
            n_ok = int(np.sum(ok))
            if n_ok < 60:
                # Fallback to non-SA rows if a fold window precedes SA sufficiency
                Xp_fill = np.nan_to_num(Xp_d, nan=0.0)
                ok2 = tr_mask & np.isfinite(y_dlr)
                Xt = Xp_fill[ok2] - np.mean(Xp_fill[ok2], axis=0, keepdims=True)
                yt = y_dlr[ok2] - np.mean(y_dlr[ok2])
            else:
                Xt = Xp_d[ok] - np.mean(Xp_d[ok], axis=0, keepdims=True)
                yt = y_dlr[ok] - np.mean(y_dlr[ok])

            sd_x = np.maximum(np.std(Xt, axis=0), 1e-8)
            Xs = Xt / sd_x[None, :]
            corr = (Xs.T @ Xs) / max(len(Xs) - 1, 1)
            evals, evecs = np.linalg.eigh(corr)
            top_idx = np.argsort(evals)[::-1][:2]
            V2 = evecs[:, top_idx]
            F2 = Xs @ V2
            lam_p = 0.05 * float(len(yt))
            gamma = np.linalg.solve(F2.T @ F2 + lam_p * np.eye(2), F2.T @ yt)
            w_raw = (V2 @ gamma) / sd_x
            ref_b = Xp_l @ w_raw
            weight_info[p] = {"scheme": "rolling_pca", "weights": [round(float(x), 4) for x in w_raw]}
        else:
            raise ValueError(f"Unknown weight_scheme: {weight_scheme}")

        s_resid = pd.Series(y_log - ref_b)
        mz_map[p] = ((s_resid - s_resid.rolling(24, min_periods=24).mean()) / (s_resid.rolling(24, min_periods=24).std() + 1e-9)).to_numpy()

    return mz_map, weight_info


# ==============================================================================
# 4. Generalized D3 Signal Generator (Modes + Weights + Module Ablations)
# ==============================================================================
def gen_d3_signals_academic(
    feats_4h: dict,
    params: dict,
    mode: str = "full",
    weight_scheme: str = "prior",
    mz_override: Optional[Dict[str, np.ndarray]] = None,
    use_sync_gate: bool = True,
    use_cross_basket: bool = True,
    holiday_mode: str = "objective",
    use_vol_gate: bool = True,
    use_oi_gate: bool = True,
) -> Dict[str, dict]:
    """
    Generate D3 signals under arbitrary mode, weighting scheme, and module ablations.
    - `mode`: "full" | "diff_only" | "res_only"
    - `holiday_mode`: "objective" | "legacy_hardcoded" | "none"
    """
    sync_th = float(params["sync_th"])
    z_th = float(params["z_th"])
    tp_yz = float(params["tp_yz"])

    use_seas = weight_scheme == "prior"
    sigs: Dict[str, dict] = {}

    for p in TRADABLE_UNIVERSE:
        f = feats_4h[p]
        n = f["n"]
        ac, ao = f["ac"], f["ao"]
        yz_adj, yz_raw = f["yz_adj"], f["yz_raw"]
        sync = f["sync_ratio"]
        pc1 = f["pc1_imp5"]
        ws = f["w_seas"] if use_seas else np.ones(n, dtype=np.float64)

        if not use_cross_basket:
            mz = f["mz24_own"]
        elif mz_override is not None and p in mz_override:
            mz = mz_override[p]
        else:
            mz = f["mz24_prior"] if weight_scheme == "prior" else f["mz24_equal"]

        # Calendar / Holiday & OI Gates
        if holiday_mode == "objective":
            pre_hol_blk = f["obj_pre_block"]
            hol_exit = f["obj_force_exit"]
            use_backstop = True
        elif holiday_mode == "legacy_hardcoded":
            pre_hol_blk = f["leg_pre_block"]
            hol_exit = f["leg_force_exit"]
            use_backstop = False
        elif holiday_mode == "none":
            pre_hol_blk = np.zeros(n, dtype=bool)
            hol_exit = np.zeros(n, dtype=bool)
            use_backstop = False
        else:
            raise ValueError(f"Unknown holiday_mode: {holiday_mode}")

        oi_ok = f["oi_ok"] if use_oi_gate else np.ones(n, dtype=bool)
        vol_ok = (f["yz_rmb"] >= 3.6 * f["rt_fric_2t"]) if use_vol_gate else np.ones(n, dtype=bool)
        gate = vol_ok & (~pre_hol_blk) & oi_ok & np.isfinite(mz) & np.isfinite(yz_raw) & (yz_raw > 0)

        # Regime Differentiation (Mean Reversion) Branch
        if mode in ("full", "diff_only"):
            diff_mode = (sync < sync_th) if (use_sync_gate and use_cross_basket) else np.ones(n, dtype=bool)
            mr_l = gate & diff_mode & (mz <= -z_th) & (ac > ao) & (f["clv"] >= 0.52)
            mr_s = gate & diff_mode & (mz >= z_th) & (ac < ao) & (f["clv"] <= 0.48)
        else:
            diff_mode = np.zeros(n, dtype=bool)
            mr_l = np.zeros(n, dtype=bool)
            mr_s = np.zeros(n, dtype=bool)

        # Macro Resonance Momentum Branch
        if mode in ("full", "res_only") and use_cross_basket:
            res_mode = (sync >= sync_th) if use_sync_gate else np.ones(n, dtype=bool)
            res_l = gate & res_mode & (pc1 >= 0.85) & (f["pc1_load"] >= 0.12) & (f["rel_vol"] >= 1.35) & ((ac - ao) >= 0.80 * yz_adj) & (f["clv"] >= 0.65)
            res_s = gate & res_mode & (pc1 <= -0.85) & (f["pc1_load"] >= 0.12) & (f["rel_vol"] >= 1.35) & ((ao - ac) >= 0.80 * yz_adj) & (f["clv"] <= 0.35)
        else:
            res_l = np.zeros(n, dtype=bool)
            res_s = np.zeros(n, dtype=bool)

        ent = np.zeros(n, dtype=np.int8)
        ent[mr_l | res_l] = 1
        ent[mr_s | res_s] = -1

        score = np.where(
            res_l | res_s,
            np.abs(pc1) * sync * 2.0 * ws,
            np.where(mr_l | mr_s, np.abs(np.nan_to_num(mz)) * ws, 0.0),
        )

        ex = np.zeros(n, dtype=np.int8)
        if mode in ("full", "diff_only"):
            ex[diff_mode & (mz >= 0.65)] = 1
            ex[diff_mode & (mz <= -0.65)] = -1
        ex[hol_exit] = 2

        tp_d = np.where(mr_l | mr_s, yz_raw * tp_yz, 0.0)
        tr_d = np.where(res_l | res_s, yz_raw * 4.5, 0.0)

        sigs[p] = {
            "entry_dir": ent,
            "entry_score": score,
            "exit_sig": ex,
            "sl_dist": yz_raw * 2.8,
            "tp_dist": tp_d,
            "trail_dist": tr_d,
            "trail_activate_dist": tr_d * 1.30,
            "max_hold": 20,
            "use_holiday_backstop": use_backstop,
        }
    return sigs


# ==============================================================================
# 5. Competing Models & Academic Benchmarks
# ==============================================================================
def gen_bm_s7_signals(feats_1h: dict) -> Dict[str, dict]:
    sigs = {}
    for p in TRADABLE_UNIVERSE:
        f = feats_1h[p]
        n = f["n"]
        ent = np.zeros(n, dtype=np.int8)
        ex = np.zeros(n, dtype=np.int8)
        score = np.zeros(n, dtype=np.float64)
        sl_d = np.zeros(n, dtype=np.float64)
        tp_d = np.zeros(n, dtype=np.float64)
        if p == "MA":
            pz = f["pz_28"]
            gate = f["atr14_rmb"] >= (6.0 * 26.0)
            valid = gate & np.isfinite(pz) & np.isfinite(f["atr14_raw"])
            ent[valid & (pz <= -2.3) & (f["ac"] > f["ao"])] = 1
            ent[valid & (pz >= 2.3) & (f["ac"] < f["ao"])] = -1
            score = np.abs(np.nan_to_num(pz, nan=0.0))
            vz = np.isfinite(pz)
            ex[vz & (pz >= 0.75)] = 1
            ex[vz & (pz <= -0.75)] = -1
            sl_d = np.where(np.isfinite(f["atr14_raw"]), f["atr14_raw"] * 1.9, 0.0)
            tp_d = np.where(np.isfinite(f["atr14_raw"]), f["atr14_raw"] * 4.3, 0.0)
        sigs[p] = {
            "entry_dir": ent, "entry_score": score, "exit_sig": ex,
            "sl_dist": sl_d, "tp_dist": tp_d, "max_hold": 48,
        }
    return sigs


def gen_d1_kalman_ou_signals(feats_1h: dict, params: dict) -> Dict[str, dict]:
    w = int(params["w"])
    z_th = float(params["z_th"])
    tau_max = float(params["tau_max"])
    tp_yz = float(params["tp_yz"])
    sigs = {}
    for p in TRADABLE_UNIVERSE:
        f = feats_1h[p]
        n = f["n"]
        zs = f["zs_by_w"][w]
        tau = f["tau_ou"]
        gate = (f["yz_rmb"] >= 3.8 * f["rt_fric_2t"]) & (tau >= 3.0) & (tau <= tau_max) & np.isfinite(zs) & np.isfinite(f["yz_raw"])
        ent = np.zeros(n, dtype=np.int8)
        ent[gate & (zs <= -z_th) & (f["ac"] > f["ao"])] = 1
        ent[gate & (zs >= z_th) & (f["ac"] < f["ao"])] = -1
        tau_safe = np.where(np.isfinite(tau), np.clip(tau, 3.0, tau_max), tau_max)
        score = np.where(ent != 0, np.abs(np.nan_to_num(zs)) / np.sqrt(tau_safe), 0.0)
        ex = np.zeros(n, dtype=np.int8)
        vz = np.isfinite(zs)
        ex[vz & (zs >= 0.65)] = 1
        ex[vz & (zs <= -0.65)] = -1
        mh_raw = np.ceil(2.5 * tau_safe).astype(np.int64)
        mh_arr = np.where(np.isfinite(tau), np.clip(mh_raw, 16, 48), 48)
        sigs[p] = {
            "entry_dir": ent, "entry_score": score, "exit_sig": ex,
            "sl_dist": f["yz_raw"] * 2.8, "tp_dist": f["yz_raw"] * tp_yz, "max_hold_arr": mh_arr,
        }
    return sigs


def gen_d2_nonlinear_regime_signals(feats_4h: dict, params: dict) -> Dict[str, dict]:
    ss_p = int(params["ss_p"])
    k_band = float(params["k_band"])
    h_z_th = float(params["h_z_th"])
    m_trail = float(params["m_trail"])
    sigs = {}
    for p in TRADABLE_UNIVERSE:
        f = feats_4h[p]
        n = f["n"]
        ac, ao = f["ac"], f["ao"]
        yz_adj, yz_raw = f["yz_adj"], f["yz_raw"]
        H_z = f["hurst_z"]
        pe = f["pe_val"]
        ss = f["ss_by_p"][ss_p]
        up = ss + k_band * yz_adj
        dn = ss - k_band * yz_adj
        pc = np.roll(ac, 1); pc[0] = ac[0]
        pup = np.roll(up, 1); pup[0] = up[0]
        pdn = np.roll(dn, 1); pdn[0] = dn[0]
        ss_lag3 = np.roll(ss, 3); ss_lag3[:3] = ss[:3]
        gate = (f["yz_rmb"] >= 4.0 * f["rt_fric_2t"]) & (H_z >= h_z_th) & (pe <= 0.93)
        ent = np.zeros(n, dtype=np.int8)
        ent[gate & (ac > up) & (pc <= pup) & (ss > ss_lag3) & (ac > ao) & (f["clv"] >= 0.58)] = 1
        ent[gate & (ac < dn) & (pc >= pdn) & (ss < ss_lag3) & (ac < ao) & (f["clv"] <= 0.42)] = -1
        score = np.where(ent != 0, np.abs(ac - ss) / np.maximum(yz_adj, 1e-9) * (1.05 - pe), 0.0)
        ex = np.zeros(n, dtype=np.int8)
        ex[ac < ss - 0.5 * yz_adj] = 1
        ex[ac > ss + 0.5 * yz_adj] = -1
        tr_d = yz_raw * m_trail
        sigs[p] = {
            "entry_dir": ent, "entry_score": score, "exit_sig": ex,
            "sl_dist": yz_raw * 2.9, "tp_dist": np.zeros(n, dtype=np.float64),
            "trail_dist": tr_d, "trail_activate_dist": tr_d * 1.30, "max_hold": 28,
        }
    return sigs


def gen_d4_micro_tail_signals(feats_4h: dict, params: dict) -> Dict[str, dict]:
    L = int(params["L"])
    flow_th = float(params["flow_th"])
    m_trail = float(params["m_trail"])
    sigs = {}
    for p in TRADABLE_UNIVERSE:
        f = feats_4h[p]
        n = f["n"]
        ac, ao = f["ac"], f["ao"]
        yz_raw = f["yz_raw"]
        sf = f["sf_by_win"][L]
        sk = f["vw_skew_by_win"][L]
        ami = f["amihud_ratio"]
        rv = f["rel_vol"]
        clv = f["clv"]
        gate = (f["yz_rmb"] >= 3.8 * f["rt_fric_2t"]) & (ami <= 2.2) & (rv >= 1.25)
        ent = np.zeros(n, dtype=np.int8)
        ent[gate & (sf >= flow_th) & (sk >= 0.15) & (ac > ao) & (clv >= 0.65)] = 1
        ent[gate & (sf <= -flow_th) & (sk <= -0.15) & (ac < ao) & (clv <= 0.35)] = -1
        score = np.where(ent != 0, np.abs(sf) / np.maximum(ami, 0.4), 0.0)
        tr_d = yz_raw * m_trail
        sigs[p] = {
            "entry_dir": ent, "entry_score": score, "exit_sig": np.zeros(n, dtype=np.int8),
            "sl_dist": yz_raw * 3.0, "tp_dist": np.zeros(n, dtype=np.float64),
            "trail_dist": tr_d, "trail_activate_dist": tr_d * 1.30, "max_hold": 22,
        }
    return sigs


# ==============================================================================
# 6. D5 Purged Triple-Barrier L2 Logistic + Ridge Meta-Labeling
# ==============================================================================
def _build_d5_raw_feature_matrix(f: dict) -> np.ndarray:
    return np.column_stack(
        [
            f["mom8"],
            f["sf_by_win"][10],
            -np.clip(np.nan_to_num(f["mz24_prior"], nan=0.0), -3.5, 3.5),
            f["sync_ratio"] * f["pc1_imp5"],
            f["hurst_z"],
            f["vw_skew_by_win"][10],
            -np.clip(np.nan_to_num(f["zs_by_w"][24], nan=0.0), -3.5, 3.5),
        ]
    )


def _compute_purged_triple_barrier_labels(
    df: pd.DataFrame,
    f: dict,
    prod: str,
    cand_dir: np.ndarray,
    train_start_idx: int,
    train_end_idx: int,
    sl_yz: float = 2.9,
    tp_yz: float = 5.6,
    max_hold: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    spec = CONTRACT_SPECS[prod]
    mult = float(spec["mult"])
    tick = float(spec["tick"])
    slip_pts = 2.0 * tick

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    ep = df["contract_epoch"].to_numpy(dtype=np.int64)
    will_roll = f["will_roll"]
    yz_raw = f["yz_raw"]

    safe_end = train_end_idx - max_hold - 1
    cand_idxs, y_r = [], []
    for t in range(max(train_start_idx, 40), safe_end + 1):
        d = int(cand_dir[t])
        if d == 0 or will_roll[t]:
            continue
        ent_i = t + 1
        if ep[ent_i] != ep[t] or h[ent_i] == l[ent_i]:
            continue
        raw_o = float(o[ent_i])
        en_exec = raw_o + d * slip_pts
        en_comm = calc_commission(prod, en_exec, 1)

        sl_d = float(yz_raw[t]) * sl_yz
        tp_d = float(yz_raw[t]) * tp_yz
        if sl_d <= tick:
            continue
        if d == 1:
            sl_px = float(np.floor((raw_o - sl_d) / tick) * tick)
            tp_px = float(np.ceil((raw_o + tp_d) / tick) * tick)
        else:
            sl_px = float(np.ceil((raw_o + sl_d) / tick) * tick)
            tp_px = float(np.floor((raw_o - tp_d) / tick) * tick)

        end_k = min(ent_i + max_hold - 1, train_end_idx)
        exit_raw = float(c[end_k])
        for k in range(ent_i, end_k + 1):
            if ep[k] != ep[ent_i]:
                exit_raw = float(c[k - 1])
                break
            oi, hi, li = float(o[k]), float(h[k]), float(l[k])
            if d == 1:
                if oi <= sl_px: exit_raw = oi; break
                elif li <= sl_px and hi >= tp_px: exit_raw = sl_px; break
                elif li <= sl_px: exit_raw = sl_px; break
                elif oi >= tp_px: exit_raw = oi; break
                elif hi >= tp_px: exit_raw = tp_px; break
            else:
                if oi >= sl_px: exit_raw = oi; break
                elif hi >= sl_px and li <= tp_px: exit_raw = sl_px; break
                elif hi >= sl_px: exit_raw = sl_px; break
                elif oi <= tp_px: exit_raw = oi; break
                elif li <= tp_px: exit_raw = tp_px; break
            if will_roll[k] or k == end_k:
                exit_raw = float(c[k])
                break

        ex_exec = exit_raw - d * slip_pts
        ex_comm = calc_commission(prod, ex_exec, 1)
        net_rmb = (ex_exec - en_exec) * d * mult - en_comm - ex_comm
        risk_rmb = max(sl_d * mult, 100.0)
        cand_idxs.append(t)
        y_r.append(np.clip(net_rmb / risk_rmb, -2.5, 4.0))

    yr_arr = np.array(y_r, dtype=np.float64)
    return np.array(cand_idxs, dtype=np.int64), yr_arr, (yr_arr > 0.0).astype(np.float64)


def _fit_l2_logistic(X: np.ndarray, y: np.ndarray, l2_reg: float) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    w0 = np.zeros(d + 1, dtype=np.float64)
    if n < 10 or y.mean() <= 0.02 or y.mean() >= 0.98:
        b0 = float(math.log(np.clip(y.mean(), 0.05, 0.95) / (1.0 - np.clip(y.mean(), 0.05, 0.95)))) if n > 0 else 0.0
        return np.zeros(d, dtype=np.float64), b0

    def loss_grad(params):
        w, b = params[:-1], params[-1]
        logits = np.clip(X @ w + b, -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        eps = 1e-12
        nll = -np.mean(y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps))
        reg = 0.5 * (l2_reg / n) * float(np.dot(w, w))
        diff = (probs - y) / n
        return float(nll + reg), np.append(X.T @ diff + (l2_reg / n) * w, float(np.sum(diff)))

    res = minimize(loss_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 120})
    return res.x[:-1], float(res.x[-1])


def _fit_l2_ridge(X: np.ndarray, y_r: np.ndarray, l2_reg: float) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    if n < 10:
        return np.zeros(d, dtype=np.float64), 0.0
    mu_y = float(np.mean(y_r))
    w = np.linalg.solve(X.T @ X + l2_reg * np.eye(d), X.T @ (y_r - mu_y))
    return w, mu_y


def fit_and_predict_d5_fold(
    universe_4h: Dict[str, pd.DataFrame],
    feats_4h: dict,
    train_start_td: str,
    train_end_td: str,
    params: dict,
) -> Dict[str, dict]:
    l2_reg = float(params["l2_reg"])
    q_cut = float(params["q_cut"])
    m_trail = float(params["m_trail"])
    sl_yz, tp_yz, max_hold = 2.9, 5.6, 20

    td_arr = feats_4h["MA"]["trading_date"]
    tr_idxs = np.flatnonzero((td_arr >= train_start_td) & (td_arr <= train_end_td))
    tr_s, tr_e = int(tr_idxs[0]), int(tr_idxs[-1])

    X_list, yr_list, yb_list = [], [], []
    cand_dir_map, X_ori_map = {}, {}

    for p in TRADABLE_UNIVERSE:
        f = feats_4h[p]
        n = f["n"]
        gate = (f["yz_rmb"] >= 3.6 * f["rt_fric_2t"]) & (~f["obj_pre_block"]) & f["oi_ok"]
        sf = f["sf_by_win"][10]
        mz = np.nan_to_num(f["mz24_prior"], nan=0.0)
        cdir = np.zeros(n, dtype=np.int8)
        c_long = gate & (((sf >= 1.55) & (f["ac"] > f["ao"]) & (f["clv"] >= 0.60)) | ((mz <= -1.95) & (f["ac"] > f["ao"]) & (f["clv"] >= 0.52)))
        c_short = gate & (((sf <= -1.55) & (f["ac"] < f["ao"]) & (f["clv"] <= 0.40)) | ((mz >= 1.95) & (f["ac"] < f["ao"]) & (f["clv"] <= 0.48)))
        cdir[c_long] = 1
        cdir[c_short] = -1
        cand_dir_map[p] = cdir

        X_raw = _build_d5_raw_feature_matrix(f)
        X_ori = X_raw.copy()
        for col_j in (0, 1, 2, 3, 5, 6):
            X_ori[:, col_j] = X_raw[:, col_j] * cdir.astype(np.float64)
        X_ori_map[p] = X_ori

        c_idx, yr, yb = _compute_purged_triple_barrier_labels(
            universe_4h[p], f, p, cdir, tr_s, tr_e, sl_yz=sl_yz, tp_yz=tp_yz, max_hold=max_hold
        )
        if len(c_idx) > 0:
            X_list.append(X_ori[c_idx])
            yr_list.append(yr)
            yb_list.append(yb)

    X_tr = np.vstack(X_list)
    yr_tr = np.concatenate(yr_list)
    yb_tr = np.concatenate(yb_list)

    mu_tr = np.mean(X_tr, axis=0)
    sd_tr = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Xs_tr = np.clip((X_tr - mu_tr) / sd_tr, -3.5, 3.5)

    w_log, b_log = _fit_l2_logistic(Xs_tr, yb_tr, l2_reg)
    w_rdg, b_rdg = _fit_l2_ridge(Xs_tr, yr_tr, l2_reg)
    probs_tr = 1.0 / (1.0 + np.exp(-np.clip(Xs_tr @ w_log + b_log, -20.0, 20.0)))
    p_cut = float(np.quantile(probs_tr, q_cut))

    sigs: Dict[str, dict] = {}
    for p in TRADABLE_UNIVERSE:
        f = feats_4h[p]
        n = f["n"]
        cdir = cand_dir_map[p]
        Xs_all = np.clip((X_ori_map[p] - mu_tr) / sd_tr, -3.5, 3.5)
        probs = 1.0 / (1.0 + np.exp(-np.clip(Xs_all @ w_log + b_log, -20.0, 20.0)))
        exp_r = Xs_all @ w_rdg + b_rdg

        take = (cdir != 0) & (probs >= p_cut) & (exp_r > -0.02)
        ent = np.where(take, cdir, 0).astype(np.int8)
        score = np.where(take, np.maximum(exp_r + 0.1, 0.05) * probs, 0.0)
        ex = np.zeros(n, dtype=np.int8)
        ex[f["obj_force_exit"]] = 2
        tr_d = f["yz_raw"] * m_trail
        sigs[p] = {
            "entry_dir": ent,
            "entry_score": score,
            "exit_sig": ex,
            "sl_dist": f["yz_raw"] * sl_yz,
            "tp_dist": f["yz_raw"] * tp_yz,
            "trail_dist": tr_d,
            "trail_activate_dist": tr_d * 1.30,
            "max_hold": max_hold,
            "use_holiday_backstop": True,
            "meta_model_info": {
                "n_purged_train": int(len(X_tr)),
                "pos_rate_train": round(float(yb_tr.mean()), 4),
                "p_cut": round(p_cut, 4),
            },
        }
    return sigs


# ==============================================================================
# 7. Passive & Naive Academic Benchmarks + High-Frequency 15m Control
# ==============================================================================
def gen_bm_buyhold_signals(feats_4h: dict) -> Dict[str, dict]:
    sigs = {}
    for p in TRADABLE_UNIVERSE:
        n = feats_4h[p]["n"]
        sigs[p] = {
            "entry_dir": np.ones(n, dtype=np.int8),
            "entry_score": np.ones(n, dtype=np.float64),
            "exit_sig": np.zeros(n, dtype=np.int8),
            "sl_dist": np.zeros(n, dtype=np.float64),
            "tp_dist": np.zeros(n, dtype=np.float64),
            "max_hold": 0,
        }
    return sigs


def _monthly_target_to_signals(target_dir: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = len(target_dir)
    ent = target_dir.astype(np.int8)
    ex = np.zeros(n, dtype=np.int8)
    for i in range(1, n):
        if target_dir[i] != target_dir[i - 1] and target_dir[i - 1] != 0:
            ex[i] = 2
    return ent, ex


def gen_bm_tsmom_12m_signals(feats_4h: dict) -> Dict[str, dict]:
    """Moskowitz et al. (2012) monthly-rebalanced 12-month time-series momentum."""
    sigs = {}
    for p in TRADABLE_UNIVERSE:
        f = feats_4h[p]
        n = f["n"]
        td = f["trading_date"]
        ret12 = f["ret12m_d1"]
        target = np.zeros(n, dtype=np.int8)
        cur_d = 0
        for i in range(n):
            if i == 0:
                if np.isfinite(ret12[i]):
                    cur_d = 1 if ret12[i] >= 0.0 else -1
            else:
                # Rebalance strictly on first bar of each calendar month using D-1 trailing 12M return
                if td[i][:7] != td[i - 1][:7] and np.isfinite(ret12[i]):
                    cur_d = 1 if ret12[i] >= 0.0 else -1
            target[i] = cur_d
        ent, ex = _monthly_target_to_signals(target)
        sigs[p] = {
            "entry_dir": ent,
            "entry_score": np.abs(ent).astype(np.float64),
            "exit_sig": ex,
            "sl_dist": np.zeros(n, dtype=np.float64),
            "tp_dist": np.zeros(n, dtype=np.float64),
            "max_hold": 0,
        }
    return sigs


def gen_bm_xsmom_3m_signals(feats_4h: dict) -> Dict[str, dict]:
    """Monthly-rebalanced cross-sectional momentum (long top 2, short bottom 2 by 60d D-1 return)."""
    ref_td = feats_4h["MA"]["trading_date"]
    n = len(ref_td)
    target_map = {p: np.zeros(n, dtype=np.int8) for p in TRADABLE_UNIVERSE}
    cur_map = {p: 0 for p in TRADABLE_UNIVERSE}

    for i in range(n):
        rebal = (i == 0) or (ref_td[i][:7] != ref_td[i - 1][:7])
        if rebal:
            vals = [(p, feats_4h[p]["ret3m_d1"][i]) for p in TRADABLE_UNIVERSE]
            if all(np.isfinite(v) for _, v in vals):
                vals.sort(key=lambda x: x[1])
                cur_map[vals[0][0]] = -1
                cur_map[vals[1][0]] = -1
                cur_map[vals[2][0]] = 1
                cur_map[vals[3][0]] = 1
        for p in TRADABLE_UNIVERSE:
            target_map[p][i] = cur_map[p]

    sigs = {}
    for p in TRADABLE_UNIVERSE:
        ent, ex = _monthly_target_to_signals(target_map[p])
        sigs[p] = {
            "entry_dir": ent,
            "entry_score": np.abs(ent).astype(np.float64),
            "exit_sig": ex,
            "sl_dist": np.zeros(n, dtype=np.float64),
            "tp_dist": np.zeros(n, dtype=np.float64),
            "max_hold": 0,
        }
    return sigs


def gen_bm_naive_boll_signals(feats_4h: dict) -> Dict[str, dict]:
    """Unfiltered single-commodity 24-bar Bollinger +/-2.0 sigma mean-reversion benchmark."""
    sigs = {}
    for p in TRADABLE_UNIVERSE:
        f = feats_4h[p]
        n = f["n"]
        ac, ao = f["ac"], f["ao"]
        ma = f["boll_ma24"]
        sd = f["boll_sd24"]
        ok = np.isfinite(ma) & np.isfinite(sd) & (sd > 1e-9) & np.isfinite(f["yz_raw"])
        up = ma + 2.0 * sd
        dn = ma - 2.0 * sd
        ent = np.zeros(n, dtype=np.int8)
        ent[ok & (ac < dn) & (ac > ao)] = 1
        ent[ok & (ac > up) & (ac < ao)] = -1
        ex = np.zeros(n, dtype=np.int8)
        ex[ok & (ac >= ma + 0.5 * sd)] = 1
        ex[ok & (ac <= ma - 0.5 * sd)] = -1
        score = np.where(ent != 0, np.abs(ac - ma) / np.maximum(sd, 1e-9), 0.0)
        sigs[p] = {
            "entry_dir": ent,
            "entry_score": score,
            "exit_sig": ex,
            "sl_dist": f["yz_raw"] * 2.8,
            "tp_dist": np.zeros(n, dtype=np.float64),
            "max_hold": 20,
        }
    return sigs


def gen_bm_naive_trend_signals(feats_4h: dict) -> Dict[str, dict]:
    """Unfiltered 24-bar Donchian breakout trend-following benchmark."""
    sigs = {}
    for p in TRADABLE_UNIVERSE:
        f = feats_4h[p]
        n = f["n"]
        ac, ao = f["ac"], f["ao"]
        hi24, lo24 = f["donch_hi24"], f["donch_lo24"]
        ok = np.isfinite(hi24) & np.isfinite(lo24) & np.isfinite(f["yz_raw"])
        ent = np.zeros(n, dtype=np.int8)
        ent[ok & (ac > hi24) & (ac > ao)] = 1
        ent[ok & (ac < lo24) & (ac < ao)] = -1
        score = np.where(ent != 0, np.abs(ac - np.where(ent == 1, hi24, lo24)) / np.maximum(f["yz_adj"], 1e-9), 0.0)
        tr_d = f["yz_raw"] * 4.5
        sigs[p] = {
            "entry_dir": ent,
            "entry_score": score,
            "exit_sig": np.zeros(n, dtype=np.int8),
            "sl_dist": f["yz_raw"] * 2.8,
            "tp_dist": np.zeros(n, dtype=np.float64),
            "trail_dist": tr_d,
            "trail_activate_dist": tr_d * 1.30,
            "max_hold": 28,
        }
    return sigs


def gen_hf_boll_rsi_15m_signals(feats_15m: dict) -> Dict[str, dict]:
    """V12.2 15m Bollinger+RSI+D-1 SC/1H Regime control ported onto unified t->t+1 academic engine."""
    sigs = {}
    for p in TRADABLE_UNIVERSE:
        f = feats_15m[p]
        n = f["n"]
        ac = f["ac"]
        rsi = f["rsi"]
        rsi_buy = 42.0
        gate = (
            f["warmed"]
            & (~f["cross_break_after"])
            & np.isfinite(f["boll_dn"])
            & np.isfinite(rsi)
            & f["sc_bull_ma5"]
            & (~(f["d1_bear_ma20"] & (~f["sc_bull_ma20"])))
            & (f["d1_hv20"] >= 0.08)
            & (f["d1_hv20"] <= 0.55)
            & (f["d1_hv_ratio"] <= 1.35)
            & f["h1_allow_long"]
        )
        ent = np.zeros(n, dtype=np.int8)
        ent[gate & (ac < f["boll_dn"]) & (rsi < rsi_buy)] = 1
        ex = np.zeros(n, dtype=np.int8)
        ex[(rsi > 68.0) | (ac >= f["boll_up"])] = 1
        sl_pts = 500.0 / f["mult"]  # Exact V12.2 -500 RMB stop-loss threshold in raw price points
        sigs[p] = {
            "entry_dir": ent,
            "entry_score": np.where(ent == 1, rsi_buy - np.nan_to_num(rsi), 0.0),
            "exit_sig": ex,
            "sl_dist": np.full(n, sl_pts, dtype=np.float64),
            "tp_dist": np.zeros(n, dtype=np.float64),
            "max_hold": 192,
        }
    return sigs


# ==============================================================================
# 8. Prespecified Candidate Grids & Dispatch
# ==============================================================================
STRATEGY_TF = {
    "D3_Full": "4H",
    "D3_DiffOnly": "4H",
    "D3_ResOnly": "4H",
    "BM_BuyHold_EW": "4H",
    "BM_TSMOM_12M": "4H",
    "BM_XSMOM_3M": "4H",
    "BM_Naive_Boll_4H": "4H",
    "BM_Naive_Trend_4H": "4H",
    "BM_S7_MA_1H": "1H",
    "D1_Kalman_OU": "1H",
    "D2_Nonlinear_Regime": "4H",
    "D4_Micro_Tail_Flow": "4H",
    "D5_Rolling_ML_Meta": "4H",
    "HF_BollRSI_15m": "15m",
}

CANDIDATE_GRIDS = {
    "D1_Kalman_OU": [
        {"w": w, "z_th": z, "tau_max": tm, "tp_yz": tp}
        for w in (28, 36)
        for z in (2.0, 2.2)
        for tm in (24.0, 32.0)
        for tp in (5.8, 6.6)
    ],
    "D2_Nonlinear_Regime": [
        {"ss_p": sp, "k_band": kb, "h_z_th": hz, "m_trail": mt}
        for sp in (26, 34)
        for kb in (2.0, 2.3)
        for hz in (-0.15, 0.05)
        for mt in (4.2, 4.8)
    ],
    "D3_Macro_Policy_PCA": [
        {"sync_th": sy, "z_th": z, "tp_yz": tp}
        for sy in (0.42, 0.46)
        for z in (1.9, 2.15)
        for tp in (5.4, 6.2)
    ],
    "D4_Micro_Tail_Flow": [
        {"L": l, "flow_th": fl, "m_trail": mt}
        for l in (8, 12)
        for fl in (1.6, 1.9, 2.2)
        for mt in (4.4, 5.2)
    ],
    "D5_Rolling_ML_Meta": [
        {"l2_reg": l2, "q_cut": qc, "m_trail": mt}
        for l2 in (6.0, 18.0)
        for qc in (0.45, 0.60)
        for mt in (4.4, 5.2)
    ],
}
