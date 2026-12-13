"""
paper_research/src/trial_audit.py
================================================================================
Reusable machinery for the full trial / model-search audit (Task 2):

  1. `stitch_config`      -- evaluate one frozen signal set across the twelve
                             semi-annual OOS folds and stitch a single continuous
                             out-of-sample daily return series (strictly causal
                             volatility targeting warm-started from Fold-1 IS).
  2. `config_metrics`     -- trades, annualised return, Sharpe, max drawdown,
                             skewness, raw kurtosis, Newey--West t/p, Calmar,
                             profit factor, per-fold and per-year breakdowns.
  3. `effective_trials`   -- effective number of independent trials from the
                             correlation structure of the candidate return
                             matrix (eigenvalue participation ratio and
                             correlation-distance clustering).
  4. `gen_zero_tuning_*`  -- the pre-registered, zero-tuning benchmark rules
                             (equal-weight three-sector basket, trailing 24-month
                             strictly in-sample empirical quantiles, fixed
                             standard take-profit / stop-loss).
  5. `fold_quantile_thresholds_equal` -- strictly causal per-fold quantiles of
                             the EQUAL-WEIGHT basket |mz| and of Sync.

Nothing here modifies files outside `paper_research/`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from paper_research.src.academic_engine import (
    ANN_TRADING_DAYS,
    CONTRACT_SPECS,
    TRADABLE_UNIVERSE,
    evaluate_excess_return_portfolio,
)
from paper_research.src.stat_tests import newey_west_t_test
from paper_research.src.walk_forward_academic import (
    FOLDS_12,
    INIT_TRAIN_START_TD,
    _shift_train_start,
    stitch_oos_excess_runs,
)


# ==============================================================================
# 1. One frozen configuration -> stitched 12-fold OOS result
# ==============================================================================
def fold_one_is_window(window_mode: str = "expanding") -> Tuple[str, str]:
    """Training window used for the Fold-1 in-sample volatility warm-up."""
    tr_e = FOLDS_12[0][3]
    tr_s = INIT_TRAIN_START_TD if window_mode == "expanding" else _shift_train_start(tr_e, 24)
    return tr_s, tr_e


def stitch_config(
    sigs: Dict[str, dict],
    bars: Dict[str, pd.DataFrame],
    label: str,
    window_mode: str = "expanding",
    slippage_ticks: float = 2.0,
    comm_mult: float = 1.0,
    delay_bars: int = 0,
    products: Sequence[str] = TRADABLE_UNIVERSE,
    continuous_roll: bool = False,
    folds: Sequence[tuple] = FOLDS_12,
) -> dict:
    """
    Evaluate a frozen signal dictionary over the twelve OOS folds and stitch the
    result exactly as the paper does (Fold-1 IS warm-up prepended before causal
    volatility targeting, so no look-ahead enters the VT weights).
    """
    tr_s, tr_e = fold_one_is_window(window_mode)
    fold1_is = evaluate_excess_return_portfolio(
        bars, sigs, tr_s, tr_e,
        slippage_ticks=slippage_ticks, comm_mult=comm_mult, delay_bars=delay_bars,
        products=products, continuous_roll=continuous_roll,
    )
    fold_oos_runs = []
    for fname, oos_s, oos_e, _ in folds:
        r_oos = evaluate_excess_return_portfolio(
            bars, sigs, oos_s, oos_e,
            slippage_ticks=slippage_ticks, comm_mult=comm_mult, delay_bars=delay_bars,
            products=products, continuous_roll=continuous_roll,
        )
        fold_oos_runs.append({"fold": fname, "res": r_oos})
    st = stitch_oos_excess_runs(fold_oos_runs, fold1_is, label)
    return st


def _series_stats(r: np.ndarray) -> Dict[str, float]:
    r = np.asarray(r, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) < 5 or float(np.std(r, ddof=1)) < 1e-15:
        return {"skew": 0.0, "kurt_raw": 3.0, "ann_vol_pct": 0.0}
    return {
        "skew": float(stats.skew(r, bias=False)),
        "kurt_raw": float(stats.kurtosis(r, fisher=False, bias=False)),
        "ann_vol_pct": float(np.std(r, ddof=1) * math.sqrt(ANN_TRADING_DAYS) * 100.0),
    }


def config_metrics(stitched: dict, track: str = "ew") -> Dict[str, float]:
    """Headline metrics for one stitched configuration."""
    ew = stitched["ew_metrics"]
    vt = stitched["vt10_metrics"]
    s_ew = stitched["oos_ew_net"].to_numpy(dtype=np.float64)
    s_vt = stitched["oos_vt10_net"].to_numpy(dtype=np.float64)
    st_ew = _series_stats(s_ew)
    st_vt = _series_stats(s_vt)
    return {
        "trades": int(ew["trades"]),
        "win_rate_pct": float(ew["win_rate_pct"]),
        "profit_factor": float(ew["profit_factor"]),
        "ew_ann_ret_pct": float(ew["ann_ret_pct"]),
        "ew_sharpe": float(ew["sharpe"]),
        "ew_max_dd_pct": float(ew["max_dd_pct"]),
        "ew_skew": st_ew["skew"],
        "ew_kurt_raw": st_ew["kurt_raw"],
        "ew_ann_vol_pct": st_ew["ann_vol_pct"],
        "ew_nw_t": float(stitched["nw_ew"]["t_stat"]),
        "ew_nw_p": float(stitched["nw_ew"]["p_val"]),
        "vt_ann_ret_pct": float(vt["ann_ret_pct"]),
        "vt_sharpe": float(vt["sharpe"]),
        "vt_max_dd_pct": float(vt["max_dd_pct"]),
        "vt_skew": st_vt["skew"],
        "vt_kurt_raw": st_vt["kurt_raw"],
        "vt_nw_t": float(stitched["nw_vt10"]["t_stat"]),
        "vt_nw_p": float(stitched["nw_vt10"]["p_val"]),
        "n_days": int(len(s_ew)),
    }


def fold_and_year_breakdown(stitched: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per-fold and per-calendar-year trade counts and return statistics."""
    trades = stitched["trade_list"]
    ew = stitched["oos_ew_net"]
    fold_rows, year_rows = [], []
    for fname, oos_s, oos_e, _ in FOLDS_12:
        sub = ew[(ew.index >= oos_s) & (ew.index <= oos_e)]
        tr = [t for t in trades if oos_s <= str(t["entry_td"]) <= oos_e]
        m = _series_stats(sub.to_numpy(dtype=np.float64))
        fold_rows.append(
            {
                "fold": fname,
                "oos_start": oos_s,
                "oos_end": oos_e,
                "n_days": int(len(sub)),
                "trades": int(len(tr)),
                "ann_ret_pct": float(np.mean(sub) * ANN_TRADING_DAYS * 100.0) if len(sub) else 0.0,
                "sharpe": float(np.mean(sub) / np.std(sub, ddof=1) * math.sqrt(ANN_TRADING_DAYS))
                if len(sub) > 2 and np.std(sub, ddof=1) > 1e-15 else 0.0,
                "skew": m["skew"],
                "kurt_raw": m["kurt_raw"],
            }
        )
    years = sorted({str(d)[:4] for d in ew.index})
    for yr in years:
        sub = ew[[str(d)[:4] == yr for d in ew.index]]
        tr = [t for t in trades if str(t["entry_td"])[:4] == yr]
        fold_year = yr in ("2021", "2022")
        year_rows.append(
            {
                "year": yr,
                "n_days": int(len(sub)),
                "trades": int(len(tr)),
                "ann_ret_pct": float(np.mean(sub) * ANN_TRADING_DAYS * 100.0) if len(sub) else 0.0,
                "sharpe": float(np.mean(sub) / np.std(sub, ddof=1) * math.sqrt(ANN_TRADING_DAYS))
                if len(sub) > 2 and np.std(sub, ddof=1) > 1e-15 else 0.0,
                "is_full_year": not fold_year,
            }
        )
    return pd.DataFrame(fold_rows), pd.DataFrame(year_rows)


# ==============================================================================
# 2. Effective number of independent trials
# ==============================================================================
def effective_trials(series: Dict[str, pd.Series], rho_cuts: Sequence[float] = (0.7, 0.8, 0.9)) -> Dict[str, object]:
    """
    Effective number of independent trials implied by the cross-sectional
    correlation of candidate return series.

    * `n_eigen`  : participation ratio of the correlation eigenvalues,
                   (sum lambda)^2 / sum lambda^2 (Li & Ji 2005 style).
    * `n_cluster`: number of clusters from average-linkage clustering of the
                   correlation distance 1 - rho at each requested cut-off.
    * `n_hi_corr`: number of candidates whose correlation with the best candidate
                   exceeds 0.9 (a direct "how many copies of the winner" count).
    """
    keys = [k for k, s in series.items() if s is not None and len(s) > 30]
    mat = pd.DataFrame({k: series[k] for k in keys}).dropna(how="all").fillna(0.0)
    x = mat.to_numpy(dtype=np.float64)
    sd = x.std(axis=0, ddof=1)
    keep = sd > 1e-12
    x = x[:, keep]
    keys = [k for k, f in zip(keys, keep) if f]
    corr = np.corrcoef(x, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)

    n = corr.shape[0]
    evals = np.linalg.eigvalsh(corr)
    evals = np.clip(evals, 0.0, None)
    n_eigen = float((evals.sum() ** 2) / max(np.sum(evals ** 2), 1e-12))

    dist = 1.0 - corr
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(0.5 * (dist + dist.T), 0.0, 2.0)
    z = linkage(squareform(dist, checks=False), method="average")
    clusters = {}
    for cut in rho_cuts:
        labels = fcluster(z, t=1.0 - float(cut), criterion="distance")
        clusters[float(cut)] = int(len(np.unique(labels)))

    # correlation with the best (highest-Sharpe) candidate
    sr = x.mean(axis=0) / np.maximum(x.std(axis=0, ddof=1), 1e-12)
    best = int(np.argmax(sr))
    n_hi = int(np.sum(corr[best, :] > 0.9))
    return {
        "n_series": int(n),
        "n_eigen": n_eigen,
        "n_cluster": clusters,
        "n_hi_corr_90_with_best": n_hi,
        "corr_mean_offdiag": float((corr.sum() - n) / max(n * (n - 1), 1)),
        "corr_p50_offdiag": float(np.median(corr[np.triu_indices(n, 1)])) if n > 1 else 1.0,
        "sr_dispersion_daily": float(np.std(sr, ddof=1)) if n > 1 else 0.0,
    }


# ==============================================================================
# 3. Pre-registered zero-tuning benchmark
# ==============================================================================
def fold_quantile_thresholds_equal(
    feats_4h: dict,
    tr_s: str,
    tr_e: str,
    q_z: float,
    q_sync: float,
    products: Sequence[str] = TRADABLE_UNIVERSE,
) -> Dict[str, float]:
    """
    Strictly causal per-fold thresholds estimated only on [tr_s, tr_e]:

      z_th   = q_z-th empirical quantile of |mz24_equal| pooled across products
      sync_th= q_sync-th empirical quantile of the daily synchronization ratio

    `mz24_equal` is the residual against the parameter-free equal-weight
    three-sector basket (w = 1/3 on domestic / global / chemical), so no
    prior weights enter.
    """
    abs_mz: List[np.ndarray] = []
    for p in products:
        f = feats_4h[p]
        td = f["trading_date"]
        m = (td >= tr_s) & (td <= tr_e)
        mz = np.abs(np.asarray(f["mz24_equal"], dtype=np.float64)[m])
        abs_mz.append(mz[np.isfinite(mz)])
    pooled = np.concatenate(abs_mz)
    # Sync is a daily macro object measured once per trading date
    df_sync = pd.DataFrame({"td": np.concatenate([feats_4h[p]["trading_date"] for p in products]),
                            "s": np.concatenate([np.asarray(feats_4h[p]["sync_ratio"], dtype=np.float64) for p in products])})
    df_sync = df_sync[(df_sync["td"] >= tr_s) & (df_sync["td"] <= tr_e)].dropna()
    daily_sync = df_sync.groupby("td", sort=False)["s"].first().to_numpy(dtype=np.float64)
    return {
        "z_th": float(np.quantile(pooled, q_z)),
        "sync_th": float(np.quantile(daily_sync, q_sync)),
        "n_abs_mz": int(len(pooled)),
        "n_sync_days": int(len(daily_sync)),
    }


def gen_zero_tuning_signals(
    feats_4h: dict,
    z_th: float,
    sync_th: float,
    tp_yz: float = 5.4,
    mode: str = "zt_standard",
    products: Sequence[str] = TRADABLE_UNIVERSE,
) -> Dict[str, dict]:
    """
    Pre-registered zero-tuning rule.

    Common core (identical in both variants):
        mz  = residual z-score against the *equal-weight* three-sector basket
        long  when mz <= -z_th and Sync < sync_th
        short when mz >= +z_th and Sync < sync_th
        stop  = 2.8 x Yang-Zhang range ; target = tp_yz x Yang-Zhang range
        max holding = 20 bars ; objective exchange-calendar holiday backstop
        exit when the residual crosses back through +/-0.65

    `mode = "zt_standard"` additionally applies the *frozen standard* D3
    execution filters (candle confirmation, volatility-vs-friction screen,
    open-interest migration gate).  `mode = "zt_bare"` applies none of them, so
    the signal is a pure quantile rule with no discretionary filter at all.
    """
    use_confirm = mode == "zt_standard"
    use_vol = mode == "zt_standard"
    use_oi = mode == "zt_standard"
    out: Dict[str, dict] = {}
    for p in products:
        f = feats_4h[p]
        n = f["n"]
        ac = np.asarray(f["ac"], dtype=np.float64)
        ao = np.asarray(f["ao"], dtype=np.float64)
        yz_raw = np.asarray(f["yz_raw"], dtype=np.float64)
        yz_rmb = np.asarray(f["yz_rmb"], dtype=np.float64)
        mz = np.asarray(f["mz24_equal"], dtype=np.float64)
        sync = np.asarray(f["sync_ratio"], dtype=np.float64)
        clv = np.asarray(f["clv"], dtype=np.float64)

        gate = np.isfinite(mz) & np.isfinite(yz_raw) & (yz_raw > 0) & (~np.asarray(f["obj_pre_block"], dtype=bool))
        if use_vol:
            gate &= yz_rmb >= 3.6 * np.asarray(f["rt_fric_2t"], dtype=np.float64)
        if use_oi:
            gate &= np.asarray(f["oi_ok"], dtype=bool)

        diff_mode = sync < float(sync_th)
        long_ok = gate & diff_mode & (mz <= -float(z_th))
        short_ok = gate & diff_mode & (mz >= float(z_th))
        if use_confirm:
            long_ok &= (ac > ao) & (clv >= 0.52)
            short_ok &= (ac < ao) & (clv <= 0.48)

        ent = np.zeros(n, dtype=np.int8)
        ent[long_ok] = 1
        ent[short_ok] = -1

        ex = np.zeros(n, dtype=np.int8)
        ex[diff_mode & (mz >= 0.65)] = 1
        ex[diff_mode & (mz <= -0.65)] = -1
        ex[np.asarray(f["obj_force_exit"], dtype=bool)] = 2

        out[p] = {
            "entry_dir": ent,
            "entry_score": np.abs(np.nan_to_num(mz, nan=0.0)),
            "exit_sig": ex,
            "sl_dist": yz_raw * 2.8,
            "tp_dist": np.where(ent != 0, yz_raw * float(tp_yz), 0.0),
            "trail_dist": np.zeros(n, dtype=np.float64),
            "trail_activate_dist": np.zeros(n, dtype=np.float64),
            "max_hold": 20,
            "use_holiday_backstop": True,
        }
    return out


def zero_tuning_walk_forward(
    feats_4h: dict,
    bars: Dict[str, pd.DataFrame],
    q_z: float,
    q_sync: float,
    tp_yz: float = 5.4,
    mode: str = "zt_standard",
    window_months: int = 24,
    products: Sequence[str] = TRADABLE_UNIVERSE,
) -> dict:
    """
    Walk the pre-registered rule forward: at each fold the two thresholds are
    re-estimated from the trailing `window_months` of in-sample data only, then
    the rule is applied unchanged out of sample.  No parameter of the rule is
    ever chosen by maximising an objective.
    """
    fold_oos_runs, thresh_rows = [], []
    fold1_is = None
    for f_idx, (fname, oos_s, oos_e, tr_e) in enumerate(FOLDS_12):
        tr_s = _shift_train_start(tr_e, window_months)
        th = fold_quantile_thresholds_equal(feats_4h, tr_s, tr_e, q_z, q_sync, products=products)
        sigs = gen_zero_tuning_signals(feats_4h, th["z_th"], th["sync_th"], tp_yz=tp_yz, mode=mode, products=products)
        if f_idx == 0:
            fold1_is = evaluate_excess_return_portfolio(
                bars, sigs, tr_s, tr_e, slippage_ticks=2.0, comm_mult=1.0, delay_bars=0, products=products
            )
        res = evaluate_excess_return_portfolio(
            bars, sigs, oos_s, oos_e, slippage_ticks=2.0, comm_mult=1.0, delay_bars=0, products=products
        )
        fold_oos_runs.append({"fold": fname, "res": res})
        thresh_rows.append(
            {
                "fold": fname,
                "train_start": tr_s,
                "train_end": tr_e,
                "q_z": q_z,
                "q_sync": q_sync,
                "realized_z_th": round(th["z_th"], 4),
                "realized_sync_th": round(th["sync_th"], 4),
                "n_abs_mz_obs": th["n_abs_mz"],
                "n_sync_days": th["n_sync_days"],
            }
        )
    label = f"ZT_{mode}_q{int(round(q_z * 1000))}_s{int(round(q_sync * 100))}_tp{tp_yz}"
    st = stitch_oos_excess_runs(fold_oos_runs, fold1_is, label)
    st["threshold_log"] = pd.DataFrame(thresh_rows)
    return st


def frozen_rule_holdout(
    bars: Dict[str, pd.DataFrame],
    sigs: Dict[str, dict],
    start: str,
    end: str,
    products: Sequence[str] = TRADABLE_UNIVERSE,
    label: str = "frozen",
) -> dict:
    """Evaluate a completely frozen signal set on an untouched date window."""
    res = evaluate_excess_return_portfolio(
        bars, sigs, start, end, slippage_ticks=2.0, comm_mult=1.0, delay_bars=0, products=products
    )
    r = res["daily_ew_net"]
    m = _series_stats(r.to_numpy(dtype=np.float64))
    nw = newey_west_t_test(r.to_numpy(dtype=np.float64))
    return {
        "label": label,
        "start": start,
        "end": end,
        "n_days": int(len(r)),
        "trades": int(len(res["trade_list"])),
        "ann_ret_pct": float(np.mean(r) * ANN_TRADING_DAYS * 100.0) if len(r) else 0.0,
        "sharpe": float(np.mean(r) / np.std(r, ddof=1) * math.sqrt(ANN_TRADING_DAYS))
        if len(r) > 2 and np.std(r, ddof=1) > 1e-15 else 0.0,
        "max_dd_pct": _max_drawdown_pct(r.to_numpy(dtype=np.float64)),
        "skew": m["skew"],
        "kurt_raw": m["kurt_raw"],
        "nw_t": float(nw["t_stat"]),
        "nw_p": float(nw["p_val"]),
        "series": r,
        "trade_list": res["trade_list"],
    }


def _max_drawdown_pct(r: np.ndarray) -> float:
    if len(r) == 0:
        return 0.0
    eq = np.cumprod(1.0 + np.asarray(r, dtype=np.float64))
    peak = np.maximum.accumulate(eq)
    return float(np.max((peak - eq) / np.maximum(peak, 1e-12)) * 100.0)
