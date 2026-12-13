"""
paper_research/src/walk_forward_academic.py
================================================================================
12-Fold Walk-Forward OOS orchestration, Top-K Jackknife reconstruction,
and Retail Track multi-fold runner for Phase 2 academic empirical studies.
"""

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from paper_research.src.academic_engine import (
    ANN_TRADING_DAYS,
    TRADABLE_UNIVERSE,
    apply_causal_vol_target,
    compute_crra_cer_pct,
    compute_excess_return_metrics,
    evaluate_excess_return_portfolio,
    simulate_retail_mutex_portfolio,
)
from paper_research.src.stat_tests import (
    deflated_sharpe_ratio,
    ledoit_wolf_sharpe_diff_test,
    newey_west_t_test,
)
from paper_research.src.strategies_academic import (
    CANDIDATE_GRIDS,
    STRATEGY_TF,
    estimate_d3_rolling_weights_and_mz,
    fit_and_predict_d5_fold,
    gen_bm_buyhold_signals,
    gen_bm_naive_boll_signals,
    gen_bm_naive_trend_signals,
    gen_bm_s7_signals,
    gen_bm_tsmom_12m_signals,
    gen_bm_xsmom_3m_signals,
    gen_d1_kalman_ou_signals,
    gen_d2_nonlinear_regime_signals,
    gen_d3_signals_academic,
    gen_d4_micro_tail_signals,
    gen_hf_boll_rsi_15m_signals,
)

INIT_TRAIN_START_TD = "2019-03-15"

FOLDS_12: List[Tuple[str, str, str, str]] = [
    ("2021H1", "2021-01-01", "2021-06-30", "2020-12-31"),
    ("2021H2", "2021-07-01", "2021-12-31", "2021-06-30"),
    ("2022H1", "2022-01-01", "2022-06-30", "2021-12-31"),
    ("2022H2", "2022-07-01", "2022-12-31", "2022-06-30"),
    ("2023H1", "2023-01-01", "2023-06-30", "2022-12-31"),
    ("2023H2", "2023-07-01", "2023-12-31", "2023-06-30"),
    ("2024H1", "2024-01-01", "2024-06-30", "2023-12-31"),
    ("2024H2", "2024-07-01", "2024-12-31", "2024-06-30"),
    ("2025H1", "2025-01-01", "2025-06-30", "2024-12-31"),
    ("2025H2", "2025-07-01", "2025-12-31", "2025-06-30"),
    ("2026H1", "2026-01-01", "2026-06-30", "2025-12-31"),
    ("2026H2", "2026-07-01", "2026-11-23", "2026-06-30"),
]


def _shift_train_start(train_end: str, months_back: int = 24) -> str:
    dt = pd.Timestamp(train_end) - pd.DateOffset(months=months_back) + pd.DateOffset(days=1)
    return max(dt.strftime("%Y-%m-%d"), INIT_TRAIN_START_TD)


def score_is_candidate(res: dict, min_trades: int = 12) -> float:
    trades = res["trade_list"]
    tr = len(trades)
    if tr < min_trades:
        return -1e6 + tr
    m = compute_excess_return_metrics(res["daily_ew_net"], trades=trades, daily_gross=res["daily_ew_gross"])
    ann_ret = float(m["ann_ret_pct"])
    pf = min(float(m["profit_factor"]), 4.0)
    sharpe = float(m["sharpe"])
    calmar = float(m["calmar"])
    if ann_ret <= 0.0 or pf < 1.0:
        return ann_ret / 5.0 + (pf - 1.0)
    return 0.45 * sharpe + 0.35 * min(calmar, 5.0) + 0.20 * (pf - 1.0)


def stitch_oos_excess_runs(
    fold_oos_runs: List[dict],
    fold1_is_run: dict,
    strategy_name: str,
    bench_ew: Optional[pd.Series] = None,
    bench_vt10: Optional[pd.Series] = None,
) -> dict:
    """
    Concatenate non-overlapping OOS fold daily series and construct strictly causal
    Volatility-Targeted (10% target ann. vol) series prepended by Fold 1 IS warmup.
    """
    ew_net_parts = [r["res"]["daily_ew_net"] for r in fold_oos_runs]
    ew_grs_parts = [r["res"]["daily_ew_gross"] for r in fold_oos_runs]
    vt_pre_parts = [r["res"]["daily_vt_pre_net"] for r in fold_oos_runs]
    prod_net_parts = [r["res"]["prod_daily_net"] for r in fold_oos_runs]
    prod_grs_parts = [r["res"]["prod_daily_gross"] for r in fold_oos_runs]
    prod_vol_parts = [r["res"]["prod_ewma60_d1"] for r in fold_oos_runs]

    oos_ew_net = pd.concat(ew_net_parts).sort_index()
    oos_ew_grs = pd.concat(ew_grs_parts).sort_index()
    oos_vt_pre = pd.concat(vt_pre_parts).sort_index()
    oos_prod_net = pd.concat(prod_net_parts).sort_index()
    oos_prod_grs = pd.concat(prod_grs_parts).sort_index()
    oos_prod_vol = pd.concat(prod_vol_parts).sort_index()

    # Prepend Fold 1 IS days strictly before OOS start so VT10 starts warm and leak-free
    first_oos_td = str(oos_ew_net.index[0])
    is_warmup = fold1_is_run["daily_vt_pre_net"]
    is_warmup = is_warmup[is_warmup.index < first_oos_td]
    full_pre_vt = pd.concat([is_warmup, oos_vt_pre]).sort_index()
    oos_vt10_net, vt_weights = apply_causal_vol_target(full_pre_vt, oos_dates=oos_ew_net.index)

    all_trades: List[dict] = []
    fold_breakdown: Dict[str, dict] = {}
    uid_offset = 0
    for item in fold_oos_runs:
        fn = item["fold"]
        res = item["res"]
        tr_f = []
        for t in res["trade_list"]:
            tc = dict(t)
            tc["fold"] = fn
            tc["global_trade_uid"] = uid_offset + int(tc["trade_uid"])
            tr_f.append(tc)
        all_trades.extend(tr_f)
        uid_offset += len(res["trade_list"])
        fm = compute_excess_return_metrics(res["daily_ew_net"], trades=res["trade_list"], daily_gross=res["daily_ew_gross"])
        fold_breakdown[fn] = fm

    all_trades.sort(key=lambda x: (x["entry_dt"], x["exit_dt"]))
    ew_m = compute_excess_return_metrics(oos_ew_net, trades=all_trades, daily_gross=oos_ew_grs)
    vt_m = compute_excess_return_metrics(oos_vt10_net, trades=all_trades)

    nw_ew = newey_west_t_test(oos_ew_net.to_numpy(dtype=np.float64))
    nw_vt = newey_west_t_test(oos_vt10_net.to_numpy(dtype=np.float64))
    dsr_ew = deflated_sharpe_ratio(oos_ew_net.to_numpy(dtype=np.float64))
    dsr_vt = deflated_sharpe_ratio(oos_vt10_net.to_numpy(dtype=np.float64))

    if bench_ew is not None:
        lw_ew = ledoit_wolf_sharpe_diff_test(oos_ew_net.reindex(bench_ew.index).fillna(0.0).to_numpy(), bench_ew.to_numpy())
    else:
        lw_ew = ledoit_wolf_sharpe_diff_test(oos_ew_net.to_numpy(), np.zeros(len(oos_ew_net)))

    if bench_vt10 is not None:
        lw_vt = ledoit_wolf_sharpe_diff_test(oos_vt10_net.reindex(bench_vt10.index).fillna(0.0).to_numpy(), bench_vt10.to_numpy())
    else:
        lw_vt = ledoit_wolf_sharpe_diff_test(oos_vt10_net.to_numpy(), np.zeros(len(oos_vt10_net)))

    return {
        "strategy": strategy_name,
        "ew_metrics": ew_m,
        "vt10_metrics": vt_m,
        "nw_ew": nw_ew,
        "nw_vt10": nw_vt,
        "lw_ew": lw_ew,
        "lw_vt10": lw_vt,
        "dsr_ew": dsr_ew,
        "dsr_vt10": dsr_vt,
        "oos_ew_net": oos_ew_net,
        "oos_ew_gross": oos_ew_grs,
        "oos_vt10_net": oos_vt10_net,
        "oos_vt_pre_net": oos_vt_pre,
        "vt_weights": vt_weights,
        "oos_prod_net": oos_prod_net,
        "oos_prod_gross": oos_prod_grs,
        "oos_prod_vol_d1": oos_prod_vol,
        "fold1_is_pre_vt": is_warmup,
        "fold_oos_runs": fold_oos_runs,
        "fold_breakdown": fold_breakdown,
        "trade_list": all_trades,
    }


def _run_d3_variant_wf(
    universe: dict,
    feats_by_tf: dict,
    strategy_label: str,
    d3_kwargs_fn: Callable[[], dict],
    folds: Sequence[tuple] = FOLDS_12,
    window_mode: str = "expanding",
    is_slippage_ticks: float = 2.0,
    is_comm_mult: float = 1.0,
    oos_slippage_ticks: float = 2.0,
    oos_comm_mult: float = 1.0,
    delay_bars: int = 0,
    min_trades_is: Optional[int] = None,
    weight_scheme: str = "prior",
    collect_candidate_series: bool = False,
) -> dict:
    bars_4h = universe["4H"]
    feats_4h = feats_by_tf["4H"]
    cands = CANDIDATE_GRIDS["D3_Macro_Policy_PCA"]
    kw = d3_kwargs_fn()
    mode = kw.get("mode", "full")
    m_tr = min_trades_is if min_trades_is is not None else (5 if mode == "res_only" else 12)

    needs_fold_fit = weight_scheme in ("rolling_ols", "rolling_ridge", "rolling_pca")
    sig_cache: Dict[int, Dict[str, dict]] = {}
    if not needs_fold_fit:
        for idx_c, c_par in enumerate(cands):
            sig_cache[idx_c] = gen_d3_signals_academic(
                feats_4h, c_par, weight_scheme=weight_scheme, **kw
            )

    cand_fold_runs: Dict[int, List[pd.Series]] = {idx_c: [] for idx_c in range(len(cands))}
    cand_fold_vt_pre: Dict[int, List[pd.Series]] = {idx_c: [] for idx_c in range(len(cands))}
    cand_fold1_is_pre: Dict[int, pd.Series] = {}
    frozen_folds: List[dict] = []

    for f_num, (fname, oos_s, oos_e, tr_e) in enumerate(folds):
        tr_s = INIT_TRAIN_START_TD if window_mode == "expanding" else _shift_train_start(tr_e, 24)
        fold_sigs = {}
        weight_info = {}
        if needs_fold_fit:
            mz_ov, weight_info = estimate_d3_rolling_weights_and_mz(
                feats_4h, weight_scheme=weight_scheme, train_start_td=tr_s, train_end_td=tr_e
            )
            for idx_c, c_par in enumerate(cands):
                fold_sigs[idx_c] = gen_d3_signals_academic(
                    feats_4h, c_par, weight_scheme=weight_scheme, mz_override=mz_ov, **kw
                )
        else:
            fold_sigs = sig_cache

        best_score = -1e9
        best_idx = 0
        best_is_res = None
        for idx_c in range(len(cands)):
            res_is = evaluate_excess_return_portfolio(
                bars_4h,
                fold_sigs[idx_c],
                tr_s,
                tr_e,
                slippage_ticks=is_slippage_ticks,
                comm_mult=is_comm_mult,
                delay_bars=0,
            )
            sc = score_is_candidate(res_is, min_trades=m_tr)
            if sc > best_score:
                best_score = sc
                best_idx = idx_c
                best_is_res = res_is

            if collect_candidate_series:
                if f_num == 0:
                    cand_fold1_is_pre[idx_c] = res_is["daily_vt_pre_net"]
                r_c_oos = evaluate_excess_return_portfolio(
                    bars_4h,
                    fold_sigs[idx_c],
                    oos_s,
                    oos_e,
                    slippage_ticks=oos_slippage_ticks,
                    comm_mult=oos_comm_mult,
                    delay_bars=delay_bars,
                )
                cand_fold_runs[idx_c].append(r_c_oos["daily_ew_net"])
                cand_fold_vt_pre[idx_c].append(r_c_oos["daily_vt_pre_net"])

        frozen_folds.append(
            {
                "fold": fname,
                "train_start": tr_s,
                "train_end": tr_e,
                "oos_start": oos_s,
                "oos_end": oos_e,
                "params": dict(cands[best_idx]),
                "weight_info": weight_info,
                "sigs": fold_sigs[best_idx],
                "is_res": best_is_res,
            }
        )

    fold_oos_runs = []
    for ff in frozen_folds:
        res_oos = evaluate_excess_return_portfolio(
            bars_4h,
            ff["sigs"],
            ff["oos_start"],
            ff["oos_end"],
            slippage_ticks=oos_slippage_ticks,
            comm_mult=oos_comm_mult,
            delay_bars=delay_bars,
        )
        fold_oos_runs.append({"fold": ff["fold"], "res": res_oos})

    stitched = stitch_oos_excess_runs(fold_oos_runs, frozen_folds[0]["is_res"], strategy_label)
    stitched["frozen_folds"] = [{k: v for k, v in ff.items() if k not in ("sigs", "is_res")} for ff in frozen_folds]
    stitched["_frozen_sigs_full"] = frozen_folds
    if collect_candidate_series:
        stitched["all_candidate_ew_series"] = [
            pd.concat(cand_fold_runs[idx_c]).sort_index() for idx_c in range(len(cands))
        ]
        vt_cands = []
        oos_idx = stitched["oos_ew_net"].index
        first_oos_td = str(oos_idx[0])
        for idx_c in range(len(cands)):
            is_pre = cand_fold1_is_pre[idx_c]
            is_pre = is_pre[is_pre.index < first_oos_td]
            oos_pre = pd.concat(cand_fold_vt_pre[idx_c]).sort_index()
            vt_s, _ = apply_causal_vol_target(pd.concat([is_pre, oos_pre]).sort_index(), oos_dates=oos_idx)
            vt_cands.append(vt_s)
        stitched["all_candidate_vt_series"] = vt_cands
    return stitched


def run_strategy_walk_forward_academic(
    strategy_name: str,
    universe: dict,
    feats_by_tf: dict,
    folds: Sequence[tuple] = FOLDS_12,
    window_mode: str = "expanding",
    oos_slippage_ticks: float = 2.0,
    oos_comm_mult: float = 1.0,
    delay_bars: int = 0,
    collect_candidate_series: bool = False,
) -> dict:
    """Unified 12-fold Walk-Forward runner for all strategies and academic benchmarks."""
    d3_presets = {
        "D3_Full": dict(mode="full", holiday_mode="objective"),
        "D3_DiffOnly": dict(mode="diff_only", holiday_mode="objective"),
        "D3_ResOnly": dict(mode="res_only", holiday_mode="objective"),
    }
    if strategy_name in d3_presets:
        preset = d3_presets[strategy_name]
        return _run_d3_variant_wf(
            universe,
            feats_by_tf,
            strategy_label=strategy_name,
            d3_kwargs_fn=lambda p=preset: dict(p),
            folds=folds,
            window_mode=window_mode,
            oos_slippage_ticks=oos_slippage_ticks,
            oos_comm_mult=oos_comm_mult,
            delay_bars=delay_bars,
            collect_candidate_series=collect_candidate_series,
        )

    tf = STRATEGY_TF[strategy_name]
    bars_tf = universe[tf]
    is_continuous = strategy_name in ("BM_BuyHold_EW", "BM_TSMOM_12M", "BM_XSMOM_3M")
    is_fixed = strategy_name in (
        "BM_BuyHold_EW",
        "BM_TSMOM_12M",
        "BM_XSMOM_3M",
        "BM_Naive_Boll_4H",
        "BM_Naive_Trend_4H",
        "BM_S7_MA_1H",
        "HF_BollRSI_15m",
    )

    if is_fixed:
        if strategy_name == "BM_BuyHold_EW":
            sigs = gen_bm_buyhold_signals(feats_by_tf["4H"])
        elif strategy_name == "BM_TSMOM_12M":
            sigs = gen_bm_tsmom_12m_signals(feats_by_tf["4H"])
        elif strategy_name == "BM_XSMOM_3M":
            sigs = gen_bm_xsmom_3m_signals(feats_by_tf["4H"])
        elif strategy_name == "BM_Naive_Boll_4H":
            sigs = gen_bm_naive_boll_signals(feats_by_tf["4H"])
        elif strategy_name == "BM_Naive_Trend_4H":
            sigs = gen_bm_naive_trend_signals(feats_by_tf["4H"])
        elif strategy_name == "BM_S7_MA_1H":
            sigs = gen_bm_s7_signals(feats_by_tf["1H"])
        elif strategy_name == "HF_BollRSI_15m":
            sigs = gen_hf_boll_rsi_15m_signals(feats_by_tf["15m"])
        else:
            raise ValueError(f"Unhandled fixed strategy: {strategy_name}")

        fold_oos_runs = []
        fold1_tr_s = INIT_TRAIN_START_TD
        fold1_tr_e = folds[0][3]
        fold1_is_res = evaluate_excess_return_portfolio(
            bars_tf,
            sigs,
            fold1_tr_s,
            fold1_tr_e,
            slippage_ticks=oos_slippage_ticks,
            comm_mult=oos_comm_mult,
            delay_bars=delay_bars,
            continuous_roll=is_continuous,
        )
        frozen_folds = []
        for fname, oos_s, oos_e, tr_e in folds:
            res_oos = evaluate_excess_return_portfolio(
                bars_tf,
                sigs,
                oos_s,
                oos_e,
                slippage_ticks=oos_slippage_ticks,
                comm_mult=oos_comm_mult,
                delay_bars=delay_bars,
                continuous_roll=is_continuous,
            )
            fold_oos_runs.append({"fold": fname, "res": res_oos})
            frozen_folds.append(
                {
                    "fold": fname,
                    "train_start": fold1_tr_s,
                    "train_end": tr_e,
                    "oos_start": oos_s,
                    "oos_end": oos_e,
                    "params": {"fixed": True},
                    "sigs": sigs,
                }
            )
        stitched = stitch_oos_excess_runs(fold_oos_runs, fold1_is_res, strategy_name)
        stitched["frozen_folds"] = [{k: v for k, v in ff.items() if k != "sigs"} for ff in frozen_folds]
        stitched["_frozen_sigs_full"] = frozen_folds
        if collect_candidate_series:
            stitched["all_candidate_ew_series"] = [stitched["oos_ew_net"]]
            stitched["all_candidate_vt_series"] = [stitched["oos_vt10_net"]]
        return stitched

    # Tuned rule or ML competitor
    cands = CANDIDATE_GRIDS[strategy_name]
    min_tr = 20 if tf == "1H" else 12
    is_ml = strategy_name == "D5_Rolling_ML_Meta"

    sig_cache: Dict[int, Dict[str, dict]] = {}
    if not is_ml:
        for idx_c, cand in enumerate(cands):
            if strategy_name == "D1_Kalman_OU":
                sig_cache[idx_c] = gen_d1_kalman_ou_signals(feats_by_tf["1H"], cand)
            elif strategy_name == "D2_Nonlinear_Regime":
                sig_cache[idx_c] = gen_d2_nonlinear_regime_signals(feats_by_tf["4H"], cand)
            elif strategy_name == "D4_Micro_Tail_Flow":
                sig_cache[idx_c] = gen_d4_micro_tail_signals(feats_by_tf["4H"], cand)
            else:
                raise ValueError(f"Unknown strategy {strategy_name}")

    cand_fold_runs: Dict[int, List[pd.Series]] = {idx_c: [] for idx_c in range(len(cands))}
    cand_fold_vt_pre: Dict[int, List[pd.Series]] = {idx_c: [] for idx_c in range(len(cands))}
    cand_fold1_is_pre: Dict[int, pd.Series] = {}
    frozen_folds = []

    for f_num, (fname, oos_s, oos_e, tr_e) in enumerate(folds):
        tr_s = INIT_TRAIN_START_TD if window_mode == "expanding" else _shift_train_start(tr_e, 24)
        best_score = -1e9
        best_idx = 0
        best_sigs = None
        best_is_res = None

        for idx_c, cand in enumerate(cands):
            sigs_c = (
                fit_and_predict_d5_fold(bars_tf, feats_by_tf["4H"], tr_s, tr_e, cand)
                if is_ml
                else sig_cache[idx_c]
            )
            res_is = evaluate_excess_return_portfolio(
                bars_tf, sigs_c, tr_s, tr_e, slippage_ticks=2.0, comm_mult=1.0, delay_bars=0
            )
            sc = score_is_candidate(res_is, min_trades=min_tr)
            if sc > best_score:
                best_score = sc
                best_idx = idx_c
                best_sigs = sigs_c
                best_is_res = res_is

            if collect_candidate_series:
                if f_num == 0:
                    cand_fold1_is_pre[idx_c] = res_is["daily_vt_pre_net"]
                r_c_oos = evaluate_excess_return_portfolio(
                    bars_tf,
                    sigs_c,
                    oos_s,
                    oos_e,
                    slippage_ticks=oos_slippage_ticks,
                    comm_mult=oos_comm_mult,
                    delay_bars=delay_bars,
                )
                cand_fold_runs[idx_c].append(r_c_oos["daily_ew_net"])
                cand_fold_vt_pre[idx_c].append(r_c_oos["daily_vt_pre_net"])

        frozen_folds.append(
            {
                "fold": fname,
                "train_start": tr_s,
                "train_end": tr_e,
                "oos_start": oos_s,
                "oos_end": oos_e,
                "params": dict(cands[best_idx]),
                "sigs": best_sigs,
                "is_res": best_is_res,
            }
        )

    fold_oos_runs = []
    for ff in frozen_folds:
        res_oos = evaluate_excess_return_portfolio(
            bars_tf,
            ff["sigs"],
            ff["oos_start"],
            ff["oos_end"],
            slippage_ticks=oos_slippage_ticks,
            comm_mult=oos_comm_mult,
            delay_bars=delay_bars,
        )
        fold_oos_runs.append({"fold": ff["fold"], "res": res_oos})

    stitched = stitch_oos_excess_runs(fold_oos_runs, frozen_folds[0]["is_res"], strategy_name)
    stitched["frozen_folds"] = [{k: v for k, v in ff.items() if k not in ("sigs", "is_res")} for ff in frozen_folds]
    stitched["_frozen_sigs_full"] = frozen_folds
    if collect_candidate_series:
        stitched["all_candidate_ew_series"] = [
            pd.concat(cand_fold_runs[idx_c]).sort_index() for idx_c in range(len(cands))
        ]
        vt_cands = []
        oos_idx = stitched["oos_ew_net"].index
        first_oos_td = str(oos_idx[0])
        for idx_c in range(len(cands)):
            is_pre = cand_fold1_is_pre[idx_c]
            is_pre = is_pre[is_pre.index < first_oos_td]
            oos_pre = pd.concat(cand_fold_vt_pre[idx_c]).sort_index()
            vt_s, _ = apply_causal_vol_target(pd.concat([is_pre, oos_pre]).sort_index(), oos_dates=oos_idx)
            vt_cands.append(vt_s)
        stitched["all_candidate_vt_series"] = vt_cands
    return stitched


# ==============================================================================
# 2. Top-K Trade Jackknife Reconstruction (Right-Tail Fragility Audit)
# ==============================================================================
def compute_jackknife_topk(stitched_res: dict, drop_k: int = 0) -> dict:
    """
    Reconstruct exact OOS EW and Vol-Targeted 10% excess returns after removing the
    top `drop_k` winning OOS trades ranked by trade net excess return.
    """
    all_trades = stitched_res["trade_list"]
    if drop_k <= 0 or len(all_trades) == 0:
        ew_m = stitched_res["ew_metrics"]
        vt_m = stitched_res["vt10_metrics"]
        return {
            "drop_k": 0,
            "remaining_trades": len(all_trades),
            "ew_ann_ret_pct": ew_m["ann_ret_pct"],
            "ew_sharpe": ew_m["sharpe"],
            "ew_max_dd_pct": ew_m["max_dd_pct"],
            "ew_nw_t": round(stitched_res["nw_ew"]["t_stat"], 3),
            "ew_nw_p": round(stitched_res["nw_ew"]["p_val"], 4),
            "vt_ann_ret_pct": vt_m["ann_ret_pct"],
            "vt_sharpe": vt_m["sharpe"],
            "vt_max_dd_pct": vt_m["max_dd_pct"],
            "vt_nw_t": round(stitched_res["nw_vt10"]["t_stat"], 3),
            "vt_nw_p": round(stitched_res["nw_vt10"]["p_val"], 4),
            "dropped_trades_info": [],
        }

    # Rank trades by realized trade net_ret_ex descending
    ranked = sorted(all_trades, key=lambda t: t["net_ret_ex"], reverse=True)
    to_drop = ranked[: min(drop_k, len(ranked))]
    drop_by_fold_prod: Dict[Tuple[str, str], set] = {}
    for td_item in to_drop:
        key = (td_item["fold"], td_item["product"])
        drop_by_fold_prod.setdefault(key, set()).add(int(td_item["trade_uid"]))

    ew_parts = []
    vt_pre_parts = []
    for item in stitched_res["fold_oos_runs"]:
        fn = item["fold"]
        res = item["res"]
        prod_d = {}
        for p, pb in res["prod_bar_data"].items():
            bret = pb["bar_net_ret"].copy()
            uids_to_zero = drop_by_fold_prod.get((fn, p), set())
            if uids_to_zero:
                for tc in pb["trade_ret_contribs"]:
                    if int(tc["trade_uid"]) in uids_to_zero:
                        for k_idx, val_c in zip(tc["k_indices"], tc["net_contribs"]):
                            bret[k_idx] -= val_c
            df_tmp = pd.DataFrame({"td": pb["td_slice"], "g": 1.0 + bret})
            prod_d[p] = df_tmp.groupby("td", sort=False)["g"].prod() - 1.0

        df_net = pd.DataFrame(prod_d).sort_index()
        df_vol = res["prod_ewma60_d1"].reindex(df_net.index)
        ew_parts.append(df_net.mean(axis=1, skipna=True))
        vt_pre_parts.append((df_net * (0.10 / df_vol.clip(lower=0.08))).mean(axis=1, skipna=True))

    ew_s = pd.concat(ew_parts).sort_index()
    vt_pre_s = pd.concat(vt_pre_parts).sort_index()
    full_pre_vt = pd.concat([stitched_res["fold1_is_pre_vt"], vt_pre_s]).sort_index()
    vt_s, _ = apply_causal_vol_target(full_pre_vt, oos_dates=ew_s.index)

    dropped_ids = {t["global_trade_uid"] for t in to_drop}
    rem_trades = [t for t in all_trades if t["global_trade_uid"] not in dropped_ids]
    ew_m = compute_excess_return_metrics(ew_s, trades=rem_trades)
    vt_m = compute_excess_return_metrics(vt_s, trades=rem_trades)
    nw_ew = newey_west_t_test(ew_s.to_numpy(dtype=np.float64))
    nw_vt = newey_west_t_test(vt_s.to_numpy(dtype=np.float64))

    return {
        "drop_k": int(drop_k),
        "remaining_trades": int(len(rem_trades)),
        "ew_ann_ret_pct": ew_m["ann_ret_pct"],
        "ew_sharpe": ew_m["sharpe"],
        "ew_max_dd_pct": ew_m["max_dd_pct"],
        "ew_nw_t": round(nw_ew["t_stat"], 3),
        "ew_nw_p": round(nw_ew["p_val"], 4),
        "vt_ann_ret_pct": vt_m["ann_ret_pct"],
        "vt_sharpe": vt_m["sharpe"],
        "vt_max_dd_pct": vt_m["max_dd_pct"],
        "vt_nw_t": round(nw_vt["t_stat"], 3),
        "vt_nw_p": round(nw_vt["p_val"], 4),
        "dropped_trades_info": [
            f"{t['product']} {t['entry_td']}({t['direction']}, {t['net_ret_ex']*100:+.2f}% / {t['net_pnl']:+.0f}RMB)"
            for t in to_drop
        ],
    }


# ==============================================================================
# 3. Retail Lot-Indivisibility Multi-Fold Evaluator
# ==============================================================================
def run_retail_stitched_oos(
    stitched_res: dict,
    universe_bars: Dict[str, pd.DataFrame],
    init_equity: float = 10_000.0,
    slippage_ticks: float = 2.0,
    comm_mult: float = 1.0,
    use_risk_gate: bool = True,
) -> dict:
    """
    Evaluate frozen 12-fold OOS signals under discrete 1-lot, mutually-exclusive
    broker margin constraints starting with `init_equity` RMB.
    """
    frozen_folds = stitched_res["_frozen_sigs_full"]
    cash_carry = float(init_equity)
    eq_parts: List[pd.Series] = []
    in_pos_parts: List[pd.Series] = []
    margin_parts: List[pd.Series] = []
    all_trades: List[dict] = []

    min_eq_intrabar = float(init_equity)
    max_dd_intrabar = 0.0
    m_skips = p_m_filt = p_r_filt = mutex_occ = raw_sigs = dual_sl = lim_blk = roll_cls = 0

    for ff in frozen_folds:
        r = simulate_retail_mutex_portfolio(
            universe_bars,
            ff["sigs"],
            ff["oos_start"],
            ff["oos_end"],
            init_equity=cash_carry,
            slippage_ticks=slippage_ticks,
            comm_mult=comm_mult,
            max_risk_frac=0.095,
            use_risk_gate=use_risk_gate,
        )
        deq = r["daily_eq"]
        cash_carry = float(deq.iloc[-1])
        eq_parts.append(deq)
        in_pos_parts.append(r["daily_in_pos"])
        margin_parts.append(r["daily_margin"])
        all_trades.extend(r["trade_list"])
        min_eq_intrabar = min(min_eq_intrabar, float(r["min_eq_intrabar"]))
        max_dd_intrabar = max(max_dd_intrabar, float(r["max_dd_intrabar"]))
        m_skips += r["margin_skips"]
        p_m_filt += r["pretrade_margin_filtered"]
        p_r_filt += r["pretrade_risk_filtered"]
        mutex_occ += r["mutex_occupied_signals"]
        raw_sigs += r["total_raw_signals"]
        dual_sl += r["dual_touch_sl"]
        lim_blk += r["limit_blocks"]
        roll_cls += r["rollover_closes"]

    stitched_eq = pd.concat(eq_parts).sort_index()
    stitched_in_pos = pd.concat(in_pos_parts).sort_index()
    stitched_margin = pd.concat(margin_parts).sort_index()

    eq_vals = stitched_eq.to_numpy(dtype=np.float64)
    prev_eq = np.empty_like(eq_vals)
    prev_eq[0] = float(init_equity)
    prev_eq[1:] = eq_vals[:-1]
    daily_rets = (eq_vals - prev_eq) / np.maximum(prev_eq, 1.0)

    n_days = len(eq_vals)
    years = n_days / ANN_TRADING_DAYS
    net_pnl = float(eq_vals[-1] - init_equity)
    cagr_pct = ((eq_vals[-1] / init_equity) ** (1.0 / max(years, 0.05)) - 1.0) * 100.0 if eq_vals[-1] > 0 else -100.0
    ann_ret_pct = float(np.mean(daily_rets) * ANN_TRADING_DAYS * 100.0)
    sd = float(np.std(daily_rets, ddof=1)) if n_days > 1 else 0.0
    sharpe = float(np.mean(daily_rets) / sd * math.sqrt(ANN_TRADING_DAYS)) if sd > 1e-12 else 0.0

    peak = np.maximum.accumulate(np.insert(eq_vals, 0, init_equity))[1:]
    dd_pct = float(np.max((peak - eq_vals) / np.maximum(peak, 1.0)) * 100.0)

    idle_days_pct = float((~stitched_in_pos.to_numpy(dtype=bool)).mean() * 100.0)
    avg_margin_util = float((stitched_margin.to_numpy(dtype=np.float64) / np.maximum(eq_vals, 1.0)).mean() * 100.0)
    sig_capture_pct = float(len(all_trades) / max(raw_sigs, 1) * 100.0)

    pnls = np.array([t["net_pnl"] for t in all_trades], dtype=np.float64) if all_trades else np.zeros(0)
    gw = float(pnls[pnls > 0].sum()) if len(pnls) else 0.0
    gl = float(abs(pnls[pnls <= 0].sum())) if len(pnls) else 0.0
    pf = float(gw / gl) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
    wr = float((pnls > 0).mean() * 100.0) if len(pnls) else 0.0

    return {
        "strategy": stitched_res["strategy"],
        "init_equity": float(init_equity),
        "end_equity": round(float(eq_vals[-1]), 2),
        "net_pnl": round(net_pnl, 2),
        "trades": len(all_trades),
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 3),
        "cagr_pct": round(cagr_pct, 2),
        "ann_ret_pct": round(ann_ret_pct, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(dd_pct, 2),
        "min_eq_intrabar": round(min_eq_intrabar, 2),
        "broke_7500": bool(min_eq_intrabar < 7_500.0),
        "capital_idle_days_pct": round(idle_days_pct, 2),
        "avg_margin_util_pct": round(avg_margin_util, 2),
        "raw_signals": int(raw_sigs),
        "signal_capture_pct": round(sig_capture_pct, 2),
        "mutex_occupied_signals": int(mutex_occ),
        "pretrade_margin_filtered": int(p_m_filt),
        "pretrade_risk_filtered": int(p_r_filt),
        "margin_skips": int(m_skips),
        "cer_gamma2_pct": round(compute_crra_cer_pct(daily_rets, 2.0), 2),
        "cer_gamma5_pct": round(compute_crra_cer_pct(daily_rets, 5.0), 2),
        "cer_gamma10_pct": round(compute_crra_cer_pct(daily_rets, 10.0), 2),
        "daily_rets": daily_rets,
        "daily_eq": stitched_eq,
    }


def evaluate_frozen_folds_stress(
    stitched_res: dict,
    bars_tf: Dict[str, pd.DataFrame],
    slippage_ticks: float,
    comm_mult: float,
    delay_bars: int = 0,
    continuous_roll: bool = False,
) -> dict:
    """Re-evaluate already-frozen 12-fold OOS signals under perturbed execution friction/delay."""
    if slippage_ticks == 2.0 and comm_mult == 1.0 and delay_bars == 0:
        return stitched_res
    fold_oos_runs = []
    for ff in stitched_res["_frozen_sigs_full"]:
        r = evaluate_excess_return_portfolio(
            bars_tf,
            ff["sigs"],
            ff["oos_start"],
            ff["oos_end"],
            slippage_ticks=slippage_ticks,
            comm_mult=comm_mult,
            delay_bars=delay_bars,
            continuous_roll=continuous_roll,
        )
        fold_oos_runs.append({"fold": ff["fold"], "res": r})
    return stitch_oos_excess_runs(
        fold_oos_runs,
        {"daily_vt_pre_net": stitched_res["fold1_is_pre_vt"]},
        stitched_res["strategy"],
    )
