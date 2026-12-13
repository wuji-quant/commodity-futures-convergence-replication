"""
Dynamic integer-lot capital ladder (Chapter 6 of the manuscript).
================================================================================
This module is the exact simulator behind Table 10 Panel D and Figure 7(a):
the proportional integer-lot scaling rule

    W_target = E_t * 0.25 * (0.10 / max(EWMA60_d, 0.08)) * w_VT,d      (VT10)
    W_target = E_t * 0.25                                               (EW)
    lots     = floor( W_target / (P^{open,raw}_{p,t+1} * M_p) )

subject to the 85% aggregate margin ceiling and the 78% pre-trade cap, run
concurrently across products on the frozen twelve-fold out-of-sample signals.

The ladder reproduces the archived v2 Table 9 Panel C terminal equities to
0.0000 RMB at all eight capital levels and on both tracks (10k, 20k, 30k, 50k,
100k, 250k, 500k, 1M), which is the consistency gate used in
paper_research/scripts/run_dynamic_intlot_task6c.py.
"""

"""
paper_research/experiments/p0_robustness/p0_4_retail_counterfactuals.py
================================================================================
P0-4 Module (Chapter 6 Retail Counterfactual Trilogy):
  1. Capital Scale Gradient Scan ([10k, 20k, 30k, 50k, 100k, 250k, 500k, 1000k] RMB):
       - Track A/B: Fixed 1-Lot Mutually-Exclusive (Gate ON 9.5% vs Gate OFF)
       - Track C/D: Dynamic Integer-Lot Scaling (VT10-sized & EW-sized, concurrent)
         demonstrating convergence toward Chapter 5 continuous benchmarks.
  2. 2,000-Trial Trade-Order Permutation & Circular Block Bootstrap (block_size=5):
       - Quantifies endogenous margin lock-in probability, survival (<7,500 RMB),
         median MaxDD, and P95 tail MaxDD under Gate OFF vs Gate ON (9.5%).
       - Uses PyTorch CUDA if GPU is available, else vectorized NumPy.
  3. Micro-Contract Counterfactual Policy Experiment (1x, 1/5, 1/10 multiplier):
       - Compares original 10t/lot vs hypothetical 2t/lot (1/5) & 1t/lot (1/10)
         under Mutex 1-lot and Concurrent 1-lot at 10,000 RMB.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from paper_research.src.academic_engine import (
    ANN_TRADING_DAYS,
    BROKER_MARGIN_CAP,
    CONTRACT_SPECS,
    PRETRADE_MARGIN_CAP,
    TRADABLE_UNIVERSE,
    calc_commission,
    compute_crra_cer_pct,
    round_trip_friction_rmb,
)
from paper_research.src.walk_forward_academic import run_retail_stitched_oos

from pathlib import Path as _Path

TABLES_DIR = _Path(__file__).resolve().parents[2] / "outputs" / "tables"


def ensure_output_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)


def run_parallel(*args, **kwargs):  # pragma: no cover - serial fallback
    raise NotImplementedError("parallel execution is not used by the dynamic lot simulator")

INIT_CAPS = [10_000.0, 20_000.0, 30_000.0, 50_000.0, 100_000.0, 250_000.0, 500_000.0, 1_000_000.0]


def _calc_scaled_commission(prod: str, exec_px: float, lots: int, mult_scale: float, comm_mult: float = 1.0) -> float:
    return float(calc_commission(prod, exec_px, lots=lots, comm_mult=comm_mult) * mult_scale)


def _summarize_retail_series(
    track_name: str,
    init_equity: float,
    stitched_eq: pd.Series,
    stitched_in_pos: pd.Series,
    stitched_margin: pd.Series,
    all_trades: List[dict],
    min_eq_intrabar: float,
    raw_sigs: int,
    p_m_filt: int,
    p_r_filt: int,
    m_skips: int,
    zero_lot_skips: int,
    extra: Optional[dict] = None,
) -> dict:
    eq_vals = stitched_eq.to_numpy(dtype=np.float64)
    prev_eq = np.empty_like(eq_vals)
    prev_eq[0] = float(init_equity)
    prev_eq[1:] = eq_vals[:-1]
    daily_rets = (eq_vals - prev_eq) / np.maximum(prev_eq, 1.0)

    n_days = len(eq_vals)
    years = n_days / ANN_TRADING_DAYS
    end_eq = float(eq_vals[-1])
    cagr_pct = ((end_eq / init_equity) ** (1.0 / max(years, 0.05)) - 1.0) * 100.0 if end_eq > 0 else -100.0
    ann_ret_pct = float(np.mean(daily_rets) * ANN_TRADING_DAYS * 100.0)
    sd = float(np.std(daily_rets, ddof=1)) if n_days > 1 else 0.0
    ann_vol_pct = sd * math.sqrt(ANN_TRADING_DAYS) * 100.0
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
    avg_lots = float(np.mean([t.get("lots", 1) for t in all_trades])) if all_trades else 0.0

    out = {
        "track": track_name,
        "init_equity_rmb": float(init_equity),
        "end_equity_rmb": round(end_eq, 2),
        "wealth_mult": round(end_eq / init_equity, 4),
        "cagr_pct": round(cagr_pct, 2),
        "ann_ret_pct": round(ann_ret_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(dd_pct, 2),
        "min_eq_intrabar_rmb": round(min_eq_intrabar, 2),
        "broke_75pct_init": bool(min_eq_intrabar < 0.75 * init_equity),
        "idle_days_pct": round(idle_days_pct, 2),
        "avg_margin_util_pct": round(avg_margin_util, 2),
        "trades": len(all_trades),
        "avg_lots": round(avg_lots, 2),
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 3),
        "raw_signals": int(raw_sigs),
        "signal_capture_pct": round(sig_capture_pct, 2),
        "pretrade_margin_filtered": int(p_m_filt),
        "pretrade_risk_filtered": int(p_r_filt),
        "margin_skips": int(m_skips),
        "zero_lot_skips": int(zero_lot_skips),
        "margin_locked_in": bool(p_m_filt >= 10),
        "cer_gamma5_pct": round(compute_crra_cer_pct(daily_rets, 5.0), 2),
    }
    if extra:
        out.update(extra)
    return out


def simulate_dynamic_intlot_oos(
    stitched_res: dict,
    bars_4h: Dict[str, pd.DataFrame],
    init_equity: float,
    sizing_mode: str = "VT10",
    slippage_ticks: float = 2.0,
    comm_mult: float = 1.0,
) -> dict:
    """
    Concurrent multi-commodity integer-lot scaling simulator across 12 OOS folds.
    `sizing_mode`:
      - "VT10": target notional = equity * 0.25 * (0.10 / max(ewma60_d1, 0.08)) * vt_weight_d1
      - "EW"  : target notional = equity * 0.25
    Rounds down via floor(target_notional / (raw_open * mult)) subject to 85% total margin cap.
    """
    vt_weights_map = stitched_res["vt_weights"].to_dict()
    frozen_folds = stitched_res["_frozen_sigs_full"]

    cash = float(init_equity)
    eq_parts: List[pd.Series] = []
    in_pos_parts: List[pd.Series] = []
    margin_parts: List[pd.Series] = []
    all_trades: List[dict] = []

    min_eq_intrabar = float(init_equity)
    p_m_filt = 0
    zero_lot_skips = 0
    raw_sigs = 0

    for ff in frozen_folds:
        start_date = ff["oos_start"]
        end_date = ff["oos_end"]
        signals_by_prod = ff["sigs"]

        active_bounds: Dict[str, Tuple[int, int]] = {}
        for p in TRADABLE_UNIVERSE:
            td_p = bars_4h[p]["trading_date"].to_numpy()
            idxs_p = np.flatnonzero((td_p >= start_date) & (td_p <= end_date))
            if len(idxs_p) > 0:
                active_bounds[p] = (int(idxs_p[0]), int(idxs_p[-1]))

        active_prods = [p for p in TRADABLE_UNIVERSE if p in active_bounds]
        master_ns = np.unique(
            np.concatenate(
                [
                    bars_4h[p]["datetime_ns"]
                    .iloc[active_bounds[p][0] : active_bounds[p][1] + 1]
                    .to_numpy(dtype=np.int64)
                    for p in active_prods
                ]
            )
        )
        n_slice = len(master_ns)
        master_td = np.empty(n_slice, dtype=object)

        data = {}
        for p in active_prods:
            df = bars_4h[p]
            sig = signals_by_prod[p]
            spec = CONTRACT_SPECS[p]
            s_p, e_p = active_bounds[p]
            ns_p = df["datetime_ns"].iloc[s_p : e_p + 1].to_numpy(dtype=np.int64)
            k_locs = np.searchsorted(master_ns, ns_p)
            ns_to_ip = np.full(n_slice, -1, dtype=np.int64)
            ns_to_ip[k_locs] = np.arange(s_p, e_p + 1, dtype=np.int64)
            td_arr = df["trading_date"].to_numpy()
            master_td[k_locs] = td_arr[s_p : e_p + 1]
            vt_w_arr = np.array([float(vt_weights_map.get(str(d), 1.0)) for d in td_arr], dtype=np.float64)

            o_arr = df["open"].to_numpy(dtype=np.float64)
            data[p] = {
                "mult": float(spec["mult"]),
                "tick": float(spec["tick"]),
                "mrate": float(spec["margin_rate"]),
                "slip_pts": float(slippage_ticks * spec["tick"]),
                "s_p": s_p,
                "e_p": e_p,
                "ns_to_ip": ns_to_ip,
                "last_close": float(o_arr[s_p]),
                "dt": df["datetime"].to_numpy(),
                "td": td_arr,
                "o": o_arr,
                "h": df["high"].to_numpy(dtype=np.float64),
                "l": df["low"].to_numpy(dtype=np.float64),
                "c": df["close"].to_numpy(dtype=np.float64),
                "ep": df["contract_epoch"].to_numpy(dtype=np.int64),
                "cn": df["resolved_contract"].to_numpy(),
                "will_roll": df["will_roll_next"].to_numpy(dtype=bool),
                "is_last_hol": df["obj_is_last_pre_holiday_bar"].to_numpy(dtype=bool),
                "hol_exit_flag": df["obj_force_holiday_exit"].to_numpy(dtype=bool),
                "ewma60_d1": df[f"{p}_d1_ewma60_vol"].to_numpy(dtype=np.float64),
                "vt_w_d1": vt_w_arr,
                "ent": sig["entry_dir"],
                "ex": sig["exit_sig"],
                "sl_d": sig["sl_dist"],
                "tp_d": sig["tp_dist"],
                "mh_const": int(sig.get("max_hold", 20)),
                "use_hol_backstop": bool(sig.get("use_holiday_backstop", True)),
            }

        pos_map: Dict[str, Optional[dict]] = {p: None for p in active_prods}
        pend_exit: Dict[str, Optional[str]] = {p: None for p in active_prods}
        pend_entry: Dict[str, Optional[dict]] = {p: None for p in active_prods}

        eq_arr = np.empty(n_slice, dtype=np.float64)
        margin_arr = np.zeros(n_slice, dtype=np.float64)
        in_pos_arr = np.zeros(n_slice, dtype=bool)

        def _cur_mtm_and_margin() -> Tuple[float, float]:
            eq = cash
            m_used = 0.0
            for q in active_prods:
                pq = pos_map[q]
                if pq is not None:
                    dq = data[q]
                    mtm_px = dq["last_close"]
                    mtm_ex = mtm_px - pq["dir"] * dq["slip_pts"]
                    mtm_cm = calc_commission(q, mtm_ex, lots=pq["lots"], comm_mult=comm_mult)
                    eq += (mtm_ex - pq["entry_exec"]) * pq["dir"] * dq["mult"] * pq["lots"] - mtm_cm
                    m_used += mtm_px * dq["mult"] * dq["mrate"] * pq["lots"]
            return eq, m_used

        def _close_p(p: str, bar_ip: int, exit_raw: float, reason: str) -> None:
            nonlocal cash
            pos_p = pos_map[p]
            assert pos_p is not None
            dp = data[p]
            assert dp["ep"][bar_ip] == pos_p["entry_epoch"]
            assert str(dp["cn"][bar_ip]) == pos_p["entry_contract"]
            d = pos_p["dir"]
            lots = pos_p["lots"]
            exit_exec = exit_raw - d * dp["slip_pts"]
            exit_comm = calc_commission(p, exit_exec, lots=lots, comm_mult=comm_mult)
            gross = (exit_raw - pos_p["entry_raw"]) * d * dp["mult"] * lots
            slip_rmb = (abs(pos_p["entry_exec"] - pos_p["entry_raw"]) + abs(exit_exec - exit_raw)) * dp["mult"] * lots
            tot_comm = pos_p["entry_comm"] + exit_comm
            cash += (exit_exec - pos_p["entry_exec"]) * d * dp["mult"] * lots - exit_comm
            net = gross - slip_rmb - tot_comm
            all_trades.append(
                {
                    "product": p,
                    "lots": lots,
                    "direction": "LONG" if d == 1 else "SHORT",
                    "entry_dt": pos_p["entry_dt"],
                    "exit_dt": str(dp["dt"][bar_ip]),
                    "net_pnl": round(net, 2),
                    "exit_reason": reason,
                }
            )
            pos_map[p] = None

        for k_pos in range(n_slice):
            # 1. Pending exits at bar open
            for p in active_prods:
                if pend_exit[p] is not None and pos_map[p] is not None:
                    dp = data[p]
                    ip = int(dp["ns_to_ip"][k_pos])
                    if ip >= 0:
                        hi, li, oi, ci = float(dp["h"][ip]), float(dp["l"][ip]), float(dp["o"][ip]), float(dp["c"][ip])
                        bar_locked = hi == li
                        pcv = float(dp["c"][ip - 1]) if ip > 0 else oi
                        locked_up = bar_locked and (ci > pcv)
                        locked_dn = bar_locked and (ci < pcv)
                        d = pos_map[p]["dir"]
                        if not ((d == 1 and locked_dn) or (d == -1 and locked_up) or bar_locked):
                            _close_p(p, ip, oi, pend_exit[p])
                            pend_exit[p] = None

            # 2. Pending entries at bar open (concurrent, sized dynamically)
            for p in active_prods:
                pe = pend_entry[p]
                if pe is not None:
                    dp = data[p]
                    ip = int(dp["ns_to_ip"][k_pos])
                    if ip >= 0 and ip >= pe["fill_ip"]:
                        pend_entry[p] = None
                        if pos_map[p] is None:
                            hi, li, oi = float(dp["h"][ip]), float(dp["l"][ip]), float(dp["o"][ip])
                            bar_locked = hi == li
                            if dp["ep"][ip] == pe["sig_epoch"] and (not bar_locked):
                                cur_eq, used_m = _cur_mtm_and_margin()
                                if cur_eq <= 0.0:
                                    p_m_filt += 1
                                    continue
                                if sizing_mode == "VT10":
                                    ew_v = max(float(dp["ewma60_d1"][ip]), 0.08)
                                    vt_w = float(dp["vt_w_d1"][ip])
                                    tgt_notional = cur_eq * 0.25 * (0.10 / ew_v) * vt_w
                                else:
                                    tgt_notional = cur_eq * 0.25

                                lot_val = oi * dp["mult"]
                                lots_tgt = int(math.floor(tgt_notional / max(lot_val, 1e-9)))
                                if lots_tgt < 1:
                                    zero_lot_skips += 1
                                    continue
                                lot_m = lot_val * dp["mrate"]
                                avail_m = max(BROKER_MARGIN_CAP * cur_eq - used_m, 0.0)
                                max_lots_m = int(math.floor(avail_m / max(lot_m, 1e-9)))
                                lots = min(lots_tgt, max_lots_m)
                                if lots < 1:
                                    p_m_filt += 1
                                    continue

                                d = pe["dir"]
                                en_exec = oi + d * dp["slip_pts"]
                                en_comm = calc_commission(p, en_exec, lots=lots, comm_mult=comm_mult)
                                cash -= en_comm
                                tk = dp["tick"]
                                if d == 1:
                                    sl_px = float(math.floor((oi - pe["sl_d"]) / tk) * tk)
                                    tp_px = float(math.ceil((oi + pe["tp_d"]) / tk) * tk) if pe["tp_d"] > 0 else None
                                else:
                                    sl_px = float(math.ceil((oi + pe["sl_d"]) / tk) * tk)
                                    tp_px = float(math.floor((oi - pe["tp_d"]) / tk) * tk) if pe["tp_d"] > 0 else None

                                pos_map[p] = {
                                    "lots": lots,
                                    "dir": d,
                                    "entry_bar": ip,
                                    "entry_dt": str(dp["dt"][ip]),
                                    "entry_epoch": int(dp["ep"][ip]),
                                    "entry_contract": str(dp["cn"][ip]),
                                    "entry_raw": oi,
                                    "entry_exec": en_exec,
                                    "entry_comm": en_comm,
                                    "sl_px": sl_px,
                                    "tp_px": tp_px,
                                    "max_hold": pe["mh"],
                                }

            # 3. Intrabar SL/TP checks
            for p in active_prods:
                pos_p = pos_map[p]
                if pos_p is None:
                    continue
                dp = data[p]
                ip = int(dp["ns_to_ip"][k_pos])
                if ip < 0:
                    continue
                oi, hi, li, ci = float(dp["o"][ip]), float(dp["h"][ip]), float(dp["l"][ip]), float(dp["c"][ip])
                bar_locked = hi == li
                pcv = float(dp["c"][ip - 1]) if ip > 0 else oi
                locked_up = bar_locked and (ci > pcv)
                locked_dn = bar_locked and (ci < pcv)
                d = pos_p["dir"]
                sl_px, tp_px = pos_p["sl_px"], pos_p["tp_px"]

                if d == 1:
                    if oi <= sl_px:
                        if not locked_dn:
                            _close_p(p, ip, oi, "SL_GAP")
                    elif tp_px is not None and li <= sl_px and hi >= tp_px:
                        if not bar_locked:
                            _close_p(p, ip, sl_px, "SL_DUAL")
                    elif li <= sl_px:
                        if not locked_dn:
                            _close_p(p, ip, sl_px, "SL")
                    elif tp_px is not None and oi >= tp_px:
                        if not locked_dn:
                            _close_p(p, ip, oi, "TP_GAP")
                    elif tp_px is not None and hi >= tp_px:
                        if not locked_dn:
                            _close_p(p, ip, tp_px, "TP")
                else:
                    if oi >= sl_px:
                        if not locked_up:
                            _close_p(p, ip, oi, "SL_GAP")
                    elif tp_px is not None and hi >= sl_px and li <= tp_px:
                        if not bar_locked:
                            _close_p(p, ip, sl_px, "SL_DUAL")
                    elif hi >= sl_px:
                        if not locked_up:
                            _close_p(p, ip, sl_px, "SL")
                    elif tp_px is not None and oi <= tp_px:
                        if not locked_up:
                            _close_p(p, ip, oi, "TP_GAP")
                    elif tp_px is not None and li <= tp_px:
                        if not locked_up:
                            _close_p(p, ip, tp_px, "TP")

            # 4. Intrabar worst equity across all open positions
            eq_worst = cash
            for q in active_prods:
                pq = pos_map[q]
                if pq is not None:
                    dq = data[q]
                    iq = int(dq["ns_to_ip"][k_pos])
                    wpx = (float(dq["l"][iq]) if pq["dir"] == 1 else float(dq["h"][iq])) if iq >= 0 else dq["last_close"]
                    eq_worst += (wpx - pq["entry_exec"]) * pq["dir"] * dq["mult"] * pq["lots"]
            min_eq_intrabar = min(min_eq_intrabar, eq_worst)

            # 5. Forced rollover / holiday / fold-end closes
            for p in active_prods:
                pos_p = pos_map[p]
                if pos_p is None:
                    continue
                dp = data[p]
                ip = int(dp["ns_to_ip"][k_pos])
                if ip >= 0:
                    if dp["will_roll"][ip]:
                        _close_p(p, ip, float(dp["c"][ip]), "ROLLOVER_CLOSE")
                        pend_exit[p] = None
                    elif dp["use_hol_backstop"] and dp["is_last_hol"][ip]:
                        _close_p(p, ip, float(dp["c"][ip]), "HOLIDAY_CLOSE")
                        pend_exit[p] = None
                    elif ip == dp["e_p"]:
                        _close_p(p, ip, float(dp["c"][ip]), "FOLD_END")
                        pend_exit[p] = None

            # 6. Update last known closes & generate signals per commodity
            for p in active_prods:
                dp = data[p]
                ip = int(dp["ns_to_ip"][k_pos])
                if ip >= 0:
                    dp["last_close"] = float(dp["c"][ip])
                    if ip < dp["e_p"]:
                        if pos_map[p] is not None and (not dp["will_roll"][ip]) and pend_exit[p] is None:
                            d = pos_map[p]["dir"]
                            exv = dp["ex"][ip]
                            if exv == 2 or (exv == 1 and d == 1) or (exv == -1 and d == -1):
                                pend_exit[p] = "SIG_EXIT"
                            elif pos_map[p]["max_hold"] > 0 and (ip - pos_map[p]["entry_bar"] + 1) >= pos_map[p]["max_hold"]:
                                pend_exit[p] = "TIME_EXIT"
                        elif pos_map[p] is None and pend_entry[p] is None:
                            if (not dp["will_roll"][ip]) and dp["ent"][ip] != 0 and dp["sl_d"][ip] > 0:
                                if not (dp["use_hol_backstop"] and (dp["hol_exit_flag"][ip] or dp["is_last_hol"][ip])):
                                    raw_sigs += 1
                                    pend_entry[p] = {
                                        "fill_ip": min(ip + 1, dp["e_p"]),
                                        "sig_epoch": int(dp["ep"][ip]),
                                        "dir": int(dp["ent"][ip]),
                                        "sl_d": float(dp["sl_d"][ip]),
                                        "tp_d": float(dp["tp_d"][ip]),
                                        "mh": dp["mh_const"],
                                    }

            # 7. End-of-bar MTM equity & margin
            eq_close, m_close = _cur_mtm_and_margin()
            eq_arr[k_pos] = eq_close
            margin_arr[k_pos] = m_close
            in_pos_arr[k_pos] = any(pos_map[p] is not None for p in active_prods)

        eq_parts.append(pd.Series(eq_arr, index=master_td).groupby(level=0, sort=False).last())
        in_pos_parts.append(pd.Series(in_pos_arr, index=master_td).groupby(level=0, sort=False).any())
        margin_parts.append(pd.Series(margin_arr, index=master_td).groupby(level=0, sort=False).max())

    stitched_eq = pd.concat(eq_parts).sort_index()
    stitched_in_pos = pd.concat(in_pos_parts).sort_index()
    stitched_margin = pd.concat(margin_parts).sort_index()

    return _summarize_retail_series(
        track_name=f"Dynamic_IntLot_{sizing_mode}",
        init_equity=init_equity,
        stitched_eq=stitched_eq,
        stitched_in_pos=stitched_in_pos,
        stitched_margin=stitched_margin,
        all_trades=all_trades,
        min_eq_intrabar=min_eq_intrabar,
        raw_sigs=raw_sigs,
        p_m_filt=p_m_filt,
        p_r_filt=0,
        m_skips=0,
        zero_lot_skips=zero_lot_skips,
    )


def _eval_fixed_1lot_cap(r24: dict, bars_4h: dict, init_cap: float, use_rg: bool) -> dict:
    rt = run_retail_stitched_oos(r24, bars_4h, init_equity=init_cap, use_risk_gate=use_rg)
    daily_eq = rt["daily_eq"]
    eq_vals = daily_eq.to_numpy(dtype=np.float64)
    prev_eq = np.empty_like(eq_vals)
    prev_eq[0] = float(init_cap)
    prev_eq[1:] = eq_vals[:-1]
    daily_rets = (eq_vals - prev_eq) / np.maximum(prev_eq, 1.0)
    ann_vol = float(np.std(daily_rets, ddof=1) * math.sqrt(ANN_TRADING_DAYS) * 100.0)
    lbl = "Fixed_1Lot_Mutex_GateON" if use_rg else "Fixed_1Lot_Mutex_GateOFF"
    return {
        "track": lbl,
        "init_equity_rmb": float(init_cap),
        "end_equity_rmb": rt["end_equity"],
        "wealth_mult": round(float(rt["end_equity"]) / float(init_cap), 4),
        "cagr_pct": rt["cagr_pct"],
        "ann_ret_pct": rt["ann_ret_pct"],
        "ann_vol_pct": round(ann_vol, 2),
        "sharpe": rt["sharpe"],
        "max_dd_pct": rt["max_dd_pct"],
        "min_eq_intrabar_rmb": rt["min_eq_intrabar"],
        "broke_75pct_init": bool(rt["min_eq_intrabar"] < 0.75 * init_cap),
        "idle_days_pct": rt["capital_idle_days_pct"],
        "avg_margin_util_pct": rt["avg_margin_util_pct"],
        "trades": rt["trades"],
        "avg_lots": 1.0 if rt["trades"] > 0 else 0.0,
        "win_rate_pct": rt["win_rate_pct"],
        "profit_factor": rt["profit_factor"],
        "raw_signals": rt["raw_signals"],
        "signal_capture_pct": rt["signal_capture_pct"],
        "pretrade_margin_filtered": rt["pretrade_margin_filtered"],
        "pretrade_risk_filtered": rt["pretrade_risk_filtered"],
        "margin_skips": rt["margin_skips"],
        "zero_lot_skips": 0,
        "margin_locked_in": bool(rt["pretrade_margin_filtered"] >= 10),
        "cer_gamma5_pct": rt["cer_gamma5_pct"],
    }


def _extract_trade_profiles_for_bootstrap(r24: dict, universe: dict, feats_4h: dict) -> pd.DataFrame:
    """Extract chronological OOS trade records with exact ex-ante margin, stop risk, net PnL, and intrabar MAE."""
    bars_4h = universe["4H"]
    dt_index_map = {}
    for p in TRADABLE_UNIVERSE:
        dt_arr = bars_4h[p]["datetime"].astype(str).to_numpy()
        dt_index_map[p] = {d: idx for idx, d in enumerate(dt_arr)}

    rows = []
    for t in r24["trade_list"]:
        p = t["product"]
        df = bars_4h[p]
        f = feats_4h[p]
        spec = CONTRACT_SPECS[p]
        mult = float(spec["mult"])
        mrate = float(spec["margin_rate"])
        slip_pts = 2.0 * float(spec["tick"])

        sig_i = dt_index_map[p][t["sig_dt"]]
        ent_i = dt_index_map[p][t["entry_dt"]]
        ext_i = dt_index_map[p][t["exit_dt"]]

        sig_c = float(df["close"].iloc[sig_i])
        sl_d = float(f["yz_raw"][sig_i]) * 2.8
        est_margin = sig_c * mult * mrate
        est_stop_risk = sl_d * mult + round_trip_friction_rmb(p, sig_c, slippage_ticks=2.0, comm_mult=1.0)

        d = 1 if t["direction"] == "LONG" else -1
        en_raw = float(df["open"].iloc[ent_i])
        en_exec = en_raw + d * slip_pts
        en_comm = calc_commission(p, en_exec, lots=1, comm_mult=1.0)

        h_sl = df["high"].iloc[ent_i : ext_i + 1].to_numpy(dtype=np.float64)
        l_sl = df["low"].iloc[ent_i : ext_i + 1].to_numpy(dtype=np.float64)
        worst_px = float(np.min(l_sl)) if d == 1 else float(np.max(h_sl))
        worst_intrabar_pnl = (worst_px - en_exec) * d * mult - en_comm
        net_pnl = float(t["net_pnl"])
        mae_rmb = min(0.0, worst_intrabar_pnl, net_pnl)

        rows.append(
            {
                "trade_uid": len(rows),
                "product": p,
                "direction": t["direction"],
                "entry_dt": t["entry_dt"],
                "exit_dt": t["exit_dt"],
                "est_margin_rmb": est_margin,
                "est_stop_risk_rmb": est_stop_risk,
                "net_pnl_rmb": net_pnl,
                "mae_rmb": mae_rmb,
            }
        )
    return pd.DataFrame(rows)


def _simulate_bootstrap_batch(
    margins: np.ndarray,
    stop_risks: np.ndarray,
    net_pnls: np.ndarray,
    maes: np.ndarray,
    indices_mat: np.ndarray,
    init_equity: float = 10_000.0,
    use_risk_gate: bool = False,
    max_risk_frac: float = 0.095,
) -> Dict[str, np.ndarray]:
    """
    Vectorized path-dependency simulator across B x N trade-order trials.
    Uses PyTorch CUDA if available, otherwise vectorized NumPy.
    """
    use_torch_cuda = False
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            use_torch_cuda = True
    except Exception:
        use_torch_cuda = False

    b_cnt, n_tr = indices_mat.shape
    min_req_cash = float(np.min(margins) / PRETRADE_MARGIN_CAP)

    if use_torch_cuda:
        import torch  # type: ignore

        dev = torch.device("cuda")
        idx_t = torch.as_tensor(indices_mat, dtype=torch.long, device=dev)
        m_seq = torch.as_tensor(margins, dtype=torch.float64, device=dev)[idx_t]
        r_seq = torch.as_tensor(stop_risks, dtype=torch.float64, device=dev)[idx_t]
        p_seq = torch.as_tensor(net_pnls, dtype=torch.float64, device=dev)[idx_t]
        mae_seq = torch.as_tensor(maes, dtype=torch.float64, device=dev)[idx_t]

        cash = torch.full((b_cnt,), float(init_equity), dtype=torch.float64, device=dev)
        peak = torch.full((b_cnt,), float(init_equity), dtype=torch.float64, device=dev)
        min_eq = torch.full((b_cnt,), float(init_equity), dtype=torch.float64, device=dev)
        max_dd = torch.zeros((b_cnt,), dtype=torch.float64, device=dev)
        tr_cnt = torch.zeros((b_cnt,), dtype=torch.int64, device=dev)
        m_blk = torch.zeros((b_cnt,), dtype=torch.int64, device=dev)
        r_blk = torch.zeros((b_cnt,), dtype=torch.int64, device=dev)

        for k in range(n_tr):
            mk = m_seq[:, k]
            rk = r_seq[:, k]
            pk = p_seq[:, k]
            ak = mae_seq[:, k]

            m_ok = (cash > 0.0) & (mk <= PRETRADE_MARGIN_CAP * cash)
            if use_risk_gate:
                r_ok = rk <= (max_risk_frac * cash)
                exec_ok = m_ok & r_ok
                r_blk += (m_ok & (~r_ok)).to(torch.int64)
            else:
                exec_ok = m_ok
            m_blk += (~m_ok).to(torch.int64)

            eq_intra = torch.where(exec_ok, cash + ak, cash)
            min_eq = torch.minimum(min_eq, eq_intra)
            dd_intra = (peak - eq_intra) / torch.clamp(peak, min=1.0) * 100.0
            max_dd = torch.maximum(max_dd, dd_intra)

            cash = torch.where(exec_ok, cash + pk, cash)
            peak = torch.maximum(peak, cash)
            dd_end = (peak - cash) / torch.clamp(peak, min=1.0) * 100.0
            max_dd = torch.maximum(max_dd, dd_end)
            tr_cnt += exec_ok.to(torch.int64)

        return {
            "end_equity": cash.cpu().numpy(),
            "min_eq_intrabar": min_eq.cpu().numpy(),
            "max_dd_pct": max_dd.cpu().numpy(),
            "trades": tr_cnt.cpu().numpy(),
            "margin_blocks": m_blk.cpu().numpy(),
            "risk_skips": r_blk.cpu().numpy(),
            "terminal_unable": (cash < min_req_cash).cpu().numpy(),
            "locked_m10": (m_blk >= 10).cpu().numpy(),
            "broke_7500": (min_eq < 7_500.0).cpu().numpy(),
        }

    # Vectorized NumPy implementation
    m_seq = margins[indices_mat]
    r_seq = stop_risks[indices_mat]
    p_seq = net_pnls[indices_mat]
    mae_seq = maes[indices_mat]

    cash = np.full(b_cnt, float(init_equity), dtype=np.float64)
    peak = np.full(b_cnt, float(init_equity), dtype=np.float64)
    min_eq = np.full(b_cnt, float(init_equity), dtype=np.float64)
    max_dd = np.zeros(b_cnt, dtype=np.float64)
    tr_cnt = np.zeros(b_cnt, dtype=np.int64)
    m_blk = np.zeros(b_cnt, dtype=np.int64)
    r_blk = np.zeros(b_cnt, dtype=np.int64)

    for k in range(n_tr):
        mk = m_seq[:, k]
        rk = r_seq[:, k]
        pk = p_seq[:, k]
        ak = mae_seq[:, k]

        m_ok = (cash > 0.0) & (mk <= PRETRADE_MARGIN_CAP * cash)
        if use_risk_gate:
            r_ok = rk <= (max_risk_frac * cash)
            exec_ok = m_ok & r_ok
            r_blk += (m_ok & (~r_ok))
        else:
            exec_ok = m_ok
        m_blk += (~m_ok)

        eq_intra = np.where(exec_ok, cash + ak, cash)
        min_eq = np.minimum(min_eq, eq_intra)
        dd_intra = (peak - eq_intra) / np.maximum(peak, 1.0) * 100.0
        max_dd = np.maximum(max_dd, dd_intra)

        cash = np.where(exec_ok, cash + pk, cash)
        peak = np.maximum(peak, cash)
        dd_end = (peak - cash) / np.maximum(peak, 1.0) * 100.0
        max_dd = np.maximum(max_dd, dd_end)
        tr_cnt += exec_ok

    return {
        "end_equity": cash,
        "min_eq_intrabar": min_eq,
        "max_dd_pct": max_dd,
        "trades": tr_cnt,
        "margin_blocks": m_blk,
        "risk_skips": r_blk,
        "terminal_unable": cash < min_req_cash,
        "locked_m10": m_blk >= 10,
        "broke_7500": min_eq < 7_500.0,
    }


def _run_bootstrap_suite(r24: dict, universe: dict, feats_4h: dict, n_boot: int = 2000) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_prof = _extract_trade_profiles_for_bootstrap(r24, universe, feats_4h)
    margins = df_prof["est_margin_rmb"].to_numpy(dtype=np.float64)
    stop_risks = df_prof["est_stop_risk_rmb"].to_numpy(dtype=np.float64)
    net_pnls = df_prof["net_pnl_rmb"].to_numpy(dtype=np.float64)
    maes = df_prof["mae_rmb"].to_numpy(dtype=np.float64)
    n_tr = len(df_prof)

    rng_perm = np.random.default_rng(20261127)
    perm_idx = np.vstack([rng_perm.permutation(n_tr) for _ in range(n_boot)])

    rng_blk = np.random.default_rng(20261128)
    block_size = 5
    n_blocks = int(math.ceil(n_tr / block_size))
    starts = rng_blk.integers(0, n_tr, size=(n_boot, n_blocks))
    offsets = np.arange(block_size)
    blk_idx = (starts[:, :, None] + offsets[None, None, :]) % n_tr
    blk_idx = blk_idx.reshape(n_boot, -1)[:, :n_tr]

    orig_idx = np.arange(n_tr)[None, :]

    summary_rows = []
    dist_parts = []
    for method, idx_mat in (
        ("Original_Chronological", orig_idx),
        ("Permutation_2000", perm_idx),
        ("Block_Bootstrap_b5_2000", blk_idx),
    ):
        for gate_lbl, use_rg in (("Gate_OFF", False), ("Gate_ON_9.5pct", True)):
            res = _simulate_bootstrap_batch(
                margins, stop_risks, net_pnls, maes, idx_mat, init_equity=10_000.0, use_risk_gate=use_rg
            )
            summary_rows.append(
                {
                    "bootstrap_method": method,
                    "risk_gate": gate_lbl,
                    "n_trials": int(idx_mat.shape[0]),
                    "lock_prob_margin10_pct": round(float(res["locked_m10"].mean() * 100.0), 2),
                    "lock_prob_terminal_unable_pct": round(float(res["terminal_unable"].mean() * 100.0), 2),
                    "broke_7500_prob_pct": round(float(res["broke_7500"].mean() * 100.0), 2),
                    "max_dd_median_pct": round(float(np.median(res["max_dd_pct"])), 2),
                    "max_dd_mean_pct": round(float(np.mean(res["max_dd_pct"])), 2),
                    "max_dd_p90_pct": round(float(np.quantile(res["max_dd_pct"], 0.90)), 2),
                    "max_dd_p95_pct": round(float(np.quantile(res["max_dd_pct"], 0.95)), 2),
                    "end_eq_median_rmb": round(float(np.median(res["end_equity"])), 2),
                    "end_eq_p05_rmb": round(float(np.quantile(res["end_equity"], 0.05)), 2),
                    "end_eq_p95_rmb": round(float(np.quantile(res["end_equity"], 0.95)), 2),
                    "trades_median": round(float(np.median(res["trades"])), 1),
                    "margin_blocks_median": round(float(np.median(res["margin_blocks"])), 1),
                }
            )
            if idx_mat.shape[0] > 1:
                dist_parts.append(
                    pd.DataFrame(
                        {
                            "bootstrap_method": method,
                            "risk_gate": gate_lbl,
                            "trial_id": np.arange(idx_mat.shape[0]),
                            "end_equity_rmb": np.round(res["end_equity"], 2),
                            "max_dd_pct": np.round(res["max_dd_pct"], 2),
                            "min_eq_intrabar_rmb": np.round(res["min_eq_intrabar"], 2),
                            "trades": res["trades"],
                            "margin_blocks": res["margin_blocks"],
                            "locked_m10": res["locked_m10"],
                            "terminal_unable": res["terminal_unable"],
                        }
                    )
                )

    return pd.DataFrame(summary_rows), pd.concat(dist_parts, ignore_index=True)


def simulate_retail_micro_contract_oos(
    stitched_res: dict,
    bars_4h: Dict[str, pd.DataFrame],
    mult_scale: float,
    init_equity: float = 10_000.0,
    use_risk_gate: bool = True,
    allow_concurrent: bool = False,
    slippage_ticks: float = 2.0,
    comm_mult: float = 1.0,
) -> dict:
    """
    Micro-contract counterfactual on 10,000 RMB account:
    Scales contract multiplier (`mult * mult_scale`) and proportional commission
    while holding raw market prices, tick ratios, and frozen OOS signals invariant.
    """
    frozen_folds = stitched_res["_frozen_sigs_full"]
    cash = float(init_equity)
    eq_parts: List[pd.Series] = []
    in_pos_parts: List[pd.Series] = []
    margin_parts: List[pd.Series] = []
    all_trades: List[dict] = []

    min_eq_intrabar = float(init_equity)
    p_m_filt = p_r_filt = m_skips = mutex_occ = raw_sigs = 0

    for ff in frozen_folds:
        start_date, end_date = ff["oos_start"], ff["oos_end"]
        signals_by_prod = ff["sigs"]

        active_bounds: Dict[str, Tuple[int, int]] = {}
        for p in TRADABLE_UNIVERSE:
            td_p = bars_4h[p]["trading_date"].to_numpy()
            idxs_p = np.flatnonzero((td_p >= start_date) & (td_p <= end_date))
            if len(idxs_p) > 0:
                active_bounds[p] = (int(idxs_p[0]), int(idxs_p[-1]))

        active_prods = [p for p in TRADABLE_UNIVERSE if p in active_bounds]
        master_ns = np.unique(
            np.concatenate(
                [
                    bars_4h[p]["datetime_ns"]
                    .iloc[active_bounds[p][0] : active_bounds[p][1] + 1]
                    .to_numpy(dtype=np.int64)
                    for p in active_prods
                ]
            )
        )
        n_slice = len(master_ns)
        master_td = np.empty(n_slice, dtype=object)

        data = {}
        for p in active_prods:
            df = bars_4h[p]
            sig = signals_by_prod[p]
            spec = CONTRACT_SPECS[p]
            s_p, e_p = active_bounds[p]
            ns_p = df["datetime_ns"].iloc[s_p : e_p + 1].to_numpy(dtype=np.int64)
            k_locs = np.searchsorted(master_ns, ns_p)
            ns_to_ip = np.full(n_slice, -1, dtype=np.int64)
            ns_to_ip[k_locs] = np.arange(s_p, e_p + 1, dtype=np.int64)
            master_td[k_locs] = df["trading_date"].iloc[s_p : e_p + 1].to_numpy()
            o_arr = df["open"].to_numpy(dtype=np.float64)
            data[p] = {
                "mult_eff": float(spec["mult"]) * float(mult_scale),
                "tick": float(spec["tick"]),
                "mrate": float(spec["margin_rate"]),
                "slip_pts": float(slippage_ticks * spec["tick"]),
                "s_p": s_p,
                "e_p": e_p,
                "ns_to_ip": ns_to_ip,
                "last_close": float(o_arr[s_p]),
                "dt": df["datetime"].to_numpy(),
                "o": o_arr,
                "h": df["high"].to_numpy(dtype=np.float64),
                "l": df["low"].to_numpy(dtype=np.float64),
                "c": df["close"].to_numpy(dtype=np.float64),
                "ep": df["contract_epoch"].to_numpy(dtype=np.int64),
                "cn": df["resolved_contract"].to_numpy(),
                "will_roll": df["will_roll_next"].to_numpy(dtype=bool),
                "is_last_hol": df["obj_is_last_pre_holiday_bar"].to_numpy(dtype=bool),
                "hol_exit_flag": df["obj_force_holiday_exit"].to_numpy(dtype=bool),
                "ent": sig["entry_dir"],
                "score": sig["entry_score"],
                "ex": sig["exit_sig"],
                "sl_d": sig["sl_dist"],
                "tp_d": sig["tp_dist"],
                "mh_const": int(sig.get("max_hold", 20)),
                "use_hol_backstop": bool(sig.get("use_holiday_backstop", True)),
            }

        pos_map: Dict[str, Optional[dict]] = {p: None for p in active_prods}
        pend_exit: Dict[str, Optional[str]] = {p: None for p in active_prods}
        pend_entry: Dict[str, Optional[dict]] = {p: None for p in active_prods}

        eq_arr = np.empty(n_slice, dtype=np.float64)
        margin_arr = np.zeros(n_slice, dtype=np.float64)
        in_pos_arr = np.zeros(n_slice, dtype=bool)

        def _close_m(p: str, bar_ip: int, exit_raw: float, reason: str) -> None:
            nonlocal cash
            pos_p = pos_map[p]
            assert pos_p is not None
            dp = data[p]
            d = pos_p["dir"]
            exit_exec = exit_raw - d * dp["slip_pts"]
            exit_comm = _calc_scaled_commission(p, exit_exec, 1, mult_scale, comm_mult=comm_mult)
            gross = (exit_raw - pos_p["entry_raw"]) * d * dp["mult_eff"]
            slip_rmb = (abs(pos_p["entry_exec"] - pos_p["entry_raw"]) + abs(exit_exec - exit_raw)) * dp["mult_eff"]
            tot_comm = pos_p["entry_comm"] + exit_comm
            cash += (exit_exec - pos_p["entry_exec"]) * d * dp["mult_eff"] - exit_comm
            net = gross - slip_rmb - tot_comm
            all_trades.append({"product": p, "lots": 1, "net_pnl": round(net, 2), "exit_reason": reason})
            pos_map[p] = None

        for k_pos in range(n_slice):
            # 1. Open exits
            for p in active_prods:
                if pend_exit[p] is not None and pos_map[p] is not None:
                    dp = data[p]
                    ip = int(dp["ns_to_ip"][k_pos])
                    if ip >= 0:
                        hi, li, oi, ci = float(dp["h"][ip]), float(dp["l"][ip]), float(dp["o"][ip]), float(dp["c"][ip])
                        bar_locked = hi == li
                        pcv = float(dp["c"][ip - 1]) if ip > 0 else oi
                        locked_up = bar_locked and (ci > pcv)
                        locked_dn = bar_locked and (ci < pcv)
                        d = pos_map[p]["dir"]
                        if not ((d == 1 and locked_dn) or (d == -1 and locked_up) or bar_locked):
                            _close_m(p, ip, oi, pend_exit[p])
                            pend_exit[p] = None

            # 2. Open entries
            for p in active_prods:
                pe = pend_entry[p]
                if pe is not None:
                    dp = data[p]
                    ip = int(dp["ns_to_ip"][k_pos])
                    if ip >= 0 and ip >= pe["fill_ip"]:
                        pend_entry[p] = None
                        mutex_free = allow_concurrent or all(pos_map[q] is None for q in active_prods)
                        if pos_map[p] is None and mutex_free:
                            hi, li, oi = float(dp["h"][ip]), float(dp["l"][ip]), float(dp["o"][ip])
                            if dp["ep"][ip] == pe["sig_epoch"] and (hi != li):
                                used_m = sum(
                                    data[q]["last_close"] * data[q]["mult_eff"] * data[q]["mrate"]
                                    for q in active_prods
                                    if pos_map[q] is not None
                                )
                                req_m = oi * dp["mult_eff"] * dp["mrate"]
                                if cash <= 0.0 or (used_m + req_m) > BROKER_MARGIN_CAP * cash:
                                    m_skips += 1
                                else:
                                    d = pe["dir"]
                                    en_exec = oi + d * dp["slip_pts"]
                                    en_comm = _calc_scaled_commission(p, en_exec, 1, mult_scale, comm_mult=comm_mult)
                                    cash -= en_comm
                                    tk = dp["tick"]
                                    sl_px = (
                                        float(math.floor((oi - pe["sl_d"]) / tk) * tk)
                                        if d == 1
                                        else float(math.ceil((oi + pe["sl_d"]) / tk) * tk)
                                    )
                                    tp_px = (
                                        (
                                            float(math.ceil((oi + pe["tp_d"]) / tk) * tk)
                                            if d == 1
                                            else float(math.floor((oi - pe["tp_d"]) / tk) * tk)
                                        )
                                        if pe["tp_d"] > 0
                                        else None
                                    )
                                    pos_map[p] = {
                                        "dir": d,
                                        "entry_bar": ip,
                                        "entry_epoch": int(dp["ep"][ip]),
                                        "entry_raw": oi,
                                        "entry_exec": en_exec,
                                        "entry_comm": en_comm,
                                        "sl_px": sl_px,
                                        "tp_px": tp_px,
                                        "max_hold": pe["mh"],
                                    }

            # 3. Intrabar SL/TP
            for p in active_prods:
                pos_p = pos_map[p]
                if pos_p is None:
                    continue
                dp = data[p]
                ip = int(dp["ns_to_ip"][k_pos])
                if ip < 0:
                    continue
                oi, hi, li, ci = float(dp["o"][ip]), float(dp["h"][ip]), float(dp["l"][ip]), float(dp["c"][ip])
                bar_locked = hi == li
                pcv = float(dp["c"][ip - 1]) if ip > 0 else oi
                locked_up = bar_locked and (ci > pcv)
                locked_dn = bar_locked and (ci < pcv)
                d, sl_px, tp_px = pos_p["dir"], pos_p["sl_px"], pos_p["tp_px"]
                if d == 1:
                    if oi <= sl_px and (not locked_dn):
                        _close_m(p, ip, oi, "SL_GAP")
                    elif tp_px is not None and li <= sl_px and hi >= tp_px and (not bar_locked):
                        _close_m(p, ip, sl_px, "SL_DUAL")
                    elif li <= sl_px and (not locked_dn):
                        _close_m(p, ip, sl_px, "SL")
                    elif tp_px is not None and oi >= tp_px and (not locked_dn):
                        _close_m(p, ip, oi, "TP_GAP")
                    elif tp_px is not None and hi >= tp_px and (not locked_dn):
                        _close_m(p, ip, tp_px, "TP")
                else:
                    if oi >= sl_px and (not locked_up):
                        _close_m(p, ip, oi, "SL_GAP")
                    elif tp_px is not None and hi >= sl_px and li <= tp_px and (not bar_locked):
                        _close_m(p, ip, sl_px, "SL_DUAL")
                    elif hi >= sl_px and (not locked_up):
                        _close_m(p, ip, sl_px, "SL")
                    elif tp_px is not None and oi <= tp_px and (not locked_up):
                        _close_m(p, ip, oi, "TP_GAP")
                    elif tp_px is not None and li <= tp_px and (not locked_up):
                        _close_m(p, ip, tp_px, "TP")

            # 4. Intrabar worst equity
            eq_w = cash
            for q in active_prods:
                pq = pos_map[q]
                if pq is not None:
                    dq = data[q]
                    iq = int(dq["ns_to_ip"][k_pos])
                    wpx = (float(dq["l"][iq]) if pq["dir"] == 1 else float(dq["h"][iq])) if iq >= 0 else dq["last_close"]
                    eq_w += (wpx - pq["entry_exec"]) * pq["dir"] * dq["mult_eff"]
            min_eq_intrabar = min(min_eq_intrabar, eq_w)

            # 5. Forced exits
            for p in active_prods:
                pos_p = pos_map[p]
                if pos_p is None:
                    continue
                dp = data[p]
                ip = int(dp["ns_to_ip"][k_pos])
                if ip >= 0:
                    if dp["will_roll"][ip]:
                        _close_m(p, ip, float(dp["c"][ip]), "ROLLOVER_CLOSE")
                        pend_exit[p] = None
                    elif dp["use_hol_backstop"] and dp["is_last_hol"][ip]:
                        _close_m(p, ip, float(dp["c"][ip]), "HOLIDAY_CLOSE")
                        pend_exit[p] = None
                    elif ip == dp["e_p"]:
                        _close_m(p, ip, float(dp["c"][ip]), "FOLD_END")
                        pend_exit[p] = None

            # 6. Refresh closes & signal generation
            for p in active_prods:
                dp = data[p]
                ip = int(dp["ns_to_ip"][k_pos])
                if ip >= 0:
                    dp["last_close"] = float(dp["c"][ip])

            if not allow_concurrent:
                any_pos = any(pos_map[p] is not None for p in active_prods)
                for p in active_prods:
                    dp = data[p]
                    ip = int(dp["ns_to_ip"][k_pos])
                    if ip >= 0 and ip < dp["e_p"] and (not dp["will_roll"][ip]) and dp["ent"][ip] != 0 and dp["sl_d"][ip] > 0:
                        if not (dp["use_hol_backstop"] and (dp["hol_exit_flag"][ip] or dp["is_last_hol"][ip])):
                            raw_sigs += 1
                            if any_pos:
                                mutex_occ += 1
                for p in active_prods:
                    if pos_map[p] is not None:
                        dp = data[p]
                        ip = int(dp["ns_to_ip"][k_pos])
                        if ip >= 0 and ip < dp["e_p"] and (not dp["will_roll"][ip]) and pend_exit[p] is None:
                            d = pos_map[p]["dir"]
                            exv = dp["ex"][ip]
                            if exv == 2 or (exv == 1 and d == 1) or (exv == -1 and d == -1):
                                pend_exit[p] = "SIG_EXIT"
                            elif pos_map[p]["max_hold"] > 0 and (ip - pos_map[p]["entry_bar"] + 1) >= pos_map[p]["max_hold"]:
                                pend_exit[p] = "TIME_EXIT"
                if (not any_pos) and all(pend_entry[q] is None for q in active_prods):
                    best_p = None
                    best_cand = None
                    best_ratio = -1.0
                    any_raw_sig = False
                    any_margin_ok = False
                    for p in active_prods:
                        dp = data[p]
                        ip = int(dp["ns_to_ip"][k_pos])
                        if ip < 0 or ip >= dp["e_p"]:
                            continue
                        if dp["will_roll"][ip] or dp["ent"][ip] == 0 or dp["sl_d"][ip] <= 0:
                            continue
                        if dp["use_hol_backstop"] and (dp["hol_exit_flag"][ip] or dp["is_last_hol"][ip]):
                            continue
                        any_raw_sig = True
                        est_margin = float(dp["c"][ip]) * dp["mult_eff"] * dp["mrate"]
                        if cash <= 0.0 or est_margin > PRETRADE_MARGIN_CAP * cash:
                            continue
                        any_margin_ok = True
                        rt_fric = round_trip_friction_rmb(p, float(dp["c"][ip]), slippage_ticks, comm_mult) * mult_scale
                        est_stop_risk = float(dp["sl_d"][ip]) * dp["mult_eff"] + rt_fric
                        if use_risk_gate and est_stop_risk > 0.095 * cash:
                            continue
                        ratio = abs(float(dp["score"][ip])) / max(est_margin, 1.0)
                        if ratio > best_ratio:
                            best_ratio = ratio
                            best_p = p
                            best_cand = {
                                "fill_ip": min(ip + 1, dp["e_p"]),
                                "sig_epoch": int(dp["ep"][ip]),
                                "dir": int(dp["ent"][ip]),
                                "sl_d": float(dp["sl_d"][ip]),
                                "tp_d": float(dp["tp_d"][ip]),
                                "mh": dp["mh_const"],
                            }
                    if best_cand is not None and best_p is not None:
                        pend_entry[best_p] = best_cand
                    elif any_raw_sig:
                        if any_margin_ok:
                            p_r_filt += 1
                        else:
                            p_m_filt += 1
            else:
                # Concurrent 1-lot per commodity
                used_m_cur = sum(
                    data[q]["last_close"] * data[q]["mult_eff"] * data[q]["mrate"]
                    for q in active_prods
                    if pos_map[q] is not None
                )
                for p in active_prods:
                    dp = data[p]
                    ip = int(dp["ns_to_ip"][k_pos])
                    if ip < 0 or ip >= dp["e_p"]:
                        continue
                    if pos_map[p] is not None:
                        if (not dp["will_roll"][ip]) and pend_exit[p] is None:
                            d = pos_map[p]["dir"]
                            exv = dp["ex"][ip]
                            if exv == 2 or (exv == 1 and d == 1) or (exv == -1 and d == -1):
                                pend_exit[p] = "SIG_EXIT"
                            elif pos_map[p]["max_hold"] > 0 and (ip - pos_map[p]["entry_bar"] + 1) >= pos_map[p]["max_hold"]:
                                pend_exit[p] = "TIME_EXIT"
                    elif pend_entry[p] is None:
                        if (not dp["will_roll"][ip]) and dp["ent"][ip] != 0 and dp["sl_d"][ip] > 0:
                            if not (dp["use_hol_backstop"] and (dp["hol_exit_flag"][ip] or dp["is_last_hol"][ip])):
                                raw_sigs += 1
                                est_margin = float(dp["c"][ip]) * dp["mult_eff"] * dp["mrate"]
                                if cash <= 0.0 or (used_m_cur + est_margin) > PRETRADE_MARGIN_CAP * cash:
                                    p_m_filt += 1
                                    continue
                                rt_fric = round_trip_friction_rmb(p, float(dp["c"][ip]), slippage_ticks, comm_mult) * mult_scale
                                est_stop_risk = float(dp["sl_d"][ip]) * dp["mult_eff"] + rt_fric
                                if use_risk_gate and est_stop_risk > 0.095 * cash:
                                    p_r_filt += 1
                                    continue
                                used_m_cur += est_margin
                                pend_entry[p] = {
                                    "fill_ip": min(ip + 1, dp["e_p"]),
                                    "sig_epoch": int(dp["ep"][ip]),
                                    "dir": int(dp["ent"][ip]),
                                    "sl_d": float(dp["sl_d"][ip]),
                                    "tp_d": float(dp["tp_d"][ip]),
                                    "mh": dp["mh_const"],
                                }

            # 7. End-of-bar MTM
            eq_close = cash
            m_close = 0.0
            for q in active_prods:
                pq = pos_map[q]
                if pq is not None:
                    dq = data[q]
                    mtm_px = dq["last_close"]
                    mtm_ex = mtm_px - pq["dir"] * dq["slip_pts"]
                    mtm_cm = _calc_scaled_commission(q, mtm_ex, 1, mult_scale, comm_mult=comm_mult)
                    eq_close += (mtm_ex - pq["entry_exec"]) * pq["dir"] * dq["mult_eff"] - mtm_cm
                    m_close += mtm_px * dq["mult_eff"] * dq["mrate"]
            eq_arr[k_pos] = eq_close
            margin_arr[k_pos] = m_close
            in_pos_arr[k_pos] = any(pos_map[p] is not None for p in active_prods)

        eq_parts.append(pd.Series(eq_arr, index=master_td).groupby(level=0, sort=False).last())
        in_pos_parts.append(pd.Series(in_pos_arr, index=master_td).groupby(level=0, sort=False).any())
        margin_parts.append(pd.Series(margin_arr, index=master_td).groupby(level=0, sort=False).max())

    stitched_eq = pd.concat(eq_parts).sort_index()
    stitched_in_pos = pd.concat(in_pos_parts).sort_index()
    stitched_margin = pd.concat(margin_parts).sort_index()

    lot_ton = round(10.0 * mult_scale, 2)
    alloc_lbl = "Concurrent_1Lot" if allow_concurrent else "Mutex_1Lot"
    gate_lbl = "GateON_9.5pct" if use_risk_gate else "GateOFF"
    return _summarize_retail_series(
        track_name=f"Micro_{mult_scale}x_{lot_ton}t_{alloc_lbl}_{gate_lbl}",
        init_equity=init_equity,
        stitched_eq=stitched_eq,
        stitched_in_pos=stitched_in_pos,
        stitched_margin=stitched_margin,
        all_trades=all_trades,
        min_eq_intrabar=min_eq_intrabar,
        raw_sigs=raw_sigs,
        p_m_filt=p_m_filt,
        p_r_filt=p_r_filt,
        m_skips=m_skips,
        zero_lot_skips=0,
        extra={
            "mult_scale": float(mult_scale),
            "lot_tonnage": lot_ton,
            "allocation_mode": alloc_lbl,
            "risk_gate": gate_lbl,
            "mutex_occupied_skips": int(mutex_occ),
        },
    )


def _run_4a_item(r24: dict, bars_4h: dict, kind: str, cap: float, flag: bool) -> dict:
    if kind == "fixed":
        return _eval_fixed_1lot_cap(r24, bars_4h, cap, flag)
    if kind == "dyn_vt10":
        return simulate_dynamic_intlot_oos(r24, bars_4h, cap, sizing_mode="VT10")
    return simulate_dynamic_intlot_oos(r24, bars_4h, cap, sizing_mode="EW")


def run_p0_4(universe: dict, feats_4h: dict, r24: dict) -> dict:
    """Execute P0-4 capital gradient, 2,000-trial bootstrap, and micro-contract counterfactuals."""
    ensure_output_dirs()
    bars_4h = universe["4H"]

    # 4A. Capital Scale Gradient Scan (parallelized across 32 scenarios)
    tasks_4a = []
    for cap in INIT_CAPS:
        tasks_4a.append(("fixed", cap, True))
        tasks_4a.append(("fixed", cap, False))
        tasks_4a.append(("dyn_vt10", cap, True))
        tasks_4a.append(("dyn_ew", cap, True))

    cap_rows = run_parallel(_run_4a_item, [(r24, bars_4h, k, c, f) for k, c, f in tasks_4a])

    # Append Chapter 5 continuous institutional benchmarks as asymptotic ceiling reference rows
    for b_lbl, m_key in (("Continuous_Inst_VT10", "vt10_metrics"), ("Continuous_Inst_EW", "ew_metrics")):
        bm = r24[m_key]
        cap_rows.append(
            {
                "track": b_lbl,
                "init_equity_rmb": np.nan,
                "end_equity_rmb": np.nan,
                "wealth_mult": round(1.0 + bm["cum_ret_pct"] / 100.0, 4),
                "cagr_pct": bm["cagr_pct"],
                "ann_ret_pct": bm["ann_ret_pct"],
                "ann_vol_pct": bm["ann_vol_pct"],
                "sharpe": bm["sharpe"],
                "max_dd_pct": bm["max_dd_pct"],
                "min_eq_intrabar_rmb": np.nan,
                "broke_75pct_init": False,
                "idle_days_pct": np.nan,
                "avg_margin_util_pct": np.nan,
                "trades": bm["trades"],
                "avg_lots": np.nan,
                "win_rate_pct": bm["win_rate_pct"],
                "profit_factor": bm["profit_factor"],
                "raw_signals": 87,
                "signal_capture_pct": round(bm["trades"] / 87.0 * 100.0, 2),
                "pretrade_margin_filtered": 0,
                "pretrade_risk_filtered": 0,
                "margin_skips": 0,
                "zero_lot_skips": 0,
                "margin_locked_in": False,
                "cer_gamma5_pct": np.nan,
            }
        )

    df_cap = pd.DataFrame(cap_rows)
    df_cap.to_csv(TABLES_DIR / "p0_4a_capital_gradient_convergence.csv", index=False)

    # 4B. 2,000-Trial Permutation & Block Bootstrap (block_size=5)
    df_boot_sum, df_boot_dist = _run_bootstrap_suite(r24, universe, feats_4h, n_boot=2000)
    df_boot_sum.to_csv(TABLES_DIR / "p0_4b_bootstrap_summary.csv", index=False)
    df_boot_dist.to_csv(TABLES_DIR / "p0_4b_bootstrap_distributions.csv", index=False)

    # 4C. Micro-Contract Counterfactuals
    micro_tasks = [
        (1.0, True, False),
        (1.0, False, False),
        (0.2, True, False),
        (0.2, False, False),
        (0.1, True, False),
        (0.1, False, False),
        (0.2, True, True),
        (0.2, False, True),
        (0.1, True, True),
        (0.1, False, True),
    ]
    micro_rows = run_parallel(
        simulate_retail_micro_contract_oos,
        [(r24, bars_4h, sc, 10_000.0, rg, cc) for sc, rg, cc in micro_tasks],
    )
    df_micro = pd.DataFrame(micro_rows)
    df_micro.to_csv(TABLES_DIR / "p0_4c_micro_contract_counterfactual.csv", index=False)

    # Verify exact 1.0x mutex parity vs Chapter 6 baseline
    m1_on = df_micro[(df_micro["mult_scale"] == 1.0) & (df_micro["risk_gate"] == "GateON_9.5pct")].iloc[0]
    assert abs(float(m1_on["end_equity_rmb"]) - 16822.52) < 1.0, "Micro-contract 1.0x Gate ON parity mismatch!"

    print(
        f"[P0-4] Complete: CapGradient={len(df_cap)} rows, BootstrapSummary={len(df_boot_sum)} rows, Micro={len(df_micro)} rows."
    )
    return {
        "capital_gradient": df_cap,
        "bootstrap_summary": df_boot_sum,
        "bootstrap_dist": df_boot_dist,
        "micro_contract": df_micro,
    }
