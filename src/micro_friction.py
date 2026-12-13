"""
paper_research/src/micro_friction.py
================================================================================
Non-proportional friction stress simulator for the 1/5 and 1/10 micro-contract
counterfactuals.

The published Table 10 Panel B scaled *everything* proportionally: contract
multiplier, commission and slippage all shrink together.  That is mechanically
convenient but ignores three frictions the referee raises:

  (i)   a wider bid-ask spread on a thinly traded micro contract,
  (ii)  per-lot clearing/declaration fees that are *fixed* per contract and do
        not shrink when the multiplier shrinks, and
  (iii) depth-driven non-fills.

This module ports the mutually-exclusive / concurrent bar-by-bar retail engine
verbatim from `p0_4_retail_counterfactuals.simulate_retail_micro_contract_oos`
and adds three parameters:

  `slippage_ticks`  one-way slippage in ticks (S0 uses 2, S5 uses 6);
  `rigid_frac`      share of the standard-contract *fixed* fee that stays
                    per-lot: 0 = fully proportional (old behaviour), 1 = the
                    fixed clearing/declaration fee is charged at the full
                    standard-contract level on every micro lot;
  `fill_prob`       probability that a signal actually fills (S4 uses 0.90);
  `delay_bars`      optional extra fill delay in bars.

With `rigid_frac = 0`, `fill_prob = 1`, `delay_bars = 0` and the same
`slippage_ticks` the module reproduces the legacy counterfactual exactly, which
is asserted in the driver before any scenario is run.
"""

from __future__ import annotations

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
    compute_crra_cer_pct,
)


def _commission_micro(prod: str, exec_px: float, mult_scale: float = 1.0,
                      rigid_frac: float = 0.0, comm_mult: float = 1.0) -> float:
    """
    Per-lot commission of the scaled contract.

    The proportional part (notional x fee rate) shrinks with the multiplier.
    The fixed per-lot part is charged at

        mult_scale + rigid_frac * (1 - mult_scale)

    of its standard-contract level, so `rigid_frac = 0` is the old fully
    proportional rule and `rigid_frac = 1` leaves the fixed fee untouched.
    """
    spec = CONTRACT_SPECS[prod]
    if spec["fee_mode"] == "ratio":
        ratio_part = exec_px * spec["mult"] * spec["fee_rate"]
        fixed_part = spec["fee_addon"]
    else:
        ratio_part = 0.0
        fixed_part = spec["fee_fixed"] + spec["fee_addon"]
    fixed_scale = mult_scale + rigid_frac * (1.0 - mult_scale)
    return float(comm_mult * (ratio_part * mult_scale + fixed_part * fixed_scale))


def _round_trip_friction_micro(prod: str, ref_px: float, mult_scale: float,
                               slippage_ticks: float, rigid_frac: float,
                               comm_mult: float = 1.0) -> float:
    spec = CONTRACT_SPECS[prod]
    comm_rt = 2.0 * _commission_micro(prod, ref_px, mult_scale, rigid_frac, comm_mult)
    slip_rt = 2.0 * slippage_ticks * spec["tick"] * spec["mult"] * mult_scale
    return float(comm_rt + slip_rt)


def _summarise(track_name, init_equity, stitched_eq, stitched_in_pos, stitched_margin,
               all_trades, min_eq_intrabar, raw_sigs, p_m_filt, p_r_filt, m_skips,
               mutex_occ, fill_misses, total_fills, mult_scale, lot_ton, alloc_lbl,
               gate_lbl, slippage_ticks, rigid_frac, fill_prob, delay_bars) -> dict:
    eq_vals = stitched_eq.to_numpy(dtype=np.float64)
    prev = np.empty_like(eq_vals)
    prev[0] = float(init_equity)
    prev[1:] = eq_vals[:-1]
    rets = (eq_vals - prev) / np.maximum(prev, 1.0)
    n_days = len(eq_vals)
    years = n_days / ANN_TRADING_DAYS
    sd = float(np.std(rets, ddof=1)) if n_days > 1 else 0.0
    sharpe = float(np.mean(rets) / sd * math.sqrt(ANN_TRADING_DAYS)) if sd > 1e-12 else 0.0
    peak = np.maximum.accumulate(np.insert(eq_vals, 0, float(init_equity)))[1:]
    dd = float(np.max((peak - eq_vals) / np.maximum(peak, 1.0)) * 100.0)
    pnls = np.array([t["net_pnl"] for t in all_trades], dtype=np.float64) if all_trades else np.zeros(0)
    gw = float(pnls[pnls > 0].sum()) if len(pnls) else 0.0
    gl = float(abs(pnls[pnls <= 0].sum())) if len(pnls) else 0.0
    return {
        "track": track_name,
        "init_equity_rmb": float(init_equity),
        "end_equity_rmb": round(float(eq_vals[-1]), 2),
        "cagr_pct": round(((eq_vals[-1] / init_equity) ** (1.0 / max(years, 0.05)) - 1.0) * 100.0, 2)
        if eq_vals[-1] > 0 else -100.0,
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(dd, 2),
        "min_eq_intrabar_rmb": round(float(min_eq_intrabar), 2),
        "trades": len(all_trades),
        "win_rate_pct": round(float((pnls > 0).mean() * 100.0), 2) if len(pnls) else 0.0,
        "profit_factor": round(gw / gl, 3) if gl > 1e-9 else (9.99 if gw > 0 else 0.0),
        "cer_gamma5_pct": round(float(compute_crra_cer_pct(rets, 5.0)), 2),
        "cer_gamma2_pct": round(float(compute_crra_cer_pct(rets, 2.0)), 2),
        "raw_signals": int(raw_sigs),
        "pretrade_margin_filtered": int(p_m_filt),
        "pretrade_risk_filtered": int(p_r_filt),
        "margin_skips": int(m_skips),
        "margin_locked_in": bool(float(min_eq_intrabar) < 0.75 * init_equity),
        "mutex_occupied_skips": int(mutex_occ),
        "fill_misses": int(fill_misses),
        "fill_miss_pct": round(100.0 * fill_misses / max(total_fills, 1), 2),
        "idle_days_pct": round(float((~stitched_in_pos.to_numpy(dtype=bool)).mean() * 100.0), 2),
        "mult_scale": float(mult_scale),
        "lot_tonnage": float(lot_ton),
        "allocation_mode": alloc_lbl,
        "risk_gate": gate_lbl,
        "slippage_ticks": float(slippage_ticks),
        "rigid_frac": float(rigid_frac),
        "fill_prob": float(fill_prob),
        "delay_bars": int(delay_bars),
        "daily_eq": stitched_eq,
    }


def simulate_micro_friction_oos(
    stitched_res: dict,
    bars_4h: Dict[str, pd.DataFrame],
    mult_scale: float,
    init_equity: float = 10_000.0,
    use_risk_gate: bool = True,
    allow_concurrent: bool = False,
    slippage_ticks: float = 2.0,
    comm_mult: float = 1.0,
    rigid_frac: float = 0.0,
    fill_prob: float = 1.0,
    delay_bars: int = 0,
    seed: int = 0,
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
    fill_misses = 0
    total_fills = 0

    for fold_i, ff in enumerate(frozen_folds):
        rng = np.random.default_rng(int(seed) * 100003 + fold_i)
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
            exit_comm = _commission_micro(p, exit_exec, mult_scale, rigid_frac, comm_mult)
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
                                total_fills += 1
                                if fill_prob < 1.0 and rng.random() >= fill_prob:
                                    fill_misses += 1
                                    continue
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
                                    en_comm = _commission_micro(p, en_exec, mult_scale, rigid_frac, comm_mult)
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
                        rt_fric = _round_trip_friction_micro(p, float(dp["c"][ip]), mult_scale, slippage_ticks, rigid_frac, comm_mult)
                        est_stop_risk = float(dp["sl_d"][ip]) * dp["mult_eff"] + rt_fric
                        if use_risk_gate and est_stop_risk > 0.095 * cash:
                            continue
                        ratio = abs(float(dp["score"][ip])) / max(est_margin, 1.0)
                        if ratio > best_ratio:
                            best_ratio = ratio
                            best_p = p
                            best_cand = {
                                "fill_ip": min(ip + 1 + delay_bars, dp["e_p"]),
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
                                rt_fric = _round_trip_friction_micro(p, float(dp["c"][ip]), mult_scale, slippage_ticks, rigid_frac, comm_mult)
                                est_stop_risk = float(dp["sl_d"][ip]) * dp["mult_eff"] + rt_fric
                                if use_risk_gate and est_stop_risk > 0.095 * cash:
                                    p_r_filt += 1
                                    continue
                                used_m_cur += est_margin
                                pend_entry[p] = {
                                    "fill_ip": min(ip + 1 + delay_bars, dp["e_p"]),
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
                    mtm_cm = _commission_micro(q, mtm_ex, mult_scale, rigid_frac, comm_mult)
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
    return _summarise(
        track_name=f"Micro_{mult_scale:g}x_{lot_ton:g}t_{alloc_lbl}_{gate_lbl}",
        init_equity=init_equity,
        stitched_eq=stitched_eq,
        stitched_in_pos=stitched_in_pos,
        stitched_margin=stitched_margin,
        all_trades=all_trades,
        min_eq_intrabar=min_eq_intrabar,
        raw_sigs=raw_sigs, p_m_filt=p_m_filt, p_r_filt=p_r_filt, m_skips=m_skips,
        mutex_occ=mutex_occ, fill_misses=fill_misses, total_fills=total_fills,
        mult_scale=mult_scale, lot_ton=lot_ton, alloc_lbl=alloc_lbl, gate_lbl=gate_lbl,
        slippage_ticks=slippage_ticks, rigid_frac=rigid_frac, fill_prob=fill_prob, delay_bars=delay_bars,
    )
