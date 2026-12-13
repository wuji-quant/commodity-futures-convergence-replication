"""
paper_research/src/retail_bootstrap.py
================================================================================
Full bar-by-bar signal-stream block bootstrap for the discrete small-account
simulator.

The previous (published) Table 10 Panel A resampled the 69 *isolated trades* and
rebuilt the equity curve from trade P&L.  That procedure ignores (i) the
bar-level mutual-exclusion competition between products, (ii) the pre-trade and
broker margin constraints, (iii) stop-loss / take-profit path dependence inside
bars, and (iv) the compounding of the account balance.  Its natural-order
baseline is 31,267 RMB whereas the bar-by-bar Table-9 simulator gives 4,793 RMB.

This module replaces it with a resampling scheme that operates on the
*trading-day* index of the full 4-product 4H opportunity stream and feeds every
resampled path unchanged through `simulate_retail_mutex_portfolio`, i.e. the
exact engine behind Table 9.

Synthetic-path construction
---------------------------
1. The 1,426 out-of-sample trading days are cut into contiguous blocks of `b`
   days by a circular bootstrap (each block start is uniform on [0, 1426) and
   blocks wrap around the calendar).
2. The concatenated 1,426-day sequence of (bars, signals) is spliced into a
   synthetic price path.  Inside a block the original OHLC shape is preserved
   *exactly* (every bar's high/low/close relative to its open is unchanged, so
   stop-loss and take-profit touches are identical to the original), and the
   whole block is multiplied by one scalar chosen so that its first open equals
   the previous block's last close.  The splice therefore introduces no
   artificial price jump.
3. The spliced path is one synthetic contract (`contract_epoch = 0`,
   `resolved_contract = "SYN"`), because a resampled path has no genuine
   rollover.  The original `will_roll_next` flags travel with their bars, so a
   position still closes before a genuine contract-switch jump inside a block.
4. The synthetic path is cut into the same twelve segment lengths as the
   walk-forward and each segment is run as a separate engine call with the cash
   balance carried forward, exactly as `run_retail_stitched_oos` does.  With the
   identity resampling (block = the day itself) this reproduces the published
   Table-9 terminal values to the cent.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from paper_research.src.academic_engine import (
    ANN_TRADING_DAYS,
    CONTRACT_SPECS,
    TRADABLE_UNIVERSE,
    compute_crra_cer_pct,
    simulate_retail_mutex_portfolio,
)

SIM_BASE_NS = 1_609_718_400_000_000_000  # 2021-01-04 00:00 UTC+8 in ns
BARS_PER_DAY = 2


# ==============================================================================
# 1. Pre-computation of the frozen opportunity stream
# ==============================================================================
def prepare_stream(universe_4h: Dict[str, pd.DataFrame], stitched: dict) -> dict:
    """
    Extract, for every product, the bar arrays and signal arrays of the 1,426
    out-of-sample days, plus the twelve segment lengths.
    """
    folds = stitched["_frozen_sigs_full"]

    # union trading dates across products over the OOS window, split by fold
    fold_days: List[np.ndarray] = []
    for ff in folds:
        td_ma = universe_4h[TRADABLE_UNIVERSE[0]]["trading_date"].to_numpy()
        m = (td_ma >= ff["oos_start"]) & (td_ma <= ff["oos_end"])
        fold_days.append(np.unique(td_ma[m]))
    all_days = np.concatenate(fold_days)
    n_days = len(all_days)
    day_index = {str(d): i for i, d in enumerate(all_days)}

    prods: Dict[str, dict] = {}
    for p in TRADABLE_UNIVERSE:
        df = universe_4h[p].reset_index(drop=True)
        td = df["trading_date"].to_numpy()
        day_of_bar = np.array([day_index.get(str(d), -1) for d in td], dtype=np.int64)
        keep = day_of_bar >= 0
        bidx = np.flatnonzero(keep)
        day_of_bar = day_of_bar[keep]

        # signals: each bar belongs to the fold that owns its trading date
        ent = np.zeros(len(df), dtype=np.int8)
        score = np.zeros(len(df), dtype=np.float64)
        ex = np.zeros(len(df), dtype=np.int8)
        sl = np.zeros(len(df), dtype=np.float64)
        tp = np.zeros(len(df), dtype=np.float64)
        tr = np.zeros(len(df), dtype=np.float64)
        ta = np.zeros(len(df), dtype=np.float64)
        mh = np.full(len(df), 20, dtype=np.int64)
        for ff in folds:
            sig = ff["sigs"][p]
            m = (td >= ff["oos_start"]) & (td <= ff["oos_end"])
            ent[m] = sig["entry_dir"][m]
            score[m] = sig["entry_score"][m]
            ex[m] = sig["exit_sig"][m]
            sl[m] = sig["sl_dist"][m]
            tp[m] = sig["tp_dist"][m]
            if "trail_dist" in sig:
                tr[m] = sig["trail_dist"][m]
            if "trail_activate_dist" in sig:
                ta[m] = sig["trail_activate_dist"][m]
            if "max_hold_arr" in sig and sig["max_hold_arr"] is not None:
                mh[m] = sig["max_hold_arr"][m]
            elif "max_hold" in sig:
                mh[m] = int(sig["max_hold"])

        # per-day bar slices (bars of a day are contiguous and ordered by time)
        cnt = np.zeros(n_days, dtype=np.int64)
        start = np.full(n_days, -1, dtype=np.int64)
        for d in range(n_days):
            sel = np.flatnonzero(day_of_bar == d)
            if len(sel):
                cnt[d] = len(sel)
                start[d] = sel[0]

        prods[p] = {
            "bars": bidx,
            "day_of_bar": day_of_bar,
            "cnt": cnt,
            "start": start,
            "o": df["open"].to_numpy(dtype=np.float64)[bidx],
            "h": df["high"].to_numpy(dtype=np.float64)[bidx],
            "l": df["low"].to_numpy(dtype=np.float64)[bidx],
            "c": df["close"].to_numpy(dtype=np.float64)[bidx],
            "half": df["half_id"].to_numpy(dtype=np.int64)[bidx],
            "will_roll": df["will_roll_next"].to_numpy(dtype=bool)[bidx],
            "is_last_hol": (df["obj_is_last_pre_holiday_bar"].to_numpy(dtype=bool)[bidx]
                            if "obj_is_last_pre_holiday_bar" in df.columns
                            else np.zeros(len(bidx), dtype=bool)),
            "hol_exit": (df["obj_force_holiday_exit"].to_numpy(dtype=bool)[bidx]
                         if "obj_force_holiday_exit" in df.columns
                         else np.zeros(len(bidx), dtype=bool)),
            "sig": {"entry_dir": ent[bidx], "entry_score": score[bidx], "exit_sig": ex[bidx],
                    "sl_dist": sl[bidx], "tp_dist": tp[bidx], "trail_dist": tr[bidx],
                    "trail_activate_dist": ta[bidx], "max_hold_arr": mh[bidx],
                    "max_hold": 20, "use_holiday_backstop": True},
        }

    tds, dt, ns = synthetic_calendar(n_days)
    return {"prods": prods, "all_days": all_days, "fold_days": fold_days, "n_days": n_days,
            "cal": (tds, dt, ns), "cal_tds": tds}


def synthetic_calendar(n_days: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic trading-date strings, datetime strings and ns stamps."""
    tds = pd.bdate_range("2021-01-04", periods=n_days).strftime("%Y-%m-%d").to_numpy()
    ns = np.empty(n_days * BARS_PER_DAY, dtype=np.int64)
    dt = np.empty(n_days * BARS_PER_DAY, dtype=object)
    for d in range(n_days):
        for hh in (0, 1):
            k = d * BARS_PER_DAY + hh
            ns[k] = SIM_BASE_NS + k * 3_600_000_000_000
            dt[k] = str(pd.Timestamp(ns[k], unit="ns")) + " (syn)"
    return tds, dt, ns


# ==============================================================================
# 2. Synthetic path construction
# ==============================================================================
def build_synthetic_path(pre: dict, src_days: np.ndarray, block_of_day: np.ndarray,
                         cal: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> Tuple[Dict[str, pd.DataFrame], Dict[str, dict]]:
    """
    Assemble the resampled 1,426-day bar/signal stream.

    `src_days[d]` is the original day index placed at synthetic day `d`;
    `block_of_day[d]` is the block id of synthetic day `d` (0, 1, 2, ...).
    """
    tds, dt, ns = cal
    bars_out: Dict[str, pd.DataFrame] = {}
    sigs_out: Dict[str, dict] = {}

    for p, P in pre["prods"].items():
        cnt = P["cnt"][src_days]
        start = P["start"][src_days]
        total = int(cnt.sum())
        off = np.concatenate([[0], np.cumsum(cnt)])
        idx = np.empty(total, dtype=np.int64)
        for k in range(int(cnt.max())):
            sel = cnt > k
            idx[off[:-1][sel] + k] = start[sel] + k

        day_of_bar = np.repeat(np.arange(len(src_days)), cnt)
        blk = block_of_day[day_of_bar]

        o = P["o"][idx]
        h = P["h"][idx]
        l = P["l"][idx]
        c = P["c"][idx]
        scale = np.ones(total, dtype=np.float64)
        prev_close = None
        for b_id in np.unique(blk):
            pos = np.flatnonzero(blk == b_id)
            if not len(pos):
                continue
            k = 1.0 if prev_close is None else prev_close / max(float(P["o"][idx[pos[0]]]), 1e-12)
            scale[pos] = k
            prev_close = k * float(P["c"][idx[pos[-1]]])

        bars_out[p] = pd.DataFrame({
            "trading_date": tds[day_of_bar],
            "datetime_ns": ns[day_of_bar * BARS_PER_DAY + P["half"][idx]],
            "datetime": dt[day_of_bar * BARS_PER_DAY + P["half"][idx]],
            "open": o * scale,
            "high": h * scale,
            "low": l * scale,
            "close": c * scale,
            "contract_epoch": np.zeros(total, dtype=np.int64),
            "resolved_contract": np.array(["SYN"] * total, dtype=object),
            "will_roll_next": P["will_roll"][idx],
            "obj_is_last_pre_holiday_bar": P["is_last_hol"][idx],
            "obj_force_holiday_exit": P["hol_exit"][idx],
        })
        sigs_out[p] = {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(P["o"]) else v)
                       for k, v in P["sig"].items()}
    return bars_out, sigs_out


# ==============================================================================
# 3. One bootstrap path through the Table-9 engine
# ==============================================================================
def run_path(pre: dict, bars: Dict[str, pd.DataFrame], sigs: Dict[str, dict],
             init_equity: float, use_risk_gate: bool, max_risk_frac: float = 0.095,
             pretrade_margin_cap: float = 0.78, broker_margin_cap: float = 0.85,
             segment_days: Optional[Sequence[int]] = None) -> dict:
    """Run the twelve Table-9 segments with the cash balance carried forward."""
    day_tds = pre["cal_tds"]
    if segment_days is None:
        segment_days = [len(fd) for fd in pre["fold_days"]]

    cash = float(init_equity)
    eq_parts, in_pos_parts, margin_parts = [], [], []
    all_trades: List[dict] = []
    min_eq = float(init_equity)
    max_dd_abs = 0.0
    m_skips = p_m_filt = p_r_filt = mutex_occ = raw_sigs = 0
    start = 0
    for seg in segment_days:
        s_date = str(day_tds[start])
        e_date = str(day_tds[min(start + seg - 1, len(day_tds) - 1)])
        r = simulate_retail_mutex_portfolio(
            bars, sigs, s_date, e_date, init_equity=cash,
            slippage_ticks=2.0, comm_mult=1.0, max_risk_frac=max_risk_frac,
            use_risk_gate=use_risk_gate,
            pretrade_margin_cap=pretrade_margin_cap, broker_margin_cap=broker_margin_cap,
        )
        deq = r["daily_eq"]
        cash = float(deq.iloc[-1])
        eq_parts.append(deq)
        in_pos_parts.append(r["daily_in_pos"])
        margin_parts.append(r["daily_margin"])
        all_trades.extend(r["trade_list"])
        min_eq = min(min_eq, float(r["min_eq_intrabar"]))
        m_skips += r["margin_skips"]
        p_m_filt += r["pretrade_margin_filtered"]
        p_r_filt += r["pretrade_risk_filtered"]
        mutex_occ += r["mutex_occupied_signals"]
        raw_sigs += r["total_raw_signals"]
        start += seg

    eq = pd.concat(eq_parts).sort_index()
    eqv = eq.to_numpy(dtype=np.float64)

    # ---- full-account lock-in: can the account open *any* product? ----------
    # Cheapest one-lot initial margin on each synthetic trading date, computed
    # from that date's closing prices. At cap c the account is fully locked out
    # on days with equity < cheapest_margin / c.
    margin_by_day = {}
    for p_, df_ in bars.items():
        spec = CONTRACT_SPECS[p_]
        c_ = df_["close"].to_numpy(dtype=np.float64)
        td_ = df_["trading_date"].to_numpy()
        m_ = c_ * spec["mult"] * spec["margin_rate"]
        for d_, v_ in zip(td_, m_):
            prev = margin_by_day.get(d_)
            margin_by_day[d_] = v_ if prev is None else min(prev, v_)
    days = [d for d in eq.index]
    cheapest = np.array([margin_by_day.get(d, np.nan) for d in days], dtype=np.float64)
    with np.errstate(invalid="ignore"):
        locked = eqv < (cheapest / pretrade_margin_cap)
        hard_locked = eqv < cheapest
    full_lock_any = bool(np.nansum(locked.astype(float)) > 0)
    full_lock_days = int(np.nansum(locked.astype(float)))
    hard_lock_any = bool(np.nansum(hard_locked.astype(float)) > 0)
    min_margin_rmb = float(np.nanmin(cheapest)) if np.isfinite(cheapest).any() else float("nan")
    prev = np.empty_like(eqv)
    prev[0] = float(init_equity)
    prev[1:] = eqv[:-1]
    rets = (eqv - prev) / np.maximum(prev, 1.0)
    peak = np.maximum.accumulate(np.insert(eqv, 0, float(init_equity)))[1:]
    dd = float(np.max((peak - eqv) / np.maximum(peak, 1.0)) * 100.0)
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = float(np.mean(rets) / sd * math.sqrt(ANN_TRADING_DAYS)) if sd > 1e-12 else 0.0
    return {
        "end_equity": float(eqv[-1]),
        "min_eq_intrabar": float(min_eq),
        "max_dd_pct": dd,
        "sharpe": sharpe,
        "cer_gamma5_pct": float(compute_crra_cer_pct(rets, 5.0)),
        "trades": len(all_trades),
        "win_rate_pct": float(100.0 * sum(1 for t in all_trades if float(t.get("net_pnl", 0.0)) > 0) / max(len(all_trades), 1)),
        "margin_skips": int(m_skips),
        "pretrade_margin_filtered": int(p_m_filt),
        "pretrade_risk_filtered": int(p_r_filt),
        "mutex_occupied_signals": int(mutex_occ),
        "raw_signals": int(raw_sigs),
        "daily_rets": rets,
        "full_lock_any": full_lock_any,
        "full_lock_days": full_lock_days,
        "hard_lock_any": hard_lock_any,
        "min_margin_rmb": min_margin_rmb,
    }


def min_open_margin(bars: Dict[str, pd.DataFrame]) -> float:
    """Smallest margin requirement (in RMB) across products at the final bar."""
    best = np.inf
    for p, df in bars.items():
        c = float(df["close"].iloc[-1])
        best = min(best, c * CONTRACT_SPECS[p]["mult"] * CONTRACT_SPECS[p]["margin_rate"])
    return float(best)


# ==============================================================================
# 4. Circular block bootstrap sampler
# ==============================================================================
def draw_blocks(n_days: int, block_len: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Circular block bootstrap day index and block id arrays of length n_days."""
    n_blocks = int(math.ceil(n_days / block_len))
    starts = rng.integers(0, n_days, size=n_blocks)
    src = np.concatenate([(np.arange(s, s + block_len) % n_days) for s in starts])[:n_days]
    blk = np.repeat(np.arange(n_blocks), block_len)[:n_days]
    return src.astype(np.int64), blk.astype(np.int64)
