"""
paper_research/src/causal_data_pipeline.py
================================================================================
Reusable, zero-lookahead causal data cleaning, rollover state machine, 4H session
synthesis, and read-only workspace snapshot verification utilities.

Strictly isolated inside `paper_research/`. Never modifies any files outside
`paper_research/`.
"""

import json
from datetime import date, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

BJ_TZ = timezone(timedelta(hours=8))

STANDARD_CLEAN_COLS: List[str] = [
    "datetime",
    "datetime_ns",
    "close_datetime",
    "close_ts_ns",
    "trading_date",
    "symbol",
    "underlying_symbol",
    "data_source",
    "causal_contract",
    "resolved_contract",
    "contract_epoch",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "open_oi",
    "close_oi",
    "is_rollover",
    "roll_detect_reason",
    "rollover_gap",
    "is_external_gap",
    "roll_factor",
    "cum_rollover_gap",
    "adj_open",
    "adj_high",
    "adj_low",
    "adj_close",
    "smooth_open",
    "smooth_high",
    "smooth_low",
    "smooth_close",
]


def _build_valid_hms() -> Dict[str, set]:
    hm_1m = set()
    hm_5m = set()
    hm_15m = set()
    hm_30m = {
        "09:00", "09:30", "10:00", "10:30", "11:00",
        "13:30", "14:00", "14:30", "21:00", "21:30", "22:00", "22:30",
    }
    hm_1h = {"09:00", "10:00", "11:00", "13:00", "14:00", "21:00", "22:00"}

    def add_range(s_hm: str, e_hm: str) -> None:
        sh, sm = map(int, s_hm.split(":"))
        eh, em = map(int, e_hm.split(":"))
        cur, end = sh * 60 + sm, eh * 60 + em
        while cur < end:
            hh, mm = divmod(cur, 60)
            s = f"{hh:02d}:{mm:02d}"
            hm_1m.add(s)
            if mm % 5 == 0:
                hm_5m.add(s)
            if mm % 15 == 0:
                hm_15m.add(s)
            cur += 1

    for s, e in [("09:00", "10:15"), ("10:30", "11:30"), ("13:30", "15:00"), ("21:00", "23:00")]:
        add_range(s, e)

    return {"1m": hm_1m, "5m": hm_5m, "15m": hm_15m, "30m": hm_30m, "1h": hm_1h}


STD_HMS = _build_valid_hms()
VALID_SC_1H_DAY_NIGHT_HM = {"09:00", "10:00", "11:00", "13:00", "14:00", "21:00", "22:00", "23:00"}
VALID_SC_1H_AFTER_MIDNIGHT_HM = {"00:00", "01:00", "02:00"}


# ==============================================================================
# 1. Read-Only Workspace Snapshot Guard
# ==============================================================================
def capture_workspace_snapshot(project_root: Path) -> Dict[str, dict]:
    """Capture size and mtime_ns of all protected pre-existing files outside paper_research/ and .agents/."""
    snap: Dict[str, dict] = {}
    for p in sorted(project_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(project_root).as_posix()
        top = rel.split("/")[0]
        if top in ("paper_research", ".agents", "__pycache__") or "/__pycache__/" in rel:
            continue
        st = p.stat()
        snap[rel] = {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    return snap


def verify_workspace_snapshot(project_root: Path, snapshot_path: Path) -> dict:
    """Assert zero additions, removals, or modifications in protected workspace paths."""
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Missing read-only baseline snapshot: {snapshot_path}")
    saved = json.loads(snapshot_path.read_text(encoding="utf-8"))
    current = capture_workspace_snapshot(project_root)

    added = sorted(set(current.keys()) - set(saved.keys()))
    removed = sorted(set(saved.keys()) - set(current.keys()))
    modified = sorted(
        k
        for k in (set(current.keys()) & set(saved.keys()))
        if current[k]["size"] != saved[k]["size"] or current[k]["mtime_ns"] != saved[k]["mtime_ns"]
    )
    if added or removed or modified:
        raise AssertionError(
            f"Read-only workspace violation! added={added[:5]}, removed={removed[:5]}, modified={modified[:5]}"
        )
    return {
        "checked_files": len(saved),
        "added": 0,
        "removed": 0,
        "modified": 0,
        "status": "PASS",
    }


# ==============================================================================
# 2. Timestamp Normalization, Historical Session Rules & Causal Trading Date
# ==============================================================================
def _next_weekday_str(d_str: str) -> str:
    d = date.fromisoformat(d_str) + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.isoformat()


def _ge_weekday_str(d_str: str) -> str:
    d = date.fromisoformat(d_str)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.isoformat()


def normalize_timestamp_bj(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize timestamps to Asia/Shanghai (UTC+8) string and int64 nanoseconds."""
    out = df.copy()
    if "datetime_ns" in out.columns and out["datetime_ns"].notna().all():
        ns = pd.to_numeric(out["datetime_ns"], errors="coerce")
        valid_ns = ns.notna() & (ns > 0)
        out = out[valid_ns].copy()
        out["datetime_ns"] = ns[valid_ns].astype(np.int64)
        dt_bj = pd.to_datetime(out["datetime_ns"], unit="ns", utc=True).dt.tz_convert(BJ_TZ)
        out["datetime"] = dt_bj.dt.strftime("%Y-%m-%d %H:%M:%S")
    else:
        parsed = pd.to_datetime(out["datetime"], errors="coerce")
        out = out[parsed.notna()].copy()
        parsed = parsed[parsed.notna()].dt.as_unit("ns")
        dt_bj = parsed.dt.tz_localize(BJ_TZ) if parsed.dt.tz is None else parsed.dt.tz_convert(BJ_TZ)
        out["datetime"] = dt_bj.dt.strftime("%Y-%m-%d %H:%M:%S")
        out["datetime_ns"] = dt_bj.astype("int64")
    return out


def compute_close_ts_ns(df: pd.DataFrame, freq: str, product: str) -> pd.Series:
    """Compute exact physical bar close timestamp in nanoseconds (UTC+8)."""
    dt_ns = df["datetime_ns"].astype(np.int64)
    if freq == "1m":
        return dt_ns + np.int64(60 * 1_000_000_000)
    if freq == "5m":
        return dt_ns + np.int64(300 * 1_000_000_000)
    if freq == "15m":
        return dt_ns + np.int64(900 * 1_000_000_000)
    if freq == "30m":
        hm = df["datetime"].str[11:16]
        offset_sec = np.where(hm == "10:00", 900, 1800)
        return dt_ns + offset_sec.astype(np.int64) * np.int64(1_000_000_000)
    if freq == "1h":
        hm = df["datetime"].str[11:16]
        dt_str = df["datetime"]
        half_hour = (
            (hm == "11:00")
            | ((hm == "02:00") & (product == "SC"))
            | ((hm == "23:00") & (product in ("MA", "FG", "SA")) & (dt_str < "2019-12-11"))
            | ((hm == "23:00") & (product == "M") & (dt_str < "2019-04-01"))
        )
        offset_sec = np.where(half_hour, 1800, 3600)
        return dt_ns + offset_sec.astype(np.int64) * np.int64(1_000_000_000)
    if freq == "1d":
        return dt_ns + np.int64(15 * 3600 * 1_000_000_000)
    raise ValueError(f"Unsupported freq: {freq}")


def check_valid_session_mask(dt_bj: pd.Series, dt_str: pd.Series, freq: str, product: str) -> pd.Series:
    """Validate legal Chinese commodity futures trading sessions including historical night-session regimes."""
    dow = dt_bj.dt.dayofweek
    hm = dt_bj.dt.strftime("%H:%M")

    if freq == "1d":
        return dow < 5

    if product == "SC" and freq == "1h":
        day_night = (dow < 5) & hm.isin(VALID_SC_1H_DAY_NIGHT_HM)
        after_mid = dow.isin([1, 2, 3, 4, 5]) & hm.isin(VALID_SC_1H_AFTER_MIDNIGHT_HM)
        return day_night | after_mid

    base_ok = (dow < 5) & hm.isin(STD_HMS[freq])

    # Historical night session 21:00-23:30 regimes:
    # - CZCE (MA, FG, SA): prior to 2019-12-11
    # - DCE (M): prior to 2019-04-01
    # - Note: EG (DCE, listed 2018-12-10) started night session 21:00-23:00 on 2019-03-29; never had 23:00 bars.
    if product in ("MA", "FG", "SA", "M"):
        cutoff = "2019-04-01" if product == "M" else "2019-12-11"
        pre_cut = (dt_str < cutoff) & (dow < 5)
        if freq == "1m":
            return base_ok | (pre_cut & (hm >= "23:00") & (hm <= "23:29"))
        if freq == "5m":
            return base_ok | (pre_cut & (hm >= "23:00") & (hm <= "23:25"))
        if freq == "15m":
            return base_ok | (pre_cut & hm.isin({"23:00", "23:15"}))
        if freq in ("30m", "1h"):
            return base_ok | (pre_cut & (hm == "23:00"))

    if product == "RB":
        pre16 = dt_str < "2016-05-04"
        if freq == "1h":
            return (
                base_ok
                | (pre16 & (dow < 5) & (hm == "23:00"))
                | (pre16 & dow.isin([1, 2, 3, 4, 5]) & (hm == "00:00"))
            )
        if freq == "30m":
            return (
                base_ok
                | (pre16 & (dow < 5) & hm.isin({"23:00", "23:30"}))
                | (pre16 & dow.isin([1, 2, 3, 4, 5]) & hm.isin({"00:00", "00:30"}))
            )
        if freq == "15m":
            return (
                base_ok
                | (pre16 & (dow < 5) & hm.isin({"23:00", "23:15", "23:30", "23:45"}))
                | (pre16 & dow.isin([1, 2, 3, 4, 5]) & hm.isin({"00:00", "00:15", "00:30", "00:45"}))
            )

    return base_ok


def assign_trading_date_causal(
    df: pd.DataFrame,
    freq: str,
    product: str,
    trading_days_sorted: Optional[np.ndarray],
) -> pd.Series:
    """Causally map bar timestamps (including night sessions) to official trading_date."""
    cal_dates = df["datetime"].str[:10].to_numpy()
    if freq == "1d":
        return pd.Series(cal_dates, index=df.index)

    hours = df["datetime"].str[11:13].astype(int).to_numpy()
    if trading_days_sorted is None or len(trading_days_sorted) == 0:
        td = []
        for cd, hr in zip(cal_dates, hours):
            if hr >= 21:
                td.append(_next_weekday_str(cd))
            elif product == "SC" and hr < 3:
                td.append(_ge_weekday_str(cd))
            else:
                td.append(cd)
        return pd.Series(np.array(td, dtype=object), index=df.index)

    n_cal = len(trading_days_sorted)
    td = np.empty(len(df), dtype=object)
    right_idx = np.searchsorted(trading_days_sorted, cal_dates, side="right")
    left_idx = np.searchsorted(trading_days_sorted, cal_dates, side="left")
    for i in range(len(df)):
        hr = hours[i]
        cd = cal_dates[i]
        if hr >= 21:
            td[i] = trading_days_sorted[right_idx[i]] if right_idx[i] < n_cal else _next_weekday_str(cd)
        elif product == "SC" and hr < 3:
            td[i] = trading_days_sorted[left_idx[i]] if left_idx[i] < n_cal else _ge_weekday_str(cd)
        else:
            td[i] = cd
    return pd.Series(td, index=df.index)


# ==============================================================================
# 3. 100% Causal Rollover State Machine & Dual-Track Price Builder
# ==============================================================================
def detect_rollovers_causal_state_machine(
    df: pd.DataFrame,
    freq: str,
    round_4: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """
    100% causal rollover state machine:
      - Uses underlying_symbol transition as primary rollover signal;
      - When main-continuous quote mapping lags physical KQ.m rollover at session open
        (1d or hm in ('21:00', '09:00')) on non-single-stitched bars with oi_pct >= 0.80
        and (gap_pct >= 0.03 or |dOI| > volume), flags physical rollover immediately;
      - Suppresses duplicate rollover flag when delayed underlying_symbol label catches up
        with |oi_pct| < 0.25.
    """
    out = df.reset_index(drop=True).copy()
    n = len(out)
    if n == 0:
        return out, {"rollover_count": 0, "lagged_fixes_applied": 0, "delayed_labels_suppressed": 0}

    u = out["underlying_symbol"].astype(str).str.strip().to_numpy()
    ds = (
        out["data_source"].astype(str).str.strip().to_numpy()
        if "data_source" in out.columns
        else np.full(n, "tqsdk", dtype=object)
    )
    o = out["open"].to_numpy(dtype=np.float64)
    c = out["close"].to_numpy(dtype=np.float64)
    v = out["volume"].to_numpy(dtype=np.float64)
    oi = out["close_oi"].to_numpy(dtype=np.float64)
    hm = out["datetime"].str[11:16].to_numpy()

    is_roll = np.zeros(n, dtype=bool)
    epoch = np.zeros(n, dtype=np.int64)
    causal_ct = np.empty(n, dtype=object)
    reasons = np.empty(n, dtype=object)
    reasons[0] = "init"
    causal_ct[0] = u[0]

    awaiting: Optional[str] = None
    cur_ep = 0

    for i in range(1, n):
        prev_c = c[i - 1]
        prev_oi = oi[i - 1]
        gap_pct = abs(o[i] - prev_c) / prev_c if prev_c > 0 else 0.0
        oi_pct = (oi[i] - prev_oi) / prev_oi if prev_oi > 0 else 0.0
        doi = abs(oi[i] - prev_oi)
        is_sess_open = True if freq == "1d" else (hm[i] in ("21:00", "09:00"))
        allow_lag_fix = ds[i] != "tqsdk_single_stitched"

        if u[i] == u[i - 1]:
            if allow_lag_fix and is_sess_open and oi_pct >= 0.80 and (gap_pct >= 0.03 or doi > v[i]):
                is_roll[i] = True
                awaiting = u[i]
                cur_ep += 1
                reasons[i] = "oi_surge_phys_roll_lagged_symbol"
                causal_ct[i] = f"{u[i]}->NEXT_EP{cur_ep}"
            else:
                reasons[i] = "same_contract" if awaiting is None else "awaiting_label_catchup"
                causal_ct[i] = u[i] if awaiting is None else f"{u[i]}->NEXT_EP{cur_ep}"
        else:
            if awaiting == u[i - 1] and abs(oi_pct) < 0.25:
                is_roll[i] = False
                awaiting = None
                reasons[i] = "suppressed_delayed_symbol_catchup"
                causal_ct[i] = u[i]
            else:
                is_roll[i] = True
                awaiting = None
                cur_ep += 1
                reasons[i] = "underlying_symbol_switch"
                causal_ct[i] = u[i]
        epoch[i] = cur_ep

    out["is_rollover"] = is_roll
    out["contract_epoch"] = epoch
    out["causal_contract"] = causal_ct
    ep_to_name = out.groupby("contract_epoch", sort=False)["underlying_symbol"].last().to_dict()
    out["resolved_contract"] = out["contract_epoch"].map(ep_to_name).astype(str)
    out["roll_detect_reason"] = reasons

    prev_c_s = out["close"].shift(1)
    raw_open_gap = (out["open"] - prev_c_s).fillna(0.0)
    raw_gap_pct = (raw_open_gap.abs() / prev_c_s.replace(0, np.nan)).fillna(0.0)

    out["rollover_gap"] = np.where(
        out["is_rollover"],
        np.round(raw_open_gap, 4) if round_4 else raw_open_gap,
        0.0,
    )
    out["is_external_gap"] = ((~out["is_rollover"]) & (out.index > 0) & (raw_gap_pct >= 0.02)).astype(bool)

    roll_ratio = np.where(
        out["is_rollover"] & (out["open"] > 0) & (prev_c_s > 0),
        prev_c_s / out["open"],
        1.0,
    )
    out["roll_factor"] = np.cumprod(roll_ratio)
    for col in ("open", "high", "low", "close"):
        vals = out[col] * out["roll_factor"]
        out[f"adj_{col}"] = np.round(vals, 4) if round_4 else vals

    cg = out["rollover_gap"].cumsum()
    out["cum_rollover_gap"] = np.round(cg, 4) if round_4 else cg
    for col in ("open", "high", "low", "close"):
        sv = out[col] - out["cum_rollover_gap"]
        out[f"smooth_{col}"] = np.round(sv, 4) if round_4 else sv

    meta = {
        "rollover_count": int(out["is_rollover"].sum()),
        "lagged_fixes_applied": int((out["roll_detect_reason"] == "oi_surge_phys_roll_lagged_symbol").sum()),
        "delayed_labels_suppressed": int((out["roll_detect_reason"] == "suppressed_delayed_symbol_catchup").sum()),
    }
    return out, meta


# ==============================================================================
# 4. Unified Clean Pipeline & 4H Session Synthesizer
# ==============================================================================
def clean_raw_series(
    raw_df: pd.DataFrame,
    product: str,
    freq: str,
    symbol: str,
    trading_days_sorted: np.ndarray,
    eff_start_td: Optional[str] = None,
    end_td: Optional[str] = None,
    round_4: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """Clean raw OHLCV data, map trading_date causally, apply rollover state machine, and return 32-col schema."""
    df = raw_df.copy()
    if "symbol" not in df.columns:
        df["symbol"] = symbol
    if "underlying_symbol" not in df.columns:
        df["underlying_symbol"] = ""
    df["underlying_symbol"] = df["underlying_symbol"].fillna("").astype(str).str.strip()

    if "data_source" not in df.columns:
        df["data_source"] = df["source"] if "source" in df.columns else "tqsdk"
    df["data_source"] = df["data_source"].fillna("tqsdk").astype(str)

    for c in ("volume", "open_oi", "close_oi"):
        df[c] = pd.to_numeric(df[c] if c in df.columns else 0, errors="coerce").fillna(0).astype(np.int64)

    df = normalize_timestamp_bj(df).sort_values("datetime_ns").reset_index(drop=True)
    dup_dropped = int(df["datetime_ns"].duplicated(keep="last").sum())
    df = df[~df["datetime_ns"].duplicated(keep="last")].reset_index(drop=True)

    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    valid = (
        df[["open", "high", "low", "close"]].notna().all(axis=1)
        & (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
        & (df["volume"] >= 0)
        & (df["high"] >= df["low"])
    )
    bad_price_dropped = int((~valid).sum())
    df = df[valid].reset_index(drop=True)

    max_oc = np.maximum(df["open"], df["close"])
    min_oc = np.minimum(df["open"], df["close"])
    ohlc_clamped = int(((df["high"] < max_oc) | (df["low"] > min_oc)).sum())
    df["high"] = np.maximum(df["high"], max_oc)
    df["low"] = np.minimum(df["low"], min_oc)

    dt_bj = pd.to_datetime(df["datetime_ns"], unit="ns", utc=True).dt.tz_convert(BJ_TZ)
    sess_ok = check_valid_session_mask(dt_bj, df["datetime"], freq, product)
    ghost_dropped = int((~sess_ok).sum())
    df = df[sess_ok].reset_index(drop=True)

    shell = (
        (df["volume"] == 0)
        & (df["open"] == df["high"])
        & (df["high"] == df["low"])
        & (df["low"] == df["close"])
    )
    shell_dropped = int(shell.sum())
    df = df[~shell].reset_index(drop=True)

    df["close_ts_ns"] = compute_close_ts_ns(df, freq, product)
    close_dt_bj = pd.to_datetime(df["close_ts_ns"], unit="ns", utc=True).dt.tz_convert(BJ_TZ)
    df["close_datetime"] = close_dt_bj.dt.strftime("%Y-%m-%d %H:%M:%S")
    df["trading_date"] = assign_trading_date_causal(df, freq, product, trading_days_sorted)

    if eff_start_td is not None:
        df = df[df["trading_date"] >= eff_start_td].reset_index(drop=True)
    if end_td is not None:
        df = df[df["trading_date"] <= end_td].reset_index(drop=True)

    df, roll_meta = detect_rollovers_causal_state_machine(df, freq=freq, round_4=round_4)
    for col in STANDARD_CLEAN_COLS:
        if col not in df.columns:
            raise KeyError(f"Missing expected output column: {col}")

    meta = {
        "rows": int(len(df)),
        "dup_dropped": dup_dropped,
        "bad_price_dropped": bad_price_dropped,
        "ohlc_clamped": ohlc_clamped,
        "ghost_dropped": ghost_dropped,
        "shell_dropped": shell_dropped,
        **roll_meta,
    }
    return df[STANDARD_CLEAN_COLS].copy(), meta


def synthesize_session_4h_v2(df_1h: pd.DataFrame) -> pd.DataFrame:
    """
    Synthesize strict half-day 4H bars respecting domestic session boundaries:
      - half_id = 0 (Night session): hm >= '21:00' or hm < '03:00' (covers 21:00, 22:00, and pre-2019 23:00 / 00:00)
      - half_id = 1 (Day session):   09:00, 10:00, 11:00, 13:00, 14:00
    Never mixes different contract_epoch inside a single 4H bar.
    """
    df = df_1h.sort_values("datetime_ns").reset_index(drop=True).copy()
    if "contract_epoch" not in df.columns:
        df["contract_epoch"] = df["is_rollover"].astype(np.int64).cumsum()
    if "resolved_contract" not in df.columns:
        ep_to_name = df.groupby("contract_epoch", sort=False)["underlying_symbol"].last().to_dict()
        df["resolved_contract"] = df["contract_epoch"].map(ep_to_name).astype(str)

    hm = df["datetime"].str[11:16]
    df["half_id"] = np.where((hm >= "21:00") | (hm < "03:00"), 0, 1)

    max_ep_nunq = int(df.groupby(["trading_date", "half_id"], sort=False)["contract_epoch"].nunique().max())
    assert max_ep_nunq == 1, f"4H bar crosses contract epoch (max nunique={max_ep_nunq})"

    g = df.groupby(["trading_date", "half_id"], sort=False).agg(
        datetime=("datetime", "first"),
        datetime_ns=("datetime_ns", "first"),
        close_datetime=("close_datetime", "last"),
        close_ts_ns=("close_ts_ns", "last"),
        underlying_symbol=("underlying_symbol", "first"),
        resolved_contract=("resolved_contract", "first"),
        contract_epoch=("contract_epoch", "first"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        open_oi=("open_oi", "first"),
        close_oi=("close_oi", "last"),
        is_rollover=("is_rollover", "any"),
        adj_open=("adj_open", "first"),
        adj_high=("adj_high", "max"),
        adj_low=("adj_low", "min"),
        adj_close=("adj_close", "last"),
        smooth_open=("smooth_open", "first"),
        smooth_high=("smooth_high", "max"),
        smooth_low=("smooth_low", "min"),
        smooth_close=("smooth_close", "last"),
    ).reset_index()
    g["hm"] = g["datetime"].str[11:16]
    assert g["datetime_ns"].is_monotonic_increasing, "4H datetime_ns is not strictly increasing"
    assert int(g["is_rollover"].sum()) == int(df["is_rollover"].sum()), "4H rollover count mismatch"
    return g
