"""
paper_research/src/academic_engine.py
================================================================================
Unified zero-lookahead academic backtest & empirical evaluation engine.

Fixes structural methodological defects while keeping 100% read-only isolation:
  1. Explicit universe separation:
       - TRADABLE_UNIVERSE: ("MA", "M", "RB", "FU")  [10t/lot, 1 RMB tick]
       - INFO_ONLY_UNIVERSE: ("EG", "FG", "SA", "SC", "JM") [Macro/Peer factors]
  2. Dual-track evaluation:
       - Primary Track (Journal Standard): Standardized single-commodity
         fully-collateralized bar/daily excess return
           r_{p,t}^{ex} = (P_{p,t}^{exec} - P_{p,t-1}^{exec}) / P_{p,t-1}^{raw}
         aggregated into (a) Equal-Weighted (EW) portfolio and (b) 10%
         Annualized Volatility-Targeted Portfolio (Moskowitz et al., 2012) using
         strictly lagged (d-1) 60-day EWMA volatilities.
       - Retail Friction Track: Discrete 1-lot, margin-constrained simulator
         (10,000 RMB / 8,369 RMB) quantifying lot-size indivisibility drag,
         capital idle ratio, and CRRA Certainty Equivalent Return (CER).
  3. Unified execution semantics across all strategies, ablations, benchmarks,
     and 15m controls:
       signal at bar t close -> fill at bar t+1+delay open -> pessimistic tick-
       rounded SL/TP anchored to raw open -> SL_GAP -> SL_DUAL -> SL -> TP ->
       causal pre-rollover exit (`entry_contract == exit_contract` asserted) &
       pre-holiday exit.
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from paper_research.src.causal_data_pipeline import synthesize_session_4h_v2
from paper_research.src.holiday_calendar import (
    build_bar_holiday_masks,
    build_legacy_hardcoded_holiday_masks,
    load_published_exchange_trading_dates,
)

SRC_DIR = Path(__file__).resolve().parent
PAPER_DIR = SRC_DIR.parent
ROOT_DIR = PAPER_DIR.parent
DATA_EXT_DIR = PAPER_DIR / "data_ext"
LM_CLEAN_DIR = ROOT_DIR / "data_low_margin" / "clean"
V3_VERIFIED_DIR = ROOT_DIR / "research_v3_advanced_wf" / "data_verified"

ALL_9_PRODUCTS = ("RB", "JM", "FG", "MA", "EG", "SA", "SC", "FU", "M")
TRADABLE_UNIVERSE = ("MA", "M", "RB", "FU")
INFO_ONLY_UNIVERSE = ("EG", "FG", "SA", "SC", "JM")
INTRADAY_7_PRODUCTS = ("MA", "EG", "M", "RB", "FU", "FG", "SA")

EXTENDED_START_TD = "2018-12-10"
MACRO_WARMUP_TD = "2018-07-16"
COMMON_END_TD = "2026-11-23"

BROKER_MARGIN_CAP = 0.85
PRETRADE_MARGIN_CAP = 0.78
SURVIVAL_LINE = 7_500.0
ANN_TRADING_DAYS = 244.0

CONTRACT_SPECS: Dict[str, dict] = {
    "MA": {
        "name": "Methanol", "cn_name": "甲醇", "exchange": "CZCE", "sector": "Chem-Mid",
        "mult": 10.0, "tick": 1.0, "margin_rate": 0.185,
        "fee_mode": "ratio", "fee_rate": 0.0001, "fee_fixed": 0.0, "fee_addon": 0.01,
        "role": "TRADABLE", "track2_eligible": True,
    },
    "M": {
        "name": "Soybean Meal", "cn_name": "豆粕", "exchange": "DCE", "sector": "Agri",
        "mult": 10.0, "tick": 1.0, "margin_rate": 0.140,
        "fee_mode": "fixed", "fee_rate": 0.0, "fee_fixed": 1.50, "fee_addon": 0.01,
        "role": "TRADABLE", "track2_eligible": True,
    },
    "RB": {
        "name": "Rebar", "cn_name": "螺纹钢", "exchange": "SHFE", "sector": "Ferrous",
        "mult": 10.0, "tick": 1.0, "margin_rate": 0.140,
        "fee_mode": "ratio", "fee_rate": 0.0001, "fee_fixed": 0.0, "fee_addon": 0.01,
        "role": "TRADABLE", "track2_eligible": True,
    },
    "FU": {
        "name": "Fuel Oil", "cn_name": "燃料油", "exchange": "SHFE", "sector": "Energy",
        "mult": 10.0, "tick": 1.0, "margin_rate": 0.160,
        "fee_mode": "ratio", "fee_rate": 0.00005, "fee_fixed": 0.0, "fee_addon": 0.01,
        "role": "TRADABLE", "track2_eligible": True,
    },
    "EG": {
        "name": "Ethylene Glycol", "cn_name": "乙二醇", "exchange": "DCE", "sector": "Chem-Mid",
        "mult": 10.0, "tick": 1.0, "margin_rate": 0.165,
        "fee_mode": "fixed", "fee_rate": 0.0, "fee_fixed": 3.00, "fee_addon": 0.01,
        "role": "INFO_ONLY", "track2_eligible": False,
    },
    "FG": {
        "name": "Flat Glass", "cn_name": "玻璃", "exchange": "CZCE", "sector": "Ferrous-Const",
        "mult": 20.0, "tick": 1.0, "margin_rate": 0.180,
        "fee_mode": "fixed", "fee_rate": 0.0, "fee_fixed": 6.00, "fee_addon": 0.01,
        "role": "INFO_ONLY", "track2_eligible": False,
    },
    "SA": {
        "name": "Soda Ash", "cn_name": "纯碱", "exchange": "CZCE", "sector": "Chem-Mid",
        "mult": 20.0, "tick": 1.0, "margin_rate": 0.180,
        "fee_mode": "ratio", "fee_rate": 0.0002, "fee_fixed": 0.0, "fee_addon": 0.01,
        "role": "INFO_ONLY", "track2_eligible": False,
    },
    "SC": {
        "name": "Crude Oil", "cn_name": "原油", "exchange": "INE", "sector": "Energy-Global",
        "mult": 1000.0, "tick": 0.1, "margin_rate": 0.180,
        "fee_mode": "fixed", "fee_rate": 0.0, "fee_fixed": 20.01, "fee_addon": 0.0,
        "role": "INFO_ONLY", "track2_eligible": False,
    },
    "JM": {
        "name": "Coking Coal", "cn_name": "焦煤", "exchange": "DCE", "sector": "Ferrous",
        "mult": 60.0, "tick": 0.5, "margin_rate": 0.180,
        "fee_mode": "ratio", "fee_rate": 0.0001, "fee_fixed": 0.0, "fee_addon": 0.01,
        "role": "INFO_ONLY", "track2_eligible": False,
    },
}


def get_universe_manifest() -> pd.DataFrame:
    rows = []
    for p in TRADABLE_UNIVERSE + INFO_ONLY_UNIVERSE:
        sp = CONTRACT_SPECS[p]
        if p in ("MA", "EG", "SC", "JM"):
            src = "paper_research/data_ext"
        else:
            src = "data_low_margin/clean"
        rows.append(
            {
                "product": p,
                "name": sp["name"],
                "exchange": sp["exchange"],
                "sector": sp["sector"],
                "role": sp["role"],
                "mult": sp["mult"],
                "tick": sp["tick"],
                "margin_rate": sp["margin_rate"],
                "fee_mode": sp["fee_mode"],
                "source_dir": src,
            }
        )
    return pd.DataFrame(rows)


def print_universe_manifest() -> None:
    df_m = get_universe_manifest()
    print("=" * 100)
    print("ASSET ROLE SEPARATION MANIFEST (4 Tradable vs. 5 Macro/Cross-Commodity Info-Only)")
    print("=" * 100)
    for role in ("TRADABLE", "INFO_ONLY"):
        sub = df_m[df_m["role"] == role]
        tag = "Tradable Portfolio Pool (10t/lot, 1-tick=10 RMB)" if role == "TRADABLE" else "Macro & Industrial-Chain Information Pool (Strictly Non-Traded)"
        print(f"  [{role}] {tag}:")
        for r in sub.itertuples(index=False):
            print(
                f"    - {r.product:<3} ({r.name:<15} | {r.exchange:<4} | {r.sector:<13}) "
                f"mult={r.mult:>6.1f} tick={r.tick:>4.1f} margin={r.margin_rate*100:4.1f}% src={r.source_dir}"
            )
    print("=" * 100)


def calc_commission(prod: str, exec_px: float, lots: int = 1, comm_mult: float = 1.0) -> float:
    spec = CONTRACT_SPECS[prod]
    if spec["fee_mode"] == "ratio":
        per_lot = exec_px * spec["mult"] * spec["fee_rate"] + spec["fee_addon"]
    else:
        per_lot = spec["fee_fixed"] + spec["fee_addon"]
    return float(per_lot * lots * comm_mult)


def calc_margin(prod: str, raw_px: float, lots: int = 1) -> float:
    spec = CONTRACT_SPECS[prod]
    return float(raw_px * spec["mult"] * spec["margin_rate"] * lots)


def round_trip_friction_rmb(
    prod: str,
    ref_px: float,
    slippage_ticks: float = 2.0,
    comm_mult: float = 1.0,
) -> float:
    spec = CONTRACT_SPECS[prod]
    comm_rt = 2.0 * calc_commission(prod, ref_px, lots=1, comm_mult=comm_mult)
    slip_rt = 2.0 * slippage_ticks * spec["tick"] * spec["mult"]
    return float(comm_rt + slip_rt)


def load_series(
    key: str,
    custom_override: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    if custom_override is not None and key in custom_override:
        df = custom_override[key].sort_values("datetime_ns").reset_index(drop=True).copy()
    else:
        prod, freq = key.split("_", 1)
        if freq == "15m":
            if prod in ("MA", "EG"):
                p = V3_VERIFIED_DIR / f"{key}.parquet"
            else:
                p = LM_CLEAN_DIR / f"{key}.parquet"
        elif prod in ("MA", "EG", "SC", "JM"):
            p = DATA_EXT_DIR / f"{key}.parquet"
        else:
            p = LM_CLEAN_DIR / f"{key}.parquet"
        df = pd.read_parquet(p).sort_values("datetime_ns").reset_index(drop=True)

    if "contract_epoch" not in df.columns:
        df["contract_epoch"] = df["is_rollover"].astype(np.int64).cumsum()
    if "resolved_contract" not in df.columns:
        ep_to_name = df.groupby("contract_epoch", sort=False)["underlying_symbol"].last().to_dict()
        df["resolved_contract"] = df["contract_epoch"].map(ep_to_name).astype(str)
    return df


# ==============================================================================
# 1. Causal 9-Commodity Daily Macro & Asset Volatility Panel (2018-07-16 ~ End)
# ==============================================================================
def build_9prod_daily_macro_v2(
    macro_warmup_td: str = MACRO_WARMUP_TD,
    end_td: str = COMMON_END_TD,
    custom_override: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """
    Build strictly causal daily macro panel spanning [macro_warmup_td, end_td].
    Handles later listings cleanly without lookahead:
      - MA, M, RB, FG, JM, SC, FU active throughout >= 2018-07-16
      - EG starts 2018-12-10
      - SA starts 2019-12-06
    Rolling 60-day PCA uses all active commodities with complete finite 60-day windows.
    """
    pca_order = list(ALL_9_PRODUCTS)
    ref_d1 = load_series("MA_1d", custom_override=custom_override)
    ref_d1 = ref_d1[(ref_d1["trading_date"] >= macro_warmup_td) & (ref_d1["trading_date"] <= end_td)].copy()
    ref_d1 = ref_d1.sort_values("trading_date").drop_duplicates("trading_date", keep="last").reset_index(drop=True)

    n = len(ref_d1)
    master_tds = ref_d1[["trading_date", "datetime_ns", "close_ts_ns"]].copy()
    macro_cols: Dict[str, np.ndarray] = {
        "trading_date": master_tds["trading_date"].to_numpy(),
        "datetime_ns": master_tds["datetime_ns"].to_numpy(),
        "close_ts_ns": master_tds["close_ts_ns"].to_numpy(),
    }

    z1_mat = np.full((n, len(pca_order)), np.nan, dtype=np.float64)
    s5_mat = np.full((n, len(pca_order)), np.nan, dtype=np.float64)
    s10_mat = np.full((n, len(pca_order)), np.nan, dtype=np.float64)

    for j, p in enumerate(pca_order):
        df = load_series(f"{p}_1d", custom_override=custom_override)
        df = df[(df["trading_date"] >= macro_warmup_td) & (df["trading_date"] <= end_td)].copy()
        df = df.sort_values("trading_date").drop_duplicates("trading_date", keep="last").reset_index(drop=True)

        # Compute causal metrics strictly on observed trading days of product p
        ac_p = pd.to_numeric(df["adj_close"], errors="coerce")
        lr1_p = np.log(ac_p / ac_p.shift(1))
        vol20_p = lr1_p.rolling(20, min_periods=10).std().clip(lower=0.003)
        z1_p = (lr1_p / vol20_p).clip(-4.0, 4.0)

        lr5_p = np.log(ac_p / ac_p.shift(5))
        lr10_p = np.log(ac_p / ac_p.shift(10))
        s5_p = (lr5_p / (vol20_p * math.sqrt(5.0))).clip(-4.0, 4.0)
        s10_p = (lr10_p / (vol20_p * math.sqrt(10.0))).clip(-4.0, 4.0)

        # Causal 60-day EWMA annualized volatility for Vol-Targeting (shifted on alignment to intraday D-1)
        ewm_var = lr1_p.ewm(com=60.0, min_periods=20).var()
        ewma60_vol_p = np.sqrt(ANN_TRADING_DAYS * ewm_var).clip(lower=0.05)

        # Historical Volatility & V12.2 Daily Regime columns for HF_BollRSI_15m control
        hv20_p = (lr1_p.rolling(20, min_periods=10).std() * math.sqrt(252.0)).clip(lower=0.05)
        hv_ma60_p = hv20_p.rolling(60, min_periods=20).mean()
        hv_ratio_p = (hv20_p / hv_ma60_p).fillna(1.0)
        ma5_p = ac_p.rolling(5, min_periods=5).mean()
        ma10_p = ac_p.rolling(10, min_periods=10).mean()
        ma20_p = ac_p.rolling(20, min_periods=20).mean()

        # Causal TSMOM (244d) and XSMOM (60d) lookback returns
        ret_12m_p = (ac_p / ac_p.shift(244)) - 1.0
        ret_3m_p = (ac_p / ac_p.shift(60)) - 1.0

        # Same-contract 5-day OI change
        ep = df["contract_epoch"].to_numpy(dtype=np.int64)
        oi = df["close_oi"].to_numpy(dtype=np.float64)
        oi_chg5 = np.zeros(len(df), dtype=np.float64)
        for idx_i in range(5, len(df)):
            if ep[idx_i] == ep[idx_i - 5] and oi[idx_i - 5] > 0:
                oi_chg5[idx_i] = (oi[idx_i] - oi[idx_i - 5]) / oi[idx_i - 5]

        feat_p = pd.DataFrame(
            {
                "trading_date": df["trading_date"].to_numpy(),
                f"{p}_d1_adj_close": ac_p.to_numpy(dtype=np.float64),
                f"{p}_d1_z1": z1_p.to_numpy(dtype=np.float64),
                f"{p}_d1_s5": s5_p.to_numpy(dtype=np.float64),
                f"{p}_d1_s10": s10_p.to_numpy(dtype=np.float64),
                f"{p}_d1_vol20": vol20_p.to_numpy(dtype=np.float64),
                f"{p}_d1_ewma60_vol": ewma60_vol_p.to_numpy(dtype=np.float64),
                f"{p}_d1_hv20": hv20_p.to_numpy(dtype=np.float64),
                f"{p}_d1_hv_ratio": hv_ratio_p.to_numpy(dtype=np.float64),
                f"{p}_d1_bull_ma5": (ac_p > ma5_p).fillna(True).to_numpy(dtype=bool),
                f"{p}_d1_bull_ma20": (ac_p > ma20_p).fillna(True).to_numpy(dtype=bool),
                f"{p}_d1_bear_ma20": (ac_p < ma20_p).fillna(False).to_numpy(dtype=bool),
                f"{p}_d1_bear_strong": ((ac_p < ma20_p) & (ma10_p < ma20_p)).fillna(False).to_numpy(dtype=bool),
                f"{p}_d1_ret12m": ret_12m_p.to_numpy(dtype=np.float64),
                f"{p}_d1_ret3m": ret_3m_p.to_numpy(dtype=np.float64),
                f"{p}_d1_oi_chg5": oi_chg5,
            }
        )

        merged_p = master_tds[["trading_date"]].merge(feat_p, on="trading_date", how="left")
        for col in feat_p.columns:
            if col == "trading_date":
                continue
            if col.endswith(("_bull_ma5", "_bull_ma20", "_bear_ma20", "_bear_strong")):
                default_val = True if "bull" in col else False
                macro_cols[col] = merged_p[col].fillna(default_val).to_numpy(dtype=bool)
            elif col.endswith("_oi_chg5"):
                macro_cols[col] = merged_p[col].fillna(0.0).to_numpy(dtype=np.float64)
            else:
                macro_cols[col] = merged_p[col].to_numpy(dtype=np.float64)

        z1_mat[:, j] = merged_p[f"{p}_d1_z1"].to_numpy(dtype=np.float64)
        s5_mat[:, j] = merged_p[f"{p}_d1_s5"].to_numpy(dtype=np.float64)
        s10_mat[:, j] = merged_p[f"{p}_d1_s10"].to_numpy(dtype=np.float64)

    # Rolling 60-day active-universe PCA
    win_pca = 60
    sync_ratio = np.full(n, 1.0 / len(pca_order), dtype=np.float64)
    pc1_imp5 = np.zeros(n, dtype=np.float64)
    pc1_imp10 = np.zeros(n, dtype=np.float64)
    pc1_loadings = np.zeros((n, len(pca_order)), dtype=np.float64)
    n_pca_active = np.zeros(n, dtype=np.int64)

    for i in range(win_pca - 1, n):
        sub_all = z1_mat[i - win_pca + 1 : i + 1]
        col_ok = np.all(np.isfinite(sub_all), axis=0) & np.isfinite(s5_mat[i]) & np.isfinite(s10_mat[i])
        act = np.flatnonzero(col_ok)
        if len(act) < 3:
            continue
        sub = sub_all[:, act]
        std_c = np.std(sub, axis=0)
        keep_mask = std_c > 1e-9
        act = act[keep_mask]
        sub = sub[:, keep_mask]
        if len(act) < 3:
            continue

        corr = np.corrcoef(sub, rowvar=False)
        evals, evecs = np.linalg.eigh(corr)
        idx_max = int(np.argmax(evals))
        lam1 = float(max(evals[idx_max], 0.0))
        v1 = evecs[:, idx_max].copy()
        if np.sum(v1) < 0:
            v1 = -v1

        n_act = len(act)
        n_pca_active[i] = n_act
        sync_ratio[i] = lam1 / float(n_act)
        for k_loc, j_glob in enumerate(act):
            pc1_loadings[i, j_glob] = float(v1[k_loc])
        denom = math.sqrt(max(lam1, 1.0))
        pc1_imp5[i] = float(np.dot(v1, s5_mat[i, act]) / denom)
        pc1_imp10[i] = float(np.dot(v1, s10_mat[i, act]) / denom)

    macro_cols["macro_sync_ratio"] = sync_ratio
    macro_cols["macro_pc1_imp5"] = pc1_imp5
    macro_cols["macro_pc1_imp10"] = pc1_imp10
    macro_cols["macro_pca_n_active"] = n_pca_active

    for j, p in enumerate(pca_order):
        macro_cols[f"{p}_pc1_load"] = pc1_loadings[:, j]

    return pd.DataFrame(macro_cols)


def align_daily_macro_to_intraday(df_bar: pd.DataFrame, macro_d1: pd.DataFrame) -> pd.DataFrame:
    """Strictly D-1 backward merge: d1_trading_date < bar.trading_date and d1_close_ts_ns < bar.datetime_ns."""
    ltf = df_bar.sort_values("datetime_ns").reset_index(drop=True).copy()
    htf = macro_d1.sort_values("trading_date").drop_duplicates("trading_date", keep="last").reset_index(drop=True).copy()

    ltf["_ltf_td_int"] = pd.to_datetime(ltf["trading_date"]).astype("int64")
    htf_r = htf.rename(
        columns={
            "trading_date": "d1_trading_date",
            "datetime_ns": "d1_datetime_ns",
            "close_ts_ns": "d1_close_ts_ns",
        }
    )
    htf_r["_htf_td_int"] = pd.to_datetime(htf["trading_date"]).astype("int64")

    merged = pd.merge_asof(
        ltf,
        htf_r,
        left_on="_ltf_td_int",
        right_on="_htf_td_int",
        direction="backward",
        allow_exact_matches=False,
    )
    merged.drop(columns=["_ltf_td_int", "_htf_td_int"], inplace=True)
    assert merged["d1_close_ts_ns"].notna().all(), "Unaligned D-1 macro bars exist"
    assert (merged["d1_trading_date"] < merged["trading_date"]).all(), "Lookahead on trading_date!"
    assert (merged["d1_close_ts_ns"].astype(np.int64) < merged["datetime_ns"].astype(np.int64)).all(), "D-1 close_ts_ns >= bar datetime_ns!"
    return merged


def align_peer_intraday_closes(
    target_df: pd.DataFrame,
    peer_1h_map: Dict[str, pd.DataFrame],
    peer_names: Sequence[str],
) -> pd.DataFrame:
    """
    Strictly causal alignment of peer 1H adj_close prices onto target_df using
    physical bar close timestamps (`peer.close_ts_ns <= target.close_ts_ns`).
    Uses 1H peers so pre-2019-12-11 `23:30` vs `23:00` night ends never leak or stale-lag.
    """
    out = target_df.sort_values("close_ts_ns").reset_index(drop=True).copy()
    for q in peer_names:
        pq = peer_1h_map[q][["close_ts_ns", "adj_close"]].sort_values("close_ts_ns").copy()
        pq = pq.rename(columns={"close_ts_ns": f"_peer_{q}_close_ts", "adj_close": f"peer_{q}_adj_close"})
        m = pd.merge_asof(
            out[["close_ts_ns"]],
            pq,
            left_on="close_ts_ns",
            right_on=f"_peer_{q}_close_ts",
            direction="backward",
            allow_exact_matches=True,
        )
        ts_q = m[f"_peer_{q}_close_ts"]
        valid = ts_q.notna()
        assert (ts_q[valid].astype(np.int64) <= out.loc[valid, "close_ts_ns"].astype(np.int64)).all(), (
            f"Causal violation aligning {q} onto target bars!"
        )
        out[f"peer_{q}_adj_close"] = m[f"peer_{q}_adj_close"].to_numpy(dtype=np.float64)
    return out.sort_values("datetime_ns").reset_index(drop=True)


# ==============================================================================
# 2. Intraday Feature Builders (Yang-Zhang, Wilder ATR, Holiday Masks)
# ==============================================================================
def compute_yang_zhang_vol(
    ao: np.ndarray,
    ah: np.ndarray,
    al: np.ndarray,
    ac: np.ndarray,
    window: int = 14,
) -> np.ndarray:
    n = len(ac)
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = ao[0]
    prev_c[1:] = ac[:-1]

    o_ret = pd.Series(np.log(np.maximum(ao, 1e-9) / np.maximum(prev_c, 1e-9)))
    c_ret = pd.Series(np.log(np.maximum(ac, 1e-9) / np.maximum(ao, 1e-9)))
    u_ret = pd.Series(np.log(np.maximum(ah, 1e-9) / np.maximum(ao, 1e-9)))
    d_ret = pd.Series(np.log(np.maximum(al, 1e-9) / np.maximum(ao, 1e-9)))
    rs = u_ret * (u_ret - c_ret) + d_ret * (d_ret - c_ret)

    min_p = max(5, window // 2)
    var_o = o_ret.rolling(window, min_periods=min_p).var(ddof=1).fillna(0.0)
    var_c = c_ret.rolling(window, min_periods=min_p).var(ddof=1).fillna(0.0)
    var_rs = rs.rolling(window, min_periods=min_p).mean().clip(lower=0.0).fillna(0.0)

    k = 0.34 / (1.34 + (window + 1.0) / max(window - 1.0, 2.0))
    return np.sqrt(np.maximum(var_o.to_numpy() + k * var_c.to_numpy() + (1.0 - k) * var_rs.to_numpy(), 1e-12))


def build_base_bar_features(
    df_bar: pd.DataFrame,
    prod: str,
    sess_col: str,
    exchange_calendar_tds: Sequence[str],
) -> pd.DataFrame:
    df = df_bar.sort_values("datetime_ns").reset_index(drop=True).copy()
    if "hm" not in df.columns:
        df["hm"] = df["datetime"].str[11:16]

    ao = df["adj_open"].to_numpy(dtype=np.float64)
    ah = df["adj_high"].to_numpy(dtype=np.float64)
    al = df["adj_low"].to_numpy(dtype=np.float64)
    ac = df["adj_close"].to_numpy(dtype=np.float64)
    rc = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)
    mult = float(CONTRACT_SPECS[prod]["mult"])

    yz_vol = compute_yang_zhang_vol(ao, ah, al, ac, window=14)
    df["yz_vol"] = yz_vol
    df["yz_adj"] = yz_vol * ac
    df["yz_raw"] = yz_vol * rc
    df["yz_rmb"] = df["yz_raw"] * mult

    pc = pd.Series(ac).shift(1)
    tr = pd.concat([pd.Series(ah - al), (pd.Series(ah) - pc).abs(), (pd.Series(al) - pc).abs()], axis=1).max(axis=1)
    atr_adj = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().to_numpy()
    df["atr14_adj"] = atr_adj
    df["atr14_pct"] = atr_adj / np.maximum(ac, 1e-9)
    df["atr14_raw"] = df["atr14_pct"] * rc
    df["atr14_rmb"] = df["atr14_raw"] * mult

    df["sess_vol_ma20"] = df.groupby(sess_col, sort=False)["volume"].transform(
        lambda s: s.astype(np.float64).rolling(20, min_periods=5).mean().shift(1)
    )
    df["rel_vol"] = v / (df["sess_vol_ma20"].to_numpy(dtype=np.float64) + 1.0)
    rng = np.maximum(ah - al, 1e-9)
    df["clv"] = np.clip((ac - al) / rng, 0.0, 1.0)
    df["will_roll_next"] = df["is_rollover"].shift(-1, fill_value=False).astype(bool)

    obj_blk, obj_ex, obj_last = build_bar_holiday_masks(df, exchange_trading_dates=exchange_calendar_tds)
    leg_blk, leg_ex = build_legacy_hardcoded_holiday_masks(df)
    df["obj_pre_holiday_block"] = obj_blk
    df["obj_force_holiday_exit"] = obj_ex
    df["obj_is_last_pre_holiday_bar"] = obj_last
    df["legacy_pre_holiday_block"] = leg_blk
    df["legacy_force_holiday_exit"] = leg_ex
    return df


def _attach_1h_regime_to_15m(df_15m: pd.DataFrame, df_1h: pd.DataFrame) -> pd.DataFrame:
    h1 = df_1h.sort_values("close_ts_ns").reset_index(drop=True).copy()
    close = h1["adj_close"]
    high = h1["adj_high"]
    low = h1["adj_low"]

    net_chg = close - close.shift(14)
    vol_sum = close.diff().abs().rolling(14).sum()
    signed_er = net_chg / (vol_sum + 1e-9)

    pc = close.shift(1)
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    up_m = high.diff()
    dn_m = -low.diff()
    p_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=h1.index)
    m_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=h1.index)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    p_di = 100.0 * (p_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / (atr + 1e-9))
    m_di = 100.0 * (m_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / (atr + 1e-9))
    dx = 100.0 * (p_di - m_di).abs() / (p_di + m_di + 1e-9)
    adx = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    bear_align = (close < ma20) & (ma20 < ma60)
    is_bear = (signed_er < -0.35) | ((adx > 25.0) & (m_di > p_di)) | (bear_align & (signed_er < -0.20))
    warmup = h1.index < 65
    h1["h1_allow_long"] = np.where(warmup, True, ~is_bear)
    h1_sub = h1[["close_ts_ns", "h1_allow_long"]].rename(columns={"close_ts_ns": "_h1_close_ts"})

    out = df_15m.sort_values("close_ts_ns").reset_index(drop=True).copy()
    m = pd.merge_asof(
        out[["close_ts_ns"]],
        h1_sub,
        left_on="close_ts_ns",
        right_on="_h1_close_ts",
        direction="backward",
        allow_exact_matches=True,
    )
    valid = m["_h1_close_ts"].notna()
    assert (m.loc[valid, "_h1_close_ts"].astype(np.int64) <= out.loc[valid, "close_ts_ns"].astype(np.int64)).all()
    out["h1_allow_long"] = m["h1_allow_long"].fillna(True).to_numpy(dtype=bool)
    return out.sort_values("datetime_ns").reset_index(drop=True)


def load_academic_universe(
    start_td: str = EXTENDED_START_TD,
    end_td: str = COMMON_END_TD,
    macro_warmup_td: str = MACRO_WARMUP_TD,
    include_15m: bool = True,
    custom_override: Optional[Dict[str, pd.DataFrame]] = None,
) -> dict:
    """
    Load unified zero-lookahead 9-commodity research universe across [start_td, end_td].
    - `macro_d1` warms up from `macro_warmup_td` (2018-07-16) for full D-1 PCA by 2018-12-10.
    - `4H` & `1H` cover all 4 tradable assets (`MA, M, RB, FU`) + 3 intraday peers (`EG, FG, SA`).
    - `4H` has exact 3,741 synchronized half-day bars across `(MA, M, RB, FU, FG)`.
    - `15m` control loads `(M, RB, FU)` across `[start_td, end_td]` and `MA` from `2021-11-19`.
    """
    exch_cal_tds = load_published_exchange_trading_dates()
    macro_d1 = build_9prod_daily_macro_v2(
        macro_warmup_td=macro_warmup_td,
        end_td=end_td,
        custom_override=custom_override,
    )

    raw_1h: Dict[str, pd.DataFrame] = {}
    raw_4h: Dict[str, pd.DataFrame] = {}
    for p in INTRADAY_7_PRODUCTS:
        eff_start = start_td if p != "SA" else max(start_td, "2019-12-06")
        df1 = load_series(f"{p}_1h", custom_override=custom_override)
        df1 = df1[(df1["trading_date"] >= eff_start) & (df1["trading_date"] <= end_td)].sort_values("datetime_ns").reset_index(drop=True)
        df1["hm"] = df1["datetime"].str[11:16]
        df4 = synthesize_session_4h_v2(df1)
        raw_1h[p] = df1
        raw_4h[p] = df4

    # Common 4H grid across (MA, M, RB, FU)
    ref_keys = raw_4h["MA"][["trading_date", "half_id"]].copy()
    for p in ("M", "RB", "FU"):
        k_set = set(zip(raw_4h[p]["trading_date"], raw_4h[p]["half_id"]))
        mask = [k in k_set for k in zip(ref_keys["trading_date"], ref_keys["half_id"])]
        ref_keys = ref_keys[mask]
    common_4h_set = set(zip(ref_keys["trading_date"], ref_keys["half_id"]))

    u1h: Dict[str, pd.DataFrame] = {}
    u4h: Dict[str, pd.DataFrame] = {}
    peer_list = list(INTRADAY_7_PRODUCTS)

    for p in TRADABLE_UNIVERSE:
        f1 = build_base_bar_features(raw_1h[p], prod=p, sess_col="hm", exchange_calendar_tds=exch_cal_tds)
        f1 = align_daily_macro_to_intraday(f1, macro_d1)
        f1 = align_peer_intraday_closes(f1, raw_1h, peer_names=peer_list)
        u1h[p] = f1

        df4_sub = raw_4h[p][[k in common_4h_set for k in zip(raw_4h[p]["trading_date"], raw_4h[p]["half_id"])]].sort_values("datetime_ns").reset_index(drop=True)
        f4 = build_base_bar_features(df4_sub, prod=p, sess_col="half_id", exchange_calendar_tds=exch_cal_tds)
        f4 = align_daily_macro_to_intraday(f4, macro_d1)
        # Strictly causal peer alignment using 1H close_ts_ns (zero 23:30 vs 23:00 leakage!)
        f4 = align_peer_intraday_closes(f4, raw_1h, peer_names=peer_list)
        u4h[p] = f4

    # Assert exact 4H (trading_date, half_id) alignment across TRADABLE_UNIVERSE
    ref_td_4h = u4h["MA"]["trading_date"].to_numpy()
    ref_half_4h = u4h["MA"]["half_id"].to_numpy()
    for p in TRADABLE_UNIVERSE:
        assert np.array_equal(ref_td_4h, u4h[p]["trading_date"].to_numpy()), f"{p} 4H trading_date mismatch"
        assert np.array_equal(ref_half_4h, u4h[p]["half_id"].to_numpy()), f"{p} 4H half_id mismatch"

    u15m: Dict[str, pd.DataFrame] = {}
    if include_15m:
        for p in TRADABLE_UNIVERSE:
            eff_15m_start = max(start_td, "2021-11-19") if p == "MA" else start_td
            d15 = load_series(f"{p}_15m", custom_override=custom_override)
            d15 = d15[(d15["trading_date"] >= eff_15m_start) & (d15["trading_date"] <= end_td)].sort_values("datetime_ns").reset_index(drop=True)
            f15 = build_base_bar_features(d15, prod=p, sess_col="hm", exchange_calendar_tds=exch_cal_tds)
            f15 = align_daily_macro_to_intraday(f15, macro_d1)
            f15 = _attach_1h_regime_to_15m(f15, raw_1h[p])
            u15m[p] = f15

    return {
        "4H": u4h,
        "1H": u1h,
        "15m": u15m,
        "macro_d1": macro_d1,
        "raw_1h": raw_1h,
        "raw_4h": raw_4h,
        "exchange_trading_dates": exch_cal_tds,
    }


# ==============================================================================
# 3. Unified Pessimistic Matching Engine + Exact Bar Excess Return Ledger
# ==============================================================================
def run_single_commodity_engine(
    df: pd.DataFrame,
    sig: dict,
    prod: str,
    start_idx: int,
    end_idx: int,
    slippage_ticks: float = 2.0,
    comm_mult: float = 1.0,
    delay_bars: int = 0,
    continuous_roll: bool = False,
) -> dict:
    """
    Unified causal single-commodity execution engine over index range [start_idx, end_idx].

    Exact bar-level fully-collateralized excess return:
        r_{p,t}^{ex} = (P_{p,t}^{exec} - P_{p,t-1}^{exec}) / P_{p,t-1}^{raw}
    implemented via `smooth` price differences inside single `contract_epoch` and `raw` denominators.
    Returns gross & net bar excess returns, net RMB delta curve, and per-trade return attributions.
    """
    spec = CONTRACT_SPECS[prod]
    mult = float(spec["mult"])
    tick = float(spec["tick"])
    slip_pts = float(slippage_ticks * tick)

    n_slice = end_idx - start_idx + 1
    if n_slice <= 0:
        return {
            "trades": [],
            "bar_net_ret": np.zeros(0, dtype=np.float64),
            "bar_gross_ret": np.zeros(0, dtype=np.float64),
            "bar_net_rmb_delta": np.zeros(0, dtype=np.float64),
            "trade_ret_contribs": [],
            "stats": {"dual_touch_sl": 0, "limit_blocks": 0, "rollover_closes": 0, "holiday_closes": 0},
        }

    dt = df["datetime"].to_numpy()
    td = df["trading_date"].to_numpy()
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    so = df["smooth_open"].to_numpy(dtype=np.float64)
    sc = df["smooth_close"].to_numpy(dtype=np.float64)
    ep = df["contract_epoch"].to_numpy(dtype=np.int64)
    cn = df["resolved_contract"].to_numpy()
    will_roll = df["will_roll_next"].to_numpy(dtype=bool)
    is_last_hol = df["obj_is_last_pre_holiday_bar"].to_numpy(dtype=bool) if "obj_is_last_pre_holiday_bar" in df.columns else np.zeros(len(df), dtype=bool)
    hol_exit_flag = df["obj_force_holiday_exit"].to_numpy(dtype=bool) if "obj_force_holiday_exit" in df.columns else np.zeros(len(df), dtype=bool)

    ent = sig["entry_dir"]
    ex = sig["exit_sig"]
    sl_d = sig["sl_dist"]
    tp_d = sig["tp_dist"]
    tr_d = sig.get("trail_dist", np.zeros(len(df), dtype=np.float64))
    tr_act = sig.get("trail_activate_dist", np.zeros(len(df), dtype=np.float64))
    mh_arr = sig.get("max_hold_arr", None)
    mh_const = int(sig.get("max_hold", 48))
    use_hol_backstop = bool(sig.get("use_holiday_backstop", False))

    bar_net_ret = np.zeros(n_slice, dtype=np.float64)
    bar_gross_ret = np.zeros(n_slice, dtype=np.float64)
    bar_net_rmb_delta = np.zeros(n_slice, dtype=np.float64)

    cash = 0.0
    pos: Optional[dict] = None
    pend_exit: Optional[str] = None
    pend_entry: Optional[dict] = None

    trades: List[dict] = []
    trade_ret_contribs: List[dict] = []
    stats = {"dual_touch_sl": 0, "limit_blocks": 0, "rollover_closes": 0, "holiday_closes": 0}

    def _close(bar_i: int, k_pos: int, exit_raw: float, reason: str) -> None:
        nonlocal cash, pos
        assert pos is not None
        assert ep[bar_i] == pos["entry_epoch"], f"Rollover violation {prod} at {dt[bar_i]}"
        assert str(cn[bar_i]) == pos["entry_contract"], f"Contract mismatch {prod}"
        d = pos["dir"]
        exit_exec = exit_raw - d * slip_pts
        exit_comm = calc_commission(prod, exit_exec, lots=1, comm_mult=comm_mult)
        fric_out_pts = slip_pts + exit_comm / mult

        # Exact smooth diff inside same epoch == exit_raw - entry_raw
        exit_smooth = pos["entry_smooth"] + (exit_raw - pos["entry_raw"])
        gross_rmb = (exit_raw - pos["entry_raw"]) * d * mult
        slip_rmb = (abs(pos["entry_exec"] - pos["entry_raw"]) + abs(exit_exec - exit_raw)) * mult
        tot_comm = pos["entry_comm"] + exit_comm
        net_rmb = gross_rmb - slip_rmb - tot_comm
        cash += (exit_exec - pos["entry_exec"]) * d * mult - exit_comm

        if bar_i == pos["entry_bar"]:
            denom = pos["entry_raw"]
            g_r = d * (exit_smooth - pos["entry_smooth"]) / denom
            n_r = (d * (exit_smooth - pos["entry_smooth"]) - pos["fric_in_pts"] - fric_out_pts) / denom
        else:
            prev_raw_c = float(c[bar_i - 1])
            prev_sm_c = float(sc[bar_i - 1])
            g_r = d * (exit_smooth - prev_sm_c) / prev_raw_c
            n_r = (d * (exit_smooth - prev_sm_c) - fric_out_pts) / prev_raw_c

        bar_gross_ret[k_pos] += g_r
        bar_net_ret[k_pos] += n_r
        pos["k_list"].append(k_pos)
        pos["net_list"].append(n_r)
        pos["gross_list"].append(g_r)

        comp_net_ret = float(np.prod(1.0 + np.asarray(pos["net_list"], dtype=np.float64)) - 1.0)
        comp_gross_ret = float(np.prod(1.0 + np.asarray(pos["gross_list"], dtype=np.float64)) - 1.0)

        if reason == "ROLLOVER_CLOSE":
            stats["rollover_closes"] += 1
        elif reason == "HOLIDAY_CLOSE":
            stats["holiday_closes"] += 1

        tid = len(trades)
        trades.append(
            {
                "trade_uid": tid,
                "product": prod,
                "direction": "LONG" if d == 1 else "SHORT",
                "sig_dt": str(dt[pos["sig_bar"]]),
                "entry_dt": pos["entry_dt"],
                "exit_dt": str(dt[bar_i]),
                "entry_td": pos["entry_td"],
                "exit_td": str(td[bar_i]),
                "entry_contract": pos["entry_contract"],
                "exit_contract": str(cn[bar_i]),
                "entry_raw": round(pos["entry_raw"], 4),
                "exit_raw": round(float(exit_raw), 4),
                "sl_px": round(pos["sl_px"], 4),
                "tp_px": round(pos["tp_px"], 4) if pos["tp_px"] is not None else None,
                "gross_pnl": round(gross_rmb, 2),
                "commission": round(tot_comm, 2),
                "slippage": round(slip_rmb, 2),
                "net_pnl": round(net_rmb, 2),
                "gross_ret_ex": comp_gross_ret,
                "net_ret_ex": comp_net_ret,
                "hold_bars": int(bar_i - pos["entry_bar"]),
                "exit_reason": reason,
            }
        )
        trade_ret_contribs.append(
            {
                "trade_uid": tid,
                "product": prod,
                "net_ret_ex": comp_net_ret,
                "net_pnl": net_rmb,
                "k_indices": pos["k_list"],
                "net_contribs": pos["net_list"],
            }
        )
        pos = None

    for k_pos, i in enumerate(range(start_idx, end_idx + 1)):
        bar_locked = bool(h[i] == l[i])
        prev_c_val = float(c[i - 1]) if i > 0 else float(o[i])
        locked_up = bool(bar_locked and c[i] > prev_c_val)
        locked_dn = bool(bar_locked and c[i] < prev_c_val)

        # 1. Pending active exit at bar open
        if pend_exit is not None and pos is not None:
            can_close = not ((pos["dir"] == 1 and locked_dn) or (pos["dir"] == -1 and locked_up) or bar_locked)
            if can_close:
                _close(i, k_pos, float(o[i]), pend_exit)
                pend_exit = None
            else:
                stats["limit_blocks"] += 1

        # 2. Pending entry at bar open (only if epoch matches for normal rules; continuous_roll uses fresh contract open)
        if pend_entry is not None and i >= pend_entry["fill_i"]:
            pe = pend_entry
            pend_entry = None
            epoch_ok = (ep[i] == pe["sig_epoch"]) or bool(pe.get("allow_next_epoch", False))
            if pos is None and epoch_ok and (not bar_locked):
                raw_open = float(o[i])
                d = pe["dir"]
                en_exec = raw_open + d * slip_pts
                en_comm = calc_commission(prod, en_exec, lots=1, comm_mult=comm_mult)
                fric_in_pts = slip_pts + en_comm / mult
                cash -= en_comm

                if pe["sl_d"] > 0:
                    if d == 1:
                        sl_px = float(math.floor((raw_open - pe["sl_d"]) / tick) * tick)
                    else:
                        sl_px = float(math.ceil((raw_open + pe["sl_d"]) / tick) * tick)
                else:
                    sl_px = -1e18 if d == 1 else 1e18

                if pe["tp_d"] > 0:
                    tp_px = (
                        float(math.ceil((raw_open + pe["tp_d"]) / tick) * tick)
                        if d == 1
                        else float(math.floor((raw_open - pe["tp_d"]) / tick) * tick)
                    )
                else:
                    tp_px = None

                pos = {
                    "dir": d,
                    "sig_bar": pe["sig_bar"],
                    "entry_bar": i,
                    "entry_dt": str(dt[i]),
                    "entry_td": str(td[i]),
                    "entry_epoch": int(ep[i]),
                    "entry_contract": str(cn[i]),
                    "entry_raw": raw_open,
                    "entry_smooth": float(so[i]),
                    "entry_exec": en_exec,
                    "entry_comm": en_comm,
                    "fric_in_pts": fric_in_pts,
                    "sl_px": sl_px,
                    "tp_px": tp_px,
                    "trail_d": pe["tr_d"],
                    "trail_act": pe["tr_act"],
                    "max_hold": pe["mh"],
                    "best_px": raw_open,
                    "k_list": [],
                    "net_list": [],
                    "gross_list": [],
                }

        # 3. Intrabar stop-loss / take-profit checks
        if pos is not None:
            d = pos["dir"]
            sl_px = pos["sl_px"]
            tp_px = pos["tp_px"]
            o_px, h_px, l_px = float(o[i]), float(h[i]), float(l[i])

            if d == 1:
                if o_px <= sl_px:
                    if not locked_dn:
                        _close(i, k_pos, o_px, "SL_GAP")
                    else:
                        stats["limit_blocks"] += 1
                elif tp_px is not None and l_px <= sl_px and h_px >= tp_px:
                    stats["dual_touch_sl"] += 1
                    if not bar_locked:
                        _close(i, k_pos, sl_px, "SL_DUAL")
                    else:
                        stats["limit_blocks"] += 1
                elif l_px <= sl_px:
                    if not locked_dn:
                        _close(i, k_pos, sl_px, "SL")
                    else:
                        stats["limit_blocks"] += 1
                elif tp_px is not None and o_px >= tp_px:
                    if not locked_dn:
                        _close(i, k_pos, o_px, "TP_GAP")
                elif tp_px is not None and h_px >= tp_px:
                    if not locked_dn:
                        _close(i, k_pos, tp_px, "TP")
            else:
                if o_px >= sl_px:
                    if not locked_up:
                        _close(i, k_pos, o_px, "SL_GAP")
                    else:
                        stats["limit_blocks"] += 1
                elif tp_px is not None and h_px >= sl_px and l_px <= tp_px:
                    stats["dual_touch_sl"] += 1
                    if not bar_locked:
                        _close(i, k_pos, sl_px, "SL_DUAL")
                    else:
                        stats["limit_blocks"] += 1
                elif h_px >= sl_px:
                    if not locked_up:
                        _close(i, k_pos, sl_px, "SL")
                    else:
                        stats["limit_blocks"] += 1
                elif tp_px is not None and o_px <= tp_px:
                    if not locked_up:
                        _close(i, k_pos, o_px, "TP_GAP")
                elif tp_px is not None and l_px <= tp_px:
                    if not locked_up:
                        _close(i, k_pos, tp_px, "TP")

        # 4. Update trailing stop after intrabar checks (for t+1)
        if pos is not None and pos["trail_d"] > 0:
            d = pos["dir"]
            if d == 1:
                pos["best_px"] = max(pos["best_px"], float(h[i]))
                if (pos["best_px"] - pos["entry_raw"]) >= pos["trail_act"]:
                    cand = float(math.floor((pos["best_px"] - pos["trail_d"]) / tick) * tick)
                    if cand > pos["sl_px"]:
                        pos["sl_px"] = cand
            else:
                pos["best_px"] = min(pos["best_px"], float(l[i]))
                if (pos["entry_raw"] - pos["best_px"]) >= pos["trail_act"]:
                    cand = float(math.ceil((pos["best_px"] + pos["trail_d"]) / tick) * tick)
                    if cand < pos["sl_px"]:
                        pos["sl_px"] = cand

        # 5. Forced close prior to contract rollover / pre-holiday backstop / fold end
        if pos is not None:
            if will_roll[i]:
                _close(i, k_pos, float(c[i]), "ROLLOVER_CLOSE")
                pend_exit = None
            elif use_hol_backstop and is_last_hol[i]:
                _close(i, k_pos, float(c[i]), "HOLIDAY_CLOSE")
                pend_exit = None
            elif i == end_idx:
                _close(i, k_pos, float(c[i]), "FOLD_END")
                pend_exit = None

        # 6. Mark-to-market continuation return if position stays open at bar close
        if pos is not None:
            d = pos["dir"]
            if i == pos["entry_bar"]:
                denom = pos["entry_raw"]
                g_r = d * (float(sc[i]) - pos["entry_smooth"]) / denom
                n_r = (d * (float(sc[i]) - pos["entry_smooth"]) - pos["fric_in_pts"]) / denom
            else:
                denom = float(c[i - 1])
                g_r = d * (float(sc[i]) - float(sc[i - 1])) / denom
                n_r = g_r
            bar_gross_ret[k_pos] += g_r
            bar_net_ret[k_pos] += n_r
            pos["k_list"].append(k_pos)
            pos["net_list"].append(n_r)
            pos["gross_list"].append(g_r)

            mtm_raw = float(c[i])
            mtm_exec = mtm_raw - d * slip_pts
            mtm_comm = calc_commission(prod, mtm_exec, lots=1, comm_mult=comm_mult)
            bar_net_rmb_delta[k_pos] = cash + (mtm_exec - pos["entry_exec"]) * d * mult - mtm_comm
        else:
            bar_net_rmb_delta[k_pos] = cash

        # 7. Generate signal at bar close for t+1+delay open
        if i < end_idx:
            if pos is not None and (not will_roll[i]):
                if pend_exit is None:
                    d = pos["dir"]
                    if ex[i] == 2 or (ex[i] == 1 and d == 1) or (ex[i] == -1 and d == -1):
                        pend_exit = "SIG_EXIT"
                    elif pos["max_hold"] > 0 and (i - pos["entry_bar"] + 1) >= pos["max_hold"]:
                        pend_exit = "TIME_EXIT"
            elif pos is None and pend_entry is None and ent[i] != 0:
                if continuous_roll and will_roll[i]:
                    mh_v = int(mh_arr[i]) if mh_arr is not None else mh_const
                    pend_entry = {
                        "fill_i": min(i + 1 + delay_bars, end_idx),
                        "sig_bar": i,
                        "sig_epoch": int(ep[i]),
                        "allow_next_epoch": True,
                        "dir": int(ent[i]),
                        "sl_d": float(sl_d[i]),
                        "tp_d": float(tp_d[i]),
                        "tr_d": float(tr_d[i]),
                        "tr_act": float(tr_act[i]),
                        "mh": max(mh_v, 0),
                    }
                elif (not will_roll[i]) and (continuous_roll or sl_d[i] > 0) and not (use_hol_backstop and (hol_exit_flag[i] or is_last_hol[i])):
                    mh_v = int(mh_arr[i]) if mh_arr is not None else mh_const
                    pend_entry = {
                        "fill_i": min(i + 1 + delay_bars, end_idx),
                        "sig_bar": i,
                        "sig_epoch": int(ep[i]),
                        "allow_next_epoch": False,
                        "dir": int(ent[i]),
                        "sl_d": float(sl_d[i]),
                        "tp_d": float(tp_d[i]),
                        "tr_d": float(tr_d[i]),
                        "tr_act": float(tr_act[i]),
                        "mh": max(mh_v, 0),
                    }

    return {
        "trades": trades,
        "bar_net_ret": bar_net_ret,
        "bar_gross_ret": bar_gross_ret,
        "bar_net_rmb_delta": bar_net_rmb_delta,
        "trade_ret_contribs": trade_ret_contribs,
        "stats": stats,
    }


def _aggregate_bars_to_daily_returns(
    td_slice: np.ndarray,
    bar_ret: np.ndarray,
) -> pd.Series:
    df_tmp = pd.DataFrame({"td": td_slice, "g": 1.0 + bar_ret})
    return df_tmp.groupby("td", sort=False)["g"].prod() - 1.0


def evaluate_excess_return_portfolio(
    bars_by_prod: Dict[str, pd.DataFrame],
    signals_by_prod: Dict[str, dict],
    start_date: str,
    end_date: str,
    slippage_ticks: float = 2.0,
    comm_mult: float = 1.0,
    delay_bars: int = 0,
    products: Sequence[str] = TRADABLE_UNIVERSE,
    continuous_roll: bool = False,
) -> dict:
    """
    Evaluate Track 1 (Standardized Fully-Collateralized Excess Returns) on [start_date, end_date].
    Returns per-product daily net/gross excess returns, EW portfolio daily return,
    D-1 asset-vol-equalized pre-VT return series (ready for causal portfolio VT10),
    and full trade/attribution metadata.
    """
    all_trades: List[dict] = []
    prod_daily_net: Dict[str, pd.Series] = {}
    prod_daily_gross: Dict[str, pd.Series] = {}
    prod_ewma60_d1: Dict[str, pd.Series] = {}
    prod_bar_data: Dict[str, dict] = {}
    stats_agg = {"dual_touch_sl": 0, "limit_blocks": 0, "rollover_closes": 0, "holiday_closes": 0}

    for p in products:
        df = bars_by_prod[p]
        td_all = df["trading_date"].to_numpy()
        idxs = np.flatnonzero((td_all >= start_date) & (td_all <= end_date))
        if len(idxs) == 0:
            continue
        s_i, e_i = int(idxs[0]), int(idxs[-1])
        res_p = run_single_commodity_engine(
            df,
            signals_by_prod[p],
            p,
            s_i,
            e_i,
            slippage_ticks=slippage_ticks,
            comm_mult=comm_mult,
            delay_bars=delay_bars,
            continuous_roll=continuous_roll,
        )
        td_sl = td_all[s_i : e_i + 1]
        r_net_d = _aggregate_bars_to_daily_returns(td_sl, res_p["bar_net_ret"])
        r_grs_d = _aggregate_bars_to_daily_returns(td_sl, res_p["bar_gross_ret"])

        # D-1 lagged 60-day EWMA asset volatility mapped to daily index
        v_d1 = (
            pd.Series(df[f"{p}_d1_ewma60_vol"].iloc[s_i : e_i + 1].to_numpy(dtype=np.float64), index=td_sl)
            .groupby(level=0, sort=False)
            .first()
            .fillna(0.18)
        )

        prod_daily_net[p] = r_net_d
        prod_daily_gross[p] = r_grs_d
        prod_ewma60_d1[p] = v_d1
        prod_bar_data[p] = {
            "td_slice": td_sl,
            "bar_net_ret": res_p["bar_net_ret"],
            "bar_gross_ret": res_p["bar_gross_ret"],
            "trade_ret_contribs": res_p["trade_ret_contribs"],
        }
        all_trades.extend(res_p["trades"])
        for k_st in stats_agg:
            stats_agg[k_st] += int(res_p["stats"][k_st])

    all_trades.sort(key=lambda x: (x["entry_dt"], x["exit_dt"]))
    df_net = pd.DataFrame(prod_daily_net).sort_index()
    df_grs = pd.DataFrame(prod_daily_gross).sort_index()
    df_vol = pd.DataFrame(prod_ewma60_d1).sort_index()

    # Equal-weighted portfolio over available products on each day
    ew_daily_net = df_net.mean(axis=1, skipna=True)
    ew_daily_gross = df_grs.mean(axis=1, skipna=True)

    # Asset-vol equalized return (each commodity normalized to 10% vol using strictly D-1 vol)
    asset_w = 0.10 / df_vol.clip(lower=0.08)
    vt_pre_daily_net = (df_net * asset_w).mean(axis=1, skipna=True)

    return {
        "daily_ew_net": ew_daily_net,
        "daily_ew_gross": ew_daily_gross,
        "daily_vt_pre_net": vt_pre_daily_net,
        "prod_daily_net": df_net,
        "prod_daily_gross": df_grs,
        "prod_ewma60_d1": df_vol,
        "prod_bar_data": prod_bar_data,
        "trade_list": all_trades,
        "stats": stats_agg,
    }


def apply_causal_vol_target(
    full_pre_vt_series: pd.Series,
    oos_dates: Sequence[str],
    target_vol: float = 0.10,
    com: float = 60.0,
    min_periods: int = 20,
) -> Tuple[pd.Series, pd.Series]:
    """
    Strictly causal portfolio volatility targeting:
      w_{vt,d} = clip(target_vol / max(sigma_{d-1}, 0.025), 0.25, 4.0)
      r_{vt,d} = w_{vt,d} * r_{pre,d}
    Uses prior warmup days (e.g. Fold 1 in-sample days) in `full_pre_vt_series` so
    Day 1 of OOS has warm strictly lagged volatility without any future leak.
    """
    s = full_pre_vt_series.sort_index()
    ewm_std_ann = np.sqrt(ANN_TRADING_DAYS * s.ewm(com=com, min_periods=min_periods).var())
    lagged_vol = ewm_std_ann.shift(1).fillna(target_vol).clip(lower=0.025)
    weights = (target_vol / lagged_vol).clip(lower=0.25, upper=4.0)
    vt_ret = s * weights
    oos_idx = pd.Index(oos_dates)
    return vt_ret.reindex(oos_idx).fillna(0.0), weights.reindex(oos_idx).fillna(1.0)


def compute_excess_return_metrics(
    daily_rets: pd.Series,
    trades: Optional[Sequence[dict]] = None,
    daily_gross: Optional[pd.Series] = None,
    ann_factor: float = ANN_TRADING_DAYS,
) -> dict:
    r = np.asarray(daily_rets, dtype=np.float64)
    r = r[np.isfinite(r)]
    d_cnt = int(len(r))
    if d_cnt == 0:
        return {"n_days": 0, "trades": 0, "ann_ret_pct": 0.0, "sharpe": 0.0}

    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1)) if d_cnt > 1 else 0.0
    ann_ret_pct = mu * ann_factor * 100.0
    ann_vol_pct = sd * math.sqrt(ann_factor) * 100.0

    equity = np.cumprod(1.0 + r)
    final_wealth = float(equity[-1])
    cagr_pct = ((final_wealth ** (ann_factor / d_cnt)) - 1.0) * 100.0 if final_wealth > 0.0 else -100.0

    peak = np.maximum.accumulate(np.insert(equity, 0, 1.0))[1:]
    dd = (peak - equity) / np.maximum(peak, 1e-12)
    max_dd_pct = float(np.max(dd) * 100.0) if len(dd) else 0.0

    sharpe = (mu / sd) * math.sqrt(ann_factor) if sd > 1e-12 else 0.0
    neg_r = np.minimum(r, 0.0)
    down_sd = math.sqrt(float(np.mean(neg_r * neg_r)))
    sortino = (mu / down_sd) * math.sqrt(ann_factor) if down_sd > 1e-12 else (9.99 if mu > 0 else 0.0)
    calmar = (ann_ret_pct / max_dd_pct) if max_dd_pct > 1e-9 else (9.99 if ann_ret_pct > 0 else 0.0)

    ann_gross_pct = float(np.mean(np.asarray(daily_gross, dtype=np.float64)) * ann_factor * 100.0) if daily_gross is not None else ann_ret_pct

    tr_cnt = len(trades) if trades is not None else 0
    if trades:
        rets_tr = np.array([t["net_ret_ex"] for t in trades], dtype=np.float64)
        wins = rets_tr[rets_tr > 0]
        losses = rets_tr[rets_tr <= 0]
        wr = float(len(wins) / tr_cnt * 100.0)
        avg_w = float(wins.mean()) if len(wins) else 0.0
        avg_l = float(abs(losses.mean())) if len(losses) else 0.0
        payoff = float(avg_w / avg_l) if avg_l > 1e-12 else (9.99 if avg_w > 0 else 0.0)
        gw = float(wins.sum()) if len(wins) else 0.0
        gl = float(abs(losses.sum())) if len(losses) else 0.0
        pf = float(gw / gl) if gl > 1e-12 else (9.99 if gw > 0 else 0.0)
    else:
        wr = payoff = pf = 0.0

    return {
        "n_days": d_cnt,
        "trades": int(tr_cnt),
        "win_rate_pct": round(wr, 2),
        "payoff_ratio": round(payoff, 3),
        "profit_factor": round(pf, 3),
        "ann_gross_pct": round(ann_gross_pct, 2),
        "ann_ret_pct": round(ann_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_dd_pct": round(max_dd_pct, 2),
        "calmar": round(calmar, 3),
        "cum_ret_pct": round((final_wealth - 1.0) * 100.0, 2),
    }


# ==============================================================================
# 4. Retail Track (Discrete 1-Lot, Margin & Indivisibility Drag Simulator)
# ==============================================================================
def compute_crra_cer_pct(daily_acct_rets: np.ndarray, gamma: float, ann_factor: float = ANN_TRADING_DAYS) -> float:
    """Power-utility Certainty Equivalent Return (% p.a.) for risk aversion gamma > 1."""
    r = np.asarray(daily_acct_rets, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return 0.0
    r_safe = np.maximum(r, -0.95)
    log1p = np.log1p(r_safe)
    expo = (1.0 - float(gamma)) * log1p
    m_max = float(np.max(expo))
    log_mean = m_max + math.log(float(np.mean(np.exp(expo - m_max))))
    log_cer_ann = (ann_factor / (1.0 - float(gamma))) * log_mean
    if log_cer_ann < -10.0:
        return -100.0
    return float((math.exp(log_cer_ann) - 1.0) * 100.0)


def simulate_retail_mutex_portfolio(
    bars_by_prod: Dict[str, pd.DataFrame],
    signals_by_prod: Dict[str, dict],
    start_date: str,
    end_date: str,
    init_equity: float = 10_000.0,
    slippage_ticks: float = 2.0,
    comm_mult: float = 1.0,
    delay_bars: int = 0,
    products: Sequence[str] = TRADABLE_UNIVERSE,
    max_risk_frac: float = 0.095,
    use_risk_gate: bool = True,
    pretrade_margin_cap: float = PRETRADE_MARGIN_CAP,
    broker_margin_cap: float = BROKER_MARGIN_CAP,
) -> dict:
    """
    Discrete 1-lot, mutually-exclusive retail portfolio simulation over [start_date, end_date].
    Synchronizes multi-commodity timelines via union of `datetime_ns` so irregular
    1H/15m session edges (e.g. historical 23:00 bars) never cause index mismatches.
    """
    elig_prods = [p for p in products if CONTRACT_SPECS[p]["track2_eligible"] and p in bars_by_prod]
    active_bounds: Dict[str, Tuple[int, int]] = {}
    for p in elig_prods:
        td_p = bars_by_prod[p]["trading_date"].to_numpy()
        idxs_p = np.flatnonzero((td_p >= start_date) & (td_p <= end_date))
        if len(idxs_p) > 0:
            active_bounds[p] = (int(idxs_p[0]), int(idxs_p[-1]))

    if not active_bounds:
        return {"trades": 0, "net_pnl": 0.0}

    active_prods = [p for p in elig_prods if p in active_bounds]
    master_ns = np.unique(
        np.concatenate(
            [
                bars_by_prod[p]["datetime_ns"].iloc[active_bounds[p][0] : active_bounds[p][1] + 1].to_numpy(dtype=np.int64)
                for p in active_prods
            ]
        )
    )
    n_slice = len(master_ns)
    master_td = np.empty(n_slice, dtype=object)

    data = {}
    for p in active_prods:
        df = bars_by_prod[p]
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
            "mult": float(spec["mult"]),
            "tick": float(spec["tick"]),
            "mrate": float(spec["margin_rate"]),
            "slip_pts": float(slippage_ticks * spec["tick"]),
            "s_p": s_p,
            "e_p": e_p,
            "ns_to_ip": ns_to_ip,
            "last_close": float(o_arr[s_p]),
            "dt": df["datetime"].to_numpy(),
            "td": df["trading_date"].to_numpy(),
            "o": o_arr,
            "h": df["high"].to_numpy(dtype=np.float64),
            "l": df["low"].to_numpy(dtype=np.float64),
            "c": df["close"].to_numpy(dtype=np.float64),
            "ep": df["contract_epoch"].to_numpy(dtype=np.int64),
            "cn": df["resolved_contract"].to_numpy(),
            "will_roll": df["will_roll_next"].to_numpy(dtype=bool),
            "is_last_hol": df["obj_is_last_pre_holiday_bar"].to_numpy(dtype=bool) if "obj_is_last_pre_holiday_bar" in df.columns else np.zeros(len(df), dtype=bool),
            "hol_exit_flag": df["obj_force_holiday_exit"].to_numpy(dtype=bool) if "obj_force_holiday_exit" in df.columns else np.zeros(len(df), dtype=bool),
            "ent": sig["entry_dir"],
            "score": sig["entry_score"],
            "ex": sig["exit_sig"],
            "sl_d": sig["sl_dist"],
            "tp_d": sig["tp_dist"],
            "tr_d": sig.get("trail_dist", np.zeros(len(df), dtype=np.float64)),
            "tr_act": sig.get("trail_activate_dist", np.zeros(len(df), dtype=np.float64)),
            "mh_arr": sig.get("max_hold_arr", None),
            "mh_const": int(sig.get("max_hold", 48)),
            "use_hol_backstop": bool(sig.get("use_holiday_backstop", False)),
        }

    cash = float(init_equity)
    peak_eq = float(init_equity)
    min_eq_intrabar = float(init_equity)
    max_dd_intrabar = 0.0

    pos: Optional[dict] = None
    pend_exit: Optional[str] = None
    pend_entry: Optional[dict] = None

    margin_skips = 0
    pretrade_margin_filtered = 0
    pretrade_risk_filtered = 0
    mutex_occupied_signals = 0
    total_raw_signals = 0
    dual_touch_sl = 0
    limit_blocks = 0
    rollover_closes = 0
    trades: List[dict] = []

    eq_arr = np.empty(n_slice, dtype=np.float64)
    margin_arr = np.zeros(n_slice, dtype=np.float64)
    in_pos_arr = np.zeros(n_slice, dtype=bool)

    def _close_r(bar_ip: int, exit_raw: float, reason: str) -> None:
        nonlocal cash, pos, rollover_closes
        assert pos is not None
        p = pos["prod"]
        dp = data[p]
        assert dp["ep"][bar_ip] == pos["entry_epoch"]
        assert str(dp["cn"][bar_ip]) == pos["entry_contract"]
        d = pos["dir"]
        exit_exec = exit_raw - d * dp["slip_pts"]
        exit_comm = calc_commission(p, exit_exec, lots=1, comm_mult=comm_mult)
        gross = (exit_raw - pos["entry_raw"]) * d * dp["mult"]
        slip_rmb = (abs(pos["entry_exec"] - pos["entry_raw"]) + abs(exit_exec - exit_raw)) * dp["mult"]
        tot_comm = pos["entry_comm"] + exit_comm
        cash += (exit_exec - pos["entry_exec"]) * d * dp["mult"] - exit_comm
        net = gross - slip_rmb - tot_comm
        if reason == "ROLLOVER_CLOSE":
            rollover_closes += 1
        trades.append(
            {
                "product": p,
                "direction": "LONG" if d == 1 else "SHORT",
                "entry_dt": pos["entry_dt"],
                "exit_dt": str(dp["dt"][bar_ip]),
                "entry_td": pos["entry_td"],
                "exit_td": str(dp["td"][bar_ip]),
                "entry_contract": pos["entry_contract"],
                "exit_contract": str(dp["cn"][bar_ip]),
                "gross_pnl": round(gross, 2),
                "commission": round(tot_comm, 2),
                "slippage": round(slip_rmb, 2),
                "net_pnl": round(net, 2),
                "hold_bars": int(bar_ip - pos["entry_bar"]),
                "exit_reason": reason,
            }
        )
        pos = None

    for k_pos in range(n_slice):
        # 1. Open active exit
        if pend_exit is not None and pos is not None:
            dp = data[pos["prod"]]
            ip = int(dp["ns_to_ip"][k_pos])
            if ip >= 0:
                hi, li, oi, ci = float(dp["h"][ip]), float(dp["l"][ip]), float(dp["o"][ip]), float(dp["c"][ip])
                bar_locked = hi == li
                pcv = float(dp["c"][ip - 1]) if ip > 0 else oi
                locked_up = bar_locked and (ci > pcv)
                locked_dn = bar_locked and (ci < pcv)
                if not ((pos["dir"] == 1 and locked_dn) or (pos["dir"] == -1 and locked_up) or bar_locked):
                    _close_r(ip, oi, pend_exit)
                    pend_exit = None
                else:
                    limit_blocks += 1

        # 2. Open pending entry
        if pend_entry is not None:
            pe = pend_entry
            dp = data[pe["prod"]]
            ip = int(dp["ns_to_ip"][k_pos])
            if ip >= 0 and ip >= pe["fill_ip"]:
                pend_entry = None
                if pos is None:
                    p = pe["prod"]
                    hi, li, oi = float(dp["h"][ip]), float(dp["l"][ip]), float(dp["o"][ip])
                    bar_locked = hi == li
                    if dp["ep"][ip] == pe["sig_epoch"] and (not bar_locked):
                        req_m = oi * dp["mult"] * dp["mrate"]
                        if cash <= 0.0 or req_m > broker_margin_cap * cash:
                            margin_skips += 1
                        else:
                            d = pe["dir"]
                            en_exec = oi + d * dp["slip_pts"]
                            en_comm = calc_commission(p, en_exec, lots=1, comm_mult=comm_mult)
                            cash -= en_comm
                            tk = dp["tick"]
                            if d == 1:
                                sl_px = float(math.floor((oi - pe["sl_d"]) / tk) * tk)
                                tp_px = float(math.ceil((oi + pe["tp_d"]) / tk) * tk) if pe["tp_d"] > 0 else None
                            else:
                                sl_px = float(math.ceil((oi + pe["sl_d"]) / tk) * tk)
                                tp_px = float(math.floor((oi - pe["tp_d"]) / tk) * tk) if pe["tp_d"] > 0 else None
                            pos = {
                                "prod": p,
                                "dir": d,
                                "sig_bar": pe["sig_bar"],
                                "entry_bar": ip,
                                "entry_dt": str(dp["dt"][ip]),
                                "entry_td": str(dp["td"][ip]),
                                "entry_epoch": int(dp["ep"][ip]),
                                "entry_contract": str(dp["cn"][ip]),
                                "entry_raw": oi,
                                "entry_exec": en_exec,
                                "entry_comm": en_comm,
                                "sl_px": sl_px,
                                "tp_px": tp_px,
                                "trail_d": pe["tr_d"],
                                "trail_act": pe["tr_act"],
                                "max_hold": pe["mh"],
                                "best_px": oi,
                            }

        # 3. Intrabar stop-loss / take-profit checks
        if pos is not None:
            dp = data[pos["prod"]]
            ip = int(dp["ns_to_ip"][k_pos])
            if ip >= 0:
                oi, hi, li, ci = float(dp["o"][ip]), float(dp["h"][ip]), float(dp["l"][ip]), float(dp["c"][ip])
                bar_locked = hi == li
                pcv = float(dp["c"][ip - 1]) if ip > 0 else oi
                locked_up = bar_locked and (ci > pcv)
                locked_dn = bar_locked and (ci < pcv)
                d = pos["dir"]
                sl_px = pos["sl_px"]
                tp_px = pos["tp_px"]

                if d == 1:
                    if oi <= sl_px:
                        if not locked_dn:
                            _close_r(ip, oi, "SL_GAP")
                        else:
                            limit_blocks += 1
                    elif tp_px is not None and li <= sl_px and hi >= tp_px:
                        dual_touch_sl += 1
                        if not bar_locked:
                            _close_r(ip, sl_px, "SL_DUAL")
                        else:
                            limit_blocks += 1
                    elif li <= sl_px:
                        if not locked_dn:
                            _close_r(ip, sl_px, "SL")
                        else:
                            limit_blocks += 1
                    elif tp_px is not None and oi >= tp_px:
                        if not locked_dn:
                            _close_r(ip, oi, "TP_GAP")
                    elif tp_px is not None and hi >= tp_px:
                        if not locked_dn:
                            _close_r(ip, tp_px, "TP")
                else:
                    if oi >= sl_px:
                        if not locked_up:
                            _close_r(ip, oi, "SL_GAP")
                        else:
                            limit_blocks += 1
                    elif tp_px is not None and hi >= sl_px and li <= tp_px:
                        dual_touch_sl += 1
                        if not bar_locked:
                            _close_r(ip, sl_px, "SL_DUAL")
                        else:
                            limit_blocks += 1
                    elif hi >= sl_px:
                        if not locked_up:
                            _close_r(ip, sl_px, "SL")
                        else:
                            limit_blocks += 1
                    elif tp_px is not None and oi <= tp_px:
                        if not locked_up:
                            _close_r(ip, oi, "TP_GAP")
                    elif tp_px is not None and li <= tp_px:
                        if not locked_up:
                            _close_r(ip, tp_px, "TP")

        # 4. Intrabar worst equity
        if pos is not None:
            dp = data[pos["prod"]]
            ip = int(dp["ns_to_ip"][k_pos])
            if ip >= 0:
                worst_px = float(dp["l"][ip]) if pos["dir"] == 1 else float(dp["h"][ip])
            else:
                worst_px = dp["last_close"]
            eq_worst = cash + (worst_px - pos["entry_exec"]) * pos["dir"] * dp["mult"]
        else:
            eq_worst = cash
        min_eq_intrabar = min(min_eq_intrabar, eq_worst)
        max_dd_intrabar = max(max_dd_intrabar, peak_eq - eq_worst)

        # 5. Update trailing stop after intrabar checks
        if pos is not None and pos["trail_d"] > 0:
            dp = data[pos["prod"]]
            ip = int(dp["ns_to_ip"][k_pos])
            if ip >= 0:
                tk = dp["tick"]
                if pos["dir"] == 1:
                    pos["best_px"] = max(pos["best_px"], float(dp["h"][ip]))
                    if (pos["best_px"] - pos["entry_raw"]) >= pos["trail_act"]:
                        cand = float(math.floor((pos["best_px"] - pos["trail_d"]) / tk) * tk)
                        if cand > pos["sl_px"]:
                            pos["sl_px"] = cand
                else:
                    pos["best_px"] = min(pos["best_px"], float(dp["l"][ip]))
                    if (pos["entry_raw"] - pos["best_px"]) >= pos["trail_act"]:
                        cand = float(math.ceil((pos["best_px"] + pos["trail_d"]) / tk) * tk)
                        if cand < pos["sl_px"]:
                            pos["sl_px"] = cand

        # 6. Forced rollover / pre-holiday backstop / fold end close
        if pos is not None:
            dp = data[pos["prod"]]
            ip = int(dp["ns_to_ip"][k_pos])
            if ip >= 0:
                if dp["will_roll"][ip]:
                    _close_r(ip, float(dp["c"][ip]), "ROLLOVER_CLOSE")
                    pend_exit = None
                elif dp["use_hol_backstop"] and dp["is_last_hol"][ip]:
                    _close_r(ip, float(dp["c"][ip]), "HOLIDAY_CLOSE")
                    pend_exit = None
                elif ip == dp["e_p"]:
                    _close_r(ip, float(dp["c"][ip]), "FOLD_END")
                    pend_exit = None

        # Refresh last known closes
        for p in active_prods:
            dp_u = data[p]
            ip_u = int(dp_u["ns_to_ip"][k_pos])
            if ip_u >= 0:
                dp_u["last_close"] = float(dp_u["c"][ip_u])

        # 7. Close-of-bar signals & mutually-exclusive selection
        for p in active_prods:
            dp = data[p]
            ip = int(dp["ns_to_ip"][k_pos])
            if ip >= 0 and ip < dp["e_p"]:
                if (not dp["will_roll"][ip]) and dp["ent"][ip] != 0 and dp["sl_d"][ip] > 0:
                    if not (dp["use_hol_backstop"] and (dp["hol_exit_flag"][ip] or dp["is_last_hol"][ip])):
                        total_raw_signals += 1
                        if pos is not None:
                            mutex_occupied_signals += 1

        if pos is not None:
            dp = data[pos["prod"]]
            ip = int(dp["ns_to_ip"][k_pos])
            if ip >= 0 and ip < dp["e_p"] and (not dp["will_roll"][ip]) and pend_exit is None:
                d = pos["dir"]
                exv = dp["ex"][ip]
                if exv == 2 or (exv == 1 and d == 1) or (exv == -1 and d == -1):
                    pend_exit = "SIG_EXIT"
                elif pos["max_hold"] > 0 and (ip - pos["entry_bar"] + 1) >= pos["max_hold"]:
                    pend_exit = "TIME_EXIT"
        elif pend_entry is None:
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
                est_margin = float(dp["c"][ip]) * dp["mult"] * dp["mrate"]
                if cash <= 0.0 or est_margin > pretrade_margin_cap * cash:
                    continue
                any_margin_ok = True
                est_stop_risk = float(dp["sl_d"][ip]) * dp["mult"] + round_trip_friction_rmb(
                    p, float(dp["c"][ip]), slippage_ticks=slippage_ticks, comm_mult=comm_mult
                )
                if use_risk_gate and max_risk_frac > 0.0 and est_stop_risk > max_risk_frac * cash:
                    continue
                ratio = abs(float(dp["score"][ip])) / max(est_margin, 1.0)
                if ratio > best_ratio:
                    best_ratio = ratio
                    mh_v = int(dp["mh_arr"][ip]) if dp["mh_arr"] is not None else dp["mh_const"]
                    best_cand = {
                        "prod": p,
                        "fill_ip": min(ip + 1 + delay_bars, dp["e_p"]),
                        "sig_bar": ip,
                        "sig_epoch": int(dp["ep"][ip]),
                        "dir": int(dp["ent"][ip]),
                        "sl_d": float(dp["sl_d"][ip]),
                        "tp_d": float(dp["tp_d"][ip]),
                        "tr_d": float(dp["tr_d"][ip]),
                        "tr_act": float(dp["tr_act"][ip]),
                        "mh": max(mh_v, 1),
                    }
            if best_cand is not None:
                pend_entry = best_cand
            elif any_raw_sig:
                if any_margin_ok:
                    pretrade_risk_filtered += 1
                else:
                    pretrade_margin_filtered += 1

        # 8. End-of-bar MTM equity
        if pos is not None:
            dp = data[pos["prod"]]
            mtm_raw = dp["last_close"]
            mtm_exec = mtm_raw - pos["dir"] * dp["slip_pts"]
            mtm_comm = calc_commission(pos["prod"], mtm_exec, lots=1, comm_mult=comm_mult)
            eq_close = cash + (mtm_exec - pos["entry_exec"]) * pos["dir"] * dp["mult"] - mtm_comm
            margin_arr[k_pos] = mtm_raw * dp["mult"] * dp["mrate"]
            in_pos_arr[k_pos] = True
        else:
            eq_close = cash
        eq_arr[k_pos] = eq_close
        if eq_close > peak_eq:
            peak_eq = eq_close

    daily_eq = pd.Series(eq_arr, index=master_td).groupby(level=0, sort=False).last()
    daily_in_pos = pd.Series(in_pos_arr, index=master_td).groupby(level=0, sort=False).any()
    daily_margin = pd.Series(margin_arr, index=master_td).groupby(level=0, sort=False).max()

    return {
        "trades": len(trades),
        "trade_list": trades,
        "daily_eq": daily_eq,
        "daily_in_pos": daily_in_pos,
        "daily_margin": daily_margin,
        "init_equity": float(init_equity),
        "end_equity": float(daily_eq.iloc[-1]),
        "min_eq_intrabar": float(min_eq_intrabar),
        "max_dd_intrabar": float(max_dd_intrabar),
        "margin_skips": int(margin_skips),
        "pretrade_margin_filtered": int(pretrade_margin_filtered),
        "pretrade_risk_filtered": int(pretrade_risk_filtered),
        "mutex_occupied_signals": int(mutex_occupied_signals),
        "total_raw_signals": int(total_raw_signals),
        "dual_touch_sl": int(dual_touch_sl),
        "limit_blocks": int(limit_blocks),
        "rollover_closes": int(rollover_closes),
    }
