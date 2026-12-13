#!/usr/bin/env python
"""
make_sample_data.py
================================================================================
Standalone deterministic generator for the **fully synthetic** sample dataset
shipped with the replication package of:

    "Cross-Market Divergence Mean-Reversion"  (9-product Chinese commodity
    futures, 4H session bars + 1D daily bars, 2018-12-10 ~ 2026-11-23)

The generated parquet files are schema-perfect stand-ins for the licensed
historical data used by the paper.  They contain NO real market information:
every price, volume, open-interest number and contract label is simulated from
a fixed RNG seed, so the full pipeline can be smoke-tested offline.

Schema
------
Each file starts with the canonical 32-column dual-track schema used everywhere
in the project:

    datetime, datetime_ns, close_datetime, close_ts_ns, trading_date,
    symbol, underlying_symbol, data_source, causal_contract, resolved_contract,
    contract_epoch, open, high, low, close, volume, open_oi, close_oi,
    is_rollover, roll_detect_reason, rollover_gap, is_external_gap, roll_factor,
    cum_rollover_gap, adj_open, adj_high, adj_low, adj_close,
    smooth_open, smooth_high, smooth_low, smooth_close

4H files append ``half_id`` (0 = night session, 1 = day session) and ``hm``
before the derived block; 1D files go straight to the derived block.

The derived block mirrors the columns materialised by
``paper_research/src/academic_engine.py`` (bar features -> D-1 macro alignment
-> causal peer alignment) so that the real feature builder can be run directly
on ``sample_data/`` without a KeyError.

Reproducibility
---------------
    python scripts/make_sample_data.py                 # regenerate sample_data/
    python scripts/make_sample_data.py --verify-only   # validate existing files

Seed: ``SEED = 20261212`` (see ``sample_data/README.md``).

DISCLAIMER: numbers are meaningless, not derived from any licensed data, and
must never be interpreted as market evidence.
"""

from __future__ import annotations

import argparse
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

# ==============================================================================
# 0. Global configuration
# ==============================================================================
SEED = 20261212  # fixed, documented in sample_data/README.md

BJ_TZ = timezone(timedelta(hours=8))
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_DAY = timedelta(days=1)

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # replication_package/
DEFAULT_OUT_DIR = PROJECT_ROOT / "sample_data"

START_TD = "2018-12-10"   # first delivered trading day
END_TD = "2026-11-23"     # last delivered trading day
# Internal (unshipped) warm-up so that 244-day / 60-day features are finite on
# the first delivered bar.  Only rows with trading_date >= START_TD are written.
WARMUP_START = "2017-06-01"

# Product universe.  `role` follows the paper: 4 tradable + 5 information-only.
PRODUCT_ORDER: Tuple[str, ...] = ("MA", "M", "RB", "FU", "EG", "FG", "SA", "SC", "JM")
ALL_9_PRODUCTS: Tuple[str, ...] = ("RB", "JM", "FG", "MA", "EG", "SA", "SC", "FU", "M")
TRADABLE_UNIVERSE: Tuple[str, ...] = ("MA", "M", "RB", "FU")
INTRADAY_7_PRODUCTS: Tuple[str, ...] = ("MA", "EG", "M", "RB", "FU", "FG", "SA")
INFO_ONLY_UNIVERSE: Tuple[str, ...] = ("EG", "FG", "SA", "SC", "JM")

PRODUCTS: Dict[str, dict] = {
    # name / exchange prefix / contract code style / delivery-month cycle
    "MA": dict(name="Methanol", prefix="CZCE.MA", style="czce", cycle=(1, 5, 9),
               lead_days=20, base=2400.0, tick=1.0, mult=10.0, margin=0.185,
               adv=1_000_000, oi=740_000, sector="chem", beta_m=0.62, beta_s=0.52,
               roll_bias=-0.004, wick=1.1, role="TRADABLE"),
    "M": dict(name="Soybean Meal", prefix="DCE.m", style="dce", cycle=(1, 5, 9),
              lead_days=30, base=3200.0, tick=1.0, mult=10.0, margin=0.140,
              adv=980_000, oi=1_360_000, sector="agri", beta_m=0.55, beta_s=0.58,
              roll_bias=0.003, wick=1.0, role="TRADABLE"),
    "RB": dict(name="Rebar", prefix="SHFE.rb", style="shfe", cycle=(1, 5, 10),
               lead_days=30, base=3600.0, tick=1.0, mult=10.0, margin=0.140,
               adv=1_820_000, oi=1_530_000, sector="ferrous", beta_m=0.66, beta_s=0.55,
               roll_bias=-0.002, wick=1.0, role="TRADABLE"),
    "FU": dict(name="Fuel Oil", prefix="SHFE.fu", style="shfe", cycle=(1, 5, 9),
               lead_days=30, base=2800.0, tick=1.0, mult=10.0, margin=0.160,
               adv=800_000, oi=270_000, sector="energy", beta_m=0.60, beta_s=0.55,
               roll_bias=0.002, wick=1.0, role="TRADABLE"),
    "EG": dict(name="Ethylene Glycol", prefix="DCE.eg", style="dce", cycle=(1, 5, 9),
               lead_days=30, base=4500.0, tick=1.0, mult=10.0, margin=0.165,
               adv=350_000, oi=273_000, sector="chem", beta_m=0.58, beta_s=0.52,
               roll_bias=-0.010, wick=1.1, role="INFO_ONLY"),
    "FG": dict(name="Flat Glass", prefix="CZCE.FG", style="czce", cycle=(1, 5, 9),
               lead_days=20, base=1800.0, tick=1.0, mult=20.0, margin=0.180,
               adv=720_000, oi=560_000, sector="ferrous_const", beta_m=0.50, beta_s=0.52,
               roll_bias=0.005, wick=1.2, role="INFO_ONLY"),
    "SA": dict(name="Soda Ash", prefix="CZCE.SA", style="czce", cycle=(1, 5, 9),
               lead_days=20, base=1900.0, tick=1.0, mult=20.0, margin=0.180,
               adv=1_000_000, oi=700_000, sector="chem", beta_m=0.52, beta_s=0.50,
               roll_bias=-0.003, wick=1.2, role="INFO_ONLY"),
    "SC": dict(name="Crude Oil", prefix="INE.sc", style="ine", cycle=tuple(range(1, 13)),
               lead_days=40, base=550.0, tick=0.1, mult=1000.0, margin=0.180,
               adv=130_000, oi=30_000, sector="energy_global", beta_m=0.52, beta_s=0.60,
               roll_bias=0.008, wick=1.3, role="INFO_ONLY"),
    "JM": dict(name="Coking Coal", prefix="DCE.jm", style="dce", cycle=(1, 5, 9),
               lead_days=30, base=1400.0, tick=0.5, mult=60.0, margin=0.180,
               adv=250_000, oi=175_000, sector="ferrous", beta_m=0.62, beta_s=0.55,
               roll_bias=-0.004, wick=1.2, role="INFO_ONLY"),
}

CANONICAL_32: Tuple[str, ...] = (
    "datetime", "datetime_ns", "close_datetime", "close_ts_ns", "trading_date",
    "symbol", "underlying_symbol", "data_source", "causal_contract",
    "resolved_contract", "contract_epoch", "open", "high", "low", "close",
    "volume", "open_oi", "close_oi", "is_rollover", "roll_detect_reason",
    "rollover_gap", "is_external_gap", "roll_factor", "cum_rollover_gap",
    "adj_open", "adj_high", "adj_low", "adj_close",
    "smooth_open", "smooth_high", "smooth_low", "smooth_close",
)

# Per-product daily macro block emitted by build_9prod_daily_macro_v2.
MACRO_PER_PRODUCT: Tuple[str, ...] = (
    "d1_adj_close", "d1_z1", "d1_s5", "d1_s10", "d1_vol20", "d1_ewma60_vol",
    "d1_hv20", "d1_hv_ratio", "d1_bull_ma5", "d1_bull_ma20", "d1_bear_ma20",
    "d1_bear_strong", "d1_ret12m", "d1_ret3m", "d1_oi_chg5",
)
PEER_COLS: Tuple[str, ...] = tuple(f"peer_{q}_adj_close" for q in INTRADAY_7_PRODUCTS)

BOOL_COLS = ("is_rollover", "is_external_gap")
STRING_COLS = (
    "datetime", "close_datetime", "trading_date", "symbol", "underlying_symbol",
    "data_source", "causal_contract", "resolved_contract", "roll_detect_reason",
)


# ==============================================================================
# 1. Calendar (rough Chinese statutory-holiday set)
# ==============================================================================
# Approximate exchange closures (weekends handled separately).  The sample data
# are synthetic; this calendar only needs to be *roughly* right so that the
# objective pre-holiday logic has something to chew on.
HOLIDAY_RANGES: Tuple[Tuple[str, str], ...] = (
    # 2017 (warm-up only)
    ("2017-01-01", "2017-01-02"), ("2017-01-27", "2017-02-02"),
    ("2017-04-02", "2017-04-04"), ("2017-04-29", "2017-05-01"),
    ("2017-05-28", "2017-05-30"), ("2017-10-01", "2017-10-08"),
    # 2018
    ("2018-01-01", "2018-01-01"), ("2018-02-15", "2018-02-21"),
    ("2018-04-05", "2018-04-07"), ("2018-04-29", "2018-05-01"),
    ("2018-06-16", "2018-06-18"), ("2018-09-22", "2018-09-24"),
    ("2018-10-01", "2018-10-07"), ("2018-12-30", "2018-12-31"),
    # 2019
    ("2019-01-01", "2019-01-01"), ("2019-02-04", "2019-02-10"),
    ("2019-04-05", "2019-04-07"), ("2019-05-01", "2019-05-04"),
    ("2019-06-07", "2019-06-09"), ("2019-09-13", "2019-09-15"),
    ("2019-10-01", "2019-10-07"),
    # 2020
    ("2020-01-01", "2020-01-01"), ("2020-01-24", "2020-02-02"),
    ("2020-04-04", "2020-04-06"), ("2020-05-01", "2020-05-05"),
    ("2020-06-25", "2020-06-27"), ("2020-10-01", "2020-10-08"),
    # 2021
    ("2021-01-01", "2021-01-03"), ("2021-02-11", "2021-02-17"),
    ("2021-04-03", "2021-04-05"), ("2021-05-01", "2021-05-05"),
    ("2021-06-12", "2021-06-14"), ("2021-09-19", "2021-09-21"),
    ("2021-10-01", "2021-10-07"),
    # 2022
    ("2022-01-01", "2022-01-03"), ("2022-01-31", "2022-02-06"),
    ("2022-04-03", "2022-04-05"), ("2022-04-30", "2022-05-04"),
    ("2022-06-03", "2022-06-05"), ("2022-09-10", "2022-09-12"),
    ("2022-10-01", "2022-10-07"),
    # 2023
    ("2023-01-01", "2023-01-02"), ("2023-01-21", "2023-01-27"),
    ("2023-04-05", "2023-04-05"), ("2023-04-29", "2023-05-03"),
    ("2023-06-22", "2023-06-24"), ("2023-09-29", "2023-10-06"),
    # 2024
    ("2024-01-01", "2024-01-01"), ("2024-02-10", "2024-02-17"),
    ("2024-04-04", "2024-04-06"), ("2024-05-01", "2024-05-05"),
    ("2024-06-08", "2024-06-10"), ("2024-09-15", "2024-09-17"),
    ("2024-10-01", "2024-10-07"),
    # 2025
    ("2025-01-01", "2025-01-01"), ("2025-01-28", "2025-02-04"),
    ("2025-04-04", "2025-04-06"), ("2025-05-01", "2025-05-05"),
    ("2025-05-31", "2025-06-02"), ("2025-10-01", "2025-10-08"),
    # 2026 (approximate)
    ("2026-01-01", "2026-01-02"), ("2026-02-15", "2026-02-21"),
    ("2026-04-04", "2026-04-06"), ("2026-05-01", "2026-05-05"),
    ("2026-06-19", "2026-06-21"), ("2026-09-25", "2026-09-27"),
    ("2026-10-01", "2026-10-07"),
)


def _holiday_dates() -> set:
    out = set()
    for s, e in HOLIDAY_RANGES:
        d = date.fromisoformat(s)
        end = date.fromisoformat(e)
        while d <= end:
            out.add(d)
            d += _DAY
    return out


def build_trading_dates(start: str, end: str) -> List[str]:
    """Weekdays in [start, end] minus the rough statutory-holiday set."""
    holidays = _holiday_dates()
    cur = date.fromisoformat(start)
    last = date.fromisoformat(end)
    out: List[str] = []
    while cur <= last:
        if cur.weekday() < 5 and cur not in holidays:
            out.append(cur.isoformat())
        cur += _DAY
    return out


def _prev_weekday(d: date) -> date:
    d -= _DAY
    while d.weekday() >= 5:
        d -= _DAY
    return d


def _bj_ns(d: date, hm: str) -> int:
    """Naive Beijing-wall-clock timestamp -> int64 nanoseconds since UTC epoch."""
    hh, mm = (int(x) for x in hm.split(":"))
    dt = datetime(d.year, d.month, d.day, hh, mm, tzinfo=BJ_TZ)
    delta = dt - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000


# ==============================================================================
# 2. Contract schedule (causal rollover calendar)
# ==============================================================================
def _candidate_deliveries(cycle: Sequence[int]) -> List[Tuple[int, int]]:
    years = range(2015, 2030)
    cands = [(y, m) for y in years for m in sorted(cycle)]
    cands.sort()
    return cands


def _contract_code(prod: str, year: int, month: int) -> str:
    spec = PRODUCTS[prod]
    if spec["style"] == "czce":
        return f"{spec['prefix']}{str(year)[-1]}{month:02d}"
    return f"{spec['prefix']}{year}{month:02d}"


def build_roll_schedule(prod: str, tds: Sequence[str]) -> Tuple[List[str], Dict[int, float]]:
    """
    Return (underlying_symbol per trading day, {day_index: log-gap}).

    The main contract is the nearest delivery-month contract that is still more
    than ``lead_days`` calendar days away; when it gets closer than that the
    series rolls forward to the next cycle month.  The roll gap is drawn from a
    product-specific contango/backwardation distribution.
    """
    spec = PRODUCTS[prod]
    cands = _candidate_deliveries(spec["cycle"])
    first = date.fromisoformat(tds[0])
    idx = 0
    while (date(cands[idx][0], cands[idx][1], 1) - first).days <= spec["lead_days"]:
        idx += 1
    cur = cands[idx]
    labels: List[str] = []
    gaps: Dict[str, float] = {}
    for td in tds:
        d = date.fromisoformat(td)
        while (date(cur[0], cur[1], 1) - d).days <= spec["lead_days"]:
            cur = cands[cands.index(cur) + 1]
            gap = float(np.clip(_rng.normal(spec["roll_bias"], 0.012), -0.065, 0.065))
            gaps[td] = math.log(1.0 + gap)
        labels.append(_contract_code(prod, cur[0], cur[1]))
    return labels, gaps


# ==============================================================================
# 3. Price / OHLCV simulation
# ==============================================================================
_rng = np.random.default_rng(SEED)  # module-level, consumed in a fixed order


def _make_factor_series(n_bars: int) -> Dict[str, np.ndarray]:
    """Market + sector factors shared by all products on the 4H clock."""
    f_mkt = _rng.standard_normal(n_bars) * 0.0070
    # Slow systemic-comovement regime: in stress windows the market factor
    # dominates, which lifts the rolling PCA eigenvalue concentration
    # (macro_sync_ratio) towards the values observed in the real panel.
    phi, sig = 0.997, 0.017
    state = np.zeros(n_bars)
    shocks = _rng.standard_normal(n_bars) * sig
    for i in range(1, n_bars):
        state[i] = phi * state[i - 1] + shocks[i]
    mkt_scale = np.exp(np.clip(state, -0.45, 0.45))
    sectors = ("chem", "agri", "ferrous", "ferrous_const", "energy", "energy_global")
    f_sec = {s: _rng.standard_normal(n_bars) * 0.0060 for s in sectors}
    return {"market": f_mkt, "market_scale": mkt_scale, **{f"sec_{s}": f_sec[s] for s in sectors}}


def _bar_grid(tds: Sequence[str]) -> List[dict]:
    """Chronological 4H bar grid; 1-bar days occur right after a holiday gap."""
    bars: List[dict] = []
    prev_td: str | None = None
    for td in tds:
        d = date.fromisoformat(td)
        if prev_td is not None and _prev_weekday(d).isoformat() == prev_td:
            cal = _prev_weekday(d)
            bars.append(dict(trading_date=td, half_id=0, night=True,
                             cal_date=cal, datetime=f"{cal.isoformat()} 21:00:00",
                             close_datetime=f"{cal.isoformat()} 23:00:00",
                             datetime_ns=_bj_ns(cal, "21:00"),
                             close_ts_ns=_bj_ns(cal, "23:00")))
        bars.append(dict(trading_date=td, half_id=1, night=False,
                         cal_date=d, datetime=f"{d.isoformat()} 09:00:00",
                         close_datetime=f"{d.isoformat()} 15:00:00",
                         datetime_ns=_bj_ns(d, "09:00"),
                         close_ts_ns=_bj_ns(d, "15:00")))
        prev_td = td
    return bars


def _simulate_4h(prod: str, bars: Sequence[dict], factors: Dict[str, np.ndarray],
                 roll_gaps: Dict[str, float], rng: np.random.Generator) -> pd.DataFrame:
    """Simulate one product's raw 4H OHLCV path (continuous main series)."""
    spec = PRODUCTS[prod]
    base = spec["base"]
    tick = spec["tick"]
    log_base = math.log(base)
    beta_m = spec["beta_m"] * 1.15
    beta_s = spec["beta_s"] * 1.10
    f_mkt = factors["market"] * factors["market_scale"]
    f_sec = factors[f"sec_{spec['sector']}"]
    n = len(bars)
    # Slowly varying idiosyncratic-volatility regime: lets the cross-sectional
    # correlation (hence macro_sync_ratio) breathe like a real commodity panel.
    idio_phi, idio_sig = 0.995, 0.020
    idio_state = np.empty(n, dtype=np.float64)
    idio_state[0] = 0.0
    shocks = rng.standard_normal(n) * idio_sig
    for i in range(1, n):
        idio_state[i] = idio_phi * idio_state[i - 1] + shocks[i]
    idio_scale = np.exp(np.clip(idio_state, -1.0, 1.0))
    idio = rng.standard_normal(n) * (0.0070 * 0.92) * idio_scale
    oi_noise = rng.normal(0.0, 0.004, n)
    vol_noise = rng.normal(0.0, 0.35, n)
    wick_noise = np.abs(rng.normal(0.0, 0.0013, n))
    jump_draw = rng.random(n)
    jump_mag = rng.normal(0.0, 0.020, n)
    day_vol_noise = rng.normal(0.0, 0.0006, n)
    roll_gap_by_td = roll_gaps

    # locate first bar index of each trading date
    first_bar_of_td: Dict[str, int] = {}
    for i, b in enumerate(bars):
        first_bar_of_td.setdefault(b["trading_date"], i)

    rows: List[dict] = []
    log_adj = log_base
    prev_close_adj = math.exp(log_adj)
    log_off = 0.0   # cumulative roll offset (undone by roll_factor / adj_*)
    log_gap = 0.0   # cumulative news/session gap shift (kept in adj prices)
    base_oi = float(spec["oi"])
    close_oi_prev = float(np.round(base_oi * (0.9 + 0.2 * rng.random())))
    for i, b in enumerate(bars):
        is_first = first_bar_of_td[b["trading_date"]] == i
        if is_first:
            # permanent session-open gap (overnight news); occasionally large
            g = float(day_vol_noise[i])
            if b["night"] and jump_draw[i] < 0.040:
                g += float(jump_mag[i])
            log_gap += g
            if b["trading_date"] in roll_gap_by_td:
                log_off += roll_gap_by_td[b["trading_date"]]

        mean_rev = -0.0009 * (log_adj - log_base)
        ret = (beta_m * f_mkt[i] + beta_s * f_sec[i] + idio[i] + mean_rev)
        open_adj = prev_close_adj
        close_adj = open_adj * math.exp(ret)
        mult = math.exp(log_off + log_gap)
        raw_open = open_adj * mult
        raw_close = close_adj * mult
        wick = wick_noise[i] * spec["wick"]
        hi_adj = max(open_adj, close_adj) * (1.0 + wick)
        lo_adj = min(open_adj, close_adj) * (1.0 - wick)
        hi_raw = hi_adj * mult
        lo_raw = lo_adj * mult

        raw_open = round(raw_open / tick) * tick
        raw_close = round(raw_close / tick) * tick
        hi_raw = round(hi_raw / tick) * tick
        lo_raw = round(lo_raw / tick) * tick
        raw_open = max(raw_open, tick)
        raw_close = max(raw_close, tick)
        hi_raw = max(hi_raw, raw_open, raw_close)
        lo_raw = min(lo_raw, raw_open, raw_close)
        lo_raw = max(lo_raw, tick)

        # volume: night session carries ~30% of the daily turnover
        sess_w = 0.30 if b["night"] else 0.70
        bar_vol = spec["adv"] / 2.0 * sess_w * 2.0 * math.exp(vol_noise[i])
        vol = int(max(1.0, round(bar_vol)))

        open_oi = int(close_oi_prev)
        if i == 0:
            open_oi = int(round(base_oi))
        close_oi = open_oi * math.exp(oi_noise[i])
        if is_first and b["trading_date"] in roll_gap_by_td:
            surge = math.exp(rng.normal(0.25, 0.55))
            close_oi *= float(np.clip(surge, 0.35, 3.0))
        close_oi = int(max(1_000, round(close_oi)))
        close_oi_prev = close_oi

        rows.append(dict(
            datetime=b["datetime"],
            datetime_ns=b["datetime_ns"],
            close_datetime=b["close_datetime"],
            close_ts_ns=b["close_ts_ns"],
            trading_date=b["trading_date"],
            half_id=b["half_id"],
            open=raw_open, high=hi_raw, low=lo_raw, close=raw_close,
            volume=vol, open_oi=open_oi, close_oi=close_oi,
        ))
        log_adj = math.log(close_adj)
        prev_close_adj = close_adj

    df = pd.DataFrame(rows)
    # Rescale so the *delivered* sample sits around the documented price level.
    shipped = df[(df["trading_date"] >= START_TD) & (df["trading_date"] <= END_TD)]
    median_close = float(shipped["close"].median())
    scale = spec["base"] / max(median_close, 1e-9)
    for c in ("open", "high", "low", "close"):
        df[c] = np.round(df[c] * scale / tick) * tick
    df["open"] = np.maximum(df["open"], tick)
    df["close"] = np.maximum(df["close"], tick)
    df["high"] = np.maximum.reduce([df["high"], df["open"], df["close"]])
    df["low"] = np.minimum.reduce([df["low"], df["open"], df["close"]])
    df["low"] = np.maximum(df["low"], tick)
    return df


def _attach_contract_labels(df4h: pd.DataFrame, labels_by_td: Dict[str, str], prod: str) -> pd.DataFrame:
    spec = PRODUCTS[prod]
    df4h = df4h.copy()
    df4h["underlying_symbol"] = df4h["trading_date"].map(labels_by_td).astype(str)
    df4h["symbol"] = f"KQ.m@{spec['prefix']}"
    df4h["data_source"] = "tqsdk_single_stitched"
    return df4h


def reanchor_dual_track(df: pd.DataFrame) -> pd.DataFrame:
    """
    Re-anchor the causal dual-track price system at the first *delivered* bar.

    The state machine and the rolling features are computed on the (unshipped)
    warm-up history, so their cumulative factors start mid-history.  A standalone
    dataset must instead start at ``roll_factor == 1``, ``cum_rollover_gap == 0``,
    ``contract_epoch == 0`` and ``roll_detect_reason == "init"``, exactly like the
    real per-product parquets.
    """
    out = df.reset_index(drop=True).copy()
    first = 0
    out.loc[first, "rollover_gap"] = 0.0
    out.loc[first, "is_external_gap"] = False
    out.loc[first, "roll_detect_reason"] = "init"
    out.loc[first, "causal_contract"] = out.loc[first, "underlying_symbol"]
    if bool(out.loc[first, "is_rollover"]):
        # A roll that happens to land on the very first delivered bar becomes the
        # sample's starting contract, not a rollover.
        out.loc[first, "is_rollover"] = False

    rf0 = float(out["roll_factor"].iloc[0])
    out["roll_factor"] = out["roll_factor"].to_numpy(dtype=np.float64) / rf0
    for c in ("open", "high", "low", "close"):
        out[f"adj_{c}"] = out[c].to_numpy(dtype=np.float64) * out["roll_factor"].to_numpy(dtype=np.float64)
    cg0 = float(out["cum_rollover_gap"].iloc[0])
    out["cum_rollover_gap"] = out["cum_rollover_gap"].to_numpy(dtype=np.float64) - cg0
    for c in ("open", "high", "low", "close"):
        out[f"smooth_{c}"] = out[c].to_numpy(dtype=np.float64) - out["cum_rollover_gap"].to_numpy(dtype=np.float64)

    e0 = int(out["contract_epoch"].iloc[0])
    out["contract_epoch"] = out["contract_epoch"].to_numpy(dtype=np.int64) - e0
    ep_to_name = out.groupby("contract_epoch", sort=False)["underlying_symbol"].last().to_dict()
    out["resolved_contract"] = out["contract_epoch"].map(ep_to_name).astype(str)
    # yz_adj is the only base feature that depends on the level of adj_close
    out["yz_adj"] = out["yz_vol"].to_numpy(dtype=np.float64) * out["adj_close"].to_numpy(dtype=np.float64)
    return out


def aggregate_to_1d(df4h: pd.DataFrame, prod: str) -> pd.DataFrame:
    """Daily bars aggregated from the 4H path (night open -> day close)."""
    spec = PRODUCTS[prod]
    d = df4h.sort_values("datetime_ns")
    g = d.groupby("trading_date", sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        open_oi=("open_oi", "first"),
        close_oi=("close_oi", "last"),
        underlying_symbol=("underlying_symbol", "first"),
    ).reset_index()
    dts = [date.fromisoformat(td) for td in g["trading_date"]]
    g["datetime"] = [f"{x.isoformat()} 00:00:00" for x in dts]
    g["datetime_ns"] = [_bj_ns(x, "00:00") for x in dts]
    g["close_datetime"] = [f"{x.isoformat()} 15:00:00" for x in dts]
    g["close_ts_ns"] = [_bj_ns(x, "15:00") for x in dts]
    g["symbol"] = f"KQ.m@{spec['prefix']}"
    g["data_source"] = "tqsdk_main_serial"
    g["contract_epoch"] = np.int64(0)  # placeholder, recomputed by the state machine
    return g


# ==============================================================================
# 4. Causal rollover state machine + dual-track prices (verbatim port of
#    paper_research/src/causal_data_pipeline.py::detect_rollovers_causal_state_machine)
# ==============================================================================
def apply_causal_rollover(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    out = df.sort_values("datetime_ns").reset_index(drop=True).copy()
    n = len(out)
    u = out["underlying_symbol"].astype(str).str.strip().to_numpy()
    ds = out["data_source"].astype(str).str.strip().to_numpy()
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

    awaiting = None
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
    out["causal_contract"] = causal_ct.astype(str)
    ep_to_name = out.groupby("contract_epoch", sort=False)["underlying_symbol"].last().to_dict()
    out["resolved_contract"] = out["contract_epoch"].map(ep_to_name).astype(str)
    out["roll_detect_reason"] = reasons.astype(str)

    prev_c_s = out["close"].shift(1)
    raw_open_gap = (out["open"] - prev_c_s).fillna(0.0)
    raw_gap_pct = (raw_open_gap.abs() / prev_c_s.replace(0, np.nan)).fillna(0.0)
    out["rollover_gap"] = np.where(out["is_rollover"], raw_open_gap.to_numpy(), 0.0)
    out["is_external_gap"] = ((~out["is_rollover"]) & (out.index > 0) & (raw_gap_pct >= 0.02)).to_numpy(dtype=bool)

    roll_ratio = np.where(
        out["is_rollover"] & (out["open"] > 0) & (prev_c_s > 0),
        prev_c_s / out["open"],
        1.0,
    )
    out["roll_factor"] = np.cumprod(roll_ratio)
    for col in ("open", "high", "low", "close"):
        out[f"adj_{col}"] = out[col].to_numpy(dtype=np.float64) * out["roll_factor"].to_numpy()

    cg = out["rollover_gap"].cumsum()
    out["cum_rollover_gap"] = cg
    for col in ("open", "high", "low", "close"):
        out[f"smooth_{col}"] = out[col].to_numpy(dtype=np.float64) - out["cum_rollover_gap"].to_numpy()
    return out


# ==============================================================================
# 5. Derived features (port of academic_engine.build_base_bar_features)
# ==============================================================================
def compute_yang_zhang(adj_open, adj_high, adj_low, adj_close, window: int = 14) -> np.ndarray:
    n = len(adj_close)
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = adj_open[0]
    prev_c[1:] = adj_close[:-1]
    o_ret = pd.Series(np.log(np.maximum(adj_open, 1e-9) / np.maximum(prev_c, 1e-9)))
    c_ret = pd.Series(np.log(np.maximum(adj_close, 1e-9) / np.maximum(adj_open, 1e-9)))
    u_ret = pd.Series(np.log(np.maximum(adj_high, 1e-9) / np.maximum(adj_open, 1e-9)))
    d_ret = pd.Series(np.log(np.maximum(adj_low, 1e-9) / np.maximum(adj_open, 1e-9)))
    rs = u_ret * (u_ret - c_ret) + d_ret * (d_ret - c_ret)
    min_p = max(5, window // 2)
    var_o = o_ret.rolling(window, min_periods=min_p).var(ddof=1).fillna(0.0)
    var_c = c_ret.rolling(window, min_periods=min_p).var(ddof=1).fillna(0.0)
    var_rs = rs.rolling(window, min_periods=min_p).mean().clip(lower=0.0).fillna(0.0)
    k = 0.34 / (1.34 + (window + 1.0) / max(window - 1.0, 2.0))
    return np.sqrt(np.maximum(var_o.to_numpy() + k * var_c.to_numpy() + (1.0 - k) * var_rs.to_numpy(), 1e-12))


def _holiday_mask_sets(tds: Sequence[str]) -> Tuple[set, set, set]:
    """Objective long-holiday masks: last 3 pre-holiday days / penult / last day."""
    tds_list = list(tds)
    pos = {td: i for i, td in enumerate(tds_list)}
    pre_block, penult, last = set(), set(), set()
    for s, e in HOLIDAY_RANGES:
        start = date.fromisoformat(s)
        end = date.fromisoformat(e)
        before = [i for i, td in enumerate(tds_list) if date.fromisoformat(td) < start]
        after = [i for i, td in enumerate(tds_list) if date.fromisoformat(td) > end]
        if not before or not after:
            continue
        i_before = before[-1]
        i_after = after[0]
        last_before = date.fromisoformat(tds_list[i_before])
        first_after = date.fromisoformat(tds_list[i_after])
        closed_days = (first_after - last_before).days
        if closed_days < 5:
            continue
        if i_before - 2 < 0:
            continue
        penult.add(tds_list[i_before - 1])
        last.add(tds_list[i_before])
        for k in range(max(0, i_before - 2), i_before + 1):
            pre_block.add(tds_list[k])
    return pre_block, penult, last


def add_bar_features(df: pd.DataFrame, freq: str, holiday_sets: Tuple[set, set, set],
                     mult: float) -> pd.DataFrame:
    df = df.sort_values("datetime_ns").reset_index(drop=True).copy()
    ao = df["adj_open"].to_numpy(dtype=np.float64)
    ah = df["adj_high"].to_numpy(dtype=np.float64)
    al = df["adj_low"].to_numpy(dtype=np.float64)
    ac = df["adj_close"].to_numpy(dtype=np.float64)
    rc = df["close"].to_numpy(dtype=np.float64)

    yz_vol = compute_yang_zhang(ao, ah, al, ac, window=14)
    df["yz_vol"] = yz_vol
    df["yz_adj"] = yz_vol * ac
    df["yz_raw"] = yz_vol * rc
    df["yz_rmb"] = df["yz_raw"].to_numpy(dtype=np.float64) * float(mult)

    pc = pd.Series(ac).shift(1)
    tr = pd.concat([pd.Series(ah - al), (pd.Series(ah) - pc).abs(), (pd.Series(al) - pc).abs()], axis=1).max(axis=1)
    atr_adj = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().to_numpy()
    df["atr14_adj"] = atr_adj
    df["atr14_pct"] = atr_adj / np.maximum(ac, 1e-9)
    df["atr14_raw"] = df["atr14_pct"].to_numpy(dtype=np.float64) * rc
    df["atr14_rmb"] = df["atr14_raw"].to_numpy(dtype=np.float64) * mult

    sess = df["half_id"] if freq == "4h" else pd.Series(np.zeros(len(df), dtype=np.int64))
    df["_sess"] = sess.to_numpy()
    df["sess_vol_ma20"] = df.groupby("_sess", sort=False)["volume"].transform(
        lambda s: s.astype(np.float64).rolling(20, min_periods=5).mean().shift(1)
    )
    df["sess_vol_ma20"] = df["sess_vol_ma20"].fillna(df["volume"].astype(np.float64).expanding().mean())
    df["rel_vol"] = df["volume"].to_numpy(dtype=np.float64) / (df["sess_vol_ma20"].to_numpy(dtype=np.float64) + 1.0)
    rng_w = np.maximum(ah - al, 1e-9)
    df["clv"] = np.clip((ac - al) / rng_w, 0.0, 1.0)
    df["will_roll_next"] = df["is_rollover"].shift(-1, fill_value=False).to_numpy(dtype=bool)

    pre_block, penult, last = holiday_sets
    td = df["trading_date"].to_numpy()
    in_pre = np.isin(td, list(pre_block))
    in_penult = np.isin(td, list(penult))
    in_last = np.isin(td, list(last))
    next_td = np.empty(len(df), dtype=object)
    next_td[:-1] = td[1:]
    next_td[-1] = ""
    is_final_bar = td != next_td
    df["obj_pre_holiday_block"] = in_pre
    df["obj_force_holiday_exit"] = in_penult | (in_last & (~is_final_bar))
    df["obj_is_last_pre_holiday_bar"] = in_last & is_final_bar

    months = df["trading_date"].str[5:7].astype(int).to_numpy()
    days = df["trading_date"].str[8:10].astype(int).to_numpy()
    df["legacy_pre_holiday_block"] = (
        ((months == 9) & (days >= 26))
        | ((months == 4) & (days >= 27))
        | ((months == 1) & (days >= 22))
        | ((months == 2) & (days <= 3))
    )
    df["legacy_force_holiday_exit"] = ((months == 9) & (days >= 29)) | ((months == 4) & (days >= 29))
    if freq == "4h":
        df["hm"] = df["datetime"].str[11:16].astype(str)
    df.drop(columns=["_sess"], inplace=True)
    return df


# ==============================================================================
# 6. 9-product D-1 macro panel (port of build_9prod_daily_macro_v2)
# ==============================================================================
ANN_TRADING_DAYS = 244.0


def _ma(series: pd.Series, win: int, minp: int) -> pd.Series:
    return series.rolling(win, min_periods=minp).mean()


def build_d1_macro_panel(d1_frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    pca_order = list(ALL_9_PRODUCTS)
    ref = d1_frames["MA"].sort_values("trading_date").drop_duplicates("trading_date", keep="last").reset_index(drop=True)
    master_tds = ref[["trading_date", "datetime_ns", "close_ts_ns"]].copy()
    n = len(master_tds)

    z1_mat = np.full((n, len(pca_order)), np.nan)
    s5_mat = np.full((n, len(pca_order)), np.nan)
    s10_mat = np.full((n, len(pca_order)), np.nan)
    per_prod: Dict[str, pd.DataFrame] = {}

    for p in pca_order:
        df = d1_frames[p].sort_values("trading_date").drop_duplicates("trading_date", keep="last").reset_index(drop=True)
        tds_p = df["trading_date"].to_numpy()
        ac = pd.Series(pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(dtype=np.float64))
        lr1 = np.log(ac / ac.shift(1))
        vol20 = lr1.rolling(20, min_periods=10).std().clip(lower=0.003)
        z1 = (lr1 / vol20).clip(-4.0, 4.0)
        lr5 = np.log(ac / ac.shift(5))
        lr10 = np.log(ac / ac.shift(10))
        s5 = (lr5 / (vol20 * math.sqrt(5.0))).clip(-4.0, 4.0)
        s10 = (lr10 / (vol20 * math.sqrt(10.0))).clip(-4.0, 4.0)
        ewm_var = lr1.ewm(com=60.0, min_periods=20).var()
        ewma60_vol = np.sqrt(ANN_TRADING_DAYS * ewm_var).clip(lower=0.05)
        hv20 = (lr1.rolling(20, min_periods=10).std() * math.sqrt(252.0)).clip(lower=0.05)
        hv_ma60 = hv20.rolling(60, min_periods=20).mean()
        hv_ratio = (hv20 / hv_ma60).fillna(1.0)
        ma5 = _ma(ac, 5, 5)
        ma10 = _ma(ac, 10, 10)
        ma20 = _ma(ac, 20, 20)
        ret_12m = (ac / ac.shift(244)) - 1.0
        ret_3m = (ac / ac.shift(60)) - 1.0

        ep = df["contract_epoch"].to_numpy(np.int64)
        oi = df["close_oi"].to_numpy(np.float64)
        oi_chg5 = np.zeros(len(df))
        for i in range(5, len(df)):
            if ep[i] == ep[i - 5] and oi[i - 5] > 0:
                oi_chg5[i] = (oi[i] - oi[i - 5]) / oi[i - 5]

        feat = pd.DataFrame({
            "trading_date": tds_p,
            f"{p}_d1_adj_close": ac.to_numpy(dtype=np.float64),
            f"{p}_d1_z1": z1.to_numpy(dtype=np.float64),
            f"{p}_d1_s5": s5.to_numpy(dtype=np.float64),
            f"{p}_d1_s10": s10.to_numpy(dtype=np.float64),
            f"{p}_d1_vol20": vol20.to_numpy(dtype=np.float64),
            f"{p}_d1_ewma60_vol": ewma60_vol.to_numpy(dtype=np.float64),
            f"{p}_d1_hv20": hv20.to_numpy(dtype=np.float64),
            f"{p}_d1_hv_ratio": hv_ratio.to_numpy(dtype=np.float64),
            f"{p}_d1_bull_ma5": (ac > ma5).fillna(True).to_numpy(dtype=bool),
            f"{p}_d1_bull_ma20": (ac > ma20).fillna(True).to_numpy(dtype=bool),
            f"{p}_d1_bear_ma20": (ac < ma20).fillna(False).to_numpy(dtype=bool),
            f"{p}_d1_bear_strong": ((ac < ma20) & (ma10 < ma20)).fillna(False).to_numpy(dtype=bool),
            f"{p}_d1_ret12m": ret_12m.to_numpy(dtype=np.float64),
            f"{p}_d1_ret3m": ret_3m.to_numpy(dtype=np.float64),
            f"{p}_d1_oi_chg5": np.asarray(oi_chg5, dtype=np.float64),
        })
        per_prod[p] = feat
        merged = master_tds[["trading_date"]].merge(feat, on="trading_date", how="left")
        z1_mat[:, pca_order.index(p)] = merged[f"{p}_d1_z1"].to_numpy(dtype=np.float64)
        s5_mat[:, pca_order.index(p)] = merged[f"{p}_d1_s5"].to_numpy(dtype=np.float64)
        s10_mat[:, pca_order.index(p)] = merged[f"{p}_d1_s10"].to_numpy(dtype=np.float64)

    macro: Dict[str, np.ndarray] = {
        "trading_date": master_tds["trading_date"].to_numpy(),
        "datetime_ns": master_tds["datetime_ns"].to_numpy(),
        "close_ts_ns": master_tds["close_ts_ns"].to_numpy(),
    }
    for p in pca_order:
        feat = per_prod[p]
        merged = master_tds[["trading_date"]].merge(feat, on="trading_date", how="left")
        for col in feat.columns:
            if col == "trading_date":
                continue
            if col.endswith(("_bull_ma5", "_bull_ma20", "_bear_ma20", "_bear_strong")):
                default = True if "bull" in col else False
                macro[col] = merged[col].fillna(default).to_numpy(dtype=bool)
            elif col.endswith("_oi_chg5"):
                macro[col] = merged[col].fillna(0.0).to_numpy(dtype=np.float64)
            elif col.endswith(("_ret12m", "_ret3m")):
                macro[col] = merged[col].fillna(0.0).to_numpy(dtype=np.float64)
            else:
                macro[col] = merged[col].to_numpy(dtype=np.float64)

    # Rolling 60-day active-universe PCA (eigenvalue concentration / PC1 loads)
    win_pca = 60
    sync = np.full(n, 1.0 / len(pca_order))
    pc1_imp5 = np.zeros(n)
    pc1_imp10 = np.zeros(n)
    loadings = np.zeros((n, len(pca_order)))
    n_active = np.zeros(n, dtype=np.int64)
    for i in range(win_pca - 1, n):
        sub_all = z1_mat[i - win_pca + 1: i + 1]
        col_ok = np.all(np.isfinite(sub_all), axis=0) & np.isfinite(s5_mat[i]) & np.isfinite(s10_mat[i])
        act = np.flatnonzero(col_ok)
        if len(act) < 3:
            continue
        sub = sub_all[:, act]
        std_c = np.std(sub, axis=0)
        keep = std_c > 1e-9
        act = act[keep]
        sub = sub[:, keep]
        if len(act) < 3:
            continue
        corr = np.corrcoef(sub, rowvar=False)
        evals, evecs = np.linalg.eigh(corr)
        idx_max = int(np.argmax(evals))
        lam1 = float(max(evals[idx_max], 0.0))
        v1 = evecs[:, idx_max].copy()
        if np.sum(v1) < 0:
            v1 = -v1
        n_active[i] = len(act)
        sync[i] = lam1 / float(len(act))
        for k_loc, j_glob in enumerate(act):
            loadings[i, j_glob] = float(v1[k_loc])
        denom = math.sqrt(max(lam1, 1.0))
        pc1_imp5[i] = float(np.dot(v1, s5_mat[i, act]) / denom)
        pc1_imp10[i] = float(np.dot(v1, s10_mat[i, act]) / denom)

    macro["macro_sync_ratio"] = sync
    macro["macro_pc1_imp5"] = pc1_imp5
    macro["macro_pc1_imp10"] = pc1_imp10
    macro["macro_pca_n_active"] = n_active
    for j, p in enumerate(pca_order):
        macro[f"{p}_pc1_load"] = loadings[:, j]
    return pd.DataFrame(macro)


def align_macro_d1(df: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Strictly D-1 backwards merge (d1_trading_date < bar trading_date)."""
    ltf = df.sort_values("datetime_ns").reset_index(drop=True).copy()
    htf = macro.sort_values("trading_date").drop_duplicates("trading_date", keep="last").reset_index(drop=True).copy()
    ltf["_ltf_td_int"] = pd.to_datetime(ltf["trading_date"]).to_numpy().astype("datetime64[D]").astype(np.int64)
    htf_r = htf.rename(columns={"trading_date": "d1_trading_date",
                                "datetime_ns": "d1_datetime_ns",
                                "close_ts_ns": "d1_close_ts_ns"})
    htf_r["_htf_td_int"] = pd.to_datetime(htf_r["d1_trading_date"]).to_numpy().astype("datetime64[D]").astype(np.int64)
    merged = pd.merge_asof(
        ltf, htf_r, left_on="_ltf_td_int", right_on="_htf_td_int",
        direction="backward", allow_exact_matches=False,
    )
    merged.drop(columns=["_ltf_td_int", "_htf_td_int"], inplace=True)
    assert merged["d1_close_ts_ns"].notna().all(), "Unaligned D-1 macro bars exist"
    assert (merged["d1_close_ts_ns"].astype(np.int64) < merged["datetime_ns"].astype(np.int64)).all(), \
        "D-1 close_ts_ns >= bar datetime_ns (look-ahead!)"
    return merged.sort_values("datetime_ns").reset_index(drop=True)


# ==============================================================================
# 7. Causal peer close alignment + 1H regime flag
# ==============================================================================
def attach_peer_closes(df: pd.DataFrame, frames: Dict[str, pd.DataFrame], freq: str) -> pd.DataFrame:
    key_cols = ["trading_date", "half_id"] if freq == "4h" else ["trading_date"]
    out = df.copy()
    for q in INTRADAY_7_PRODUCTS:
        src = frames[q][key_cols + ["adj_close"]].rename(columns={"adj_close": f"peer_{q}_adj_close"})
        out = out.merge(src, on=key_cols, how="left", sort=False)
    assert out[[f"peer_{q}_adj_close" for q in INTRADAY_7_PRODUCTS]].notna().all().all(), "Peer NaN"
    return out


def attach_h1_allow_long(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["adj_close"]
    high = out["adj_high"]
    low = out["adj_low"]
    net_chg = close - close.shift(14)
    vol_sum = close.diff().abs().rolling(14).sum()
    signed_er = net_chg / (vol_sum + 1e-9)
    pc = close.shift(1)
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    up_m = high.diff()
    dn_m = -low.diff()
    p_dm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0), index=out.index)
    m_dm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0), index=out.index)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    p_di = 100.0 * (p_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / (atr + 1e-9))
    m_di = 100.0 * (m_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / (atr + 1e-9))
    dx = 100.0 * (p_di - m_di).abs() / (p_di + m_di + 1e-9)
    adx = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    bear_align = (close < ma20) & (ma20 < ma60)
    is_bear = (signed_er < -0.35) | ((adx > 25.0) & (m_di > p_di)) | (bear_align & (signed_er < -0.20))
    warmup = out.index < 65
    out["h1_allow_long"] = np.where(warmup, True, ~is_bear.to_numpy(dtype=bool)).astype(bool)
    return out


# ==============================================================================
# 8. Column selection / dtype enforcement / writing
# ==============================================================================
# Base bar-level features kept in the shipped files (a strict subset of the
# 17 columns emitted by build_base_bar_features: the 4 slow-warmup helper
# columns atr14_adj / atr14_pct / sess_vol_ma20 / obj_is_last_pre_holiday_bar
# are recomputed by the pipeline and are omitted for the size budget).
BASE_FEATURE_LEAN: Tuple[str, ...] = (
    "yz_vol", "yz_adj", "yz_raw", "yz_rmb",
    "atr14_raw", "atr14_rmb", "rel_vol", "clv", "will_roll_next",
    "obj_pre_holiday_block", "obj_force_holiday_exit",
    "legacy_pre_holiday_block", "legacy_force_holiday_exit",
)

SHARED_MACRO_COLS: Tuple[str, ...] = ("macro_sync_ratio", "macro_pc1_imp5", "macro_pc1_imp10")


def own_macro_columns(prod: str) -> List[str]:
    """The 15 D-1 macro columns of one product (build_9prod_daily_macro_v2)."""
    return [f"{prod}_{suffix}" for suffix in MACRO_PER_PRODUCT]


def derived_columns(freq: str, prod: str) -> List[str]:
    """
    Ordered derived block for one product/timeframe.

    All files: bar features -> (tradable only) own D-1 macro block + the shared
    macro state + the SC/JM daily peers -> intraday peer closes -> 1H regime flag.
    Information-only products do not carry the macro block: no model component
    indexes it for them and the size budget is binding.
    """
    cols: List[str] = []
    if freq == "4h":
        cols.extend(["half_id", "hm"])
    cols.extend(BASE_FEATURE_LEAN)
    if prod in TRADABLE_UNIVERSE:
        cols.extend(own_macro_columns(prod))
        cols.extend(SHARED_MACRO_COLS)
        cols.extend(["SC_d1_adj_close", "JM_d1_adj_close"])
        cols.extend([f"{prod}_pc1_load"])
    cols.extend(PEER_COLS)
    cols.extend(["h1_allow_long"])
    return cols


def expected_columns(freq: str, prod: str) -> List[str]:
    return list(CANONICAL_32) + derived_columns(freq, prod)


DERIVED_BOOL_SUFFIXES = (
    "_bull_ma5", "_bull_ma20", "_bear_ma20", "_bear_strong",
    "will_roll_next", "obj_pre_holiday_block", "obj_force_holiday_exit",
    "legacy_pre_holiday_block", "legacy_force_holiday_exit", "h1_allow_long",
)


def _is_bool(col: str) -> bool:
    return col in BOOL_COLS or col.endswith(DERIVED_BOOL_SUFFIXES)


def enforce_dtypes(df: pd.DataFrame, freq: str, prod: str) -> pd.DataFrame:
    cols = expected_columns(freq, prod)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing derived columns for {prod}_{freq}: {missing[:10]}")
    out = df[cols].copy()
    for c in cols:
        if c in CANONICAL_32:
            want = CANONICAL_DTYPE_STR[c]
            if want == "str":
                out[c] = out[c].astype(str)
            elif want == "bool":
                out[c] = out[c].to_numpy(dtype=bool)
            else:
                out[c] = out[c].astype(want)
        elif c == "hm":
            out[c] = out[c].astype(str)
        elif c == "half_id":
            out[c] = out[c].astype(np.int64)
        elif _is_bool(c):
            out[c] = out[c].to_numpy(dtype=bool)
        else:
            # Derived float track is stored as float32 so that the complete
            # 9-product x 2-timeframe sample stays inside the size budget.
            # Every consumer reads it through `.to_numpy(dtype=np.float64)`.
            out[c] = out[c].astype(np.float32)
    return out


CANONICAL_DTYPE_STR = {
    **{c: "str" for c in STRING_COLS},
    "datetime_ns": "int64", "close_ts_ns": "int64", "contract_epoch": "int64",
    "volume": "int64", "open_oi": "int64", "close_oi": "int64",
    "open": "float64", "high": "float64", "low": "float64", "close": "float64",
    "is_rollover": "bool", "is_external_gap": "bool",
    "rollover_gap": "float64", "roll_factor": "float64", "cum_rollover_gap": "float64",
    "adj_open": "float64", "adj_high": "float64", "adj_low": "float64", "adj_close": "float64",
    "smooth_open": "float64", "smooth_high": "float64", "smooth_low": "float64",
    "smooth_close": "float64",
}


def validate_frame(df: pd.DataFrame, freq: str, prod: str, path: Path) -> None:
    cols = list(df.columns)
    assert cols == expected_columns(freq, prod), f"Column order mismatch in {path.name}"
    for c, want in CANONICAL_DTYPE_STR.items():
        got = str(df[c].dtype)
        assert got == want, f"{path.name}: dtype {c}={got}, expected {want}"
    assert str(df["datetime_ns"].dtype) == "int64", f"{path.name}: datetime_ns not int64"
    dt = df["datetime_ns"].to_numpy()
    assert np.all(np.diff(dt) > 0), f"{path.name} datetime_ns not strictly increasing"
    na_counts = df.isna().sum()
    na_cols = na_counts[na_counts > 0]
    assert len(na_cols) == 0, f"NaN values in {path.name}: {na_cols.to_dict()}"
    assert (df["high"] >= df["low"]).all(), f"{path.name} high < low"
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all(), f"{path.name} high < max(open,close)"
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all(), f"{path.name} low > min(open,close)"
    for c in ("open", "high", "low", "close", "adj_open", "adj_high", "adj_low", "adj_close",
              "smooth_open", "smooth_high", "smooth_low", "smooth_close"):
        assert (df[c] > 0).all(), f"{path.name} non-positive {c}"
    assert df["trading_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all(), f"{path.name} bad trading_date"
    for c in ("datetime", "close_datetime"):
        assert df[c].str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}").all(), f"{path.name} bad {c}"
    if freq == "4h":
        assert set(df["half_id"].unique()) <= {0, 1}, f"{path.name} half_id out of range"
        n_days = len(df.groupby("trading_date"))
        n1 = int((df.groupby("trading_date").size() == 1).sum())
        assert n1 < n_days * 0.2, f"{path.name}: too many 1-bar days ({n1}/{n_days})"
    # numpy finite check on every float column
    float_cols = [c for c in df.columns if str(df[c].dtype) in ("float32", "float64")]
    assert np.isfinite(df[float_cols].to_numpy(dtype=np.float64)).all(), f"{path.name}: non-finite floats"


# ==============================================================================
# 9. Orchestration
# ==============================================================================
def generate(out_dir: Path, verbose: bool = True) -> List[dict]:
    global _rng
    _rng = np.random.default_rng(SEED)

    tds_warm = build_trading_dates(WARMUP_START, END_TD)
    bars = _bar_grid(tds_warm)
    n_bars = len(bars)
    factors = _make_factor_series(n_bars)
    if verbose:
        print(f"[make_sample_data] seed={SEED}  trading days={len(tds_warm):,d}  "
              f"4H bars={n_bars:,d}")

    holiday_sets = _holiday_mask_sets(tds_warm)

    raw_4h: Dict[str, pd.DataFrame] = {}
    raw_1d: Dict[str, pd.DataFrame] = {}
    full_1d: Dict[str, pd.DataFrame] = {}
    for idx, prod in enumerate(PRODUCT_ORDER):
        labels, roll_gaps = build_roll_schedule(prod, tds_warm)
        labels_by_td = dict(zip(tds_warm, labels))
        df4 = _simulate_4h(prod, bars, factors, roll_gaps, _rng)
        df4 = _attach_contract_labels(df4, labels_by_td, prod)
        df4 = apply_causal_rollover(df4, "4h")
        df4 = add_bar_features(df4, "4h", holiday_sets, PRODUCTS[prod]["mult"])
        df4 = attach_h1_allow_long(df4)
        raw_4h[prod] = reanchor_dual_track(
            df4[(df4["trading_date"] >= START_TD) & (df4["trading_date"] <= END_TD)].reset_index(drop=True)
        )

        d1 = aggregate_to_1d(df4, prod)
        d1 = apply_causal_rollover(d1, "1d")
        d1 = add_bar_features(d1, "1d", holiday_sets, PRODUCTS[prod]["mult"])
        d1 = attach_h1_allow_long(d1)
        full_1d[prod] = d1
        raw_1d[prod] = reanchor_dual_track(
            d1[(d1["trading_date"] >= START_TD) & (d1["trading_date"] <= END_TD)].reset_index(drop=True)
        )
        if verbose and (idx + 1) % 3 == 0:
            print(f"  simulated {idx + 1}/{len(PRODUCT_ORDER)} products")

    macro = build_d1_macro_panel(full_1d)
    if verbose:
        print(f"  macro panel: {len(macro):,d} daily rows "
              f"({macro['trading_date'].iloc[0]} -> {macro['trading_date'].iloc[-1]})")

    enriched_4h: Dict[str, pd.DataFrame] = {}
    enriched_1d: Dict[str, pd.DataFrame] = {}
    for prod in PRODUCT_ORDER:
        f4 = align_macro_d1(raw_4h[prod], macro)
        f4 = attach_peer_closes(f4, raw_4h, "4h")
        enriched_4h[prod] = enforce_dtypes(f4, "4h", prod)

        f1 = align_macro_d1(raw_1d[prod], macro)
        f1 = attach_peer_closes(f1, raw_1d, "1d")
        enriched_1d[prod] = enforce_dtypes(f1, "1d", prod)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[dict] = []
    for freq, frames in (("4h", enriched_4h), ("1d", enriched_1d)):
        for prod in PRODUCT_ORDER:
            df = frames[prod]
            path = out_dir / f"{prod}_{freq}.parquet"
            validate_frame(df, freq, prod, path)
            df.to_parquet(path, engine="pyarrow", index=False,
                          compression="zstd", compression_level=15)
            written.append(dict(file=path.name, freq=freq, product=prod, rows=len(df),
                                start=str(df["trading_date"].iloc[0]),
                                end=str(df["trading_date"].iloc[-1]),
                                size=path.stat().st_size))
            if verbose:
                print(f"  wrote {path.name:16s} shape=({len(df):>5,d}, {df.shape[1]:>3d})  "
                      f"{df['trading_date'].iloc[0]} -> {df['trading_date'].iloc[-1]}  "
                      f"{path.stat().st_size / 1e6:.2f} MB")
    total = sum(w["size"] for w in written)
    if verbose:
        print(f"[make_sample_data] {len(written)} files written, total {total / 1e6:.2f} MB")
    return written


# ==============================================================================
# 10. Verification of an existing sample_data/ directory
# ==============================================================================
def verify(out_dir: Path) -> None:
    files = sorted(out_dir.glob("*.parquet"))
    assert files, f"No parquet files found in {out_dir}"
    total = 0
    for path in files:
        prod, freq = path.stem.rsplit("_", 1)
        freq = freq.lower()
        assert prod in PRODUCTS, f"Unexpected product in {path.name}"
        assert freq in ("4h", "1d"), f"Unexpected timeframe in {path.name}"
        df = pd.read_parquet(path)
        validate_frame(df, freq, prod, path)
        total += path.stat().st_size
        print(f"  {path.name:16s} shape=({len(df):>5,d}, {df.shape[1]:>3d})  "
              f"{df['trading_date'].iloc[0]} -> {df['trading_date'].iloc[-1]}  "
              f"{path.stat().st_size / 1e6:.2f} MB")
    expected_files = {f"{p}_{f}.parquet" for p in PRODUCTS for f in ("4h", "1d")}
    assert {f.name for f in files} == expected_files, "sample_data/ file set mismatch"
    print(f"[verify] {len(files)} files OK, total {total / 1e6:.2f} MB")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate (or verify) the synthetic sample dataset.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--verify-only", action="store_true",
                        help="validate an existing sample_data/ directory instead of regenerating")
    args = parser.parse_args(argv)
    if args.verify_only:
        verify(args.out_dir)
        return 0
    generate(args.out_dir)
    verify(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
