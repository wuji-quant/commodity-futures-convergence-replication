"""
paper_research/src/holiday_calendar.py
================================================================================
Objective, zero-lookahead statutory holiday detection for Chinese commodity futures.

Replaces hardcoded Gregorian date rules (e.g., legacy `1/22–2/03`) with an
exchange-calendar gap rule:
  - Any consecutive exchange closure of `closed_calendar_days >= 5`
    (i.e. `(next_trading_date - last_trading_date).days - 1 >= 5`)
    identifies a statutory long holiday (Spring Festival, Labor Day, National Day).
  - Pre-holiday deleveraging blocks entry on the final `K = 3` trading days
    prior to the closure (`pre_k3_dates`), triggers signal exit on `td[i-1]` and
    early `td[i]` bars so `t -> t+1 open` fills cleanly before the break, and marks
    `is_last_pre_holiday_bar` on the final bar of `td[i]` as a safety backstop.
  - Strictly annual-causal: Chinese exchange holiday schedules for year `Y` are
    announced by CSRC / exchanges in Nov–Dec of year `Y-1`. Filtering exchange
    trading dates to `<= f"{Y}-12-31"` for bars in calendar year `Y` prevents
    any cross-year lookahead while preserving pre-holiday behavior on mid-year
    truncation tests.
"""

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DATA_EXT_DIR = Path(__file__).resolve().parents[1] / "data_ext"


def load_published_exchange_trading_dates(max_date: Optional[str] = None) -> List[str]:
    """Load non-price official exchange trading calendar dates (`MA_1d` trading_date column)."""
    ma_d1_path = DATA_EXT_DIR / "MA_1d.parquet"
    df_td = pd.read_parquet(ma_d1_path, columns=["trading_date"])
    tds = sorted(df_td["trading_date"].astype(str).unique().tolist())
    if max_date is not None:
        tds = [d for d in tds if d <= max_date]
    return tds


def _classify_holiday_name(last_td_before: str, first_td_after: str) -> str:
    m1 = int(last_td_before[5:7])
    m2 = int(first_td_after[5:7])
    if m1 in (1, 2) or m2 in (1, 2):
        return "Spring_Festival"
    if m1 in (4, 5) or m2 in (4, 5):
        return "Labor_Day"
    if m1 in (9, 10) or m2 in (9, 10):
        return "National_Day"
    return "Long_Holiday"


def _legacy_hardcoded_match(td_str: str) -> bool:
    m = int(td_str[5:7])
    d = int(td_str[8:10])
    return bool(
        (m == 9 and d >= 26)
        or (m == 4 and d >= 27)
        or (m == 1 and d >= 22)
        or (m == 2 and d <= 3)
    )


def extract_statutory_holidays(
    trading_dates: Sequence[str],
    min_closed_days: int = 5,
    pre_k: int = 3,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
) -> pd.DataFrame:
    """
    Detect all statutory long holidays from sorted trading dates where consecutive
    closed calendar days >= `min_closed_days`.

    Note: `closed_calendar_days = (td[i+1] - td[i]).days - 1`.
    For example, last_td = 2024-02-08, next_td = 2024-02-19 => 10 closed calendar days (02-09..02-18).
    """
    tds = sorted({str(d)[:10] for d in trading_dates if pd.notna(d) and str(d).strip()})
    if len(tds) < 2:
        return pd.DataFrame(
            columns=[
                "year",
                "holiday_name",
                "last_td_before",
                "first_td_after",
                "closed_calendar_days",
                "pre_k3_dates",
                "force_exit_dates",
                "legacy_matched_days",
                "legacy_full_hit",
            ]
        )

    dt_idx = pd.to_datetime(tds)
    rows: List[dict] = []
    for i in range(len(tds) - 1):
        closed_days = int((dt_idx[i + 1] - dt_idx[i]).days) - 1
        if closed_days < min_closed_days:
            continue
        last_td = tds[i]
        first_td = tds[i + 1]
        yr = int(last_td[:4])
        if start_year is not None and yr < start_year:
            continue
        if end_year is not None and yr > end_year:
            continue

        hname = _classify_holiday_name(last_td, first_td)
        lo = max(0, i - pre_k + 1)
        pre_dates = tds[lo : i + 1]
        exit_lo = max(0, i - 1)
        exit_dates = tds[exit_lo : i + 1]

        legacy_hits = sum(1 for d in pre_dates if _legacy_hardcoded_match(d))
        rows.append(
            {
                "year": yr,
                "holiday_name": hname,
                "last_td_before": last_td,
                "first_td_after": first_td,
                "closed_calendar_days": closed_days,
                "pre_k3_dates": "|".join(pre_dates),
                "force_exit_dates": "|".join(exit_dates),
                "legacy_matched_days": int(legacy_hits),
                "legacy_full_hit": bool(legacy_hits == len(pre_dates)),
            }
        )
    return pd.DataFrame(rows)


def build_bar_holiday_masks(
    df_bar: pd.DataFrame,
    exchange_trading_dates: Optional[Iterable[str]] = None,
    min_closed_days: int = 5,
    pre_k: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build causal pre-holiday filter and exit masks for an arbitrary bar DataFrame.

    Returns
    -------
    pre_holiday_block : np.ndarray[bool]
        True on all bars belonging to the last `pre_k` trading days before any
        statutory long holiday (`closed_calendar_days >= min_closed_days`).
    force_holiday_exit : np.ndarray[bool]
        True on all bars of `td[i-1]` and all bars of `td[i]` strictly prior to the
        final bar of `td[i]`, so `t close -> t+1 open` liquidation occurs cleanly
        inside the pre-holiday session.
    is_last_pre_holiday_bar : np.ndarray[bool]
        True solely on the final bar of `td[i]` before the closure (safety backstop).
    """
    n = len(df_bar)
    if n == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, empty.copy(), empty.copy()

    if exchange_trading_dates is None:
        cal_tds = load_published_exchange_trading_dates()
    else:
        cal_tds = sorted({str(d)[:10] for d in exchange_trading_dates if pd.notna(d) and str(d).strip()})

    td_arr = df_bar["trading_date"].astype(str).str[:10].to_numpy()
    years = sorted({int(d[:4]) for d in td_arr})

    pre_block_set = set()
    penult_td_set = set()
    last_td_set = set()

    for yr in years:
        # Annual visibility: pre-announced exchange schedule for year `yr` (<= yr-12-31)
        cal_yr = [d for d in cal_tds if d <= f"{yr}-12-31"]
        df_h = extract_statutory_holidays(
            cal_yr,
            min_closed_days=min_closed_days,
            pre_k=pre_k,
            start_year=yr,
            end_year=yr,
        )
        for row in df_h.itertuples(index=False):
            for d in str(row.pre_k3_dates).split("|"):
                if d:
                    pre_block_set.add(d)
            ex_list = [d for d in str(row.force_exit_dates).split("|") if d]
            if len(ex_list) >= 2:
                penult_td_set.add(ex_list[-2])
                last_td_set.add(ex_list[-1])
            elif len(ex_list) == 1:
                last_td_set.add(ex_list[0])

    pre_holiday_block = np.isin(td_arr, list(pre_block_set))
    in_penult = np.isin(td_arr, list(penult_td_set))
    in_last = np.isin(td_arr, list(last_td_set))

    # Identify final bar within each trading_date (handles both 1H/4H and 15m grids)
    next_td = np.empty(n, dtype=object)
    next_td[:-1] = td_arr[1:]
    next_td[-1] = ""
    is_final_bar_of_td = td_arr != next_td

    is_last_pre_holiday_bar = in_last & is_final_bar_of_td
    force_holiday_exit = in_penult | (in_last & (~is_final_bar_of_td))
    return pre_holiday_block, force_holiday_exit, is_last_pre_holiday_bar


def build_legacy_hardcoded_holiday_masks(df_bar: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reproduce legacy hardcoded Gregorian pre-holiday masks from `advanced_strategies.py`
    strictly for ablation / comparative audit purposes.
    """
    td_s = df_bar["trading_date"].astype(str)
    m = td_s.str[5:7].astype(int).to_numpy()
    d = td_s.str[8:10].astype(int).to_numpy()
    pre_block = (
        ((m == 9) & (d >= 26))
        | ((m == 4) & (d >= 27))
        | ((m == 1) & (d >= 22))
        | ((m == 2) & (d <= 3))
    )
    force_exit = ((m == 9) & (d >= 29)) | ((m == 4) & (d >= 29))
    return pre_block, force_exit


def audit_holidays_2019_2026(
    trading_dates: Optional[Sequence[str]] = None,
    min_closed_days: int = 5,
    pre_k: int = 3,
) -> pd.DataFrame:
    """Produce formatted Table D comparing objective calendar hits vs legacy hardcoded rules."""
    if trading_dates is None:
        trading_dates = load_published_exchange_trading_dates()
    return extract_statutory_holidays(
        trading_dates,
        min_closed_days=min_closed_days,
        pre_k=pre_k,
        start_year=2019,
        end_year=2026,
    )
