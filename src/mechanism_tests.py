"""
paper_research/src/mechanism_tests.py
================================================================================
Suggestive mechanism tests for the cross-market divergence / resonance panel.

These are **descriptive interaction tests, not causal identification**: they ask
whether the conditional return response to a divergence trigger is concentrated
in observable states (high speculative turnover, continuous daytime trading,
funding-tightness windows).  No instrument, no exogenous shock and no exclusion
restriction is used, and nothing here should be described as a causal effect.

Contents
--------
1. `build_mechanism_panel_4h`  -- extends the Table-2 4H panel with
     * `spec_ratio` = volume / open interest and its rolling 5-bar mean,
     * a strictly causal `spec_high` dummy (lagged rolling median),
     * an exact additive decomposition of every forward return into
       day-session / night-session / between-session-gap components,
     * prior-bar order-flow impulse and signed Amihud illiquidity proxies,
     * cross-market volatility and pre-holiday margin-window state variables.
2. `panel_fe_interaction`      -- entity fixed-effects OLS with Driscoll--Kraay
     (1998) HAC standard errors and a full interaction block.
3. `local_projection_path`     -- cumulative trigger-response path over
     h = 1..8 bars, estimated separately in tight and loose funding states.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from paper_research.src.academic_engine import ANN_TRADING_DAYS, TRADABLE_UNIVERSE
from paper_research.src.noarb_boundary import build_fe_control_matrix, dk_panel_fit, lin_comb
from paper_research.src.panel_econometrics import build_4h_panel_dataset, build_1d_panel_dataset


# ==============================================================================
# 1. Panel construction
# ==============================================================================
def _rolling_quantile_causal(x: np.ndarray, window: int, q: float, min_periods: int) -> np.ndarray:
    """Trailing rolling quantile of `x`, shifted one bar so it is known at t-1."""
    s = pd.Series(x)
    return s.rolling(window, min_periods=min_periods).quantile(q).shift(1).to_numpy(dtype=np.float64)


def _rolling_median_causal(x: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    s = pd.Series(x)
    return s.rolling(window, min_periods=min_periods).median().shift(1).to_numpy(dtype=np.float64)


def build_mechanism_panel_4h(universe: dict, feats_4h: dict, sync_th: float = 0.46,
                             z_th: float = 2.15) -> pd.DataFrame:
    """
    Build the 4H mechanism panel: the Table-2 panel plus microstructure state
    variables and the additive day / night / gap return decomposition.

    Decomposition.  For every bar b define
        d_day[b]   = 100 * log(adj_close_b / adj_open_b)   if half_id == 1 else 0
        d_night[b] = 100 * log(adj_close_b / adj_open_b)   if half_id == 0 else 0
        d_gap[b]   = 100 * log(adj_open_b / adj_close_{b-1})
    Then for any horizon h
        ret_total[t -> t+h] = d_day + d_night + d_gap  (forward sums),
    so the reversal-aligned components add up exactly to the total log return.
    """
    base = build_4h_panel_dataset(universe, feats_4h, sync_th=sync_th, z_th=z_th, weight_scheme="prior")
    frames: List[pd.DataFrame] = []
    for p in TRADABLE_UNIVERSE:
        df = universe["4H"][p].reset_index(drop=True)
        n = len(df)
        ao = df["adj_open"].to_numpy(dtype=np.float64)
        ac = df["adj_close"].to_numpy(dtype=np.float64)
        vol = df["volume"].to_numpy(dtype=np.float64)
        oi = df["close_oi"].to_numpy(dtype=np.float64)
        half = df["half_id"].to_numpy(dtype=np.int64)
        td = df["trading_date"].to_numpy()

        prev_ac = np.empty(n, dtype=np.float64)
        prev_ac[0] = ac[0]
        prev_ac[1:] = ac[:-1]
        log_intra = np.log(np.maximum(ac, 1e-12) / np.maximum(ao, 1e-12)) * 100.0
        log_gap = np.log(np.maximum(ao, 1e-12) / np.maximum(prev_ac, 1e-12)) * 100.0
        log_gap[0] = 0.0

        d_day = np.where(half == 1, log_intra, 0.0)
        d_night = np.where(half == 0, log_intra, 0.0)

        spec_ratio = vol / np.maximum(oi, 1.0)
        spec_sr5 = pd.Series(spec_ratio).rolling(5, min_periods=3).mean().to_numpy(dtype=np.float64)
        spec_med = _rolling_median_causal(spec_sr5, 120, 60)
        spec_high = np.where(np.isfinite(spec_med) & np.isfinite(spec_sr5), (spec_sr5 > spec_med).astype(float), np.nan)
        # within-session variant: trailing median computed separately for the night
        # and the day session, which strips the mechanical session-level difference
        spec_med_ws = np.full(n, np.nan, dtype=np.float64)
        for hh in (0, 1):
            m_h = half == hh
            if m_h.sum() > 40:
                spec_med_ws[m_h] = _rolling_median_causal(spec_sr5[m_h], 120, 60)
        spec_high_ws = np.where(np.isfinite(spec_med_ws) & np.isfinite(spec_sr5),
                                (spec_sr5 > spec_med_ws).astype(float), np.nan)

        # prior-3-bar signed impulse and signed Amihud illiquidity (strictly past)
        r1 = np.zeros(n, dtype=np.float64)
        r1[1:] = np.log(np.maximum(ac[1:], 1e-12) / np.maximum(ac[:-1], 1e-12)) * 100.0
        s_r1 = pd.Series(r1)
        ret3 = (s_r1.rolling(3, min_periods=3).sum()).to_numpy(dtype=np.float64)
        vol3 = pd.Series(spec_ratio).rolling(3, min_periods=3).mean().to_numpy(dtype=np.float64)
        amihud3 = np.abs(ret3) / np.maximum(vol3, 1e-6)
        ret3_q = _rolling_quantile_causal(ret3, 240, 2.0 / 3.0, 120)
        amihud_q = _rolling_quantile_causal(amihud3, 240, 2.0 / 3.0, 120)

        frame = pd.DataFrame({
            "product": p,
            "time_idx": np.arange(n, dtype=np.int64),
            "trading_date": td,
            "half_id": half,
            "d_day": d_day,
            "d_night": d_night,
            "d_gap": log_gap,
            "spec_ratio": spec_ratio,
            "spec_sr5": spec_sr5,
            "spec_high": spec_high,
            "spec_high_ws": spec_high_ws,
            "ret3_prior": ret3,
            "amihud3_prior": amihud3,
            "ret3_q67": ret3_q,
            "amihud_q67": amihud_q,
            "obj_pre_block": feats_4h[p]["obj_pre_block"].astype(float),
        })
        # raw simple forward returns for every horizon used below
        for h in (1, 2, 3, 4, 6, 8):
            fwd = np.full(n, np.nan, dtype=np.float64)
            if h < n:
                fwd[:-h] = np.where(ac[h:] > 0, (ac[h:] / np.maximum(ac[:-h], 1e-12) - 1.0) * 100.0, np.nan)
                fwd[:-h] = np.where(np.isfinite(ac[h:]), fwd[:-h], np.nan)
            frame[f"fwd_simple_h{h}"] = fwd
        frames.append(frame)
    micro = pd.concat(frames, ignore_index=True)
    panel = base.merge(micro, on=["product", "time_idx", "trading_date", "half_id"], how="left", validate="one_to_one")

    # direction-aligned simple forward returns (reference only)
    sgn0 = np.sign(panel["mz"].to_numpy(dtype=np.float64))
    for h in (1, 2, 4, 8):
        if f"fwd_ret_h{h}" in panel.columns:
            panel[f"dir_h{h}"] = -sgn0 * panel[f"fwd_ret_h{h}"].to_numpy(dtype=np.float64)

    # forward cumulative components for every horizon used in the paper
    for h in (1, 2, 3, 4, 6, 8):
        for comp, col in (("day", "d_day"), ("night", "d_night"), ("gap", "d_gap")):
            panel[f"fwd_{comp}_h{h}"] = _forward_sum(panel, col, h)

    # signed (direction-aligned) components: -sign(mz) x component
    sgn = np.sign(panel["mz"].to_numpy(dtype=np.float64))
    for h in (1, 2, 3, 4, 6, 8):
        for comp in ("day", "night", "gap"):
            panel[f"dir_{comp}_h{h}"] = -sgn * panel[f"fwd_{comp}_h{h}"].to_numpy(dtype=np.float64)
        total = (panel[f"fwd_day_h{h}"] + panel[f"fwd_night_h{h}"] + panel[f"fwd_gap_h{h}"]).to_numpy(dtype=np.float64)
        panel[f"logret_h{h}"] = total
        panel[f"dir_logret_h{h}"] = -sgn * total

    # direction-aligned prior impulse: positive when the last 3 bars moved in the
    # direction of the current deviation (i.e. the dislocation was just created)
    panel["impulse_aligned"] = sgn * panel["ret3_prior"].to_numpy(dtype=np.float64)
    panel["impulse_high"] = np.where(
        np.isfinite(panel["ret3_q67"]) & np.isfinite(panel["impulse_aligned"]),
        (panel["impulse_aligned"] > panel["ret3_q67"]).astype(float), np.nan)
    panel["amihud_aligned"] = np.where(sgn != 0.0, panel["amihud3_prior"] * sgn * np.sign(panel["ret3_prior"]), 0.0)
    panel["amihud_high"] = np.where(
        np.isfinite(panel["amihud_q67"]) & np.isfinite(panel["amihud3_prior"]),
        (panel["amihud3_prior"] > panel["amihud_q67"]).astype(float), np.nan)

    # cross-market volatility state (mean of the four products' Yang-Zhang vol)
    xs = panel.groupby("time_idx", sort=True)["yz_vol"].mean().rename("xs_vol")
    xs_df = xs.reset_index()
    xs_df["xs_vol_q75"] = _rolling_quantile_causal(xs_df["xs_vol"].to_numpy(dtype=np.float64), 240, 0.75, 120)
    xs_df["tight_vol"] = np.where(
        np.isfinite(xs_df["xs_vol_q75"]) & np.isfinite(xs_df["xs_vol"]),
        (xs_df["xs_vol"] > xs_df["xs_vol_q75"]).astype(float), np.nan)
    panel = panel.merge(xs_df, on="time_idx", how="left", validate="many_to_one")
    # market-wide open-interest contraction = deleveraging / margin-stress proxy
    oi_xs = panel.groupby("time_idx", sort=True)["oi_chg5"].mean().rename("xs_oi").reset_index()
    oi_xs["xs_oi_q25"] = _rolling_quantile_causal(oi_xs["xs_oi"].to_numpy(dtype=np.float64), 240, 0.25, 120)
    oi_xs["tight_oi"] = np.where(np.isfinite(oi_xs["xs_oi_q25"]) & np.isfinite(oi_xs["xs_oi"]),
                                  (oi_xs["xs_oi"] < oi_xs["xs_oi_q25"]).astype(float), np.nan)
    panel = panel.merge(oi_xs, on="time_idx", how="left", validate="many_to_one")
    panel["pre_holiday"] = panel["obj_pre_block"].astype(float)
    panel["tight_any"] = np.fmax(panel["tight_vol"].to_numpy(dtype=np.float64),
                                 panel["pre_holiday"].to_numpy(dtype=np.float64))
    panel.loc[~np.isfinite(panel["tight_vol"].to_numpy(dtype=np.float64)), "tight_any"] = np.nan
    return panel


def _forward_sum(panel: pd.DataFrame, col: str, h: int) -> pd.Series:
    """Forward sum of `col` over the next h bars within each product (strictly future)."""
    out = np.full(len(panel), np.nan, dtype=np.float64)
    for p in panel["product"].unique():
        m = panel["product"].to_numpy() == p
        x = panel.loc[m, col].to_numpy(dtype=np.float64)
        n = len(x)
        cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0))])
        valid = np.isfinite(x)
        prefix_bad = np.concatenate([[0], np.cumsum(~valid)])
        f = np.full(n, np.nan)
        if h < n:
            seg = cs[h + 1:] - cs[1:n - h + 1]
            bad = prefix_bad[h + 1:] - prefix_bad[1:n - h + 1]
            f[:n - h] = np.where(bad == 0, seg, np.nan)
        out[np.flatnonzero(m)] = f
    return pd.Series(out, index=panel.index)


def build_mechanism_panel_1d(universe: dict, feats_4h: dict, sync_th: float = 0.46,
                             z_th: float = 2.15) -> pd.DataFrame:
    """Daily mechanism panel with the two-way intraday / overnight split."""
    base = build_1d_panel_dataset(universe, feats_4h, sync_th=sync_th, z_th=z_th, weight_scheme="prior")
    frames: List[pd.DataFrame] = []
    for p in TRADABLE_UNIVERSE:
        df = universe["4H"][p]
        pre_hol = feats_4h[p]["obj_pre_block"].astype(float)
        df = df.assign(_pre_hol=pre_hol)
        rows = []
        for td, g in df.groupby("trading_date", sort=True):
            day = g[g["half_id"] == 1]
            if len(day) == 0:
                continue
            rows.append({
                "product": p,
                "trading_date": td,
                "day_open": float(day["adj_open"].iloc[0]),
                "day_close": float(day["adj_close"].iloc[-1]),
                "day_volume": float(g["volume"].sum()),
                "day_oi": float(g["close_oi"].iloc[-1]),
                "pre_holiday": float(g["_pre_hol"].max()),
            })
        agg = pd.DataFrame(rows)
        ac = agg["day_close"].to_numpy(dtype=np.float64)
        ao = agg["day_open"].to_numpy(dtype=np.float64)
        prev_c = np.empty(len(agg), dtype=np.float64)
        prev_c[0] = ao[0]
        prev_c[1:] = ac[:-1]
        agg["d_intraday"] = np.log(np.maximum(ac, 1e-12) / np.maximum(ao, 1e-12)) * 100.0
        agg["d_overnight"] = np.log(np.maximum(ao, 1e-12) / np.maximum(prev_c, 1e-12)) * 100.0
        agg["spec_ratio"] = agg["day_volume"] / np.maximum(agg["day_oi"], 1.0)
        agg["spec_sr5"] = pd.Series(agg["spec_ratio"]).rolling(5, min_periods=3).mean()
        med = _rolling_median_causal(agg["spec_sr5"].to_numpy(dtype=np.float64), 60, 30)
        agg["spec_high"] = np.where(np.isfinite(med) & np.isfinite(agg["spec_sr5"]),
                                    (agg["spec_sr5"].to_numpy(dtype=np.float64) > med).astype(float), np.nan)
        frames.append(agg)
    micro = pd.concat(frames, ignore_index=True)
    panel = base.merge(micro[["product", "trading_date", "d_intraday", "d_overnight", "spec_ratio",
                              "spec_sr5", "spec_high", "pre_holiday"]],
                       on=["product", "trading_date"], how="left", validate="one_to_one")
    sgn0 = np.sign(panel["mz"].to_numpy(dtype=np.float64))
    for h in (1, 3, 5):
        if f"fwd_ret_h{h}" in panel.columns:
            panel[f"dir_h{h}"] = -sgn0 * panel[f"fwd_ret_h{h}"].to_numpy(dtype=np.float64)
    for h in (1, 2, 3, 5):
        for comp, col in (("intraday", "d_intraday"), ("overnight", "d_overnight")):
            panel[f"fwd_{comp}_h{h}"] = _forward_sum(panel, col, h)
    sgn = np.sign(panel["mz"].to_numpy(dtype=np.float64))
    for h in (1, 2, 3, 5):
        for comp in ("intraday", "overnight"):
            panel[f"dir_{comp}_h{h}"] = -sgn * panel[f"fwd_{comp}_h{h}"].to_numpy(dtype=np.float64)
        tot = (panel[f"fwd_intraday_h{h}"] + panel[f"fwd_overnight_h{h}"]).to_numpy(dtype=np.float64)
        panel[f"logret_h{h}"] = tot
        panel[f"dir_logret_h{h}"] = -sgn * tot
    xs = panel.groupby("time_idx", sort=True)["realized_vol"].mean().rename("xs_vol").reset_index()
    xs["xs_vol_q75"] = _rolling_quantile_causal(xs["xs_vol"].to_numpy(dtype=np.float64), 60, 0.75, 30)
    xs["tight_vol"] = np.where(np.isfinite(xs["xs_vol_q75"]),
                               (xs["xs_vol"] > xs["xs_vol_q75"]).astype(float), np.nan)
    panel = panel.merge(xs, on="time_idx", how="left", validate="many_to_one")
    oi_xs = panel.groupby("time_idx", sort=True)["oi_chg5"].mean().rename("xs_oi").reset_index()
    oi_xs["xs_oi_q25"] = _rolling_quantile_causal(oi_xs["xs_oi"].to_numpy(dtype=np.float64), 60, 0.25, 30)
    oi_xs["tight_oi"] = np.where(np.isfinite(oi_xs["xs_oi_q25"]) & np.isfinite(oi_xs["xs_oi"]),
                                 (oi_xs["xs_oi"] < oi_xs["xs_oi_q25"]).astype(float), np.nan)
    panel = panel.merge(oi_xs, on="time_idx", how="left", validate="many_to_one")
    panel["tight_any"] = np.fmax(panel["tight_vol"].to_numpy(dtype=np.float64),
                                 panel["pre_holiday"].to_numpy(dtype=np.float64))
    panel.loc[~np.isfinite(panel["tight_vol"].to_numpy(dtype=np.float64)), "tight_any"] = np.nan
    return panel


# ==============================================================================
# 2. Fixed-effects interaction regression with Driscoll--Kraay HAC errors
# ==============================================================================
def panel_fe_interaction(
    df: pd.DataFrame,
    y_col: str,
    base_vars: Sequence[str],
    moderator: str,
    control_cols: Sequence[str],
    entity_col: str = "product",
    time_col: str = "time_idx",
    horizon_h: int = 1,
) -> Dict[str, object]:
    """
    Estimate
        y_it = alpha_i + sum_k b_k X_kit + m * M_it + sum_k d_k (X_kit * M_it) + Z_it'g + e_it
    with entity fixed effects and Driscoll--Kraay (1998) HAC inference.

    Returns the coefficients of the base variables, the moderator and each
    interaction, plus the implied effect of each base variable when M = 1.
    """
    need = [y_col, moderator] + list(base_vars) + list(control_cols)
    sub = df.dropna(subset=need).copy()
    M, names = build_fe_control_matrix(sub, control_cols=list(control_cols), entity_col=entity_col)
    mod = sub[moderator].to_numpy(dtype=np.float64)
    cols = [M]
    all_names = list(names)
    for v in base_vars:
        x = sub[v].to_numpy(dtype=np.float64)
        cols.append(x[:, None])
        all_names.append(v)
    cols.append(mod[:, None])
    all_names.append(moderator)
    for v in base_vars:
        x = sub[v].to_numpy(dtype=np.float64)
        cols.append((x * mod)[:, None])
        all_names.append(f"{v}_x_{moderator}")
    X = np.column_stack(cols)
    y = sub[y_col].to_numpy(dtype=np.float64)
    fit = dk_panel_fit(y, X, sub[time_col].to_numpy(dtype=np.int64), horizon_h=horizon_h)

    coefs: Dict[str, dict] = {}
    for j, nm in enumerate(all_names):
        if nm in list(control_cols) or nm.startswith("ent_") or nm == "const":
            continue
        c = np.zeros(len(all_names))
        c[j] = 1.0
        coefs[nm] = lin_comb(fit["beta"], fit["V"], c, fit["df_t"], label=nm)

    implied: Dict[str, dict] = {}
    for v in base_vars:
        i_base = all_names.index(v)
        i_int = all_names.index(f"{v}_x_{moderator}")
        c = np.zeros(len(all_names))
        c[i_base] = 1.0
        c[i_int] = 1.0
        implied[f"{v}_at_M1"] = lin_comb(fit["beta"], fit["V"], c, fit["df_t"], label=f"{v} at M=1")

    return {
        "coefs": coefs,
        "implied": implied,
        "n_obs": fit["n_obs"],
        "t_periods": fit["t_periods"],
        "dk_lags": fit["dk_lags"],
        "r2": fit["r2"],
        "share_moderator_1": float(np.mean(mod == 1.0)),
        "n_base_nonzero": {v: int(np.sum(sub[v].to_numpy(dtype=np.float64) != 0.0)) for v in base_vars},
        "n_interaction_nonzero": {v: int(np.sum((sub[v].to_numpy(dtype=np.float64) != 0.0) & (mod == 1.0)))
                                    for v in base_vars},
    }


def local_projection_path(
    df: pd.DataFrame,
    base_var: str,
    control_cols: Sequence[str],
    horizons: Sequence[int] = (1, 2, 3, 4, 6, 8),
    state_col: Optional[str] = None,
    state_value: float = 1.0,
    entity_col: str = "product",
    time_col: str = "time_idx",
) -> pd.DataFrame:
    """
    Cumulative response of the direction-aligned forward return to `base_var` at
    each horizon, optionally within one state of `state_col`.  This is a
    descriptive local-projection path used to compare convergence *speed* across
    funding states; it is not a structural impulse response.
    """
    rows = []
    for h in horizons:
        ycol = f"fwd_simple_h{h}" if f"fwd_simple_h{h}" in df.columns else f"fwd_ret_h{h}"
        sub = df if state_col is None else df[df[state_col] == state_value]
        sub = sub.dropna(subset=[ycol, base_var] + list(control_cols))
        if len(sub) < 200 or sub[base_var].abs().sum() == 0:
            rows.append({"horizon_h": h, "coef": np.nan, "se_dk": np.nan, "t": np.nan, "p": np.nan,
                         "ci_lo": np.nan, "ci_hi": np.nan, "n_obs": int(len(sub))})
            continue
        M, names = build_fe_control_matrix(sub, control_cols=list(control_cols), entity_col=entity_col)
        x = sub[base_var].to_numpy(dtype=np.float64)[:, None]
        X = np.column_stack([M, x])
        y = sub[ycol].to_numpy(dtype=np.float64)
        fit = dk_panel_fit(y, X, sub[time_col].to_numpy(dtype=np.int64), horizon_h=h)
        c = np.zeros(X.shape[1])
        c[-1] = 1.0
        r = lin_comb(fit["beta"], fit["V"], c, fit["df_t"], label=base_var)
        rows.append({"horizon_h": h, "coef": r["est"], "se_dk": r["se"], "t": r["t"], "p": r["p"],
                     "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                     "n_obs": int(fit["n_obs"]), "t_periods": int(fit["t_periods"])})
    return pd.DataFrame(rows)
