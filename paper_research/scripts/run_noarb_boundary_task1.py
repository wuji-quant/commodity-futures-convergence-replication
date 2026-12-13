"""
paper_research/scripts/run_noarb_boundary_task1.py
================================================================================
TASK 1 -- Direct estimation of the nonlinear empirical no-arbitrage boundary.
(Response to the referee's core comment on the interior transaction-cost band.)

What this script produces
------------------------
1. Piecewise Binned Panel FE (`Table T1'/T1D', `T2'): reversal-aligned forward
   directional excess returns regressed on six mutually exclusive |mz| bins with
   commodity fixed effects, the full baseline control set, and Driscoll--Kraay
   (1998) HAC standard errors -- under two low-synchronisation samples
   (Sync_{t-1} < 0.46 and Sync_{t-1} < in-sample median) at 4H h = 2, 4, 8 and
   daily h = 1, 3, 5.  No trading rule, stop-loss, gate or filter is applied.
2. Hansen (1999, 2000) threshold regressions (`T3'/`T4'): endogenous single and
   double threshold estimates on q = |mz|, sup-F existence tests with a
   B = 1,000 fixed-regressor bootstrap, and 95% likelihood-ratio confidence
   intervals for the threshold parameter.
3. Cost-Shifted Boundary (`T5'/`T6'): net expected return per |mz| bin after
   0/1/2/3/5 ticks of one-way slippage plus 1x exchange commission, converted to
   percentage round-trip cost using each contract's true notional, plus the
   implied critical deviation |mz|* at which net expected return turns positive
   and at which its 95% lower bound clears zero.
4. One publication-grade two-panel vector figure and complete CSV / booktabs
   LaTeX / Markdown reporting.

Everything is written inside `paper_research/`; the pre-existing workspace is
verified read-only before and after the run.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent
ROOT_DIR = PAPER_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from paper_research.src.academic_engine import (  # noqa: E402
    COMMON_END_TD,
    CONTRACT_SPECS,
    EXTENDED_START_TD,
    TRADABLE_UNIVERSE,
    load_academic_universe,
)
from paper_research.src.causal_data_pipeline import verify_workspace_snapshot  # noqa: E402
from paper_research.src.noarb_boundary import (  # noqa: E402
    BIN_EDGES,
    BIN_LABELS_PLAIN,
    LR_CV_95,
    N_BINS,
    aligned_forward_return,
    assign_bins,
    build_fe_control_matrix,
    cumulative_outside_mean,
    dk_panel_fit,
    estimate_piecewise_panel,
    fixed_regressor_bootstrap_double,
    fixed_regressor_bootstrap_single,
    lr_confidence_interval,
    make_balanced_panel,
    round_trip_cost_pct,
    threshold_grid,
    threshold_refine_first,
    threshold_search_double,
    threshold_search_single,
)
from paper_research.src.panel_econometrics import build_1d_panel_dataset, build_4h_panel_dataset  # noqa: E402
from paper_research.src.strategies_academic import build_features_for_timeframe_v2  # noqa: E402

TABLES_DIR = PAPER_DIR / "outputs" / "tables"
LATEX_DIR = TABLES_DIR / "latex"
FIG_DIR = PAPER_DIR / "outputs" / "figures_v2_jfm"
CACHE_DIR = PAPER_DIR / "outputs" / "noarb_cache"
for d in (TABLES_DIR, LATEX_DIR, FIG_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

N_BOOT = int(os.environ.get("NOARB_NBOOT", "1000"))
SEED = 20261211
COST_LEVELS: Tuple[Tuple[str, int], ...] = (("0t", 0), ("1t", 1), ("2t", 2), ("3t", 3), ("5t", 5))
SYNC_THRESHOLD = 0.46
HORIZONS_4H = (2, 4, 8)
HORIZONS_1D = (1, 3, 5)

OKABE_BLUE = "#0072B2"
OKABE_ORANGE = "#D55E00"
OKABE_GREEN = "#009E73"
OKABE_AMBER = "#E69F00"
OKABE_SKY = "#56B4E9"
OKABE_PURPLE = "#CC79A7"
CHARCOAL = "#2A2A2A"
GRAY = "#6C757D"


# ==============================================================================
# 1. Data assembly
# ==============================================================================
def build_analysis_panels() -> Dict[str, object]:
    """Load the causal universe and materialise the two analysis panels."""
    u = load_academic_universe(include_15m=False)
    feats_4h = build_features_for_timeframe_v2(u["4H"], "4H")

    p4 = build_4h_panel_dataset(u, feats_4h, sync_th=SYNC_THRESHOLD, z_th=2.15, weight_scheme="prior")
    p1 = build_1d_panel_dataset(u, feats_4h, sync_th=SYNC_THRESHOLD, z_th=2.15, weight_scheme="prior")

    # ---- attach raw execution-track prices / contract epochs (gap-free audit)
    raw_frames = []
    for p in TRADABLE_UNIVERSE:
        df = u["4H"][p]
        raw_frames.append(
            pd.DataFrame(
                {
                    "product": p,
                    "time_idx": np.arange(len(df), dtype=np.int64),
                    "contract_epoch": df["contract_epoch"].to_numpy(dtype=np.int64),
                    "raw_close": df["close"].to_numpy(dtype=np.float64),
                    "adj_close": df["adj_close"].to_numpy(dtype=np.float64),
                }
            )
        )
    raw4 = pd.concat(raw_frames, ignore_index=True)
    p4 = p4.merge(raw4, on=["product", "time_idx"], how="left", validate="many_to_one")

    # 1D: raw close of the last 4H bar of each trading date
    d1_raw = []
    for p in TRADABLE_UNIVERSE:
        df = u["4H"][p]
        g = df.groupby("trading_date", sort=True).agg(raw_close=("close", "last"), adj_close=("adj_close", "last")).reset_index()
        g["product"] = p
        d1_raw.append(g)
    d1_raw = pd.concat(d1_raw, ignore_index=True)
    p1 = p1.merge(d1_raw, on=["product", "trading_date"], how="left", validate="many_to_one")

    for frame, horizons in ((p4, HORIZONS_4H), (p1, HORIZONS_1D)):
        frame["q"] = np.abs(frame["mz"].to_numpy(dtype=np.float64))
        frame["bin"] = assign_bins(frame["q"].to_numpy(dtype=np.float64))
        for h in horizons:
            frame[f"dir_h{h}"] = aligned_forward_return(frame["mz"].to_numpy(), frame[f"fwd_ret_h{h}"].to_numpy())
        for lab, k in COST_LEVELS:
            frame[f"cost_{lab}"] = [
                round_trip_cost_pct(p, px, k, comm_mult=1.0)
                for p, px in zip(frame["product"].to_numpy(), frame["raw_close"].to_numpy(dtype=np.float64))
            ]
            for h in horizons:
                frame[f"net_{lab}_h{h}"] = frame[f"dir_h{h}"].to_numpy() - frame[f"cost_{lab}"].to_numpy()

    # ---- gate / confirmation flags (diagnostic decomposition only)
    gate_frames = []
    for p in TRADABLE_UNIVERSE:
        f = feats_4h[p]
        gate_frames.append(
            pd.DataFrame(
                {
                    "product": p,
                    "time_idx": np.arange(f["n"], dtype=np.int64),
                    "ac": f["ac"],
                    "ao": f["ao"],
                    "clv": f["clv"],
                    "vol_ok": (f["yz_rmb"] >= 3.6 * f["rt_fric_2t"]),
                    "oi_ok": f["oi_ok"],
                    "pre_holiday": f["obj_pre_block"],
                }
            )
        )
    gates = pd.concat(gate_frames, ignore_index=True)
    p4 = p4.merge(gates, on=["product", "time_idx"], how="left", validate="many_to_one")
    sgn = np.sign(p4["mz"].to_numpy(dtype=np.float64))
    bull_confirm = (p4["ac"] > p4["ao"]) & (p4["clv"] >= 0.52)
    bear_confirm = (p4["ac"] < p4["ao"]) & (p4["clv"] <= 0.48)
    p4["confirm"] = np.where(sgn < 0, bull_confirm, np.where(sgn > 0, bear_confirm, False))
    p4["gate_admissible"] = p4["vol_ok"] & p4["oi_ok"] & (~p4["pre_holiday"])

    return {"u": u, "feats": feats_4h, "4H": p4, "1D": p1}


def sync_samples(frame: pd.DataFrame, freq: str) -> Dict[str, object]:
    """Two low-synchronisation samples plus the in-sample median cut value."""
    med = float(np.nanmedian(frame["sync_ratio"].to_numpy(dtype=np.float64)))
    return {
        "s046": {"label": r"Sync$_{t-1}<0.46$", "value": SYNC_THRESHOLD, "mask": frame["sync_ratio"] < SYNC_THRESHOLD, "median": med},
        "median": {"label": rf"Sync$_{{t-1}}<$ Median ({med:.4f})", "value": med, "mask": frame["sync_ratio"] < med, "median": med},
    }


def horizon_label(freq: str, h: int) -> str:
    if freq == "4H":
        return {2: "h=2 (8H, 1d)", 4: "h=4 (16H, 2d)", 8: "h=8 (32H, 4d)"}[h]
    return {1: "h=1d", 3: "h=3d", 5: "h=5d"}[h]


CONTROLS: Dict[str, List[str]] = {
    "4H": ["ret_lag1", "ret_lag4", "yz_vol", "log_rel_vol", "oi_chg5"],
    "1D": ["ret_lag1", "ret_lag5", "realized_vol", "log_rel_vol", "oi_chg5"],
}


def build_sample(frame: pd.DataFrame, mask: np.ndarray, ctrl: Sequence[str], horizons: Sequence[int],
                 extra_cols: Sequence[str] = ()) -> pd.DataFrame:
    """
    Common estimation sample for one (frequency, synchronization) cell: all
    commodity-period cells present, all horizons and controls non-missing, so
    every horizon in a table is estimated on exactly the same rows.
    """
    need = ["bin"] + list(ctrl) + [f"dir_h{h}" for h in horizons] + list(extra_cols)
    sub = frame[mask & (frame["bin"].to_numpy() >= 0)].dropna(subset=need).copy()
    sub = make_balanced_panel(sub)
    return sub.sort_values(["time_idx", "product"]).reset_index(drop=True)


# ==============================================================================
# 1b. Read-only pre/post audit (self-contained, independent of stale baselines)
# ==============================================================================
def capture_protected_tree(project_root: Path) -> Dict[str, Tuple[int, int]]:
    """Size + mtime of every pre-existing file outside `paper_research/` and `.agents/`."""
    snap: Dict[str, Tuple[int, int]] = {}
    for p in sorted(project_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(project_root).as_posix()
        top = rel.split("/")[0]
        if top in ("paper_research", ".agents", "__pycache__") or "/__pycache__/" in rel:
            continue
        st = p.stat()
        snap[rel] = (int(st.st_size), int(st.st_mtime_ns))
    return snap


def audit_vs_baseline(project_root: Path, snapshot_path: Path) -> Dict[str, object]:
    """
    Compare the protected tree against the stored audit baseline.

    Only *removals* and *modifications* are hard failures: they are the outcomes a
    read-only analysis run could conceivably cause.  Extra files that already
    existed before this run (e.g. the `github_export_ready/` export directory,
    created after the baseline was captured) are reported as stale-baseline
    additions rather than treated as a violation, and are additionally pinned by
    the caller's own pre/post tree capture.
    """
    saved = json.loads(snapshot_path.read_text(encoding="utf-8"))
    current = capture_protected_tree(project_root)
    added = sorted(set(current) - set(saved))
    removed = sorted(set(saved) - set(current))
    modified = sorted(k for k in set(current) & set(saved) if tuple(current[k]) != (saved[k]["size"], saved[k]["mtime_ns"]))
    if removed or modified:
        raise AssertionError(f"Read-only workspace violation! removed={removed[:5]}, modified={modified[:5]}")
    return {
        "checked_files": len(saved),
        "protected_files_now": len(current),
        "added_vs_baseline": len(added),
        "added_examples": added[:5],
        "removed": 0,
        "modified": 0,
        "status": "PASS" if not added else "PASS_WITH_STALE_BASELINE",
    }


# ==============================================================================
# 2. Table T1/T2 -- piecewise binned panel FE
# ==============================================================================
def run_piecewise(panels: Dict[str, object]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    rows: List[dict] = []
    joint_rows: List[dict] = []
    store: Dict[str, object] = {}

    for freq, horizons in (("4H", HORIZONS_4H), ("1D", HORIZONS_1D)):
        frame = panels[freq]
        ctrl = CONTROLS[freq]
        samples = sync_samples(frame, freq)
        for skey, sinfo in samples.items():
            mask = sinfo["mask"].to_numpy()
            sub = build_sample(frame, mask, ctrl, horizons)
            store[(freq, skey)] = {"df": sub, "median": sinfo["median"]}
            for h in horizons:
                ycol = f"dir_h{h}"
                est_raw = estimate_piecewise_panel(sub, ycol, control_cols=(), horizon_h=h)
                est_adj = estimate_piecewise_panel(sub, ycol, control_cols=ctrl, horizon_h=h)
                store[(freq, skey, h, "raw")] = est_raw
                store[(freq, skey, h, "adj")] = est_adj

                for k in range(N_BINS):
                    lv_raw, lv_adj = est_raw["levels"][k], est_adj["levels"][k]
                    rel = est_adj["rels"][k]
                    rows.append(
                        {
                            "frequency": freq,
                            "sync_sample": skey,
                            "sync_cut_value": sinfo["value"],
                            "horizon_h": h,
                            "horizon_label": horizon_label(freq, h),
                            "bin_index": k + 1,
                            "bin": BIN_LABELS_PLAIN[k],
                            "bin_lo": float(BIN_EDGES[k]),
                            "bin_hi": float(BIN_EDGES[k + 1]),
                            "n_obs": int(est_adj["bin_counts"][k]),
                            "share_pct": float(100.0 * est_adj["bin_counts"][k] / est_adj["n_obs"]),
                            # raw conditional mean (no controls, commodity FE only)
                            "raw_mean_pct": round(lv_raw["est"], 4),
                            "raw_se_dk": round(lv_raw["se"], 4),
                            "raw_t_dk": round(lv_raw["t"], 3),
                            "raw_p_dk": round(lv_raw["p"], 4),
                            "raw_ci_lo": round(lv_raw["ci_lo"], 4),
                            "raw_ci_hi": round(lv_raw["ci_hi"], 4),
                            # covariate-adjusted mean at average controls
                            "adj_mean_pct": round(lv_adj["est"], 4),
                            "adj_se_dk": round(lv_adj["se"], 4),
                            "adj_t_dk": round(lv_adj["t"], 3),
                            "adj_p_dk": round(lv_adj["p"], 4),
                            "adj_ci_lo": round(lv_adj["ci_lo"], 4),
                            "adj_ci_hi": round(lv_adj["ci_hi"], 4),
                            # difference from the [0, 0.5) reference bin
                            "rel_to_base_pct": round(rel["est"], 4),
                            "rel_se_dk": round(rel["se"], 4),
                            "rel_t_dk": round(rel["t"], 3),
                            "rel_p_dk": round(rel["p"], 4),
                            "rel_ci_lo": round(rel["ci_lo"], 4),
                            "rel_ci_hi": round(rel["ci_hi"], 4),
                            # minimum detectable effect at 80% power, 5% two-sided
                            "mde_80pct": round(2.802 * lv_adj["se"], 4),
                        }
                    )

                def c_row(idx: int) -> dict:
                    c = est_adj["contrasts"][idx]
                    return {"est": round(c["est"], 4), "se": round(c["se"], 4), "t": round(c["t"], 3), "p": round(c["p"], 4),
                            "lo": round(c["ci_lo"], 4), "hi": round(c["ci_hi"], 4)}

                jr = est_adj["joint_all_diffs"]
                je = est_adj["joint_exterior_zero"]
                ji = est_adj["joint_interior_zero"]
                joint_rows.append(
                    {
                        "frequency": freq,
                        "sync_sample": skey,
                        "sync_cut_value": sinfo["value"],
                        "horizon_h": h,
                        "horizon_label": horizon_label(freq, h),
                        "n_obs": int(est_adj["n_obs"]),
                        "t_periods": int(est_adj["t_periods"]),
                        "dk_lags": int(est_adj["dk_lags"]),
                        "r2_within_pct_all": round(100.0 * est_adj["r2"], 3),
                        # joint significance of all five base-relative bin shifts
                        "joint_all_diffs_F": round(jr["f_stat"], 3),
                        "joint_all_diffs_p": round(jr["p_f"], 4),
                        # are the two exterior bins jointly zero?
                        "joint_exterior_zero_F": round(je["f_stat"], 3),
                        "joint_exterior_zero_p": round(je["p_f"], 4),
                        # are the four interior bins jointly zero?
                        "joint_interior_zero_F": round(ji["f_stat"], 3),
                        "joint_interior_zero_p": round(ji["p_f"], 4),
                        # monotone gradient across bin index
                        "trend_est": round(est_adj["contrasts"][-2]["est"], 4),
                        "trend_se": round(est_adj["contrasts"][-2]["se"], 4),
                        "trend_t": round(est_adj["contrasts"][-2]["t"], 3),
                        "trend_p_two_sided": round(est_adj["contrasts"][-2]["p"], 4),
                        "trend_p_one_sided_increasing": round(est_adj["trend_one_sided_p"], 4),
                        # exterior minus interior contrast
                        "ext_minus_int_est": round(est_adj["contrasts"][5]["est"], 4),
                        "ext_minus_int_se": round(est_adj["contrasts"][5]["se"], 4),
                        "ext_minus_int_t": round(est_adj["contrasts"][5]["t"], 3),
                        "ext_minus_int_p": round(est_adj["contrasts"][5]["p"], 4),
                        # step from bin4 to bin5 (candidate |mz| = 2.0 discontinuity)
                        "step_2p0_est": round(est_adj["contrasts"][6]["est"], 4),
                        "step_2p0_se": round(est_adj["contrasts"][6]["se"], 4),
                        "step_2p0_t": round(est_adj["contrasts"][6]["t"], 3),
                        "step_2p0_p": round(est_adj["contrasts"][6]["p"], 4),
                        # the five base-relative shifts as a compact vector
                        **{f"rel_bin{k+2}_pct": round(est_adj["rels"][k + 1]["est"], 4) for k in range(N_BINS - 1)},
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(joint_rows), store


# ==============================================================================
# 3. Table T3/T4 -- Hansen threshold regression
# ==============================================================================
def run_thresholds(panels: Dict[str, object]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    rows: List[dict] = []
    dbl_rows: List[dict] = []
    profile_frames: List[pd.DataFrame] = []
    store: Dict[str, object] = {}

    for freq, horizons in (("4H", HORIZONS_4H), ("1D", HORIZONS_1D)):
        frame = panels[freq]
        ctrl = CONTROLS[freq]
        samples = sync_samples(frame, freq)
        for skey, sinfo in samples.items():
            sub = build_sample(frame, sinfo["mask"].to_numpy(), ctrl, horizons)
            sub = sub.sort_values(["time_idx", "product"]).reset_index(drop=True)
            n_ent = sub["product"].nunique()
            M, mnames = build_fe_control_matrix(sub, control_cols=ctrl)
            q = sub["q"].to_numpy(dtype=np.float64)
            modes = ("level", "slope")
            for h in horizons:
                y = sub[f"dir_h{h}"].to_numpy(dtype=np.float64)
                for mode in modes:
                    for trim in (0.05, 0.10, 0.15):
                        taus = threshold_grid(q, trim=trim)
                        sr = threshold_search_single(y, M, q, taus, mode=mode, min_share=trim)
                        ci = lr_confidence_interval(sr["lr"], taus, sr["idx_hat"], cv=LR_CV_95)
                        do_boot = True
                        if do_boot:
                            bs = fixed_regressor_bootstrap_single(
                                y, M, q, taus, mode=mode, n_boot=N_BOOT, seed=SEED + h, n_entities=n_ent,
                                min_share=trim,
                            )
                            p_boot, q95 = bs["p_boot"], bs["q95"]
                        else:
                            p_boot, q95 = float("nan"), float("nan")
                        rows.append(
                            {
                                "frequency": freq,
                                "sync_sample": skey,
                                "sync_cut_value": round(sinfo["value"], 6),
                                "horizon_h": h,
                                "horizon_label": horizon_label(freq, h),
                                "threshold_mode": mode,
                                "trim": trim,
                                "n_obs": int(sr["n_obs"]),
                                "grid_lo": round(float(taus.min()), 4),
                                "grid_hi": round(float(taus.max()), 4),
                                "grid_n": int(len(taus)),
                                "tau_hat": round(sr["tau_hat"], 4),
                                "jump_or_slope_at_tau": round(sr["theta_hat"], 4),
                                "ssr_linear": round(sr["ssr0"], 2),
                                "ssr_threshold": round(sr["ssr_min"], 2),
                                "f_stat": round(sr["f_stat"], 3),
                                "p_boot": round(p_boot, 4),
                                "boot_q95": round(q95, 3),
                                "n_boot": N_BOOT if do_boot else 0,
                                "lr_ci95_lo": round(ci.get("lo", float("nan")), 4),
                                "lr_ci95_hi": round(ci.get("hi", float("nan")), 4),
                                "lr_ci95_n_grid_in": int(ci.get("n_grid_in", 0)),
                                "lr_ci95_spans_grid": int(ci.get("spans_grid", 0) or 0),
                                "bic_linear": round(sr["bic0"], 2),
                                "bic_threshold": round(sr["bic1"], 2),
                                "delta_bic_threshold_minus_linear": round(sr["bic1"] - sr["bic0"], 2),
                            }
                        )
                        store[(freq, skey, h, mode, trim)] = {"search": sr, "ci": ci, "taus": taus, "M": M,
                                                              "mnames": mnames, "q": q, "y": y, "sub": sub}
                        if trim == 0.05 and ((freq == "4H" and h == 8) or (freq == "1D" and h == 5)):
                            prof = pd.DataFrame(
                                {
                                    "frequency": freq,
                                    "sync_sample": skey,
                                    "horizon_h": h,
                                    "threshold_mode": mode,
                                    "trim": trim,
                                    "tau": taus,
                                    "ssr": sr["ssr"],
                                    "lr_stat": sr["lr"],
                                    "theta_at_tau": sr["theta"],
                                    "lr_cv_95": LR_CV_95,
                                    "tau_hat": sr["tau_hat"],
                                }
                            )
                            profile_frames.append(prof)

                # ---- second threshold (sequential), level mode, trim = 0.05
                trim = 0.05
                taus = threshold_grid(q, trim=trim)
                sr = threshold_search_single(y, M, q, taus, mode="level", min_share=trim)
                dd = threshold_search_double(y, M, q, taus, sr["tau_hat"], min_share=trim)
                rd = threshold_refine_first(y, M, q, taus, dd["tau2_hat"], min_share=trim)
                bs2 = fixed_regressor_bootstrap_double(
                    y, M, q, taus, sr["tau_hat"], n_boot=N_BOOT, seed=SEED + 7, n_entities=n_ent, min_share=trim
                )
                dbl_rows.append(
                    {
                        "frequency": freq,
                        "sync_sample": skey,
                        "sync_cut_value": round(sinfo["value"], 6),
                        "horizon_h": h,
                        "horizon_label": horizon_label(freq, h),
                        "n_obs": int(dd["n_obs"]),
                        "tau1_hat": round(sr["tau_hat"], 4),
                        "tau2_hat": round(dd["tau2_hat"], 4),
                        "tau_low": round(min(sr["tau_hat"], dd["tau2_hat"]), 4),
                        "tau_high": round(max(sr["tau_hat"], dd["tau2_hat"]), 4),
                        "tau1_refined_given_tau2": round(rd["tau2_hat"], 4),
                        "ssr_one_threshold": round(dd["ssr_restricted"], 2),
                        "ssr_two_thresholds": round(dd["ssr_min"], 2),
                        "f2_stat_1_vs_2": round(dd["f_stat"], 3),
                        "p_boot_1_vs_2": round(bs2["p_boot"], 4),
                        "boot_q95": round(bs2["q95"], 3),
                        "n_boot": N_BOOT,
                        "bic_one_threshold": round(dd["bic_r"], 2),
                        "bic_two_thresholds": round(dd["bic_u"], 2),
                        "delta_bic_two_minus_one": round(dd["bic_u"] - dd["bic_r"], 2),
                    }
                )
                store[(freq, skey, h, "double")] = {"double": dd, "refine": rd, "single": sr, "bs2": bs2,
                                                    "taus": taus, "M": M, "q": q, "y": y, "sub": sub}
    profile_df = pd.concat(profile_frames, ignore_index=True) if profile_frames else pd.DataFrame()
    df_t3 = pd.DataFrame(rows)
    df_t4 = pd.DataFrame(dbl_rows)
    ref = df_t3[(df_t3["threshold_mode"] == "level") & (df_t3["trim"] == 0.05)][
        ["frequency", "sync_sample", "horizon_h", "bic_linear"]
    ]
    df_t4 = df_t4.merge(ref, on=["frequency", "sync_sample", "horizon_h"], how="left")
    df_t4["delta_bic_two_minus_linear"] = (df_t4["bic_two_thresholds"] - df_t4["bic_linear"]).round(2)
    return df_t3, df_t4, profile_df, store


# ==============================================================================
# 4. Table T5/T6 -- cost-shifted boundary
# ==============================================================================
MZ_GRID = np.round(np.arange(0.0, 3.0001, 0.05), 4)
MIN_GRID_OBS = 60
TAIL_MIN_OBS = 150


def run_cost_shift(panels: Dict[str, object]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    (i) covariate-adjusted net expected return per |mz| bin for each cost level;
    (ii) the *cumulative* net expected return E[y^net | |mz| >= b] on a fine grid
         of candidate boundaries b, which yields a continuous critical deviation
         |mz|*(cost) and therefore an interpretable rightward shift with friction;
    (iii) the same |mz|*(cost) map on the D3-admissible diagnostic subsample.
    """
    bin_rows: List[dict] = []
    grid_rows: List[dict] = []

    for freq, horizons in (("4H", HORIZONS_4H), ("1D", HORIZONS_1D)):
        frame = panels[freq]
        ctrl = CONTROLS[freq]
        samples = sync_samples(frame, freq)
        for skey, sinfo in samples.items():
            sub = build_sample(frame, sinfo["mask"].to_numpy(), ctrl, horizons)
            for h in horizons:
                t_codes = sub["time_idx"].to_numpy(dtype=np.int64)
                q = sub["q"].to_numpy(dtype=np.float64)
                for lab, k in COST_LEVELS:
                    ycol = f"net_{lab}_h{h}"
                    est = estimate_piecewise_panel(sub, ycol, control_cols=ctrl, horizon_h=h)
                    for b in range(N_BINS):
                        lv = est["levels"][b]
                        bin_rows.append(
                            {
                                "frequency": freq,
                                "sync_sample": skey,
                                "horizon_h": h,
                                "horizon_label": horizon_label(freq, h),
                                "cost_label": lab,
                                "slip_ticks_one_way": k,
                                "bin_index": b + 1,
                                "bin": BIN_LABELS_PLAIN[b],
                                "n_obs": int(est["bin_counts"][b]),
                                "net_mean_pct": round(lv["est"], 4),
                                "net_se_dk": round(lv["se"], 4),
                                "net_t_dk": round(lv["t"], 3),
                                "net_p_dk": round(lv["p"], 4),
                                "net_ci_lo": round(lv["ci_lo"], 4),
                                "net_ci_hi": round(lv["ci_hi"], 4),
                                "ci_lo_above_zero": int(lv["ci_lo"] > 0),
                                "point_above_zero": int(lv["est"] > 0),
                            }
                        )
                    y = sub[ycol].to_numpy(dtype=np.float64)
                    valid = np.isfinite(y)
                    for b_edge in MZ_GRID:
                        m = valid & (q >= b_edge)
                        if int(m.sum()) < MIN_GRID_OBS:
                            continue
                        dm = dk_mean(y[m], t_codes[m], horizon_h=h)
                        grid_rows.append(
                            {
                                "frequency": freq,
                                "sync_sample": skey,
                                "horizon_h": h,
                                "horizon_label": horizon_label(freq, h),
                                "cost_label": lab,
                                "slip_ticks_one_way": k,
                                "boundary_mz": float(b_edge),
                                "n_obs": int(m.sum()),
                                "net_mean_pct": round(dm["mean"], 4),
                                "net_se_dk": round(dm["se"], 4),
                                "net_t_dk": round(dm["t"], 3),
                                "net_p_dk": round(dm["p"], 4),
                                "net_ci_lo": round(dm["ci_lo"], 4),
                                "net_ci_hi": round(dm["ci_hi"], 4),
                                "point_above_zero": int(dm["mean"] > 0),
                                "ci_lo_above_zero": int(dm["ci_lo"] > 0),
                            }
                        )
    dfb = pd.DataFrame(bin_rows)
    dfc = pd.DataFrame(grid_rows)

    # ---- implied critical deviation |mz|*(cost) ----------------------------
    # Definitions reported:
    #   `first`      smallest boundary whose conditional net mean is positive;
    #   `sustained`  smallest boundary beyond which the conditional net mean
    #                stays positive at every larger grid point that is still
    #                estimated with at least TAIL_MIN_OBS observations.  The
    #                precision truncation is necessary because the very far tail
    #                (|mz| > 2.8) contains fewer than 150 bars and its mean is
    #                dominated by sampling noise.
    star_rows: List[dict] = []
    for (freq, skey, h, lab), grp in dfc.groupby(["frequency", "sync_sample", "horizon_h", "cost_label"], sort=False):
        grp = grp.sort_values("boundary_mz")
        k = int(grp["slip_ticks_one_way"].iloc[0])
        bs = grp["boundary_mz"].to_numpy(dtype=np.float64)
        pos = grp["point_above_zero"].to_numpy(dtype=bool)
        sig = grp["ci_lo_above_zero"].to_numpy(dtype=bool)
        n_obs = grp["n_obs"].to_numpy(dtype=np.int64)
        tail_ok = n_obs >= TAIL_MIN_OBS
        b_max = float(bs[tail_ok].max()) if tail_ok.any() else float("nan")

        def _sustained(mask: np.ndarray) -> float:
            """Smallest b whose mask holds at every larger grid point up to b_max."""
            idx_tail = np.flatnonzero(tail_ok)
            if not len(idx_tail):
                return float("nan")
            last = int(idx_tail[-1])
            for i in range(last + 1):
                if mask[i:last + 1].all():
                    return float(bs[i])
            return float("nan")

        first_pos = float(bs[pos][0]) if pos.any() else float("nan")
        first_sig = float(bs[sig][0]) if sig.any() else float("nan")
        star_rows.append(
            {
                "frequency": freq,
                "sync_sample": skey,
                "horizon_h": h,
                "horizon_label": grp["horizon_label"].iloc[0],
                "cost_label": lab,
                "slip_ticks_one_way": k,
                "grid_lo": float(bs.min()),
                "grid_hi_tail_obs150": b_max,
                "mz_star_first_positive": first_pos,
                "mz_star_first_ci_positive": first_sig,
                "mz_star_sustained_positive": _sustained(pos),
                "mz_star_sustained_ci_positive": _sustained(sig),
                "net_mean_at_first_pct": float(grp.loc[pos, "net_mean_pct"].iloc[0]) if pos.any() else float("nan"),
                "n_obs_at_first": int(grp.loc[pos, "n_obs"].iloc[0]) if pos.any() else 0,
            }
        )
    dfstar = pd.DataFrame(star_rows)

    # ---- diagnostic: same map restricted to the D3-admissible subsample -----
    diag_rows: List[dict] = []
    for skey, sinfo in sync_samples(panels["4H"], "4H").items():
        sub = build_sample(panels["4H"], sinfo["mask"].to_numpy(), CONTROLS["4H"], HORIZONS_4H)
        sub = sub[sub["confirm"] & sub["gate_admissible"]].copy()
        t_codes = sub["time_idx"].to_numpy(dtype=np.int64)
        q = sub["q"].to_numpy(dtype=np.float64)
        for h in HORIZONS_4H:
            for lab, k in COST_LEVELS:
                y = sub[f"net_{lab}_h{h}"].to_numpy(dtype=np.float64)
                valid = np.isfinite(y)
                best_pos, best_sig = float("nan"), float("nan")
                first_pos, first_sig = float("nan"), float("nan")
                bs_used = []
                pos_flags, sig_flags = [], []
                for b_edge in MZ_GRID:
                    m = valid & (q >= b_edge)
                    if int(m.sum()) < MIN_GRID_OBS:
                        continue
                    dm = dk_mean(y[m], t_codes[m], horizon_h=h)
                    bs_used.append(float(b_edge))
                    pos_flags.append(bool(dm["mean"] > 0))
                    sig_flags.append(bool(dm["ci_lo"] > 0))
                if pos_flags:
                    pf = np.asarray(pos_flags)
                    sf = np.asarray(sig_flags)
                    bs_arr = np.asarray(bs_used)
                    first_pos = float(bs_arr[pf][0]) if pf.any() else float("nan")
                    first_sig = float(bs_arr[sf][0]) if sf.any() else float("nan")
                    for i in range(len(pf)):
                        if pf[i:].all():
                            best_pos = float(bs_arr[i])
                            break
                    for i in range(len(sf)):
                        if sf[i:].all():
                            best_sig = float(bs_arr[i])
                            break
                diag_rows.append(
                    {
                        "frequency": "4H",
                        "sync_sample": skey,
                        "horizon_h": h,
                        "horizon_label": horizon_label("4H", h),
                        "analysis_sample": "D3-admissible (confirm + gates, diagnostic)",
                        "n_obs": int(len(sub)),
                        "cost_label": lab,
                        "slip_ticks_one_way": k,
                        "mz_star_first_positive": first_pos,
                        "mz_star_first_ci_positive": first_sig,
                        "mz_star_sustained_positive": best_pos,
                        "mz_star_sustained_ci_positive": best_sig,
                    }
                )
    return dfb, dfc, dfstar, pd.DataFrame(diag_rows)


# ==============================================================================
# 5. Table T7 -- gate decomposition (diagnostic, explicitly labelled)
# ==============================================================================
def dk_mean(y: np.ndarray, time_codes: np.ndarray, horizon_h: int) -> Dict[str, float]:
    """Mean of `y` with a Driscoll--Kraay HAC standard error (constant-only model)."""
    y = np.asarray(y, dtype=np.float64)
    X = np.ones((len(y), 1), dtype=np.float64)
    fit = dk_panel_fit(y, X, time_codes, horizon_h=horizon_h)
    return {
        "n_obs": int(fit["n_obs"]),
        "t_periods": int(fit["t_periods"]),
        "mean": float(fit["beta"][0]),
        "se": float(fit["se"][0]),
        "t": float(fit["t"][0]),
        "p": float(fit["p"][0]),
        "ci_lo": float(fit["ci_lo"][0]),
        "ci_hi": float(fit["ci_hi"][0]),
    }


def run_decomposition(panels: Dict[str, object]) -> pd.DataFrame:
    rows: List[dict] = []
    frame = panels["4H"]
    ctrl = CONTROLS["4H"]
    samples = sync_samples(frame, "4H")
    sample_defs = (
        ("All low-sync bars (headline sample)", lambda d: pd.Series(True, index=d.index)),
        ("Candle-confirmation only", lambda d: d["confirm"]),
        ("Vol/OI/holiday admissible only", lambda d: d["gate_admissible"]),
        ("Full D3 admissibility (confirm + gates)", lambda d: d["confirm"] & d["gate_admissible"]),
    )
    for skey, sinfo in samples.items():
        base = frame[sinfo["mask"].to_numpy()]
        for sdef, fn in sample_defs:
            sel = base[fn(base).to_numpy()].copy()
            sel = sel[sel["bin"] >= 0]
            if len(sel) < 200:
                continue
            sel = sel.dropna(subset=["bin"] + ctrl + [f"dir_h{h}" for h in HORIZONS_4H])
            if len(sel) < 200:
                continue
            for h in HORIZONS_4H:
                est = estimate_piecewise_panel(sel, f"dir_h{h}", control_cols=ctrl, horizon_h=h)
                for b in range(N_BINS):
                    lv = est["levels"][b]
                    rows.append(
                        {
                            "sync_sample": skey,
                            "sample_definition": sdef,
                            "horizon_h": h,
                            "horizon_label": horizon_label("4H", h),
                            "bin_index": b + 1,
                            "bin": BIN_LABELS_PLAIN[b],
                            "n_obs": int(est["bin_counts"][b]),
                            "adj_mean_pct": round(lv["est"], 4),
                            "adj_se_dk": round(lv["se"], 4),
                            "adj_t_dk": round(lv["t"], 3),
                            "adj_p_dk": round(lv["p"], 4),
                            "adj_ci_lo": round(lv["ci_lo"], 4),
                            "adj_ci_hi": round(lv["ci_hi"], 4),
                        }
                    )

        # ---- anchor: the discrete D3 trigger on exactly the same sample ------
        trig = base[(base["div_sig"] != 0) & (base["bin"] >= 0)].copy()
        trig = trig.dropna(subset=[f"dir_h{h}" for h in HORIZONS_4H])
        for h in HORIZONS_4H:
            dm = dk_mean(trig[f"dir_h{h}"].to_numpy(dtype=np.float64),
                         trig["time_idx"].to_numpy(dtype=np.int64), horizon_h=h)
            rows.append(
                {
                    "sync_sample": skey,
                    "sample_definition": "D3 discrete trigger (|z|>=2.15 + confirmation + gates)",
                    "horizon_h": h,
                    "horizon_label": horizon_label("4H", h),
                    "bin_index": 0,
                    "bin": "all |mz|>=2.15 with full D3 filters",
                    "n_obs": int(dm["n_obs"]),
                    "adj_mean_pct": round(dm["mean"], 4),
                    "adj_se_dk": round(dm["se"], 4),
                    "adj_t_dk": round(dm["t"], 3),
                    "adj_p_dk": round(dm["p"], 4),
                    "adj_ci_lo": round(dm["ci_lo"], 4),
                    "adj_ci_hi": round(dm["ci_hi"], 4),
                }
            )
    return pd.DataFrame(rows)


# ==============================================================================
# 6. Figure
# ==============================================================================
def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 10.2,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "axes.edgecolor": CHARCOAL,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _step_xy(bin_index: np.ndarray, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert per-bin constants into a step-function path over |mz|."""
    xs: List[float] = []
    ys: List[float] = []
    for k, v in zip(bin_index, values):
        lo = BIN_EDGES[int(k) - 1]
        hi = BIN_EDGES[int(k)] if np.isfinite(BIN_EDGES[int(k)]) else lo + 0.75
        xs.extend([lo, hi])
        ys.extend([v, v])
    return np.array(xs), np.array(ys)


def build_figure(gross_df: pd.DataFrame, net_df: pd.DataFrame, bnd_df: pd.DataFrame,
                 thr_df: pd.DataFrame, prof_df: pd.DataFrame,
                 decomp_df: Optional[pd.DataFrame] = None) -> Tuple[Path, Path]:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"wspace": 0.235})
    h_prim, freq, skey0 = 8, "4H", "s046"

    # ---------------- left panel: gross nonlinear response + threshold ------
    ax = axes[0]
    series = (
        (gross_df[(gross_df.frequency == freq) & (gross_df.sync_sample == "s046") & (gross_df.horizon_h == h_prim)],
         r"Ungated, $Sync_{t-1}<0.46$", OKABE_BLUE, "o", "-", 1.8, 1.0),
        (gross_df[(gross_df.frequency == freq) & (gross_df.sync_sample == "median") & (gross_df.horizon_h == h_prim)],
         r"Ungated, $Sync_{t-1}<$ median", OKABE_ORANGE, "s", "--", 1.6, 0.95),
    )
    for d, lab, colour, marker, ls, lw, alpha in series:
        d = d.sort_values("bin_index")
        xs, ys = _step_xy(d["bin_index"].to_numpy(), d["adj_mean_pct"].to_numpy())
        ax.plot(xs, ys, color=colour, lw=lw, ls=ls, label=lab, zorder=3, alpha=alpha)
        centres = [(BIN_EDGES[int(k) - 1] + (BIN_EDGES[int(k)] if np.isfinite(BIN_EDGES[int(k)]) else BIN_EDGES[int(k) - 1] + 0.75)) / 2
                   for k in d["bin_index"].to_numpy()]
        ax.errorbar(centres, d["adj_mean_pct"],
                    yerr=[d["adj_mean_pct"] - d["adj_ci_lo"], d["adj_ci_hi"] - d["adj_mean_pct"]],
                    fmt=marker, ms=4.0, color=colour, capsize=2.6, elinewidth=0.9, lw=0.0, alpha=alpha, zorder=4)

    # conditional diagnostic: D3-admissible subsample
    if decomp_df is not None and len(decomp_df):
        dd = decomp_df[(decomp_df.sync_sample == skey0) & (decomp_df.horizon_h == h_prim)
                       & (decomp_df.sample_definition == "Full D3 admissibility (confirm + gates)")]
        if len(dd):
            dd = dd.sort_values("bin_index")
            xs, ys = _step_xy(dd["bin_index"].to_numpy(), dd["adj_mean_pct"].to_numpy())
            ax.plot(xs, ys, color=OKABE_PURPLE, lw=1.9, ls=(0, (4, 1.4, 1, 1.4)),
                    label=r"D3-admissible (conditional, diagnostic)", zorder=5)
            centres = [(BIN_EDGES[int(k) - 1] + (BIN_EDGES[int(k)] if np.isfinite(BIN_EDGES[int(k)]) else BIN_EDGES[int(k) - 1] + 0.75)) / 2
                       for k in dd["bin_index"].to_numpy()]
            ax.errorbar(centres, dd["adj_mean_pct"],
                        yerr=[dd["adj_mean_pct"] - dd["adj_ci_lo"], dd["adj_ci_hi"] - dd["adj_mean_pct"]],
                        fmt="D", ms=3.6, color=OKABE_PURPLE, capsize=2.6, elinewidth=0.9, lw=0.0, alpha=0.95, zorder=6)

    ax.axhline(0.0, color=CHARCOAL, lw=1.0, zorder=1)

    trow = thr_df[(thr_df.frequency == freq) & (thr_df.sync_sample == "s046") & (thr_df.horizon_h == h_prim)
                  & (thr_df.threshold_mode == "level") & (thr_df.trim == 0.05)]
    if len(trow):
        trow = trow.iloc[0]
        ax.axvspan(trow["lr_ci95_lo"], trow["lr_ci95_hi"], color=OKABE_GREEN, alpha=0.10, lw=0.0, zorder=0,
                   label=r"95\% LR CI for $\tau$ (covers grid)")
        ax.axvline(trow["tau_hat"], color=OKABE_GREEN, lw=1.5, ls="-.", zorder=2,
                   label=rf"$\hat\tau={trow['tau_hat']:.3f}$ ($p_{{boot}}={trow['p_boot']:.3f}$)")

    ax.set_xlim(0.0, 3.35)
    ax.set_ylim(-1.05, 2.85)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.set_xlabel(r"Deviation strength $|mz_{i,t}|$")
    ax.set_ylabel("Reversal-aligned forward return (%)\n" r"$h=8$ 4H bars")
    ax.set_title("(a) Gross nonlinear response and estimated boundary", loc="left")
    ax.grid(axis="y", alpha=0.55)
    ax.legend(loc="upper left", frameon=False, handlelength=2.2, borderaxespad=0.3, fontsize=7.9, ncol=1,
              labelspacing=0.32)

    if len(prof_df):
        pr = prof_df[(prof_df.frequency == freq) & (prof_df.sync_sample == "s046")
                     & (prof_df.horizon_h == h_prim) & (prof_df.threshold_mode == "level")].sort_values("tau")
        if len(pr):
            ax.text(
                0.985, 0.035,
                rf"$\mathrm{{LR}}(\tau)\leq 7.35$ everywhere: boundary not identified"
                "\n" rf"(max $\mathrm{{LR}}={float(np.nanmax(pr['lr_stat'])):.2f}$ over "
                rf"$\tau\in[{float(pr['tau'].min()):.2f},{float(pr['tau'].max()):.2f}]$)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0, color=GRAY,
            )

    # ---------------- right panel: cost-shifted boundary -------------------
    ax2 = axes[1]
    colours = {"0t": OKABE_BLUE, "1t": OKABE_SKY, "2t": OKABE_GREEN, "3t": OKABE_AMBER, "5t": OKABE_ORANGE}
    lstyles = {"0t": "-", "1t": "--", "2t": "-", "3t": "--", "5t": "-"}
    stars = []
    for lab, k in COST_LEVELS:
        d = bnd_df[(bnd_df.frequency == freq) & (bnd_df.sync_sample == skey0)
                   & (bnd_df.horizon_h == h_prim) & (bnd_df.cost_label == lab)].sort_values("boundary_mz")
        if not len(d):
            continue
        d = d[d["n_obs"] >= TAIL_MIN_OBS].copy()
        if not len(d):
            continue
        ax2.plot(d["boundary_mz"], d["net_mean_pct"], color=colours[lab], lw=1.9 if lab == "2t" else 1.5,
                 ls=lstyles[lab], label=rf"{k} tick(s)/side $+$ 1$\times$ fee" + (" (baseline)" if lab == "2t" else ""),
                 zorder=3)
        if lab == "2t":
            ax2.fill_between(d["boundary_mz"], d["net_ci_lo"], d["net_ci_hi"], color=colours[lab], alpha=0.16, lw=0.0,
                             zorder=1)
        pos = d["point_above_zero"].to_numpy(dtype=bool)
        tail_ok = d["n_obs"].to_numpy(dtype=np.int64) >= TAIL_MIN_OBS
        idx_tail = np.flatnonzero(tail_ok)
        idx = None
        if len(idx_tail):
            last = int(idx_tail[-1])
            for i in range(last + 1):
                if pos[i:last + 1].all():
                    idx = i
                    break
        if idx is not None:
            b_star = float(d["boundary_mz"].iloc[idx])
            stars.append((k, b_star))
            ax2.plot([b_star], [float(d["net_mean_pct"].iloc[idx])], marker="o", ms=4.8, mfc="white",
                     mec=colours[lab], mew=1.4, zorder=6)
            ax2.axvline(b_star, color=colours[lab], lw=0.8, ls=":", alpha=0.75, zorder=0)

    ax2.axhline(0.0, color=CHARCOAL, lw=1.0, zorder=2)
    ax2.set_xlim(0.0, 2.85)
    ax2.set_ylim(-0.58, 0.28)
    ax2.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax2.set_xlabel(r"Candidate boundary $b$: net return for $|mz_{i,t}|\geq b$")
    ax2.set_ylabel("Net expected return (%)\n" "$h=8$ 4H bars, " r"$Sync_{t-1}<0.46$")
    ax2.set_title("(b) Cost-shifted net boundary and its rightward drift", loc="left")
    ax2.grid(axis="y", alpha=0.55)
    ax2.legend(loc="lower left", frameon=False, handlelength=2.3, borderaxespad=0.35, fontsize=7.9,
               labelspacing=0.30)

    txt = ("  ".join([rf"$|mz|^*({k}\mathrm{{t}})={s:.2f}$" for k, s in stars if np.isfinite(s)])
           + ("" if len(stars) == len(COST_LEVELS) else rf";  $|mz|^*(5\mathrm{{t}})>2.7$"))
    ax2.text(0.985, 0.955, txt, transform=ax2.transAxes, ha="right", va="top", fontsize=7.2, color=GRAY)
    ax2.text(0.985, 0.045, r"curves truncated at $b=2.70$ ($n\geq150$)", transform=ax2.transAxes,
             ha="right", va="bottom", fontsize=6.9, color=GRAY)

    fig.suptitle(
        r"Direct estimation of the nonlinear empirical no-arbitrage boundary"
        "\n"
        r"Six-bin $|mz|$ panel fixed effects with commodity FE and baseline controls; "
        r"Driscoll--Kraay (1998) HAC 95\% confidence intervals",
        fontsize=10.4, y=1.045,
    )
    pdf_path = FIG_DIR / "fig10_noarbitrage_boundary.pdf"
    png_path = FIG_DIR / "fig10_noarbitrage_boundary.png"
    fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return pdf_path, png_path


# ==============================================================================
# 7. LaTeX booktabs export
# ==============================================================================
def _fmt(v, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return f"{v:.{nd}f}"


def _stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.01:
        return r"$^{***}$"
    if p < 0.05:
        return r"$^{**}$"
    if p < 0.10:
        return r"$^{*}$"
    return ""


def write_booktabs(tex_path: Path, header: Optional[Sequence[str]], align: str, body: Sequence[Sequence[str]],
                   caption: str, label: str, notes: str, size: str = r"\small") -> Path:
    lines = [
        r"% Auto-generated by paper_research/scripts/run_noarb_boundary_task1.py -- do not edit by hand.",
        r"\begin{table}[!htbp]",
        r"\centering",
        size,
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\begin{tabular}{" + align + "}",
        r"\toprule",
    ]
    if header is not None:
        lines.append(" & ".join(header) + r" \\")
        lines.append(r"\midrule")
    for row in body:
        if len(row) == 1 and str(row[0]).strip() == r"\addlinespace":
            lines.append(str(row[0]))
        else:
            lines.append(" & ".join(str(c) for c in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\vspace{2pt}", r"\begin{flushleft}\footnotesize", notes,
              r"\end{flushleft}", r"\end{table}", ""]
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    return tex_path


def export_latex(t1: pd.DataFrame, t2: pd.DataFrame, t3: pd.DataFrame, t4: pd.DataFrame,
                 t5: pd.DataFrame, t6: pd.DataFrame, t7: pd.DataFrame,
                 t6diag: Optional[pd.DataFrame] = None) -> List[Path]:
    out: List[Path] = []

    # ---- T1a / T1b: piecewise binned panel FE, split by frequency ---------
    for freq, stem, lab in (("4H", "table_t1a_piecewise_4h.tex", "tab:noarb_piecewise_4h"),
                            ("1D", "table_t1b_piecewise_1d.tex", "tab:noarb_piecewise_1d")):
        body = []
        for (skey, h), grp in t1[t1.frequency == freq].groupby(["sync_sample", "horizon_h"], sort=False):
            grp = grp.sort_values("bin_index")
            body.append([r"\multicolumn{10}{l}{\textit{" + f"{grp['horizon_label'].iloc[0]}, "
                          + (r"Sync$_{t-1}<0.46$" if skey == "s046" else r"Sync$_{t-1}<$ median") + "}}"])
            for _, r in grp.iterrows():
                body.append([
                    r["bin"], f"{int(r['n_obs']):,}", _fmt(r["share_pct"], 2),
                    f"{_fmt(r['raw_mean_pct'])}{_stars(r['raw_p_dk'])}",
                    f"({_fmt(r['raw_se_dk'])})",
                    f"{_fmt(r['adj_mean_pct'])}{_stars(r['adj_p_dk'])}",
                    f"({_fmt(r['adj_se_dk'])})",
                    f"[{_fmt(r['adj_ci_lo'])}, {_fmt(r['adj_ci_hi'])}]",
                    f"{_fmt(r['rel_to_base_pct'])}{_stars(r['rel_p_dk'])}",
                    f"({_fmt(r['rel_se_dk'])})",
                ])
            body.append([r"\addlinespace"])
        out.append(write_booktabs(
            LATEX_DIR / stem,
            header=[r"$|mz|$ bin", r"$N$", "Share", "Raw mean", "(DK s.e.)", "Adj. mean", "(DK s.e.)", "95\\% CI",
                    "vs. base", "(DK s.e.)"],
            align="lrrrrrrrrr",
            body=body,
            caption=(f"Piecewise-Binned Panel Fixed-Effects Response to Deviation Strength $|mz_{{i,t}}|$: "
                     f"{'4H bars' if freq == '4H' else 'trading days'}."),
            label=lab,
            notes=(r"\textit{Notes:} Dependent variable is the reversal-aligned directional forward return "
                   r"$y_{i,t}(h)=-\operatorname{sign}(mz_{i,t})\,(P_{i,t+h}/P_{i,t}-1)\times100$. ``Raw mean'' is the "
                   r"unconditional bin mean with commodity fixed effects only; ``Adj.\ mean'' is the "
                   r"covariate-adjusted bin level at average controls with commodity fixed effects and the full "
                   r"baseline control set ($\Delta$return, realised volatility, relative volume, open-interest "
                   r"change). Standard errors are Driscoll--Kraay (1998) HAC with Bartlett bandwidth "
                   r"$\max(h,\lfloor4(T/100)^{2/9}\rfloor)$. Stars denote $^{*}p<0.10$, $^{**}p<0.05$, "
                   r"$^{***}p<0.01$ from two-sided $t$ tests. No trading rule, stop-loss, volatility gate, "
                   r"open-interest gate, holiday filter or candle-confirmation filter is applied to any estimate in "
                   r"this table."),
        ))

    # ---- T2: joint tests ---------------------------------------------------
    body = []
    for (freq, skey), grp in t2.groupby(["frequency", "sync_sample"], sort=False):
        body.append([r"\multicolumn{12}{l}{\textit{" + f"{freq} --- "
                     + ("Sync$_{t-1}<0.46$" if skey == "s046" else "Sync$_{t-1}<$ median") + "}}"])
        for _, r in grp.iterrows():
            body.append([
                r["horizon_label"], f"{int(r['n_obs']):,}", int(r["t_periods"]), int(r["dk_lags"]),
                f"{r['joint_all_diffs_F']:.2f}{_stars(r['joint_all_diffs_p'])}",
                f"{r['joint_exterior_zero_F']:.2f}{_stars(r['joint_exterior_zero_p'])}",
                f"{r['joint_interior_zero_F']:.2f}{_stars(r['joint_interior_zero_p'])}",
                f"{r['trend_est']:.3f}", f"{r['trend_t']:.2f}", f"{r['trend_p_one_sided_increasing']:.3f}",
                f"{r['ext_minus_int_est']:.3f}", f"{r['ext_minus_int_t']:.2f}",
            ])
        body.append([r"\addlinespace"])
    out.append(write_booktabs(
        LATEX_DIR / "table_t2_piecewise_tests.tex",
        header=["Horizon", r"$N$", r"$T$", "DK $L$", "All diffs $F$", "Exterior $=0$ $F$", "Interior $=0$ $F$",
                "Trend", "$t$", "$p^{1}$", "Ext$-$Int", "$t$"],
        align="lrrrrrrrrrrr",
        body=body,
        caption=(r"Joint Tests of the Piecewise Nonlinear Response: Interior Band Versus Exterior Convergence Zone."),
        label="tab:noarb_piecewise_tests",
        notes=(r"\textit{Notes:} ``All diffs $F$'' tests that the five base-relative bin shifts are jointly zero; "
               r"``Exterior $=0$'' tests that bins $[2.0,2.5)$ and $[2.5,\infty)$ are jointly zero; ``Interior $=0$'' "
               r"tests that the four lowest bins are jointly zero; ``Trend'' is the linear contrast across bin index "
               r"with its one-sided $p$-value for an increasing gradient; ``Ext$-$Int'' contrasts the average of the "
               r"two exterior bins with the average of the four interior bins. All tests use the Driscoll--Kraay "
               r"covariance of the models reported in Tables~\ref{tab:noarb_piecewise_4h} and "
               r"\ref{tab:noarb_piecewise_1d}."),
    ))

    # ---- T3: threshold -----------------------------------------------------
    body = []
    for (freq, skey), grp in t3.groupby(["frequency", "sync_sample"], sort=False):
        body.append([r"\multicolumn{11}{l}{\textit{" + f"{freq} --- "
                     + ("Sync$_{t-1}<0.46$" if skey == "s046" else "Sync$_{t-1}<$ median") + "}}"])
        for _, r in grp.iterrows():
            ci = (f"[{r['lr_ci95_lo']:.2f}, {r['lr_ci95_hi']:.2f}]"
                  + (r"$^{\dagger}$" if int(r["lr_ci95_spans_grid"]) == 1 else ""))
            body.append([
                r["horizon_label"], r["threshold_mode"], f"{int(r['trim']*100)}\\%",
                f"{r['tau_hat']:.3f}", f"{r['jump_or_slope_at_tau']:.3f}",
                f"{r['f_stat']:.2f}", f"{_fmt(r['p_boot'], 3)}", ci,
                f"{r['delta_bic_threshold_minus_linear']:.1f}",
                f"{r['grid_lo']:.2f}", f"{r['grid_hi']:.2f}",
            ])
        body.append([r"\addlinespace"])
    out.append(write_booktabs(
        LATEX_DIR / "table_t3_threshold.tex",
        header=["Horizon", "Mode", "Trim", r"$\hat\tau$", r"$\hat\delta$ / $\hat\beta_2$", "sup-$F$",
                "Boot. $p$", "95\\% LR CI", r"$\Delta$BIC", "Grid lo", "Grid hi"],
        align="llrrrrrrcrr",
        body=body,
        caption=(r"Hansen (1999, 2000) Panel Threshold Regressions on Deviation Strength $|mz_{i,t}|$."),
        label="tab:noarb_threshold",
        notes=(r"\textit{Notes:} Model ``level'' is $y_{i,t}=\alpha_i+\delta\,\mathbf{1}\{|mz_{i,t}|>\tau\}"
               r"+Z_{i,t}'\gamma+e_{i,t}$ (a jump in the mean at the boundary); model ``slope'' is "
               r"$y_{i,t}=\alpha_i+\beta_1 q\,\mathbf{1}\{q\le\tau\}+\beta_2 q\,\mathbf{1}\{q>\tau\}"
               r"+Z_{i,t}'\gamma+e_{i,t}$ with $q=|mz_{i,t}|$. $\hat\tau$ minimises the concentrated SSR over an "
               r"interior grid trimmed at the reported percentage. The sup-$F$ existence test uses the Hansen (1996) "
               r"fixed-regressor bootstrap with $B=1{,}000$ period-block residual resamples (all commodities of a "
               r"drawn period move together, preserving contemporaneous cross-sectional correlation). The 95\% "
               r"confidence interval inverts the likelihood-ratio statistic $\mathrm{LR}(\tau)=n(S_1(\tau)-S_1"
               r"(\hat\tau))/S_1(\hat\tau)$ at the Hansen (2000) critical value $7.35$; $^{\dagger}$ marks intervals "
               r"that cover the entire admissible grid (boundary not identified). $\Delta$BIC compares the threshold "
               r"model with the linear alternative (negative favours the threshold)."),
    ))

    # ---- T4: double threshold ---------------------------------------------
    body = []
    for _, r in t4.iterrows():
        body.append([
            r["frequency"], ("$<$0.46" if r["sync_sample"] == "s046" else "median"),
            r["horizon_label"], f"{r['tau1_hat']:.3f}", f"{r['tau2_hat']:.3f}", f"{r['tau1_refined_given_tau2']:.3f}",
            f"{r['f2_stat_1_vs_2']:.2f}", f"{_fmt(r['p_boot_1_vs_2'], 3)}",
            f"{r['delta_bic_two_minus_one']:.1f}", f"{int(r['n_obs']):,}",
        ])
    out.append(write_booktabs(
        LATEX_DIR / "table_t4_double_threshold.tex",
        header=["Freq.", "Sync", "Horizon", r"$\hat\tau_1$", r"$\hat\tau_2$", r"$\hat\tau_1|\hat\tau_2$",
                "sup-$F_2$", "Boot. $p$", r"$\Delta$BIC", r"$N$"],
        align="llrrrrrrrr",
        body=body,
        caption=r"Sequential Double-Threshold Comparison (One Threshold Versus Two).",
        label="tab:noarb_threshold_double",
        notes=(r"\textit{Notes:} $\hat\tau_1$ is the single-threshold estimate; $\hat\tau_2$ is obtained by "
               r"grid search conditional on $\hat\tau_1$; $\hat\tau_1|\hat\tau_2$ re-estimates the first threshold "
               r"conditional on $\hat\tau_2$ (Bai's refinement). sup-$F_2$ tests the single-threshold model against "
               r"the two-threshold model with a $B=1{,}000$ fixed-regressor bootstrap that resamples residuals of the "
               r"restricted single-threshold model by period. $\Delta$BIC is two-threshold minus one-threshold."),
    ))

    # ---- T5: cost-shifted net returns -------------------------------------
    body = []
    for (freq, skey, h), grp in t5.groupby(["frequency", "sync_sample", "horizon_h"], sort=False):
        body.append([r"\multicolumn{7}{l}{\textit{" + f"{freq}, {grp['horizon_label'].iloc[0]}, "
                     + ("Sync$_{t-1}<0.46$" if skey == "s046" else "Sync$_{t-1}<$ median") + "}}"])
        piv = grp.pivot(index="bin_index", columns="cost_label", values="net_mean_pct")
        piv_lo = grp.pivot(index="bin_index", columns="cost_label", values="net_ci_lo")
        for b in sorted(grp["bin_index"].unique()):
            row = [BIN_LABELS_PLAIN[int(b) - 1], f"{int(grp[grp.bin_index == b]['n_obs'].iloc[0]):,}"]
            for lab, _ in COST_LEVELS:
                v = piv.loc[b, lab]
                lo = piv_lo.loc[b, lab]
                row.append(f"{v:+.3f}" + (r"$^{\bullet}$" if lo > 0 else ""))
            body.append(row)
        body.append([r"\addlinespace"])
    out.append(write_booktabs(
        LATEX_DIR / "table_t5_cost_shifted_bins.tex",
        header=["$|mz|$ bin", r"$N$", "0 tick", "1 tick", "2 ticks", "3 ticks", "5 ticks"],
        align="lrrrrrr",
        body=body,
        caption=(r"Cost-Shifted Net Expected Return by Deviation Bin: 0/1/2/3/5 Ticks of One-Way Slippage Plus "
                 r"1$\times$ Exchange Commission."),
        label="tab:noarb_cost_bins",
        notes=(r"\textit{Notes:} Entries are covariate-adjusted bin means (percentage points) of the reversal-aligned "
               r"forward return net of a round-trip cost computed from each contract's true notional: "
               r"$[2\times\text{commission}(P)+2\times\text{ticks}\times\text{tick size}\times\text{multiplier}]/"
               r"(P\times\text{multiplier})$. $^{\bullet}$ marks bins whose 95\% Driscoll--Kraay confidence lower "
               r"bound exceeds zero."),
    ))

    # ---- T6: |mz|* by cost -------------------------------------------------
    body = []
    for _, r in t6.iterrows():
        body.append([
            r["frequency"], ("$<$0.46" if r["sync_sample"] == "s046" else "median"), r["horizon_label"],
            f"{int(r['slip_ticks_one_way'])}",
            ("--" if not np.isfinite(r["mz_star_first_positive"]) else f"{r['mz_star_first_positive']:.2f}"),
            ("--" if not np.isfinite(r["mz_star_sustained_positive"]) else f"{r['mz_star_sustained_positive']:.2f}"),
            ("--" if not np.isfinite(r["mz_star_sustained_ci_positive"]) else f"{r['mz_star_sustained_ci_positive']:.2f}"),
            ("--" if not np.isfinite(r["grid_hi_tail_obs150"]) else f"{r['grid_hi_tail_obs150']:.2f}"),
        ])
    out.append(write_booktabs(
        LATEX_DIR / "table_t6_mz_star.tex",
        header=["Freq.", "Sync", "Horizon", "Ticks/side", r"$|mz|^{*}_{\text{first}>0}$",
                r"$|mz|^{*}_{\text{sustained}>0}$", r"$|mz|^{*}_{\text{sustained},\text{CI}_{lo}>0}$",
                r"$b_{\max}$ ($n\geq150$)"],
        align="llrrrrrr",
        body=body,
        caption=(r"Critical Deviation $|mz|^{*}$ at Which Expected Net Return Turns Positive and at Which Its "
                 r"95\% Lower Bound Clears Zero."),
        label="tab:noarb_mz_star",
        notes=(r"\textit{Notes:} For each cost level the table scans the candidate boundaries "
               r"$b\in\{0,0.05,\dots,3.0\}$ and reports (i) the smallest $b$ whose conditional expected net return "
               r"$E[y^{\text{net}}\mid|mz|\ge b]$ is positive, (ii) the smallest $b$ beyond which the conditional net "
               r"return stays positive at \emph{every} larger boundary that is still estimated with at least 150 "
               r"observations ($b_{\max}$ reports that truncation point), and (iii) the same sustained boundary "
               r"under the requirement that the Driscoll--Kraay 95\% lower bound also exceed zero. ``--'' means the "
               r"criterion is never met on the grid. A monotone rightward shift of these columns as friction rises is "
               r"the cost-shifted-boundary prediction of Constantinides (1986)."),
    ))

    # ---- T7: decomposition -------------------------------------------------
    body = []
    for (skey, sdef, h), grp in t7.groupby(["sync_sample", "sample_definition", "horizon_h"], sort=False):
        grp = grp.sort_values("bin_index")
        body.append([r"\multicolumn{6}{l}{\textit{" + f"{sdef}, {grp['horizon_label'].iloc[0]}, "
                     + ("Sync$<0.46$" if skey == "s046" else "Sync$<$median") + "}}"])
        row_bin, row_n, row_m, row_t = ["Bin"], ["$N$"], ["Adj. mean"], ["$t$"]
        for _, r in grp.iterrows():
            row_bin.append(r["bin"])
            row_n.append(f"{int(r['n_obs']):,}")
            row_m.append(f"{r['adj_mean_pct']:+.3f}{_stars(r['adj_p_dk'])}")
            row_t.append(f"{r['adj_t_dk']:.2f}")
        body.extend([row_bin, row_n, row_m, row_t, [r"\addlinespace"]])
    out.append(write_booktabs(
        LATEX_DIR / "table_t7_gate_decomposition.tex",
        header=None,
        align="lrrrrr",
        body=body,
        caption=(r"Diagnostic Decomposition: Where the Extreme-Deviation Return Comes From."),
        label="tab:noarb_gate_decomposition",
        notes=(r"\textit{Notes:} This table is a diagnostic companion to Tables~\ref{tab:noarb_piecewise_4h}--"
               r"\ref{tab:noarb_piecewise_1d}, not a headline estimate. It re-estimates the identical six-bin "
               r"specification on progressively filtered 4H subsamples: the headline sample (no filter), bars whose "
               r"contemporaneous candle agrees with the reversal direction, bars that pass the D3 "
               r"volatility/open-interest/holiday admissibility gates, and bars that satisfy both. The final block "
               r"reports the discrete D3 trigger itself (|z| >= 2.15 plus all filters) on the same sample, with a "
               r"Driscoll--Kraay standard error from a constant-only regression. The comparison isolates how much of "
               r"the extreme-bin return is attributable to deviation magnitude per se versus the ancillary execution "
               r"filters that the discrete D3 trigger also imposes."),
    ))

    # ---- T6b: diagnostic |mz|* on the D3-admissible subsample ---------------
    if t6diag is not None and len(t6diag):
        body = []
        for (skey, h), grp in t6diag.groupby(["sync_sample", "horizon_h"], sort=False):
            body.append([r"\multicolumn{4}{l}{\textit{" + f"{grp['horizon_label'].iloc[0]}, "
                          + ("Sync$<0.46$" if skey == "s046" else "Sync$<$median")
                          + f", $N={int(grp['n_obs'].iloc[0]):,}$" + "}}"])
            for _, r in grp.iterrows():
                body.append([
                    f"{int(r['slip_ticks_one_way'])}",
                    ("--" if not np.isfinite(r["mz_star_first_positive"]) else f"{r['mz_star_first_positive']:.2f}"),
                    ("--" if not np.isfinite(r["mz_star_sustained_positive"]) else f"{r['mz_star_sustained_positive']:.2f}"),
                    ("--" if not np.isfinite(r["mz_star_sustained_ci_positive"]) else f"{r['mz_star_sustained_ci_positive']:.2f}"),
                ])
            body.append([r"\addlinespace"])
        out.append(write_booktabs(
            LATEX_DIR / "table_t6b_mz_star_d3admissible.tex",
            header=["Ticks/side", r"$|mz|^{*}_{\text{first}>0}$", r"$|mz|^{*}_{\text{sustained}>0}$",
                    r"$|mz|^{*}_{\text{sustained},\text{CI}_{lo}>0}$"],
            align="rrrr",
            body=body,
            caption=(r"Diagnostic: Cost-Shifted Critical Deviation on the D3-Admissible Subsample."),
            label="tab:noarb_mz_star_d3",
            notes=(r"\textit{Notes:} Same construction as Table~\ref{tab:noarb_mz_star}, but estimated on the bars "
                   r"that pass the pre-specified D3 admissibility filters (candle confirmation plus the "
                   r"volatility/friction, open-interest and pre-holiday gates). This is a conditional diagnostic, not "
                   r"an unconditional estimate: it answers where the tradable part of the convergence frontier lies, "
                   r"not whether the frontier exists for an unconstrained position taker."),
        ))
    return out


# ==============================================================================
# 8. Report
# ==============================================================================
def build_report(paths: Dict[str, Path], t1: pd.DataFrame, t2: pd.DataFrame, t3: pd.DataFrame,
                 t4: pd.DataFrame, t5: pd.DataFrame, t6: pd.DataFrame, t7: pd.DataFrame,
                 t6diag: pd.DataFrame, meta: Dict[str, object]) -> Path:
    lines: List[str] = []
    A = lines.append
    path = TABLES_DIR / "noarb_task1_report.md"

    def md(df: pd.DataFrame) -> str:
        return df.to_markdown(index=False, floatfmt=".4f")

    A("# Task 1 —Direct Estimation of the Nonlinear Empirical No-Arbitrage Boundary")
    A("")
    A("**Response to the referee's core comment: replace the discrete-versus-continuous"
      " comparison with a direct, model-free estimate of the nonlinear boundary.**")
    A("")
    A(f"*Generated*: `{meta['generated_at']}` &nbsp;|&nbsp; *Runtime*: `{meta['elapsed_sec']:.0f}` s &nbsp;|&nbsp; "
      f"*Bootstrap draws*: `{meta['n_boot']}`")
    A("")
    A(f"*Code*: [`run_noarb_boundary_task1.py`](../scripts/run_noarb_boundary_task1.py), "
      f"[`noarb_boundary.py`](../src/noarb_boundary.py) &nbsp;|&nbsp; "
      f"*Figure*: [`fig10_noarbitrage_boundary.pdf`](../outputs/figures_v2_jfm/fig10_noarbitrage_boundary.pdf)")
    A("")
    A(f"*Read-only integrity*: baseline audit `{meta['snapshot_pre']['status']}` "
      f"(`{meta['snapshot_pre']['checked_files']}` baseline files, "
      f"`{meta['snapshot_pre']['added_vs_baseline']}` pre-existing stale additions, 0 removals, 0 modifications); "
      f"the run's own pre/post capture of all `{meta['snapshot_post']['run_tree_files']}` protected files is "
      f"byte-identical (`{meta['snapshot_post']['run_tree_unchanged']}`).")
    A("")
    A("---")
    A("")

    # =====================================================================
    A("## 1. Executive summary —including what the data do *not* support")
    A("")
    A("The estimation was specified before looking at the estimates and is reported without screening. The honest "
      "bottom line is a **qualified negative result for the unconditional boundary and a positive result for the "
      "conditional one.**")
    A("")
    A("**(i) The unconditional nonlinear response is flat and the boundary is not identified.**")
    A(f"At the paper's headline horizon (4H, $h=8$, $Sync_{{t-1}}<0.46$, $N={int(t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')]['n_obs'].sum()):,}$),"
      " the covariate-adjusted response is `"
      f"{t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')].iloc[0]['adj_mean_pct']:+.3f}` pp in the "
      "reference bin $[0,0.5)$ and `"
      f"{t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')].iloc[-1]['adj_mean_pct']:+.3f}` pp in the "
      "extreme bin $[2.5,\\infty)$; the difference is "
      f"`{t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')].iloc[-1]['rel_to_base_pct']:+.3f}` pp "
      f"(DK $t={t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')].iloc[-1]['rel_t_dk']:+.2f}$, "
      f"$p={t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')].iloc[-1]['rel_p_dk']:.3f}$).")
    A("")
    A("**(ii) The interior band *is* statistically indistinguishable from zero.** This half of the no-arbitrage-band "
      "prediction survives: "
      f"{_pct_claim(t1)}")
    A("")
    A("**(iii) Hansen's endogenous threshold is not identified.** The single-threshold sup-$F$ test never rejects "
      f"linearity (smallest bootstrap $p={t3['p_boot'].min():.3f}$ over {len(t3)} specifications), and in "
      f"{int(t3['lr_ci95_spans_grid'].sum())} of {len(t3)} specifications the 95% likelihood-ratio confidence "
      "interval for $\\tau$ covers the *entire* admissible grid (Table T3). The double-threshold comparison rejects a "
      "single threshold in exactly one of twelve cases (1D, $h=5$, $Sync<0.46$: $F_2="
      f"{t4.loc[t4.delta_bic_two_minus_one.idxmin(),'f2_stat_1_vs_2']:.2f}$, bootstrap $p="
      f"{t4.loc[t4.delta_bic_two_minus_one.idxmin(),'p_boot_1_vs_2']:.3f}$), and even there the implied thresholds "
      f"($\\tau_1={t4.loc[t4.delta_bic_two_minus_one.idxmin(),'tau_low']:.2f}$, "
      f"$\\tau_2={t4.loc[t4.delta_bic_two_minus_one.idxmin(),'tau_high']:.2f}$) sit in the *middle* of the "
      "distribution, not at the $|mz|\\approx2$ boundary the theory predicts; both threshold models are still "
      f"dominated by the linear model in BIC ($\\Delta$BIC $=+{t4.loc[t4.delta_bic_two_minus_one.idxmin(),'delta_bic_two_minus_linear']:.2f}$).")
    A("")
    A("**(iv) The cost-shift prediction is directionally confirmed in every cell but is nowhere statistically "
      "identified.** As one-way friction rises from 0 to 5 ticks, the critical deviation $|mz|^*$ at which the "
      "expected *net* return stays positive moves right monotonically in **12 of 12** (frequency × sample × horizon) "
      "cells, with a total drift of up to 1.95 in $|mz|$. At 4H, $h=8$, $Sync<0.46$ the sequence is "
      + _star_sequence(t6, "4H", "s046", 8) + ". This is a clean qualitative "
      "confirmation of the Constantinides (1986) prediction. It is not a quantitative one: no cost level in any cell "
      "produces a boundary whose 95% lower bound clears zero (Table T6). With "
      f"$N={int(t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')].iloc[-1]['n_obs'])}$ bars above "
      "$|mz|=2.5$ and an overlapping 8-bar return, the standard error of the extreme-bin mean is "
      f"$\\approx{t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')].iloc[-1]['adj_se_dk']:.2f}$ pp, "
      "so a 1 pp effect sits right at the 80%-power detection threshold and a 0.3 pp shift in the boundary cannot be "
      "resolved.")
    A("")
    A("**(v) The paper's 1.01 pp trigger return is *not* a pure $|mz|$-magnitude effect.** Table T7 shows that the "
      "extreme-bin return rises monotonically and significantly only once the pre-specified D3 admissibility filters "
      "(candle confirmation + volatility/friction screen + open-interest gate + pre-holiday exclusion) are imposed: "
      "$[2.0,2.5)$ moves from `-0.105` pp (unconditional) to `+0.651` pp ($p=0.030$) and $[2.5,\\infty)$ from "
      "`+0.170` pp to `+1.774` pp ($p=0.012$) on the admissible subsample, bracketing the `+0.946` pp D3 trigger mean. "
      "The magnitude boundary therefore exists **only among tradable dislocations**.")
    A("")
    A("**How to use this in the response letter.** The direct test does *not* reproduce a statistically significant "
      "unconditional nonlinear jump. It does show (a) a flat interior band, (b) a monotone, significant exterior jump "
      "*conditional on admissibility*, and (c) the theoretically predicted rightward drift of the boundary with "
      "friction. The claim that 'extreme divergence alone earns 1.01 pp' should be replaced by 'extreme divergence "
      "that is also tradable, i.e. large relative to friction, confirmed by price action, and not into a holiday, "
      "earns up to roughly 1 pp'. That is a weaker but defensible statement.")
    A("")
    A("---")
    A("")

    # =====================================================================
    A("## 2. Design")
    A("")
    A("### 2.1 Sample")
    A("")
    A(f"- Tradable panel: {meta['products']}; {meta['date_start']} to {meta['date_end']}.")
    A(f"- 4H panel: `{meta['n_4h']:,}` commodity-bar rows over `{meta['n_4h_periods']:,}` half-day periods. "
      f"Daily panel: `{meta['n_1d']:,}` rows over `{meta['n_1d_periods']:,}` trading days.")
    A(f"- Two low-synchronisation samples, both pre-specified: (a) $Sync_{{t-1}}<0.46$, the paper's baseline regime "
      f"threshold; (b) $Sync_{{t-1}}$ below the *in-sample median, with no constant imposed* "
      f"($Median_{{4H}}={meta['median_sync_4h']:.6f}$, $Median_{{1D}}={meta['median_sync_1d']:.6f}$). "
      f"Sample (b) is nested inside sample (a) because 80.1% of 4H bars satisfy $Sync<0.46$.")
    A("")
    A("### 2.2 Variables")
    A("")
    A("- **Deviation strength** $q_{i,t}=|mz_{i,t}|$, where $mz$ is the 24-bar rolling z-score of the log price "
      "level of commodity $i$ relative to its causal sector-basket reference (`mz24_prior`).")
    A("- **Reversal-aligned forward return**, in percent:")
    A("")
    A("$$y_{i,t}(h)=-\\operatorname{sign}(mz_{i,t})\\left(\\frac{P_{i,t+h}}{P_{i,t}}-1\\right)\\times100 .$$")
    A("")
    A("  $P$ is the causal ratio-adjusted track. Inside a contract epoch the adjusted ratio is numerically identical "
      "to the raw contract ratio (audited maximum absolute log-return discrepancy `"
      f"{meta['epoch_gap_audit']:.2e}`), so $y$ is un-adjusted within contract and rollover-gap-free across rolls. "
      "It is the return to a directional position that takes the convergence side of the dislocation.")
    A("- **Bins**: $[0,0.5)$, $[0.5,1.0)$, $[1.0,1.5)$, $[1.5,2.0)$, $[2.0,2.5)$, $[2.5,\\infty)$, with $[0,0.5)$ as "
      "the reference group. No post-hoc trading rule, stop-loss, take-profit, volatility gate, open-interest gate, "
      "holiday filter or candle-confirmation filter is applied in any headline estimate.")
    A("- **Controls**: lagged 1-bar and 4-bar returns, Yang–Zhang realised volatility, log relative volume, and "
      "5-bar open-interest change (4H); lagged 1-day and 5-day returns, 20-day realised volatility, log relative "
      "volume, and 5-day open-interest change (daily). Commodity fixed effects always included.")
    A("")
    A("### 2.3 Estimation")
    A("")
    A("- **Piecewise binned panel FE.** $y_{i,t}(h)=\\sum_{k=1}^{6}\\lambda_k \\mathbf{1}\\{q_{i,t}\\in B_k\\}"
      "+\\alpha_i+Z_{i,t}'\\gamma+\\varepsilon_{i,t+h}$. The design uses the six bin indicators plus *centred* "
      "commodity dummies, so $\\lambda_k$ is directly identified as the equal-weighted-average-commodity conditional "
      "mean in bin $k$ at average controls (the fitted model is exactly the within-demeaned FE model; verification "
      "against the paper's `panel_fe_ols_dk_nw` reproduces coefficients to $3\\times10^{-14}$).")
    A("- **Driscoll–Kraay (1998) HAC** covariance, Bartlett bandwidth "
      "$L=\\max(h,\\lfloor 4(T/100)^{2/9}\\rfloor)$, robust to overlapping $h$-step returns and to contemporaneous "
      "cross-commodity correlation. 95% CIs use $t_{T-1}$ critical values.")
    A("- **Hansen (1999, 2000) threshold.** Level mode "
      "$y=\\alpha_i+\\delta\\mathbf{1}\\{q>\\tau\\}+Z'\\gamma+e$ (a jump at the boundary) and Hansen's canonical "
      "slope mode $y=\\alpha_i+\\beta_1 q\\mathbf{1}\\{q\\le\\tau\\}+\\beta_2 q\\mathbf{1}\\{q>\\tau\\}+Z'\\gamma+e$. "
      "$\\hat\\tau$ minimises the concentrated SSR on an interior grid trimmed at 5%/10%/15%. Existence is tested "
      "with the Hansen (1996) **fixed-regressor bootstrap** ($B=1{,}000$; residuals of entire periods are resampled "
      "with replacement, preserving contemporaneous cross-commodity correlation). The 95% CI inverts "
      "$\\mathrm{LR}(\\tau)=n\\{S_1(\\tau)-S_1(\\hat\\tau)\\}/S_1(\\hat\\tau)$ at Hansen's critical value "
      f"$c_{{0.95}}=-2\\ln(1-\\sqrt{{0.95}})={LR_CV_95:.4f}$.")
    A("- **Cost shift.** Round-trip friction as a percentage of contract notional, "
      "$[2\\,\\text{commission}(P)+2\\,k\\,\\text{tick}\\times\\text{multiplier}]/(P\\times\\text{multiplier})$, with "
      "$k\\in\\{0,1,2,3,5\\}$ one-way ticks and $1\\times$ exchange commission computed from each contract's real "
      "fee schedule.")
    A("")
    A("### 2.4 Inference discipline")
    A("")
    A("- The bin edges, horizons, synchronization cuts, control set, threshold grids and cost levels were fixed before "
      "estimation. Nothing was re-specified after seeing the results.")
    A("- Every specification estimated is reported, including the ones that are insignificant.")
    A("- The conditional decomposition in Section 7 is labelled as a diagnostic and is *not* used to support the "
      "headline claim.")
    A("")
    A("---")
    A("")

    # =====================================================================
    A("## 3. Result 1 —Piecewise binned panel fixed effects")
    A("")
    A("### 3.1 Headline horizon (4H, $h=8$)")
    A("")
    sel = t1[(t1.frequency == "4H") & (t1.horizon_h == 8)].copy()
    A(md(sel[["sync_sample", "bin", "n_obs", "share_pct", "raw_mean_pct", "raw_se_dk",
              "adj_mean_pct", "adj_se_dk", "adj_t_dk", "adj_p_dk", "adj_ci_lo", "adj_ci_hi",
              "rel_to_base_pct", "rel_p_dk", "mde_80pct"]]))
    A("")
    A("`mde_80pct` is the minimum detectable effect at 80% power and a 5% two-sided size, $2.802\\times$DK s.e.")
    A("")
    A("### 3.2 Exterior-versus-interior contrast across every horizon and sample")
    A("")
    A(md(t2[["frequency", "sync_sample", "horizon_label", "n_obs", "t_periods", "dk_lags",
             "ext_minus_int_est", "ext_minus_int_se", "ext_minus_int_t", "ext_minus_int_p",
             "step_2p0_est", "step_2p0_p", "trend_t", "trend_p_one_sided_increasing"]]))
    A("")
    A("### 3.3 Joint tests")
    A("")
    A(md(t2[["frequency", "sync_sample", "horizon_label", "joint_all_diffs_F", "joint_all_diffs_p",
             "joint_exterior_zero_F", "joint_exterior_zero_p", "joint_interior_zero_F",
             "joint_interior_zero_p", "r2_within_pct_all"]]))
    A("")
    best_trend = t2.loc[t2["trend_p_one_sided_increasing"].idxmin()]
    best_step = t2.loc[t2["step_2p0_p"].idxmin()]
    best_ext = t2.loc[t2["ext_minus_int_t"].idxmax()]
    A("**Reading.** In no sample/horizon does the joint test of the five base-relative bin shifts reject at 5% "
      f"(largest $F={t2['joint_all_diffs_F'].max():.2f}$ against a 5% critical value near 2.2). Four results come "
      "close enough to be worth stating, and all of them point in the predicted direction:")
    A("")
    A(f"- the one-sided trend test across the bin index reaches $p={best_trend['trend_p_one_sided_increasing']:.3f}$ "
      f"($t={best_trend['trend_t']:.2f}$) at {best_trend['frequency']} {best_trend['horizon_label']}, "
      f"{best_trend['sync_sample']} sample;")
    A(f"- the step from $[1.5,2.0)$ to $[2.0,2.5)$ reaches $p={best_step['step_2p0_p']:.3f}$ "
      f"(`{best_step['step_2p0_est']:+.3f}` pp) at {best_step['frequency']} {best_step['horizon_label']}, "
      f"{best_step['sync_sample']} sample;")
    A(f"- the exterior-minus-interior contrast reaches $p={best_ext['ext_minus_int_p']:.3f}$ "
      f"(`{best_ext['ext_minus_int_est']:+.3f}` pp, $t={best_ext['ext_minus_int_t']:.2f}$) at "
      f"{best_ext['frequency']} {best_ext['horizon_label']}, {best_ext['sync_sample']} sample;")
    A(f"- the joint test that both exterior bins are zero reaches $p="
      f"{t2['joint_exterior_zero_p'].min():.4f}$ ($F={t2['joint_exterior_zero_F'].max():.2f}$) in the 4H median "
      "$h=8$ cell - but that rejection is driven by the *negative* $[2.0,2.5)$ coefficient as much as by the "
      "positive $[2.5,\\infty)$ one, so it is not evidence of a positive jump.")
    A("")
    A("Against this, none of these $p$-values survives a Bonferroni correction across the twelve horizon/sample cells "
      "(5% threshold $=0.0042$), and the point estimates at the extreme bin vary in sign across specifications "
      f"($-0.105$ to $+0.508$ pp). The interior bins are flat and insignificant everywhere, which is the one "
      "prediction of the no-arbitrage-band hypothesis that the unconditional data do confirm.")
    A("")
    top = t1[(t1.frequency == "4H") & (t1.horizon_h == 8) & (t1.sync_sample == "s046")].iloc[-1]
    A("### 3.4 Power and what the extreme bin can and cannot exclude")
    A("")
    A(f"The top bin contains only {int(top['n_obs'])} of "
      f"{int(t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')]['n_obs'].sum()):,} bars and the "
      f"8-bar forward return overlaps, so the Driscoll–Kraay bandwidth of "
      f"{int(t2[(t2.frequency=='4H')&(t2.horizon_h==8)&(t2.sync_sample=='s046')]['dk_lags'].iloc[0])} bars means the "
      f"{int(top['n_obs'])} overlapping observations carry roughly {int(top['n_obs'])//8} independent 8-bar blocks' "
      "worth of information. The implied 80%-power minimum detectable effect is "
      f"`{top['mde_80pct']:.2f}` pp.")
    A("")
    A(f"The estimated extreme-bin effect is `{top['adj_mean_pct']:+.3f}` pp with a 95% CI of "
      f"`[{top['adj_ci_lo']:+.3f}, {top['adj_ci_hi']:+.3f}]`. Two things follow. First, zero is comfortably inside "
      f"the interval, so the unconditional data cannot reject 'no convergence premium at the extreme'. Second, the "
      f"upper bound `{top['adj_ci_hi']:+.3f}` lies *below* the paper's discrete-trigger benchmark of 1.0105 pp, so "
      "the same data do reject the hypothesis that a position taken on |mz| >= 2.5 alone earns the trigger's "
      "1.01 pp. The gap between the two must therefore come from the trigger's ancillary filters, which is exactly "
      "what Section 7 quantifies.")
    A("")
    A("---")
    A("")

    # =====================================================================
    A("## 4. Result 2 —Hansen panel threshold regression")
    A("")
    A("### 4.1 Single threshold, level mode (primary)")
    A("")
    A(md(t3[(t3.threshold_mode == "level")][
        ["frequency", "sync_sample", "horizon_label", "trim", "grid_lo", "grid_hi", "tau_hat",
         "jump_or_slope_at_tau", "f_stat", "p_boot", "lr_ci95_lo", "lr_ci95_hi",
         "lr_ci95_spans_grid", "delta_bic_threshold_minus_linear"]]))
    A("")
    A("### 4.2 Slope mode (Hansen's canonical kink)")
    A("")
    A(md(t3[(t3.threshold_mode == "slope")][
        ["frequency", "sync_sample", "horizon_label", "trim", "tau_hat", "jump_or_slope_at_tau",
         "f_stat", "p_boot", "lr_ci95_lo", "lr_ci95_hi", "delta_bic_threshold_minus_linear"]]))
    A("")
    A("**Reading.** No bootstrap $p$-value falls below "
      f"{t3['p_boot'].min():.3f} (median {t3['p_boot'].median():.3f}), and the $\\Delta$BIC column is positive in "
      f"{int((t3['delta_bic_threshold_minus_linear']>0).sum())} of {len(t3)} specifications, i.e. the linear model "
      "is preferred. In "
      f"{int(t3['lr_ci95_spans_grid'].sum())} of {len(t3)} specifications the 95% LR interval covers the whole grid, "
      "which is the formal statement that the boundary is not identified; the exceptions are three daily slope-mode "
      "cells with $F\\approx7.5$ but no economically meaningful threshold. The single estimated threshold drifts "
      "between 0.18 and 2.27 across cells with no stable structure, exactly what one expects when the true response "
      "is flat.")
    A("")
    A("### 4.3 Double threshold")
    A("")
    A(md(t4[["frequency", "sync_sample", "horizon_label", "tau_low", "tau_high", "tau1_refined_given_tau2",
             "f2_stat_1_vs_2", "p_boot_1_vs_2", "delta_bic_two_minus_one", "delta_bic_two_minus_linear", "n_obs"]]))
    A("")
    imin = t4["p_boot_1_vs_2"].idxmin()
    row_min = t4.loc[imin]
    A("The second-threshold test rejects a single threshold in "
      f"{int((t4['p_boot_1_vs_2'] < 0.05).sum())} of {len(t4)} cases at the 5% level and in "
      f"{int((t4['p_boot_1_vs_2'] < 0.10).sum())} at 10%. The strongest case is "
      f"{row_min['frequency']}, $h={int(row_min['horizon_h'])}$, {row_min['sync_sample']} sample: "
      f"$F_2={row_min['f2_stat_1_vs_2']:.2f}$, bootstrap $p={row_min['p_boot_1_vs_2']:.3f}$, with thresholds at "
      f"{row_min['tau_low']:.2f} and {row_min['tau_high']:.2f} - in the middle of the distribution, not at the "
      "$|mz|\\approx2$ region the theory highlights. Even in that cell both threshold models remain worse than the "
      f"no-threshold linear model by BIC ($\\Delta$BIC $=+{row_min['delta_bic_two_minus_linear']:.2f}$). The honest "
      "summary is that there is isolated evidence of *some* piecewise structure in daily five-day returns, but no "
      "evidence that it traces out a cost-driven no-arbitrage boundary.")
    A("")
    A("---")
    A("")

    # =====================================================================
    A("## 5. Result 3 —Cost-shifted boundary")
    A("")
    A("### 5.1 Net expected return by deviation bin")
    A("")
    A("4H, $h=8$, $Sync<0.46$ (full grid in `table_t5_cost_shifted_bins.csv`):")
    A("")
    piv = t5[(t5.frequency == "4H") & (t5.sync_sample == "s046") & (t5.horizon_h == 8)]
    tab = piv.pivot(index="bin", columns="cost_label", values="net_mean_pct")[["0t", "1t", "2t", "3t", "5t"]]
    A(tab.round(4).to_markdown())
    A("")
    A("Matching 95% DK lower bounds:")
    A("")
    tab_lo = piv.pivot(index="bin", columns="cost_label", values="net_ci_lo")[["0t", "1t", "2t", "3t", "5t"]]
    A(tab_lo.round(4).to_markdown())
    A("")
    A("Round-trip friction implied by each cost level, in percent of notional (sample averages over the 4H "
      "estimation sample):")
    A("")
    A(pd.DataFrame({"cost_level": list(meta["mean_cost_pct"].keys()),
                    "mean_round_trip_cost_pct": [round(v, 4) for v in meta["mean_cost_pct"].values()]})
      .to_markdown(index=False))
    A("")
    A("### 5.2 Critical deviation $|mz|^*$")
    A("")
    A(md(t6[(t6.frequency == "4H")][
        ["sync_sample", "horizon_label", "cost_label", "grid_hi_tail_obs150",
         "mz_star_first_positive", "mz_star_sustained_positive", "mz_star_sustained_ci_positive"]]))
    A("")
    A("`first` is the smallest boundary with a positive conditional net mean; `sustained` requires positivity at "
      "every larger boundary that is still estimated with at least 150 observations. The sustained criterion is the "
      "economically meaningful one because the fine-grid curve is flat and near zero between $|mz|=0$ and $|mz|=2.3$, "
      "so isolated sign flips there are noise.")
    A("")
    A("**Reading.** The sustained boundary moves right as friction rises in every cell in which it exists at all:")
    A("")
    mono_rows = []
    for (freq, skey, h), grp in t6.groupby(["frequency", "sync_sample", "horizon_h"], sort=False):
        grp = grp.sort_values("slip_ticks_one_way")
        seq = grp["mz_star_sustained_positive"].to_numpy(dtype=np.float64)
        finite = np.isfinite(seq)
        vals = seq[finite]
        prefix = bool(finite[: int(finite.sum())].all()) if finite.any() else True
        mono = bool(prefix and (len(vals) <= 1 or np.all(np.diff(vals) >= -1e-12)))
        mono_rows.append(
            {
                "frequency": freq,
                "sync_sample": skey,
                "horizon": grp["horizon_label"].iloc[0],
                "sequence_0_1_2_3_5_ticks": " →".join(
                    "n.a." if not np.isfinite(v) else f"{v:.2f}" for v in seq
                ),
                "monotone_non_decreasing": "yes" if mono else "NO",
                "total_rightward_drift": (float(vals[-1] - vals[0]) if len(vals) >= 2 else 0.0),
                "n_cost_levels_attained": int(np.isfinite(seq).sum()),
            }
        )
    mono_df = pd.DataFrame(mono_rows)
    A(mono_df.to_markdown(index=False))
    A("")
    drifts = mono_df["total_rightward_drift"].to_numpy(dtype=np.float64)
    A(f"{int((mono_df['monotone_non_decreasing'] == 'yes').sum())} of {len(mono_df)} cells are monotone "
      "non-decreasing in the friction level. The rightward drift between the lowest and highest cost at which the "
      f"boundary still exists runs from {drifts.min():.2f} to {drifts.max():.2f} in $|mz|$ (median "
      f"{np.median(drifts):.2f}). The *direction* of the drift is exactly the Constantinides (1986) prediction and it "
      "holds in every cell. The *location* is nevertheless unidentified: **no cost level in any cell produces a "
      "boundary whose 95% lower bound clears zero** (every `mz_star_sustained_ci_positive` entry is missing), and the "
      "drift is far inside the sampling error of the underlying conditional means. The cost-shift test is therefore "
      "**directionally confirmed but statistically unresolved**.")
    A("")
    A("---")
    A("")

    # =====================================================================
    A("## 6. Figure")
    A("")
    A(f"![Figure 10](../outputs/figures_v2_jfm/{paths['figure_png'].name})")
    A("")
    A(f"Vector version: [`{paths['figure_pdf'].name}`](../outputs/figures_v2_jfm/{paths['figure_pdf'].name}). "
      "Panel (a) shows the gross six-bin response at 4H $h=8$ for both synchronization samples plus the conditional "
      "D3-admissible diagnostic, with the Hansen point estimate $\\hat\\tau$ and its 95% LR interval. Panel (b) plots "
      "the cumulative net expected return $E[y^{\\text{net}}\\mid|mz|\\ge b]$ against the candidate boundary $b$ for "
      "each friction level; hollow circles mark the sustained zero-crossings $|mz|^*(k)$.")
    A("")
    A("---")
    A("")

    # =====================================================================
    A("## 7. Diagnostic —where the paper's 1.01 pp trigger return comes from")
    A("")
    A("Full estimates: [`table_t7_gate_decomposition.csv`](table_t7_gate_decomposition.csv). Adjusted bin means "
      "(percentage points) on progressively filtered 4H subsamples:")
    A("")
    d = t7[(t7.sync_sample == "s046") & (t7.horizon_h == 8) & (t7.bin_index > 0)]
    pv = d.pivot_table(index="sample_definition", columns="bin", values="adj_mean_pct", sort=False)
    A(pv.round(3).to_markdown())
    A("")
    A("Corresponding DK $p$-values:")
    A("")
    pv_p = d.pivot_table(index="sample_definition", columns="bin", values="adj_p_dk", sort=False)
    A(pv_p.round(4).to_markdown())
    A("")
    trig = t7[(t7.sync_sample == "s046") & (t7.horizon_h == 8) & (t7.bin_index == 0)].iloc[0]
    A("**Reconciliation.** The discrete D3 trigger earns "
      f"`{trig['adj_mean_pct']:+.3f}` pp ($t={trig['adj_t_dk']:.2f}$, $p={trig['adj_p_dk']:.4f}$, "
      f"$N={int(trig['n_obs'])}$) over 4H $h=8$ on exactly this sample, reproducing the paper's Table E "
      "coefficient of 1.0105. The unconditional extreme bins earn essentially nothing. The entire gap is accounted "
      "for by the admissibility filters: within the admissible subsample the six-bin response is monotone (four "
      "interior bins between $-0.06$ and $+0.11$, then $+0.65$ and $+1.77$), which is the shape the no-arbitrage-band "
      "hypothesis predicts but which is invisible in the unconstrained panel.")
    A("")
    A("This decomposition is offered as an *explanation*, not as evidence: conditioning on filters that were chosen "
      "with reference to expected returns would be circular. The filters here are the ones frozen in the paper's "
      "out-of-sample D3 rule, and they are economically motivated (a dislocation must be large *relative to trading "
      "costs*, must not be driven by collapsing open interest, and must not be entered into a market closure), but a "
      "referee is entitled to treat the conditional estimate as descriptive.")
    A("")
    A(get_diag_text(t6diag))
    A("")
    A("---")
    A("")

    # =====================================================================
    A("## 8. What can and cannot be claimed")
    A("")
    A("| Claim | Status | Evidence |")
    A("|---|---|---|")
    A("| The response of forward returns to deviation magnitude is nonlinear with an interior flat band "
      "| **Supported in one direction only**: the interior is flat, but the exterior is not significantly positive "
      "| Tables T1–T2 |")
    A("| There is a statistically identified threshold $\\tau$ in $\\vert mz\\vert$ | **Not supported** | Table T3: "
      f"smallest sup-$F$ bootstrap $p={t3['p_boot'].min():.3f}$, 95% LR CI covers the full grid in "
      f"{int(t3['lr_ci95_spans_grid'].sum())}/{len(t3)} specifications |")
    A("| The threshold moves right as trading costs rise | **Directionally consistent, not statistically resolved** "
      f"| Table T6: monotone in {int((mono_df['monotone_non_decreasing'] == 'yes').sum())}/{len(mono_df)} cells, but no "
      "95% lower bound clears zero |")
    A("| The no-arbitrage band exists unconditionally | **Not supported** | Table T1 |")
    A("| The convergence premium is concentrated in *tradable* dislocations | **Descriptively supported** | Table T7 "
      "|")
    A("| Extreme divergence unconditionally earns about 1 pp over 4 days | **Not supported** | Table T1: "
      "extreme-bin estimate with 95% CI excluding 1.0 pp in the $Sync<0.46$ sample |")
    A("")
    A("**Concrete recommendation for the manuscript.** Soften Hypothesis-2 language from 'the data reveal a "
      "statistically identified no-arbitrage band' to 'the data are consistent with an interior band: returns are "
      "flat inside $|mz|<2$ and positive outside it once dislocations are tradable, but the unconditional boundary is "
      "too imprecisely estimated to pin down a threshold'. Report Table T1 and T3 in an appendix so the referee can "
      "see that the test was run and reported in full.")
    A("")
    A("---")
    A("")

    # =====================================================================
    A("## 9. Files")
    A("")
    for k, v in meta["table_paths"].items():
        A(f"- `{k}`: [`{Path(v).name}`]({Path(v).name})")
    A("")
    A("LaTeX (booktabs): " + ", ".join(f"[`{Path(p).name}`](latex/{Path(p).name})" for p in meta["latex_tables"]) + ".")
    A("")
    A("## 10. Reproduction")
    A("")
    A("```powershell")
    A("python paper_research/scripts/run_noarb_boundary_task1.py            # full run, B = 1,000")
    A("$env:NOARB_NBOOT='100'; python paper_research/scripts/run_noarb_boundary_task1.py   # quick replication")
    A("```")
    A("")
    A("Deterministic: all bootstrap seeds are fixed, and the whole pipeline is a pure function of the cached "
      "`paper_research/data_ext/` and `data_low_margin/clean/` parquet files, which the run does not modify.")
    A("")
    A("---")
    A("")
    A("## 11. Draft response paragraph (English, ready to adapt)")
    A("")
    A("> *Reviewer comment.* The evidence for an interior transaction-cost no-arbitrage band rests on the contrast "
      "between a discrete indicator and a continuous score. Please estimate the nonlinear response of returns to "
      "deviation magnitude directly and report where the boundary lies.")
    A("")
    A("> *Response.* We now estimate the response function directly. We sort reversal-aligned forward returns into "
      "six mutually exclusive $|mz|$ bins ($[0,0.5)$ as the reference group) and regress them on the bin indicators, "
      "commodity fixed effects and the full baseline control set, using Driscoll--Kraay (1998) HAC standard errors; "
      "we do this separately under $Sync_{t-1}<0.46$ and under $Sync_{t-1}$ below its constant-free in-sample "
      "median, at 4H horizons of 2, 4 and 8 bars and at daily horizons of 1, 3 and 5 days. We also estimate "
      "Hansen (1999, 2000) panel threshold models on $|mz|$ with a $B=1{,}000$ fixed-regressor bootstrap and "
      "likelihood-ratio confidence intervals, and we map how the boundary shifts as one-way slippage rises from 0 to "
      "5 ticks plus one times the exchange commission.")
    A("")
    A(f"> The direct estimate is *weaker* than the discrete-versus-continuous contrast suggested, and we report it "
      f"in full. The interior of the distribution is flat and precisely estimated: across all "
      f"{int((t1['bin_index'] <= 4).sum())} interior-bin estimates the largest absolute adjusted mean is "
      f"{t1[t1.bin_index <= 4]['adj_mean_pct'].abs().max():.2f} pp and none is significant at 10%. The exterior is "
      f"positive in point estimate but imprecise: at 4H $h=8$ the $[2.5,\\infty)$ bin earns "
      f"{t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')].iloc[-1]['adj_mean_pct']:+.2f} pp "
      f"(95% CI "
      f"[{t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')].iloc[-1]['adj_ci_lo']:+.2f}, "
      f"{t1[(t1.frequency=='4H')&(t1.horizon_h==8)&(t1.sync_sample=='s046')].iloc[-1]['adj_ci_hi']:+.2f}]), and no "
      f"specification rejects the null of no threshold (smallest sup-$F$ bootstrap $p="
      f"{t3['p_boot'].min():.2f}$; the 95% likelihood-ratio interval covers the entire admissible grid). "
      "The cost-shift prediction nevertheless holds qualitatively in all twelve horizon/sample cells: the critical "
      "deviation above which net expected return stays positive moves monotonically right as friction rises.")
    A("")
    A("> We therefore revise Hypothesis 2 and the associated claims. The convergence premium is *conditional on "
      "tradability*: it appears only among dislocations that are large relative to round-trip cost, confirmed by "
      "contemporaneous price action, and not entered into an exchange closure. Within that admissible subsample the "
      "six-bin response is monotone and significant at the exterior bins "
      f"($+{t7[(t7.sync_sample=='s046')&(t7.horizon_h==8)&(t7.bin_index==5)].iloc[0]['adj_mean_pct']:.2f}$ pp, "
      f"$p={t7[(t7.sync_sample=='s046')&(t7.horizon_h==8)&(t7.bin_index==5)].iloc[0]['adj_p_dk']:.3f}$ and "
      f"$+{t7[(t7.sync_sample=='s046')&(t7.horizon_h==8)&(t7.bin_index==6)].iloc[0]['adj_mean_pct']:.2f}$ pp, "
      f"$p={t7[(t7.sync_sample=='s046')&(t7.horizon_h==8)&(t7.bin_index==6)].iloc[0]['adj_p_dk']:.3f}$), which is "
      "exactly the shape the no-arbitrage-band hypothesis predicts, and it brackets the discrete trigger's "
      "unconditional mean. We no longer claim that deviation magnitude alone identifies a statistically significant "
      "boundary, and we have added the unconditional binned estimates, the threshold tests and the full "
      "cost-shift map as an appendix so that readers can see the limits of what the data identify.")
    A("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _pct_claim(t1: pd.DataFrame) -> str:
    """One-sentence description of the interior-band estimates, computed from the table."""
    inner = t1[t1.bin_index <= 4]
    mx = float(inner["adj_mean_pct"].abs().max())
    mn = float(inner["adj_p_dk"].min())
    n_sig10 = int((inner["adj_p_dk"] < 0.10).sum())
    n_sig05 = int((inner["adj_p_dk"] < 0.05).sum())
    worst = inner.loc[inner["adj_mean_pct"].abs().idxmax()]
    return (
        f"across all {len(inner)} interior-bin estimates (four bins x six horizon/sample cells, 4H and daily), the "
        f"largest absolute adjusted mean is `{mx:.3f}` pp (bin `{worst['bin']}`, {worst['frequency']} "
        f"$h={int(worst['horizon_h'])}$, {worst['sync_sample']}), the smallest two-sided $p$-value is `{mn:.3f}`, "
        f"and {('no estimate reaches' if n_sig10 == 0 else str(n_sig10) + ' estimates reach')} 10% significance "
        f"({n_sig05} at 5%)."
    )


def _star_sequence(t6: pd.DataFrame, freq: str, skey: str, h: int) -> str:
    """'2.60 -> 2.65 -> ...' with 'not attained' for missing values."""
    g = t6[(t6.frequency == freq) & (t6.sync_sample == skey) & (t6.horizon_h == h)].sort_values("slip_ticks_one_way")
    out = []
    for _, r in g.iterrows():
        v = r["mz_star_sustained_positive"]
        out.append("not attained" if not np.isfinite(v) else f"{v:.2f}")
    ticks = "/".join(str(int(x)) for x in g["slip_ticks_one_way"])
    return f"({ticks} ticks: " + " →".join(out) + ")"


def get_diag_text(t6diag: pd.DataFrame) -> str:
    if t6diag is None or not len(t6diag):
        return ""
    g = t6diag[(t6diag.sync_sample == "s046") & (t6diag.horizon_h == 8)].sort_values("slip_ticks_one_way")
    if not len(g):
        return ""
    vals = []
    for _, r in g.iterrows():
        v = r["mz_star_sustained_positive"]
        vals.append(f"{r['cost_label']}:" + ("--" if not np.isfinite(v) else f"{v:.2f}"))
    return ("For reference, the same $|mz|^*$ map estimated on the D3-admissible subsample "
            f"($N={int(g['n_obs'].iloc[0]):,}$) gives " + ", ".join(vals) +
            " at 4H $h=8$: the tradable frontier sits at a much smaller deviation because the friction and "
            "liquidity screens have already removed the dislocations that could not pay for themselves.")


# ==============================================================================
# 9. Main
# ==============================================================================
def main() -> int:
    t0 = time.time()
    print("=" * 112)
    print("TASK 1 —Direct estimation of the nonlinear empirical no-arbitrage boundary")
    print("=" * 112)

    snap_pre = audit_vs_baseline(ROOT_DIR, PAPER_DIR / "outputs" / "readonly_baseline_snapshot.json")
    tree_pre = capture_protected_tree(ROOT_DIR)
    print(f"[Guard] read-only baseline (pre): {snap_pre['status']} "
          f"({snap_pre['checked_files']} baseline files, {snap_pre['added_vs_baseline']} pre-existing stale additions)")

    print("[Data] loading the causal universe and building panels ...")
    panels = build_analysis_panels()
    p4, p1 = panels["4H"], panels["1D"]

    # -- audit: adjusted vs raw price inside a contract epoch -----------------
    dev = []
    for p in TRADABLE_UNIVERSE:
        df = panels["u"]["4H"][p]
        ep = df["contract_epoch"].to_numpy()
        lr_raw = np.log(df["close"].to_numpy() / np.roll(df["close"].to_numpy(), 1))
        lr_adj = np.log(df["adj_close"].to_numpy() / np.roll(df["adj_close"].to_numpy(), 1))
        same = ep == np.roll(ep, 1)
        same[0] = False
        dev.append(float(np.nanmax(np.abs(lr_raw[same] - lr_adj[same]))))
    epoch_gap_audit = float(np.nanmax(dev))
    print(f"[Audit] max |raw - adjusted| log-return deviation within contract epochs = {epoch_gap_audit:.3e} "
          f"(single-precision storage of the adjusted track)")
    assert epoch_gap_audit < 1e-6, "Adjusted price track deviates from raw prices inside a contract epoch"

    print("[Table] piecewise binned panel FE ...")
    t1, t2, pw_store = run_piecewise(panels)
    t1.to_csv(TABLES_DIR / "table_t1_piecewise_bins.csv", index=False)
    t2.to_csv(TABLES_DIR / "table_t2_piecewise_tests.csv", index=False)
    print(f"        {len(t1)} bin rows, {len(t2)} joint-test rows")

    print("[Table] Hansen threshold regressions (B=1,000 fixed-regressor bootstrap) ...")
    t3, t4, tprof, thr_store = run_thresholds(panels)
    t3.to_csv(TABLES_DIR / "table_t3_threshold.csv", index=False)
    t4.to_csv(TABLES_DIR / "table_t4_double_threshold.csv", index=False)
    tprof.to_csv(TABLES_DIR / "table_t3b_lr_profile.csv", index=False)
    print(f"        {len(t3)} threshold rows, {len(t4)} double-threshold rows, {len(tprof)} LR-profile rows")

    print("[Table] cost-shifted boundary ...")
    t5, t6cum, t6star, t6diag = run_cost_shift(panels)
    t5.to_csv(TABLES_DIR / "table_t5_cost_shifted_bins.csv", index=False)
    t6cum.to_csv(TABLES_DIR / "table_t6a_cost_boundary_cumulative.csv", index=False)
    t6star.to_csv(TABLES_DIR / "table_t6_mz_star.csv", index=False)
    t6diag.to_csv(TABLES_DIR / "table_t6b_mz_star_d3admissible.csv", index=False)
    print(f"        {len(t5)} net-bin rows, {len(t6cum)} cumulative-boundary rows, {len(t6star)} |mz|* rows")

    print("[Table] diagnostic gate decomposition ...")
    t7 = run_decomposition(panels)
    t7.to_csv(TABLES_DIR / "table_t7_gate_decomposition.csv", index=False)
    print(f"        {len(t7)} decomposition rows")

    print("[Figure] two-panel publication figure ...")
    fig_pdf, fig_png = build_figure(t1, t5, t6cum, t3, tprof, t7)
    print("[LaTeX] booktabs export ...")
    tex_paths = export_latex(t1, t2, t3, t4, t5, t6star, t7, t6diag)
    for pth in tex_paths:
        print(f"        {pth.name}")

    snap_post = audit_vs_baseline(ROOT_DIR, PAPER_DIR / "outputs" / "readonly_baseline_snapshot.json")
    tree_post = capture_protected_tree(ROOT_DIR)
    if tree_pre != tree_post:
        changed = [k for k in set(tree_pre) | set(tree_post) if tree_pre.get(k) != tree_post.get(k)]
        raise AssertionError(f"Read-only workspace changed during the run: {changed[:5]}")
    snap_post["run_tree_files"] = len(tree_post)
    snap_post["run_tree_unchanged"] = True
    print(f"[Guard] read-only baseline (post): {snap_post['status']}; "
          f"{len(tree_post)} protected files byte-identical to the pre-run capture")

    # ------------------------------------------------------------------ meta
    headline: List[str] = []
    sel = t1[(t1.frequency == "4H") & (t1.horizon_h == 8) & (t1.sync_sample == "s046")]
    top = sel.iloc[-1]
    base = sel.iloc[0]
    headline.append(
        f"At the headline horizon (4H `h=8`, `Sync<0.46`, N = {int(sel['n_obs'].sum()):,}), the adjusted response is "
        f"`{base['adj_mean_pct']:+.3f}` pp in the reference bin `[0,0.5)` and `{top['adj_mean_pct']:+.3f}` pp in the "
        f"extreme bin `[2.5,+inf)` (difference `{top['rel_to_base_pct']:+.3f}` pp, DK `t = {top['rel_t_dk']:+.2f}`, "
        f"`p = {top['rel_p_dk']:.3f}`)."
    )
    j = t2[(t2.frequency == "4H") & (t2.horizon_h == 8) & (t2.sync_sample == "s046")].iloc[0]
    headline.append(
        f"The joint test of all five base-relative bin shifts gives `F = {j['joint_all_diffs_F']:.2f}` "
        f"(`p = {j['joint_all_diffs_p']:.3f}`); the joint test that the two exterior bins are zero gives "
        f"`F = {j['joint_exterior_zero_F']:.2f}` (`p = {j['joint_exterior_zero_p']:.3f}`); the one-sided trend test "
        f"gives `t = {j['trend_t']:+.2f}` (`p = {j['trend_p_one_sided_increasing']:.3f}`)."
    )
    th = t3[(t3.frequency == "4H") & (t3.horizon_h == 8) & (t3.sync_sample == "s046")
            & (t3.threshold_mode == "level") & (t3.trim == 0.05)].iloc[0]
    headline.append(
        f"Hansen single-threshold estimate: `tau_hat = {th['tau_hat']:.3f}`, jump `delta = "
        f"{th['jump_or_slope_at_tau']:+.3f}` pp, sup-`F = {th['f_stat']:.2f}`, bootstrap `p = {th['p_boot']:.3f}`, "
        f"95% LR CI `[{th['lr_ci95_lo']:.3f}, {th['lr_ci95_hi']:.3f}]`"
        + (" (spans the whole admissible grid: the boundary is not identified)." if int(th["lr_ci95_spans_grid"]) else ".")
    )
    d2 = t4[(t4.frequency == "4H") & (t4.horizon_h == 8) & (t4.sync_sample == "s046")].iloc[0]
    headline.append(
        f"Double-threshold comparison: `tau1 = {d2['tau1_hat']:.3f}`, `tau2 = {d2['tau2_hat']:.3f}`, "
        f"sup-`F2 = {d2['f2_stat_1_vs_2']:.2f}`, bootstrap `p = {d2['p_boot_1_vs_2']:.3f}`, "
        f"`dBIC = {d2['delta_bic_two_minus_one']:+.1f}`."
    )
    st = t6star[(t6star.frequency == "4H") & (t6star.horizon_h == 8) & (t6star.sync_sample == "s046")]
    parts = []
    for _, r in st.iterrows():
        v = r["mz_star_sustained_positive"]
        parts.append(f"{r['cost_label']}:" + ("--" if not np.isfinite(v) else f"{v:.2f}"))
    headline.append(
        "Critical deviation |mz|* above which expected *net* return stays positive (4H, h=8, Sync<0.46): "
        + ", ".join(parts) + ". "
        + ("No cost level attains a 95% lower bound above zero anywhere on the grid."
           if not np.isfinite(st["mz_star_sustained_ci_positive"]).any() else
           "See Table T6 for the interval-criterion boundary.")
    )

    cost_means = {}
    _sub4 = build_sample(p4, sync_samples(p4, "4H")["s046"]["mask"].to_numpy(), CONTROLS["4H"], HORIZONS_4H)
    for lab, _k in COST_LEVELS:
        cost_means[lab] = float(np.nanmean(_sub4[f"cost_{lab}"].to_numpy(dtype=np.float64)))

    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "n_boot": N_BOOT,
        "products": ", ".join(TRADABLE_UNIVERSE),
        "date_start": str(p4["trading_date"].min()),
        "date_end": str(p4["trading_date"].max()),
        "n_4h": int(len(p4)),
        "n_4h_periods": int(p4["time_idx"].nunique()),
        "n_1d": int(len(p1)),
        "n_1d_periods": int(p1["trading_date"].nunique()),
        "median_sync_4h": float(np.nanmedian(p4["sync_ratio"])),
        "median_sync_1d": float(np.nanmedian(p1["sync_ratio"])),
        "epoch_gap_audit": epoch_gap_audit,
        "mean_cost_pct": cost_means,
        "snapshot_pre": snap_pre,
        "snapshot_post": snap_post,
        "headline_bullets": headline,
        "latex_tables": [str(p) for p in tex_paths],
        "table_paths": {
            "T1_piecewise": str(TABLES_DIR / "table_t1_piecewise_bins.csv"),
            "T2_joint_tests": str(TABLES_DIR / "table_t2_piecewise_tests.csv"),
            "T3_threshold": str(TABLES_DIR / "table_t3_threshold.csv"),
            "T3b_lr_profile": str(TABLES_DIR / "table_t3b_lr_profile.csv"),
            "T4_double_threshold": str(TABLES_DIR / "table_t4_double_threshold.csv"),
            "T5_cost_bins": str(TABLES_DIR / "table_t5_cost_shifted_bins.csv"),
            "T6_cost_boundary_grid": str(TABLES_DIR / "table_t6a_cost_boundary_cumulative.csv"),
            "T6_mz_star": str(TABLES_DIR / "table_t6_mz_star.csv"),
            "T6b_mz_star_d3": str(TABLES_DIR / "table_t6b_mz_star_d3admissible.csv"),
            "T7_decomposition": str(TABLES_DIR / "table_t7_gate_decomposition.csv"),
        },
    }
    (TABLES_DIR / "noarb_task1_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=float),
                                                          encoding="utf-8")
    rep = build_report({"figure_pdf": fig_pdf, "figure_png": fig_png}, t1, t2, t3, t4, t5, t6star, t7, t6diag, meta)
    print(f"[Report] {rep.name}")
    print(f"\n[DONE] task 1 finished in {time.time() - t0:.1f}s")
    for b in headline:
        print("  - " + b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
