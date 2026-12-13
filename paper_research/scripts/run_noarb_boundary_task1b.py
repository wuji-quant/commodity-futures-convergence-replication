"""
paper_research/scripts/run_noarb_boundary_task1b.py
================================================================================
TASK 1B -- Two-layer estimation of the nonlinear empirical no-arbitrage boundary.

Motivation
----------
Task 1 established that the *bare* |mz| response is flat and that no Hansen
threshold is identified.  That design deliberately applies no trading filter, so
it mixes two economically different populations: (i) large deviations that are
still falling (the "catching a falling knife" population) and (ii) large
deviations that have already exhausted, i.e. the bar closes against the
deviation and the range is wide enough to cover round-trip friction.

Task 1B keeps layer 1 exactly as published and adds layer 2: the same
specifications estimated on the subsample that satisfies the *pre-specified,
|mz|-independent* exhaustion conditions of the production rule

    confirm  : C > O and CLV >= 0.52   (for mz < 0; mirrored for mz > 0)
    VFR      : Yang--Zhang RMB range >= 3.6 x round-trip friction (2 ticks)
    OI gate  : 5-bar open-interest change > -18%
    holiday  : not the last bar before a statutory closure of >= 5 days

None of these conditions references |mz| or the forward return, so the layer-2
sample is not tuned on the object being estimated.

Outputs
-------
table_t1b_layer2_bins.csv        six-bin panel FE by layer (4H h=2/4/8, 1D h=1/3/5)
table_t1b_layer2_joint.csv       joint tests and contrasts by layer
table_t3b_layer2_threshold.csv   Hansen single threshold: tau-hat, LR 95% CI, BIC
table_t6c_layer2_boundary.csv    cumulative net-return boundary and |mz|* by cost
table_t1c_layer_compare.csv      compact bare-vs-confirmed summary (headline cell)
fig10b_two_layer_boundary.pdf/png
noarb_task1b_report.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent
ROOT_DIR = PAPER_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from paper_research.src.academic_engine import TRADABLE_UNIVERSE  # noqa: E402
from paper_research.src.noarb_boundary import (  # noqa: E402
    BIN_EDGES,
    BIN_LABELS_PLAIN,
    LR_CV_95,
    N_BINS,
    _mode_keep,
    build_fe_control_matrix,
    dk_panel_fit,
    estimate_piecewise_panel,
    fixed_regressor_bootstrap_single,
    lr_confidence_interval,
    threshold_grid,
    threshold_search_single,
    varying_regressor,
)
from run_noarb_boundary_task1 import (  # noqa: E402
    CONTROLS,
    COST_LEVELS,
    HORIZONS_1D,
    HORIZONS_4H,
    MZ_GRID,
    MIN_GRID_OBS,
    N_BOOT,
    SEED,
    TAIL_MIN_OBS,
    build_analysis_panels,
    build_sample,
    dk_mean,
    horizon_label,
    sync_samples,
)

TABLES_DIR = PAPER_DIR / "outputs" / "tables"
FIG_DIR = PAPER_DIR / "outputs" / "figures_v3"
CACHE_DIR = PAPER_DIR / "outputs" / "noarb_cache"
for _d in (TABLES_DIR, FIG_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

OKABE_BLUE = "#0072B2"
OKABE_ORANGE = "#D55E00"
OKABE_GREEN = "#009E73"
OKABE_AMBER = "#E69F00"
CHARCOAL = "#2A2A2A"
GRAY = "#6C757D"

# layer key -> (display label, mask function)
LAYERS: Tuple[Tuple[str, str, str], ...] = (
    ("L1_bare", "Bare $|mz|$ (no condition)", "bare"),
    ("L2_confirm", "Exhaustion confirmed ($C>O$ / CLV)", "confirm"),
    ("L2_full", "Confirmed + VFR + OI + holiday gates", "full"),
)


def layer_mask(df: pd.DataFrame, kind: str) -> np.ndarray:
    n = len(df)
    if kind == "bare":
        return np.ones(n, dtype=bool)
    if kind == "confirm":
        return df["confirm"].to_numpy(dtype=bool)
    return (df["confirm"] & df["gate_admissible"]).to_numpy(dtype=bool)


def masked_sample(frame: pd.DataFrame, sync_mask: np.ndarray, ctrl: Sequence[str],
                  horizons: Sequence[int], kind: str,
                  extra_cols: Sequence[str] = ()) -> pd.DataFrame:
    sub = build_sample(frame, sync_mask, ctrl, horizons, extra_cols=extra_cols)
    m = layer_mask(sub, kind)
    out = sub[m].copy().sort_values(["time_idx", "product"]).reset_index(drop=True)
    return out


# ==============================================================================
# 1. Six-bin panel FE by layer
# ==============================================================================
def run_bins(panels: Dict[str, object]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[dict] = []
    joint: List[dict] = []
    cells = (("4H", HORIZONS_4H, LAYERS),
             ("1D", HORIZONS_1D, (LAYERS[0],)))
    for freq, horizons, layers in cells:
        frame = panels[freq]
        ctrl = CONTROLS[freq]
        sinfo = sync_samples(frame, freq)["s046"]
        sync_mask = sinfo["mask"].to_numpy()
        extra = ("confirm", "gate_admissible") if freq == "4H" else ()
        for lkey, llabel, kind in layers:
            sub = masked_sample(frame, sync_mask, ctrl, horizons, kind, extra_cols=extra)
            for h in horizons:
                est = estimate_piecewise_panel(sub, f"dir_h{h}", control_cols=ctrl, horizon_h=h)
                for k in range(N_BINS):
                    lv, rel = est["levels"][k], est["rels"][k]
                    rows.append({
                        "layer": lkey, "layer_label": llabel,
                        "frequency": freq, "sync_sample": "s046",
                        "horizon_h": h, "horizon_label": horizon_label(freq, h),
                        "bin_index": k + 1, "bin": BIN_LABELS_PLAIN[k],
                        "n_obs": int(est["bin_counts"][k]),
                        "n_sample": int(est["n_obs"]),
                        "share_pct": round(100.0 * est["bin_counts"][k] / max(est["n_obs"], 1), 2),
                        "adj_mean_pct": round(lv["est"], 4),
                        "adj_se_dk": round(lv["se"], 4),
                        "adj_t_dk": round(lv["t"], 3),
                        "adj_p_dk": round(lv["p"], 4),
                        "adj_ci_lo": round(lv["ci_lo"], 4),
                        "adj_ci_hi": round(lv["ci_hi"], 4),
                        "rel_to_base_pct": round(rel["est"], 4),
                        "rel_se_dk": round(rel["se"], 4),
                        "rel_t_dk": round(rel["t"], 3),
                        "rel_p_dk": round(rel["p"], 4),
                    })
                je = est["joint_all_diffs"]
                jx = est["joint_exterior_zero"]
                joint.append({
                    "layer": lkey, "layer_label": llabel,
                    "frequency": freq, "horizon_h": h,
                    "horizon_label": horizon_label(freq, h),
                    "n_obs": int(est["n_obs"]), "t_periods": int(est["t_periods"]),
                    "dk_lags": int(est["dk_lags"]),
                    "r2_within_pct": round(100.0 * est["r2"], 3),
                    "joint_all_diffs_F": round(je["f_stat"], 3),
                    "joint_all_diffs_p": round(je["p_f"], 4),
                    "joint_exterior_zero_F": round(jx["f_stat"], 3),
                    "joint_exterior_zero_p": round(jx["p_f"], 4),
                    "ext_minus_int_est": round(est["contrasts"][5]["est"], 4),
                    "ext_minus_int_se": round(est["contrasts"][5]["se"], 4),
                    "ext_minus_int_t": round(est["contrasts"][5]["t"], 3),
                    "ext_minus_int_p": round(est["contrasts"][5]["p"], 4),
                    "bin2_pct": round(est["rels"][1]["est"], 4),
                    "bin3_pct": round(est["rels"][2]["est"], 4),
                    "bin4_pct": round(est["rels"][3]["est"], 4),
                    "bin5_pct": round(est["rels"][4]["est"], 4),
                    "bin6_pct": round(est["rels"][5]["est"], 4),
                    "trend_p_two_sided": round(est["contrasts"][-2]["p"], 4),
                    "trend_p_one_sided_increasing": round(est["trend_one_sided_p"], 4),
                    "step_2p0_est": round(est["contrasts"][7]["est"], 4),
                    "step_2p0_p": round(est["contrasts"][7]["p"], 4),
                })
    return pd.DataFrame(rows), pd.DataFrame(joint)


# ==============================================================================
# 2. Hansen single threshold by layer
# ==============================================================================
def _is_balanced(sub: pd.DataFrame) -> bool:
    n_ent = sub["product"].nunique()
    return bool((sub.groupby("time_idx")["product"].nunique() == n_ent).all())


def bootstrap_single_unbalanced(
    y: np.ndarray,
    M: np.ndarray,
    q: np.ndarray,
    taus: np.ndarray,
    mode: str,
    time_codes: np.ndarray,
    entities: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261211,
    n_entities: int = 4,
    min_share: float = 0.05,
    chunk: int = 25,
) -> Dict[str, object]:
    """
    Hansen (1996) fixed-regressor bootstrap for an *unbalanced* panel.

    A bootstrap sample is drawn by resampling whole periods of residuals from a
    donor period that contains at least the entities of the recipient period, so
    the contemporaneous cross-commodity correlation of each period is preserved
    exactly.  The threshold variable and the design matrix are held fixed.
    """
    ent_list = sorted(pd.unique(entities))
    pos_of_ent = {e: i for i, e in enumerate(ent_list)}
    n = len(y)
    MtM_inv = np.linalg.pinv(M.T @ M)
    beta0 = MtM_inv @ (M.T @ y)
    resid0 = y - M @ beta0
    ssr0 = float(resid0 @ resid0)

    # period-level residual matrix with NaN where an entity is absent
    t_uniq, t_inv = np.unique(time_codes, return_inverse=True)
    T = len(t_uniq)
    resid_mat = np.full((T, len(ent_list)), np.nan, dtype=np.float64)
    resid_mat[t_inv, np.array([pos_of_ent[e] for e in entities])] = resid0
    sig = np.zeros(T, dtype=np.int64)
    for j, e in enumerate(ent_list):
        sig |= ((~np.isnan(resid_mat[:, j])).astype(np.int64) << j)

    groups: Dict[int, dict] = {}
    for s in np.unique(sig):
        periods = np.flatnonzero(sig == s)
        ents = [j for j in range(len(ent_list)) if (s >> j) & 1]
        cand = np.flatnonzero((sig & s) == s)
        groups[int(s)] = {"periods": periods, "ents": ents, "cand": cand}

    VARY = varying_regressor(q, taus, mode)
    keep = _mode_keep(q, taus, mode, min_share)
    G_res = VARY - M @ (MtM_inv @ (M.T @ VARY))
    den = np.einsum("ij,ij->j", G_res, G_res)
    usable = keep & (den > 1e-12)
    den_safe = np.maximum(den, 1e-12)
    k_total = M.shape[1] + 1
    dof = max(n - k_total, 1)

    # row index matrix per signature group (n_targets x k)
    row_groups: Dict[int, np.ndarray] = {}
    for s, g in groups.items():
        rows = []
        for p in g["periods"]:
            rows.append([np.flatnonzero((t_inv == p) & (entities == ent_list[j]))[0]
                         for j in g["ents"]])
        row_groups[s] = np.asarray(rows, dtype=np.int64)

    rng = np.random.default_rng(seed)
    f_boot = np.empty(n_boot, dtype=np.float64)
    done = 0
    while done < n_boot:
        bsz = min(chunk, n_boot - done)
        e_star = np.zeros((bsz, n), dtype=np.float64)
        for s, g in groups.items():
            rows = row_groups[s]                           # (n_t, k)
            src = rng.integers(0, len(g["cand"]), size=(bsz, len(rows)))
            donor = g["cand"][src]                         # (bsz, n_t) period indices
            vals = resid_mat[donor][:, :, g["ents"]]       # (bsz, n_t, k)
            e_star[:, rows.ravel()] = vals.reshape(bsz, -1)
        beta_star = e_star @ M @ MtM_inv.T
        r_star = e_star - beta_star @ M.T
        t_star = r_star @ G_res
        ssr_star = np.einsum("ij,ij->i", r_star, r_star)[:, None] - (t_star ** 2) / den_safe[None, :]
        ssr_star = np.where(usable[None, :], ssr_star, np.inf)
        ssr_min = ssr_star.min(axis=1)
        rss = np.einsum("ij,ij->i", r_star, r_star)
        f_boot[done:done + bsz] = (rss - ssr_min) / np.maximum(ssr_min / dof, 1e-30)
        done += bsz

    num = G_res.T @ resid0
    ssr = ssr0 - np.where(usable, num ** 2 / den_safe, 0.0)
    ssr = np.where(usable, ssr, np.inf)
    obs_min = float(ssr.min())
    obs_f = float((ssr0 - obs_min) / max(obs_min / dof, 1e-30))
    return {
        "f_boot": f_boot,
        "observed_f": obs_f,
        "p_boot": float((1.0 + np.sum(f_boot >= obs_f)) / (n_boot + 1.0)),
        "n_boot": int(n_boot),
        "q95": float(np.quantile(f_boot, 0.95)),
        "q90": float(np.quantile(f_boot, 0.90)),
        "mean": float(f_boot.mean()),
        "sd": float(f_boot.std(ddof=1)),
    }


def run_thresholds(panels: Dict[str, object]) -> pd.DataFrame:
    rows: List[dict] = []
    cells = ((("4H", 8, 0.05, "level"), ("4H", 8, 0.10, "level"),
              ("4H", 8, 0.05, "slope"), ("4H", 4, 0.05, "level"),
              ("4H", 2, 0.05, "level"), ("1D", 5, 0.05, "level")))
    for freq, h, trim, mode in cells:
        frame = panels[freq]
        ctrl = CONTROLS[freq]
        horizons = HORIZONS_4H if freq == "4H" else HORIZONS_1D
        sinfo = sync_samples(frame, freq)["s046"]
        extra = ("confirm", "gate_admissible") if freq == "4H" else ()
        layers = LAYERS if freq == "4H" else (LAYERS[0],)
        for lkey, llabel, kind in layers:
            sub = masked_sample(frame, sinfo["mask"].to_numpy(), ctrl, horizons, kind,
                                extra_cols=extra)
            M, _ = build_fe_control_matrix(sub, control_cols=ctrl)
            q = sub["q"].to_numpy(dtype=np.float64)
            y = sub[f"dir_h{h}"].to_numpy(dtype=np.float64)
            taus = threshold_grid(q, trim=trim)
            sr = threshold_search_single(y, M, q, taus, mode=mode, min_share=trim)
            ci = lr_confidence_interval(sr["lr"], taus, sr["idx_hat"], cv=LR_CV_95)
            if _is_balanced(sub):
                bs = fixed_regressor_bootstrap_single(
                    y, M, q, taus, mode=mode, n_boot=N_BOOT, seed=SEED + 100 + h,
                    n_entities=sub["product"].nunique(), min_share=trim)
                boot_rule = "fixed-regressor (balanced)"
            else:
                bs = bootstrap_single_unbalanced(
                    y, M, q, taus, mode=mode,
                    time_codes=sub["time_idx"].to_numpy(dtype=np.int64),
                    entities=sub["product"].to_numpy(), n_boot=N_BOOT,
                    seed=SEED + 100 + h, n_entities=sub["product"].nunique(),
                    min_share=trim)
                boot_rule = "fixed-regressor (unbalanced periods)"
            rows.append({
                "layer": lkey, "layer_label": llabel,
                "frequency": freq, "horizon_h": h, "horizon_label": horizon_label(freq, h),
                "threshold_mode": mode, "trim": trim,
                "bootstrap_rule": boot_rule,
                "n_obs": int(sr["n_obs"]), "grid_lo": round(float(taus.min()), 4),
                "grid_hi": round(float(taus.max()), 4),
                "tau_hat": round(sr["tau_hat"], 4),
                "theta_at_tau": round(sr["theta_hat"], 4),
                "f_stat": round(sr["f_stat"], 3),
                "p_boot": round(float(bs["p_boot"]), 4),
                "boot_q95": round(float(bs["q95"]), 3),
                "n_boot": N_BOOT,
                "lr_ci95_lo": round(float(ci.get("lo", np.nan)), 4),
                "lr_ci95_hi": round(float(ci.get("hi", np.nan)), 4),
                "lr_ci95_n_grid_in": int(ci.get("n_grid_in", 0)),
                "lr_ci95_spans_grid": int(ci.get("spans_grid", 0) or 0),
                "bic_linear": round(sr["bic0"], 2),
                "bic_threshold": round(sr["bic1"], 2),
                "delta_bic_threshold_minus_linear": round(sr["bic1"] - sr["bic0"], 2),
                "ssr_linear": round(sr["ssr0"], 2),
                "ssr_threshold": round(sr["ssr_min"], 2),
            })
            print(f"  [T] {freq} h={h} {mode:<5} trim={trim:.2f} {lkey:<11} "
                  f"tau={sr['tau_hat']:.3f} p_boot={bs['p_boot']:.3f} "
                  f"dBIC={sr['bic1'] - sr['bic0']:+.2f}", flush=True)
    return pd.DataFrame(rows)


# ==============================================================================
# 3. Cost-shifted net-return boundary by layer
# ==============================================================================
def run_boundary(panels: Dict[str, object]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[dict] = []
    grid_rows: List[dict] = []
    freq = "4H"
    frame = panels[freq]
    ctrl = CONTROLS[freq]
    sinfo = sync_samples(frame, freq)["s046"]
    for lkey, llabel, kind in LAYERS:
        sub = masked_sample(frame, sinfo["mask"].to_numpy(), ctrl, HORIZONS_4H, kind,
                            extra_cols=("confirm", "gate_admissible"))
        t_codes = sub["time_idx"].to_numpy(dtype=np.int64)
        q = sub["q"].to_numpy(dtype=np.float64)
        for h in (4, 8):
            for lab, k in COST_LEVELS:
                y = sub[f"net_{lab}_h{h}"].to_numpy(dtype=np.float64)
                valid = np.isfinite(y)
                bs_used: List[float] = []
                pos_flags: List[bool] = []
                sig_flags: List[bool] = []
                means: List[float] = []
                n_obs_l: List[int] = []
                for b_edge in MZ_GRID:
                    m = valid & (q >= b_edge)
                    if int(m.sum()) < MIN_GRID_OBS:
                        continue
                    dm = dk_mean(y[m], t_codes[m], horizon_h=h)
                    bs_used.append(float(b_edge))
                    pos_flags.append(bool(dm["mean"] > 0))
                    sig_flags.append(bool(dm["ci_lo"] > 0))
                    means.append(float(dm["mean"]))
                    n_obs_l.append(int(m.sum()))
                    grid_rows.append({
                        "layer": lkey, "horizon_h": h, "slip_ticks_one_way": k,
                        "boundary_mz": float(b_edge), "n_obs": int(m.sum()),
                        "net_mean_pct": round(float(dm["mean"]), 4),
                        "net_ci_lo": round(float(dm["ci_lo"]), 4),
                        "net_ci_hi": round(float(dm["ci_hi"]), 4),
                    })
                if not bs_used:
                    continue
                bs_arr = np.asarray(bs_used)
                pf = np.asarray(pos_flags)
                sf = np.asarray(sig_flags)
                first_pos = float(bs_arr[pf][0]) if pf.any() else np.nan
                first_sig = float(bs_arr[sf][0]) if sf.any() else np.nan
                sust_pos = sust_sig = np.nan
                for i in range(len(pf)):
                    if pf[i:].all():
                        sust_pos = float(bs_arr[i])
                        break
                for i in range(len(sf)):
                    if sf[i:].all():
                        sust_sig = float(bs_arr[i])
                        break
                rows.append({
                    "layer": lkey, "layer_label": llabel,
                    "frequency": freq, "horizon_h": h,
                    "horizon_label": horizon_label(freq, h),
                    "cost_label": lab, "slip_ticks_one_way": k,
                    "n_obs": int(len(sub)),
                    "mz_star_first_positive": first_pos,
                    "mz_star_first_ci_positive": first_sig,
                    "mz_star_sustained_positive": sust_pos,
                    "mz_star_sustained_ci_positive": sust_sig,
                    "cum_mean_at_2p0_pct": round(float(np.interp(2.0, bs_arr, means)), 4)
                    if bs_arr.min() <= 2.0 <= bs_arr.max() else np.nan,
                    "cum_mean_at_2p5_pct": round(float(np.interp(2.5, bs_arr, means)), 4)
                    if bs_arr.min() <= 2.5 <= bs_arr.max() else np.nan,
                })
    return pd.DataFrame(rows), pd.DataFrame(grid_rows)


# ==============================================================================
# 4. Figure
# ==============================================================================
def _style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9.4, "axes.titlesize": 10.0, "axes.titleweight": "bold",
        "axes.labelsize": 9.0, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.9, "axes.edgecolor": CHARCOAL,
        "grid.color": "#DDDDDD", "grid.linewidth": 0.6, "grid.linestyle": ":",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def build_figure(bins: pd.DataFrame, bnd: pd.DataFrame, grid: pd.DataFrame) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.55))
    centers = np.array([0.25, 0.75, 1.25, 1.75, 2.25, 3.05])

    ax = axes[0]
    spec = {"L1_bare": (OKABE_BLUE, "o", "Bare $|mz|$"),
            "L2_confirm": (OKABE_AMBER, "s", "Confirmed ($C>O$ / CLV)"),
            "L2_full": (OKABE_ORANGE, "D", "Confirmed + VFR + OI + holiday")}
    for lkey, (col, mk, lab) in spec.items():
        g = bins[(bins.layer == lkey) & (bins.frequency == "4H") & (bins.horizon_h == 8)]
        g = g.sort_values("bin_index")
        y = g["adj_mean_pct"].to_numpy(dtype=np.float64)
        lo = g["adj_ci_lo"].to_numpy(dtype=np.float64)
        hi = g["adj_ci_hi"].to_numpy(dtype=np.float64)
        ax.errorbar(centers, y, yerr=[y - lo, hi - y], color=col, marker=mk,
                    ms=4.0, lw=1.35, capsize=2.2, label=lab, zorder=3)
    ax.axhline(0.0, color=GRAY, lw=0.9, ls="--")
    ax.axvline(2.15, color=GRAY, lw=0.9, ls=":")
    ax.set_xticks(centers)
    ax.set_xticklabels([r"$[0,.5)$", r"$[.5,1)$", r"$[1,1.5)$", r"$[1.5,2)$",
                        r"$[2,2.5)$", r"$[2.5,\infty)$"], fontsize=7.6)
    ax.set_xlabel(r"$|mz|$ bin (4H, $h=8$, $\mathrm{Sync}_{t-1}<0.46$)")
    ax.set_ylabel("Adjusted forward return (pp)")
    ax.set_title("(a) Naked deviation vs exhaustion-confirmed response", loc="left")
    ax.grid(axis="y", alpha=0.7)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    cols = {0: OKABE_BLUE, 2: OKABE_GREEN, 5: OKABE_ORANGE}
    for k, col in cols.items():
        g = grid[(grid.layer == "L2_full") & (grid.horizon_h == 8)
                 & (grid.slip_ticks_one_way == k)].sort_values("boundary_mz")
        if g.empty:
            continue
        ax.plot(g["boundary_mz"], g["net_mean_pct"], color=col, lw=1.45, label=f"{k} tick(s)")
        ax.fill_between(g["boundary_mz"], g["net_ci_lo"], g["net_ci_hi"], color=col, alpha=0.10, lw=0)
        row = bnd[(bnd.layer == "L2_full") & (bnd.horizon_h == 8)
                  & (bnd.slip_ticks_one_way == k)].iloc[0]
        b = float(row["mz_star_sustained_positive"])
        if np.isfinite(b):
            ax.axvline(b, color=col, lw=1.0, ls="--", alpha=0.9)
            ax.plot([b], [0.0], marker="v", color=col, ms=5)
    ax.axhline(0.0, color=GRAY, lw=0.9, ls="--")
    ax.set_xlim(1.2, 2.9)
    ax.set_xlabel(r"Candidate boundary $b$: mean net return for $|mz|\geq b$")
    ax.set_ylabel("Cumulative net mean (pp)")
    ax.set_title("(b) Cost-shifted frontier (confirmed sample)", loc="left")
    ax.grid(alpha=0.55)
    ax.legend(frameon=False, loc="upper left", fontsize=7.4, title="One-way slippage")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10b_two_layer_boundary.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig10b_two_layer_boundary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 5. Compact comparison and report
# ==============================================================================
def build_compare(bins: pd.DataFrame, joint: pd.DataFrame, thr: pd.DataFrame,
                  bnd: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lkey, llabel, _ in LAYERS:
        b = bins[(bins.layer == lkey) & (bins.frequency == "4H") & (bins.horizon_h == 8)]
        j = joint[(joint.layer == lkey) & (joint.frequency == "4H") & (joint.horizon_h == 8)].iloc[0]
        t = thr[(thr.layer == lkey) & (thr.frequency == "4H") & (thr.horizon_h == 8)
                & (thr.threshold_mode == "level") & (thr.trim == 0.05)].iloc[0]
        s = bnd[(bnd.layer == lkey) & (bnd.horizon_h == 8)].sort_values("slip_ticks_one_way")
        row = {
            "layer": lkey, "layer_label": llabel,
            "n_obs": int(b["n_sample"].iloc[0]),
            "n_extreme": int(b[b.bin_index == 6]["n_obs"].iloc[0]),
            "mean_2p0_2p5_pp": float(b[b.bin_index == 5]["adj_mean_pct"].iloc[0]),
            "mean_2p5_inf_pp": float(b[b.bin_index == 6]["adj_mean_pct"].iloc[0]),
            "p_2p0_2p5": float(b[b.bin_index == 5]["adj_p_dk"].iloc[0]),
            "p_2p5_inf": float(b[b.bin_index == 6]["adj_p_dk"].iloc[0]),
            "joint_all_F": float(j["joint_all_diffs_F"]),
            "joint_all_p": float(j["joint_all_diffs_p"]),
            "trend_p_one_sided": float(j["trend_p_one_sided_increasing"]),
            "tau_hat": float(t["tau_hat"]),
            "p_boot": float(t["p_boot"]),
            "lr_lo": float(t["lr_ci95_lo"]), "lr_hi": float(t["lr_ci95_hi"]),
            "delta_bic": float(t["delta_bic_threshold_minus_linear"]),
        }
        for _, r in s.iterrows():
            row[f"mz_star_{int(r['slip_ticks_one_way'])}t"] = float(r["mz_star_sustained_positive"])
        rows.append(row)
    return pd.DataFrame(rows)


def build_report(cmp_df: pd.DataFrame, thr: pd.DataFrame, bnd: pd.DataFrame,
                 elapsed: float) -> str:
    L: List[str] = []
    A = L.append
    A("# Task 1B — Two-Layer Estimation of the Empirical No-Arbitrage Boundary\n")
    A("*Generated*: `%s` | *Runtime*: `%.0f` s | *Bootstrap draws*: `%d`\n"
      % (time.strftime("%Y-%m-%d %H:%M:%S"), elapsed, N_BOOT))
    A("## 1. Headline comparison (4H, $h=8$, $\\mathrm{Sync}_{t-1}<0.46$)\n")
    A(cmp_df.to_markdown(index=False))
    A("\n## 2. Hansen single threshold by layer\n")
    A(thr.to_markdown(index=False))
    A("\n## 3. Cost-shifted boundary by layer\n")
    A(bnd.to_markdown(index=False))
    return "\n".join(L)


def main() -> int:
    t0 = time.time()
    print("=" * 112)
    print("TASK 1B -- two-layer nonlinear boundary (bare deviation vs exhaustion confirmed)")
    print("=" * 112)
    panels = build_analysis_panels()
    print("[data] panels ready")

    bins, joint = run_bins(panels)
    bins.to_csv(TABLES_DIR / "table_t1b_layer2_bins.csv", index=False)
    joint.to_csv(TABLES_DIR / "table_t1b_layer2_joint.csv", index=False)
    print(f"[bins] {len(bins)} rows")

    thr = run_thresholds(panels)
    thr.to_csv(TABLES_DIR / "table_t3b_layer2_threshold.csv", index=False)

    bnd, grid = run_boundary(panels)
    bnd.to_csv(TABLES_DIR / "table_t6c_layer2_boundary.csv", index=False)
    grid.to_csv(TABLES_DIR / "table_t6d_layer2_boundary_grid.csv", index=False)

    cmp_df = build_compare(bins, joint, thr, bnd)
    cmp_df.to_csv(TABLES_DIR / "table_t1c_layer_compare.csv", index=False)
    print(cmp_df.to_string(index=False))

    build_figure(bins, bnd, grid)
    rep = build_report(cmp_df, thr, bnd, time.time() - t0)
    (TABLES_DIR / "noarb_task1b_report.md").write_text(rep, encoding="utf-8")
    meta = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1), "n_boot": N_BOOT}
    (TABLES_DIR / "noarb_task1b_manifest.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
