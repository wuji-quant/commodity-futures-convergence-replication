"""
paper_research/src/figure_generator.py
================================================================================
Publication-grade 300 DPI matplotlib figure suite (PDF + PNG) for Phase 2.5.

Styling principles (Energy Economics / Journal of Futures Markets):
  - Clean white canvas, top/right spines removed, subtle horizontal gridlines
  - Okabe-Ito colorblind-safe palette paired with distinct line styles & markers
    for 100% grayscale print legibility
  - Zero overlapping labels; crisp vector PDF + 300 DPI raster PNG outputs
"""

from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _apply_academic_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 10.0,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#333333",
            "grid.color": "#D6D6D6",
            "grid.linewidth": 0.6,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return pdf_path, png_path


def _sig_stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


# ==============================================================================
# Figure 1: 2021-2026 OOS Cumulative Excess Return & Underwater Drawdown (VT10)
# ==============================================================================
def plot_figure1_oos_equity_drawdown(
    vt10_series_map: Dict[str, pd.Series],
    sharpe_map: Dict[str, float],
    out_dir: Path,
) -> Tuple[Path, Path]:
    _apply_academic_rcparams()

    specs = [
        ("D3_DiffOnly_Roll24", "D3 Diff-Only (Roll-24M)", "#004488", "-", 2.2, 5),
        ("D3_DiffOnly", "D3 Diff-Only (Expanding)", "#009988", "-", 1.85, 4),
        ("BM_BuyHold_EW", "Buy-and-Hold EW", "#555555", "--", 1.45, 3),
        ("BM_TSMOM_12M", "TSMOM (12-Month)", "#CC8800", "-.", 1.45, 3),
        ("D3_ResOnly", "D3 Resonance-Only", "#882255", ":", 1.65, 3),
        ("HF_BollRSI_15m", "15m High-Freq Control", "#CC3311", (0, (4, 1.8)), 1.55, 2),
    ]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.5, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.24}
    )

    ref_dates = None
    for key, label, color, ls, lw, zord in specs:
        s = vt10_series_map[key].sort_index()
        dt = pd.to_datetime(s.index)
        if ref_dates is None:
            ref_dates = dt
        eq = (1.0 + s.to_numpy(dtype=np.float64)).cumprod()
        cum_ret_pct = (eq - 1.0) * 100.0
        peak = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
        dd_pct = (eq / peak - 1.0) * 100.0

        sr_txt = f"{sharpe_map[key]:+.2f}"
        ax_top.plot(dt, cum_ret_pct, label=f"{label} (SR = {sr_txt})", color=color, linestyle=ls, linewidth=lw, zorder=zord)
        ax_bot.plot(dt, dd_pct, color=color, linestyle=ls, linewidth=lw * 0.92, zorder=zord)
        if key == "D3_DiffOnly_Roll24":
            ax_bot.fill_between(dt, dd_pct, 0.0, color=color, alpha=0.10, zorder=1)

    # Subtle vertical macro regime dividers
    reg_splits = [pd.Timestamp("2023-01-01"), pd.Timestamp("2025-01-01")]
    for sp in reg_splits:
        ax_top.axvline(sp, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
        ax_bot.axvline(sp, color="#888888", linestyle=":", linewidth=0.9, zorder=1)

    # Regime labels along top of upper panel & extra bottom headroom for legend
    y_hi = ax_top.get_ylim()[1]
    y_lo = ax_top.get_ylim()[0]
    y_span = y_hi - y_lo
    ax_top.set_ylim(y_lo - y_span * 0.14, y_hi + y_span * 0.12)
    y_lbl = ax_top.get_ylim()[1] - (ax_top.get_ylim()[1] - ax_top.get_ylim()[0]) * 0.04
    reg_centers = [
        (pd.Timestamp("2022-01-01"), "2021–2022\nInflation Cycle"),
        (pd.Timestamp("2024-01-01"), "2023–2024\nRange & Differentiation"),
        (pd.Timestamp("2025-12-01"), "2025–2026\nRecent Sample"),
    ]
    for cx, txt in reg_centers:
        ax_top.text(cx, y_lbl, txt, ha="center", va="top", fontsize=8.3, color="#444444", style="italic")

    ax_top.axhline(0.0, color="#222222", linewidth=0.75, zorder=1)
    ax_top.set_ylabel("Cumulative Excess Return (%)")
    ax_top.set_title("(a) Out-of-Sample Cumulative Excess Return (10% Vol-Targeted Track, 1x Fee + 2 Ticks)", loc="left", pad=8)
    ax_top.grid(True, axis="y", alpha=0.65)
    ax_top.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC", fontsize=8.0)

    ax_bot.axhline(0.0, color="#222222", linewidth=0.75, zorder=1)
    ax_bot.set_ylabel("Drawdown (%)")
    ax_bot.set_title("(b) Underwater Drawdown Profile (10% Vol-Targeted Track)", loc="left", pad=6)
    ax_bot.grid(True, axis="y", alpha=0.65)
    ax_bot.xaxis.set_major_locator(mdates.YearLocator())
    ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_bot.set_xlabel("Out-of-Sample Trading Year (12 Semi-Annual Walk-Forward Folds)")

    return _save_dual(fig, out_dir, "fig1_oos_equity_drawdown")


# ==============================================================================
# Figure 2: Module Ablation Marginal Delta-Sharpe + Friction Decay Stress Curve
# ==============================================================================
def plot_figure2_ablation_and_friction(
    df_b2: pd.DataFrame,
    df_c2: pd.DataFrame,
    df_f3: pd.DataFrame,
    out_dir: Path,
) -> Tuple[Path, Path]:
    _apply_academic_rcparams()

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.6, 5.0), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.25})

    # --- Panel (a): Module Ablation (D3_DiffOnly) ---
    sub_b2 = df_b2[(df_b2["base_model"] == "D3_DiffOnly") & (df_b2["ablation"] != "Full_Module")].copy()
    order_map = [
        ("wo_Macro_CrossBasket", "w/o Macro &\nCross-Basket"),
        ("wo_SyncRatio_Gate", "w/o SyncRatio\nRegime Gate"),
        ("wo_Volatility_VFR_Gate", "w/o Yang-Zhang\nVFR Gate"),
        ("wo_OI_Migration_Gate", "w/o OI Rollover\nMigration Gate"),
        ("wo_Holiday_Risk_Filter", "w/o Objective\nHoliday Filter"),
        ("Legacy_Hardcoded_Holiday", "Legacy Hardcoded\nCalendar*"),
    ]
    labels, vt_deltas, ew_deltas, bar_colors, bar_hatches = [], [], [], [], []
    for abl_key, lbl in order_map:
        row = sub_b2[sub_b2["ablation"] == abl_key].iloc[0]
        labels.append(lbl)
        vt_deltas.append(float(row["vt_delta_sr_vs_full"]))
        ew_deltas.append(float(row["ew_delta_sr_vs_full"]))
        if abl_key == "wo_Macro_CrossBasket":
            bar_colors.append("#CC3311")
            bar_hatches.append("")
        elif abl_key == "Legacy_Hardcoded_Holiday":
            bar_colors.append("#DDAA33")
            bar_hatches.append("///")
        else:
            bar_colors.append("#336699")
            bar_hatches.append("")

    y_pos = np.arange(len(labels))
    bars = ax_l.barh(y_pos, vt_deltas, height=0.56, color=bar_colors, edgecolor="#222222", linewidth=0.75, zorder=3)
    for bar, hch in zip(bars, bar_hatches):
        if hch:
            bar.set_hatch(hch)
    ax_l.scatter(ew_deltas, y_pos, color="white", edgecolor="#111111", marker="D", s=38, linewidth=1.2, zorder=5)

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    leg_handles = [
        Patch(facecolor="#336699", edgecolor="#222222", linewidth=0.75, label=r"VT10 Track ($\Delta\mathrm{SR}$)"),
        Patch(facecolor="#CC3311", edgecolor="#222222", linewidth=0.75, label="Core Cliff (w/o Macro)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor="#111111", markersize=6.2, markeredgewidth=1.2, label=r"EW Track ($\Delta\mathrm{SR}$)"),
    ]

    ax_l.axvline(0.0, color="#222222", linewidth=0.95, zorder=4)
    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels(labels)
    ax_l.invert_yaxis()
    ax_l.set_xlim(-0.98, 0.54)
    ax_l.set_xlabel(r"Marginal Sharpe Change vs. Full Module ($\Delta\mathrm{SR}$)")
    ax_l.set_title("(a) Module Ablation Impact (D3 Diff-Only)", loc="left", pad=8)
    ax_l.grid(True, axis="x", alpha=0.65)

    for yi, vd, ed in zip(y_pos, vt_deltas, ew_deltas):
        if vd < -0.25:
            ax_l.text(vd - 0.025, yi, f"{vd:+.3f}", va="center", ha="right", fontsize=8.5, fontweight="bold", color="#991100")
        elif vd < 0:
            ax_l.text(vd - 0.025, yi, f"{vd:+.3f}", va="center", ha="right", fontsize=8.4, color="#222222")
        else:
            ax_l.text(max(vd, ed) + 0.025, yi, f"{vd:+.3f} (VT10)", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#885500")

    ax_l.annotate(
        "*Spurious calendar mismatch\n (0/3 Spring Festival hits\n in 2021, 2023, 2024, 2026)",
        xy=(0.154, 5.0),
        xytext=(-0.94, 3.05),
        fontsize=7.6,
        color="#664400",
        style="italic",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFFDF2", ec="#CCAA55", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#886600", lw=0.9, connectionstyle="arc3,rad=0.10"),
    )
    ax_l.legend(handles=leg_handles, loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.9)

    # --- Panel (b): Friction Stress Decay (4H Differentiation vs 15m HF) ---
    fric_order = [
        ("1x_Friction_1Fee_1Tick", "1x\n(1F+1T)"),
        ("Base_Strict_1Fee_2Tick", "Base\n(1F+2T)"),
        ("2x_Friction_2Fee_2Tick", "2x\n(2F+2T)"),
        ("3x_Friction_3Fee_3Tick", "3x\n(3F+3T)"),
        ("Delay1Bar_1Fee_2Tick", "Delay\n+1 Bar"),
    ]
    x_idx = np.arange(len(fric_order))
    f_keys = [k for k, _ in fric_order]
    f_lbls = [l for _, l in fric_order]

    combined_c2 = pd.concat([df_c2, df_f3], ignore_index=True)
    line_specs = [
        ("D3_DiffOnly_Roll24", "D3 Diff-Only (Roll-24M, 4H)", "#004488", "-", "o", 2.1),
        ("D3_DiffOnly", "D3 Diff-Only (Expanding, 4H)", "#009988", "-", "s", 1.85),
        ("D3_DiffOnly_EqualWt", "D3 Diff-Only (Equal-Wt, 4H)", "#5588BB", "--", "^", 1.55),
        ("BM_Naive_Boll_4H", "Naive Bollinger (4H)", "#666666", "-.", "D", 1.45),
        ("HF_BollRSI_15m", "High-Freq Control (15m)", "#CC3311", ":", "X", 1.9),
    ]

    for s_key, lbl, color, ls, mk, lw in line_specs:
        sub = combined_c2[combined_c2["strategy"] == s_key].set_index("friction_scenario")
        ys = [float(sub.loc[fk, "vt_sharpe"]) for fk in f_keys]
        ax_r.plot(x_idx, ys, label=lbl, color=color, linestyle=ls, marker=mk, markersize=5.8, linewidth=lw, zorder=4)
        # Annotate 3x endpoint for key curves
        if s_key in ("D3_DiffOnly_Roll24", "HF_BollRSI_15m"):
            off_y = 0.14 if s_key == "D3_DiffOnly_Roll24" else -0.22
            ax_r.text(3.0, ys[3] + off_y, f"{ys[3]:+.2f}", ha="center", va="center", fontsize=8.3, fontweight="bold", color=color)

    ax_r.axhline(0.0, color="#222222", linewidth=0.9, zorder=2)
    ax_r.set_xticks(x_idx)
    ax_r.set_xticklabels(f_lbls)
    ax_r.set_ylim(-3.15, 1.25)
    ax_r.set_ylabel("Annualized Sharpe Ratio (VT10 Track)")
    ax_r.set_title("(b) Execution Friction & Latency Decay: 4H vs. 15m", loc="left", pad=8)
    ax_r.grid(True, axis="y", alpha=0.65)
    ax_r.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=8.1)

    return _save_dual(fig, out_dir, "fig2_ablation_and_friction")


# ==============================================================================
# Figure 3: Retail 10,000 RMB Account Equity vs. 7,500 RMB Survival Line
# ==============================================================================
def plot_figure3_retail_survival(
    retail_curves: Dict[str, dict],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """
    `retail_curves` expects keys:
      - "exp_on", "exp_off"   (D3_DiffOnly, 10k RMB, 9.5% Risk Gate ON / OFF)
      - "r24_on", "r24_off"   (D3_DiffOnly_Roll24, 10k RMB, 9.5% Risk Gate ON / OFF)
    Each value is the dict returned by `run_retail_stitched_oos` (including `daily_eq`).
    """
    _apply_academic_rcparams()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True, gridspec_kw={"wspace": 0.08})

    panels = [
        (ax1, "(a) D3 Diff-Only (Expanding WF): 10,000 RMB Account", retail_curves["exp_on"], retail_curves["exp_off"]),
        (ax2, "(b) D3 Diff-Only (Rolling-24M WF): 10,000 RMB Account", retail_curves["r24_on"], retail_curves["r24_off"]),
    ]

    all_vals = []
    for k in ("exp_on", "exp_off", "r24_on", "r24_off"):
        all_vals.extend([float(retail_curves[k]["daily_eq"].min()), float(retail_curves[k]["daily_eq"].max()), float(retail_curves[k]["min_eq_intrabar"])])
    y_min = min(3_400.0, min(all_vals) - 1_100.0)
    y_max = max(25_200.0, max(all_vals) + 4_800.0)

    for ax, title, r_on, r_off in panels:
        eq_on = r_on["daily_eq"].sort_index()
        eq_off = r_off["daily_eq"].sort_index()
        dt_on = pd.to_datetime(eq_on.index)
        dt_off = pd.to_datetime(eq_off.index)

        ax.axhspan(y_min, 7_500.0, color="#CC3311", alpha=0.07, zorder=1)
        ax.axhline(7_500.0, color="#AA1111", linestyle="--", linewidth=1.25, zorder=2, label="Survival Line (7,500 RMB)")
        ax.axhline(10_000.0, color="#777777", linestyle=":", linewidth=0.95, zorder=2, label="Initial Capital (10,000 RMB)")

        ax.plot(dt_on, eq_on.to_numpy(dtype=np.float64), color="#004488", linestyle="-", linewidth=2.0, zorder=4, label="9.5% Risk Gate ON")
        ax.plot(dt_off, eq_off.to_numpy(dtype=np.float64), color="#CC4411", linestyle="-.", linewidth=1.65, zorder=3, label="9.5% Risk Gate OFF")

        # Mark minimum intrabar breach cleanly pointing LEFT into open red-shaded area
        if r_off["broke_7500"]:
            idx_min = int(np.argmin(eq_off.to_numpy(dtype=np.float64)))
            ax.scatter([dt_off[idx_min]], [eq_off.iloc[idx_min]], color="#AA1111", marker="v", s=46, zorder=6)
            ax.annotate(
                f"Breach: {r_off['min_eq_intrabar']:,.0f} RMB (MaxDD {r_off['max_dd_pct']:.1f}%)",
                xy=(dt_off[idx_min], eq_off.iloc[idx_min]),
                xytext=(pd.Timestamp("2022-03-01"), 3_950.0),
                fontsize=7.9,
                color="#991100",
                fontweight="bold",
                ha="left",
                va="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7F6", ec="#CC8888", lw=0.65),
                arrowprops=dict(arrowstyle="->", color="#991100", lw=0.9, connectionstyle="arc3,rad=-0.08"),
            )

        stats_txt = (
            f"Gate ON: End {r_on['end_equity']:,.0f} RMB | Min {r_on['min_eq_intrabar']:,.0f}\n"
            f"  Idle {r_on['capital_idle_days_pct']:.1f}% | Capt. {r_on['signal_capture_pct']:.1f}% | CER($\\gamma$=5) {r_on['cer_gamma5_pct']:+.2f}%\n"
            f"Gate OFF: End {r_off['end_equity']:,.0f} RMB | Min {r_off['min_eq_intrabar']:,.0f}\n"
            f"  Idle {r_off['capital_idle_days_pct']:.1f}% | Capt. {r_off['signal_capture_pct']:.1f}% | CER($\\gamma$=5) {r_off['cer_gamma5_pct']:+.2f}%"
        )
        ax.text(
            0.025,
            0.975,
            stats_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.34", fc="white", ec="#BBBBBB", alpha=0.95, lw=0.75),
            zorder=7,
        )

        ax.set_title(title, loc="left", pad=8)
        ax.set_ylim(y_min, y_max)
        ax.grid(True, axis="y", alpha=0.6)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlabel("Out-of-Sample Trading Year")

    ax1.set_ylabel("Account Equity (RMB)")
    handles, labels_leg = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels_leg,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.075),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=8.6,
    )

    return _save_dual(fig, out_dir, "fig3_retail_10k_equity_survival")


# ==============================================================================
# Figure 4: Panel Predictive Regression Coefficients & 95% Driscoll-Kraay CIs
# ==============================================================================
def plot_figure4_panel_predictive_betas(
    df_e: pd.DataFrame,
    out_dir: Path,
) -> Tuple[Path, Path]:
    _apply_academic_rcparams()

    prim = df_e[df_e["spec"] == "Prior_Triggers_s046_z215"].copy()
    sub_4h = prim[prim["frequency"] == "4H"].sort_values("horizon_h")
    sub_1d = prim[prim["frequency"] == "1D"].sort_values("horizon_h")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.12})

    def _draw_panel(ax: plt.Axes, df_sub: pd.DataFrame, x_labels: list, title: str, xlabel: str) -> None:
        x = np.arange(len(df_sub), dtype=np.float64)
        dx = 0.16

        b1 = df_sub["beta1_div"].to_numpy(dtype=np.float64)
        e1_lo = b1 - df_sub["ci1_lo_dk"].to_numpy(dtype=np.float64)
        e1_hi = df_sub["ci1_hi_dk"].to_numpy(dtype=np.float64) - b1
        p1 = df_sub["p1_dk"].to_numpy(dtype=np.float64)

        b2 = df_sub["beta2_res"].to_numpy(dtype=np.float64)
        e2_lo = b2 - df_sub["ci2_lo_dk"].to_numpy(dtype=np.float64)
        e2_hi = df_sub["ci2_hi_dk"].to_numpy(dtype=np.float64) - b2
        p2 = df_sub["p2_dk"].to_numpy(dtype=np.float64)

        ax.axhline(0.0, color="#222222", linewidth=0.95, zorder=2)

        ax.errorbar(
            x - dx, b1, yerr=[e1_lo, e1_hi],
            fmt="-o", color="#004488", ecolor="#004488", elinewidth=1.45, capsize=4.0, capthick=1.2,
            markersize=6.4, linewidth=1.8, zorder=5,
            label=r"Divergence Signal ($\hat{\beta}_1$, 95% DK CI)",
        )
        ax.errorbar(
            x + dx, b2, yerr=[e2_lo, e2_hi],
            fmt="--s", color="#CC3311", ecolor="#CC3311", elinewidth=1.35, capsize=4.0, capthick=1.15,
            markersize=5.8, linewidth=1.55, markerfacecolor="white", markeredgewidth=1.4, zorder=4,
            label=r"Resonance Chase Signal ($\hat{\beta}_2$, 95% DK CI)",
        )

        # Annotate exact beta1 point estimates + significance stars slightly shifted left of red whiskers
        for xi, bv, hi_err, pv in zip(x - dx, b1, e1_hi, p1):
            st = _sig_stars(float(pv))
            lbl = f"{bv:+.2f}%{st}"
            ax.text(xi - 0.08, bv + hi_err + 0.14, lbl, ha="center", va="bottom", fontsize=8.3, fontweight="bold" if st else "normal", color="#003366")

        # Annotate beta2 below lower cap
        for xi, bv, lo_err, pv in zip(x + dx, b2, e2_lo, p2):
            st = _sig_stars(float(pv))
            lbl = f"{bv:+.2f}%{st}"
            ax.text(xi + 0.06, bv - lo_err - 0.16, lbl, ha="center", va="top", fontsize=7.8, color="#992211")

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlim(-0.58, len(df_sub) - 0.38)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", pad=8)
        ax.grid(True, axis="y", alpha=0.65)

    _draw_panel(
        ax1,
        sub_4h,
        ["h=1\n(4H / 0.5d)", "h=2\n(8H / 1d)", "h=4\n(2d)", "h=8\n(4d)"],
        "(a) Intraday 4H Panel (N = 14,840–14,868)",
        "Forecast Horizon (4H Bars)",
    )
    _draw_panel(
        ax2,
        sub_1d,
        ["h=1\n(1 Day)", "h=3\n(3 Days)", "h=5\n(5 Days)"],
        "(b) Daily Aggregated Panel (N = 7,628–7,644)",
        "Forecast Horizon (Trading Days)",
    )

    ax1.set_ylabel("Forward Excess Return Response (% per Signal)")
    ax1.set_ylim(-2.45, 3.85)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC", fontsize=8.4)
    ax2.text(
        0.04,
        0.96,
        "* p<0.10, ** p<0.05, *** p<0.01\n(Driscoll-Kraay 1998 HAC SEs)",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=8.1,
        style="italic",
        color="#444444",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CCCCCC", lw=0.7),
    )

    return _save_dual(fig, out_dir, "fig4_panel_predictive_betas")
