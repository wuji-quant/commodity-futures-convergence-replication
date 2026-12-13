"""
paper_research/src/latex_exporter.py
================================================================================
Automated journal-ready `booktabs` LaTeX three-line table exporter.
Reads verified CSV artifacts directly from `paper_research/outputs/tables/` and
writes clean `.tex` files to `paper_research/outputs/tables/latex/` with zero
manual transcription error.

Covers:
  Table A   : Main 12-Fold OOS Performance & Formal Statistical Inference
  Table B1  : Right-Tail Jackknife Fragility Audit (Ex-Top 1/3/5)
  Table B2  : Structural Module Ablation Study
  Table C1  : Cross-Commodity Weighting Scheme Sensitivity
  Table C2  : Transaction Cost & Execution Latency Stress Matrix
  Table C3  : Retail 1-Lot Indivisibility, Margin Drag & CRRA Welfare
  Table D   : Objective Exchange Statutory Long-Holiday Audit (2019-2026)
  Table E   : Panel Predictive Regressions (4H & 1D, Driscoll-Kraay HAC)
  Table F   : Rolling-24M (`D3_DiffOnly_Roll24`) Full Diagnostic Suite
  Table G   : Single-Commodity & Macro-Period Subsample Heterogeneity
"""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re
from typing import Dict, List

import pandas as pd


def _esc(text: object) -> str:
    s = str(text)
    s = s.replace("\u2014", "---").replace("\u2013", "--")
    s = s.replace("\\", r"\textbackslash{}")
    s = s.replace("_", r"\_")
    s = s.replace("%", r"\%")
    s = s.replace("&", r"\&")
    return s


def _stars(p: float) -> str:
    if p < 0.01:
        return "^{***}"
    if p < 0.05:
        return "^{**}"
    if p < 0.10:
        return "^{*}"
    return ""


def _fmt_num(val: float, dec: int = 2, signed: bool = False) -> str:
    if pd.isna(val):
        return "--"
    q = Decimal("1") if dec == 0 else Decimal("0." + "0" * (dec - 1) + "1")
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    if d == 0:
        d = Decimal("0").quantize(q)
    s = f"{d:,.{dec}f}"
    if signed and d >= 0 and not s.startswith("+"):
        s = "+" + s
    return s


def _wrap_table(
    caption: str,
    label: str,
    col_spec: str,
    header_lines: List[str],
    body_lines: List[str],
    notes: str,
    sideways: bool = False,
    font_cmd: str = r"\footnotesize",
    tabcolsep_pt: float = 4.0,
) -> str:
    ncols = len(re.findall(r"[lcrp]", col_spec))
    env = "sidewaystable" if (sideways or ncols >= 13) else "table"
    lines = [
        f"\\begin{{{env}}}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        font_cmd,
        f"\\setlength{{\\tabcolsep}}{{{tabcolsep_pt:g}pt}}",
        r"\begin{adjustbox}{max width=\textwidth}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
    ]
    lines.extend(header_lines)
    lines.append(r"\midrule")
    lines.extend(body_lines)
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{adjustbox}")
    if notes:
        lines.append(r"\par\vspace{4pt}")
        lines.append(r"\begin{minipage}{\textwidth}")
        lines.append(r"\footnotesize")
        lines.append(f"\\textit{{Notes:}} {notes}")
        lines.append(r"\end{minipage}")
    lines.append(f"\\end{{{env}}}")
    return "\n".join(lines) + "\n"


def _write_tex(out_dir: Path, filename: str, content: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / filename
    p.write_text(content, encoding="utf-8")
    return p


def export_all_latex_tables(tables_dir: Path, latex_dir: Path) -> Dict[str, Path]:
    exported: Dict[str, Path] = {}

    # --------------------------------------------------------------------------
    # Table A: Main 12-Fold OOS Performance
    # --------------------------------------------------------------------------
    df_a = pd.read_csv(tables_dir / "table_a_main_oos_performance.csv")
    hdr_a = [
        r" & & & \multicolumn{6}{c}{Equal-Weighted (EW) Excess Return Track} & \multicolumn{6}{c}{10\% Vol-Targeted (VT10) Track} \\",
        r"\cmidrule(lr){4-9} \cmidrule(lr){10-15}",
        r"Strategy & TF & Trades & Ann.Ret & SR & MaxDD & NW $t$ & SPA $p$ & DSR$_{50}$ & Ann.Ret & SR & MaxDD & NW $t$ & LW $p_0$ & SPA $p$ \\",
    ]
    body_a = []
    for r in df_a.itertuples(index=False):
        st_e = _stars(float(r.ew_nw_p))
        st_v = _stars(float(r.vt_nw_p))
        body_a.append(
            f"{_esc(r.strategy)} & {r.timeframe} & {int(r.trades)} & "
            f"{_fmt_num(r.ew_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.ew_sharpe, 3, True)} & {_fmt_num(r.ew_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.ew_nw_t, 2, True)}{st_e}$ & {_fmt_num(r.ew_spa_p_vs_zero, 4)} & {_fmt_num(r.ew_dsr_n50, 3)} & "
            f"{_fmt_num(r.vt_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.vt_sharpe, 3, True)} & {_fmt_num(r.vt_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.vt_nw_t, 2, True)}{st_v}$ & {_fmt_num(r.vt_lw_p_vs_zero, 4)} & {_fmt_num(r.vt_spa_p_vs_zero, 4)} \\\\"
        )
    exported["Table_A"] = _write_tex(
        latex_dir,
        "table_a_main_oos.tex",
        _wrap_table(
            "Out-of-Sample Performance and Formal Statistical Inference (12 Semi-Annual Folds, 2021--2026)",
            "tab:main_oos",
            "lcr rrrrrr rrrrrr",
            hdr_a,
            body_a,
            r"Fully-collateralized excess returns evaluated under unified $t\to t+1$ open execution with strict 1$\times$ exchange commission + 2 ticks/side slippage across tradable futures (MA, M, RB, FU; $N=1{,}426$ OOS trading days). NW $t$ denotes Newey-West (1987) HAC $t$-statistics; LW $p_0$ denotes Ledoit-Wolf (2008) CBB $p$-values ($B=5{,}000$) against zero Sharpe; SPA $p$ denotes Hansen (2005) consistent SPA $p$-values against zero; DSR$_{50}$ reports Bailey-L\'{o}pez de Prado (2014) Deflated Sharpe Ratio at $N_{\text{trials}}=50$. $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.",
            sideways=True,
            font_cmd=r"\scriptsize",
            tabcolsep_pt=3.5,
        ),
    )

    # --------------------------------------------------------------------------
    # Table B1: Jackknife Right-Tail Audit
    # --------------------------------------------------------------------------
    df_b1 = pd.read_csv(tables_dir / "table_b1_jackknife_right_tail.csv")
    hdr_b1 = [
        r" & & & \multicolumn{4}{c}{Equal-Weighted (EW)} & \multicolumn{4}{c}{10\% Vol-Targeted (VT10)} \\",
        r"\cmidrule(lr){4-7} \cmidrule(lr){8-11}",
        r"Strategy & Sample & Rem. Trades & Ann.Ret & SR & MaxDD & NW $t$ & Ann.Ret & SR & MaxDD & NW $t$ \\",
    ]
    body_b1 = []
    prev_s = None
    for r in df_b1.itertuples(index=False):
        if prev_s is not None and r.strategy != prev_s:
            body_b1.append(r"\addlinespace")
        prev_s = r.strategy
        body_b1.append(
            f"{_esc(r.strategy)} & {_esc(r.jackknife_sample)} & {int(r.remaining_trades)} & "
            f"{_fmt_num(r.ew_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.ew_sharpe, 3, True)} & {_fmt_num(r.ew_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.ew_nw_t, 2, True)}{_stars(float(r.ew_nw_p))}$ & "
            f"{_fmt_num(r.vt_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.vt_sharpe, 3, True)} & {_fmt_num(r.vt_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.vt_nw_t, 2, True)}{_stars(float(r.vt_nw_p))}$ \\\\"
        )
    exported["Table_B1"] = _write_tex(
        latex_dir,
        "table_b1_jackknife.tex",
        _wrap_table(
            "Right-Tail Fragility Audit: Top-K Trade Jackknife Removal (2021--2026 OOS)",
            "tab:jackknife",
            "llr rrrr rrrr",
            hdr_b1,
            body_b1,
            r"Reconstructs exact OOS daily excess returns and causal VT10 trajectories after zeroing out the top $K \in \{1, 3, 5\}$ winning OOS trades ranked by realized trade excess return.",
        ),
    )

    # --------------------------------------------------------------------------
    # Table B2: Module Ablation Study
    # --------------------------------------------------------------------------
    df_b2 = pd.read_csv(tables_dir / "table_b2_module_ablation.csv")
    hdr_b2 = [
        r" & & & \multicolumn{5}{c}{Equal-Weighted (EW)} & \multicolumn{5}{c}{10\% Vol-Targeted (VT10)} \\",
        r"\cmidrule(lr){4-8} \cmidrule(lr){9-13}",
        r"Base Model & Ablation & Trades & Ann.Ret & SR & $\Delta$SR & LW $p$ & MaxDD & Ann.Ret & SR & $\Delta$SR & LW $p$ & MaxDD \\",
    ]
    body_b2 = []
    prev_m = None
    for r in df_b2.itertuples(index=False):
        if prev_m is not None and r.base_model != prev_m:
            body_b2.append(r"\midrule")
        prev_m = r.base_model
        body_b2.append(
            f"{_esc(r.base_model)} & {_esc(r.ablation)} & {int(r.trades)} & "
            f"{_fmt_num(r.ew_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.ew_sharpe, 3, True)} & {_fmt_num(r.ew_delta_sr_vs_full, 3, True)} & "
            f"{_fmt_num(r.ew_lw_p_vs_full, 4)} & {_fmt_num(r.ew_max_dd_pct, 2)}\\% & "
            f"{_fmt_num(r.vt_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.vt_sharpe, 3, True)} & {_fmt_num(r.vt_delta_sr_vs_full, 3, True)} & "
            f"{_fmt_num(r.vt_lw_p_vs_full, 4)} & {_fmt_num(r.vt_max_dd_pct, 2)}\\% \\\\"
        )
    exported["Table_B2"] = _write_tex(
        latex_dir,
        "table_b2_ablation.tex",
        _wrap_table(
            "Structural Module Ablation Analysis (12-Fold Expanding Walk-Forward OOS)",
            "tab:ablation",
            "llr rrrrr rrrrr",
            hdr_b2,
            body_b2,
            r"Each ablation disables exactly one structural component while keeping the walk-forward selection protocol identical. $\Delta$SR and Ledoit-Wolf $p$-values compare each ablated variant against its respective \texttt{Full\_Module} specification.",
            sideways=True,
        ),
    )

    # --------------------------------------------------------------------------
    # Table C1: Weighting Scheme Sensitivity
    # --------------------------------------------------------------------------
    df_c1 = pd.read_csv(tables_dir / "table_c1_weight_sensitivity.csv")
    hdr_c1 = [
        r" & & & \multicolumn{5}{c}{Equal-Weighted (EW)} & \multicolumn{4}{c}{10\% Vol-Targeted (VT10)} \\",
        r"\cmidrule(lr){4-8} \cmidrule(lr){9-12}",
        r"Base Model & Weight Scheme & Trades & Ann.Ret & SR & MaxDD & NW $t$ & LW $p_{\text{prior}}$ & Ann.Ret & SR & MaxDD & NW $t$ \\",
    ]
    body_c1 = []
    prev_m = None
    for r in df_c1.itertuples(index=False):
        if prev_m is not None and r.base_model != prev_m:
            body_c1.append(r"\midrule")
        prev_m = r.base_model
        body_c1.append(
            f"{_esc(r.base_model)} & {_esc(r.weight_scheme)} & {int(r.trades)} & "
            f"{_fmt_num(r.ew_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.ew_sharpe, 3, True)} & {_fmt_num(r.ew_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.ew_nw_t, 2, True)}{_stars(float(r.ew_nw_p))}$ & {_fmt_num(r.ew_lw_p_vs_prior, 4)} & "
            f"{_fmt_num(r.vt_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.vt_sharpe, 3, True)} & {_fmt_num(r.vt_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.vt_nw_t, 2, True)}{_stars(float(r.vt_nw_p))}$ \\\\"
        )
    exported["Table_C1"] = _write_tex(
        latex_dir,
        "table_c1_weights.tex",
        _wrap_table(
            "Cross-Commodity Basket Weighting Scheme Sensitivity (Prior vs. Equal vs. In-Sample Data-Driven)",
            "tab:weights",
            "llr rrrrr rrrr",
            hdr_c1,
            body_c1,
            r"Compares economic prior sector weights (\texttt{prior}) against parameter-free equal weights (\texttt{equal}) and strictly in-sample estimated leave-self-out \texttt{rolling\_ols}, \texttt{rolling\_ridge}, and 2-PC \texttt{rolling\_pca} regression weights. LW $p_{\text{prior}}$ tests Sharpe equality against \texttt{prior}.",
            font_cmd=r"\scriptsize",
            tabcolsep_pt=3.5,
        ),
    )

    # --------------------------------------------------------------------------
    # Table C2: Transaction Cost & Delay Stress Matrix
    # --------------------------------------------------------------------------
    df_c2 = pd.read_csv(tables_dir / "table_c2_friction_stress_test.csv")
    hdr_c2 = [
        r" & & & \multicolumn{4}{c}{Equal-Weighted (EW)} & \multicolumn{4}{c}{10\% Vol-Targeted (VT10)} \\",
        r"\cmidrule(lr){4-7} \cmidrule(lr){8-11}",
        r"Strategy & Friction Scenario & Trades & Ann.Ret & SR & MaxDD & NW $t$ & Ann.Ret & SR & MaxDD & NW $t$ \\",
    ]
    body_c2 = []
    prev_s = None
    for r in df_c2.itertuples(index=False):
        if prev_s is not None and r.strategy != prev_s:
            body_c2.append(r"\addlinespace")
        prev_s = r.strategy
        body_c2.append(
            f"{_esc(r.strategy)} & {_esc(r.friction_scenario)} & {int(r.trades)} & "
            f"{_fmt_num(r.ew_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.ew_sharpe, 3, True)} & {_fmt_num(r.ew_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.ew_nw_t, 2, True)}{_stars(float(r.ew_nw_p))}$ & "
            f"{_fmt_num(r.vt_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.vt_sharpe, 3, True)} & {_fmt_num(r.vt_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.vt_nw_t, 2, True)}{_stars(float(r.vt_nw_p))}$ \\\\"
        )
    exported["Table_C2"] = _write_tex(
        latex_dir,
        "table_c2_friction.tex",
        _wrap_table(
            "Execution Friction and Signal-Delay Stress Test (Frozen 12-Fold OOS Signals)",
            "tab:friction",
            "llr rrrr rrrr",
            hdr_c2,
            body_c2,
            r"Re-evaluates frozen OOS signals under 1$\times$ (1Fee+1Tick), strict baseline (1Fee+2Ticks), 2$\times$ (2Fee+2Ticks), 3$\times$ (3Fee+3Ticks), and +1-bar execution latency (Delay1Bar).",
        ),
    )

    # --------------------------------------------------------------------------
    # Table C3: Retail Lot-Size Indivisibility & Margin Drag
    # --------------------------------------------------------------------------
    df_c3 = pd.read_csv(tables_dir / "table_c3_retail_lot_indivisibility.csv")
    hdr_c3 = [
        r"Strategy & Init (RMB) & Gate & End Eq. & Trades & CAGR & SR & MaxDD & Min Eq. & Idle\% & Capt.\% & CER$_{\gamma=5}$ \\",
    ]
    body_c3 = []
    for r in df_c3.itertuples(index=False):
        gate_s = "ON" if bool(r.risk_budget_gate_9_5pct) else "OFF"
        body_c3.append(
            f"{_esc(r.strategy)} & {int(r.init_equity_rmb):,d} & {gate_s} & "
            f"{_fmt_num(r.retail_end_eq_rmb, 0)} & {int(r.retail_trades)} & "
            f"{_fmt_num(r.retail_cagr_pct, 2, True)}\\% & {_fmt_num(r.retail_sharpe, 3, True)} & "
            f"{_fmt_num(r.retail_max_dd_pct, 2)}\\% & {_fmt_num(r.retail_min_eq_intrabar, 0)} & "
            f"{_fmt_num(r.capital_idle_days_pct, 1)}\\% & {_fmt_num(r.signal_capture_pct, 1)}\\% & "
            f"{_fmt_num(r.cer_gamma5_pct, 2, True)}\\% \\\\"
        )
    exported["Table_C3"] = _write_tex(
        latex_dir,
        "table_c3_retail.tex",
        _wrap_table(
            "Retail Margin Constraints, Lot-Size Indivisibility, and CRRA Certainty Equivalent Return (2021--2026 OOS)",
            "tab:retail",
            "lrc rrrrrrrrr",
            hdr_c3,
            body_c3,
            r"Discrete 1-lot mutually-exclusive portfolio simulation under broker margin caps (85\% hard, 78\% pre-trade). \texttt{Gate} indicates the 9.5\% pre-trade stop-loss risk budget filter. Min Eq. reports worst intrabar equity versus the 7,500 RMB survival line. CER$_{\gamma=5}$ denotes annualized CRRA Certainty Equivalent Return at relative risk aversion $\gamma=5$.",
            sideways=True,
        ),
    )

    # --------------------------------------------------------------------------
    # Table D: Objective Statutory Holiday Calendar Audit (2019-2026)
    # --------------------------------------------------------------------------
    df_d = pd.read_csv(tables_dir / "table_d_holiday_filter_dates_2019_2026.csv")
    hdr_d = [
        r"Year & Holiday & Last Pre-TD & First Post-TD & Closed Days & Pre-$K=3$ Blocked Dates & Legacy Hits \\",
    ]
    body_d = []
    for r in df_d.itertuples(index=False):
        body_d.append(
            f"{int(r.year)} & {_esc(r.holiday_name)} & {r.last_td_before} & {r.first_td_after} & "
            f"{int(r.closed_calendar_days)} & {_esc(str(r.pre_k3_dates).replace('|', ', '))} & {int(r.legacy_matched_days)}/3 \\\\"
        )
    exported["Table_D"] = _write_tex(
        latex_dir,
        "table_d_holidays.tex",
        _wrap_table(
            "Objective Exchange Statutory Long-Holiday Calendar Audit vs. Legacy Hardcoded Windows (2019--2026)",
            "tab:holidays",
            "rlccclc",
            hdr_d,
            body_d,
            r"Statutory long holidays are detected purely from published annual exchange calendars where consecutive closed calendar days $\ge 5$, blocking new entries over the final $K=3$ trading days prior to closure. Legacy Hits counts how many of the 3 pre-holiday trading days overlapped legacy fixed Gregorian windows.",
        ),
    )

    # --------------------------------------------------------------------------
    # Table E: Panel Predictive Regressions (4H & 1D, Driscoll-Kraay HAC)
    # --------------------------------------------------------------------------
    df_e = pd.read_csv(tables_dir / "table_e_panel_predictive_regressions.csv")
    hdr_e = [
        r" & & & \multicolumn{3}{c}{Differentiation ($\hat{\beta}_1$)} & \multicolumn{3}{c}{Resonance ($\hat{\beta}_2$)} & \multicolumn{2}{c}{$\hat{\beta}_1 - \hat{\beta}_2$} & \\",
        r"\cmidrule(lr){4-6} \cmidrule(lr){7-9} \cmidrule(lr){10-11}",
        r"Specification / Freq. & Horizon & $N_{\text{obs}}$ & $\hat{\beta}_1$ (\%) & DK~$t$ & NW~$t$ & $\hat{\beta}_2$ (\%) & DK~$t$ & NW~$t$ & Diff. (\%) & DK~$p$ & Within $R^2$ (\%) \\",
    ]
    body_e = []
    panel_titles = {
        "Prior_Triggers_s046_z215": r"\multicolumn{12}{l}{\textit{Panel A: Primary Discrete D3 Triggers (Prior Weights, $\text{Sync}<0.46, |z|\ge 2.15$)}} \\",
        "Prior_ContScore_s046": r"\multicolumn{12}{l}{\textit{Panel B: Continuous Linear Factor Scores (1-SD Scaled, No Discrete Dislocation Cutoff)}} \\",
        "EqualWt_Triggers_s046_z215": r"\multicolumn{12}{l}{\textit{Panel C1: Robustness --- Parameter-Free Equal-Weight Basket Triggers ($\text{Sync}<0.46, |z|\ge 2.15$)}} \\",
        "Prior_Triggers_s042_z190": r"\multicolumn{12}{l}{\textit{Panel C2: Robustness --- Alternative Grid Corner Triggers ($\text{Sync}<0.42, |z|\ge 1.90$)}} \\",
    }
    for sp_key in ("Prior_Triggers_s046_z215", "Prior_ContScore_s046", "EqualWt_Triggers_s046_z215", "Prior_Triggers_s042_z190"):
        sub = df_e[df_e["spec"] == sp_key]
        if len(sub) == 0:
            continue
        if len(body_e) > 0:
            body_e.append(r"\midrule")
        body_e.append(panel_titles[sp_key])
        for r in sub.itertuples(index=False):
            st1 = _stars(float(r.p1_dk))
            st2 = _stars(float(r.p2_dk))
            body_e.append(
                f"\\quad {r.frequency} Panel & {_esc(r.horizon_label)} & {int(r.n_obs):,d} & "
                f"${_fmt_num(r.beta1_div, 3, True)}{st1}$ & {_fmt_num(r.t1_dk, 2, True)} & {_fmt_num(r.t1_nw, 2, True)} & "
                f"${_fmt_num(r.beta2_res, 3, True)}{st2}$ & {_fmt_num(r.t2_dk, 2, True)} & {_fmt_num(r.t2_nw, 2, True)} & "
                f"{_fmt_num(r.diff_b1_minus_b2, 3, True)} & {_fmt_num(r.diff_p_dk, 4)} & {_fmt_num(r.r2_within_pct, 3)} \\\\"
            )
    exported["Table_E"] = _write_tex(
        latex_dir,
        "table_e_panel_predictive.tex",
        _wrap_table(
            "Panel Predictive Regressions: Cross-Market Differentiation vs. Macro Resonance Signals (2018--2026)",
            "tab:panel_predictive",
            "llr rrr rrr rrr",
            hdr_e,
            body_e,
            r"Estimates entity fixed-effects regressions $r_{i,t\to t+h}^{\text{ex}} = \alpha_i + \beta_1 \text{DivSignal}_{i,t} + \beta_2 \text{ResSignal}_{i,t} + \gamma'\text{Controls}_{i,t} + \varepsilon_{i,t+h}$ across MA, M, RB, and FU (2018-12-26 to 2026-11-23). Dependent variables are rollover-free forward excess returns in percentage points (\%). Controls include lagged own returns (1-bar and 4-bar on 4H; 1-day and 5-day on 1D), rolling realized volatility, log relative volume, and 5-day same-contract OI change. DK $t$ reports Driscoll-Kraay (1998) HAC $t$-statistics with Bartlett lag $L=\max(h, \lfloor 4(T/100)^{2/9}\rfloor)$; NW $t$ reports entity-level Newey-West HAC $t$-statistics. $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.",
            font_cmd=r"\scriptsize",
            tabcolsep_pt=3.5,
        ),
    )

    # --------------------------------------------------------------------------
    # Table F: D3_DiffOnly_Roll24 Complete Diagnostic Suite (F1 + F2 + F3 + F4)
    # --------------------------------------------------------------------------
    df_f1 = pd.read_csv(tables_dir / "table_f1_roll24_jackknife.csv")
    df_f2 = pd.read_csv(tables_dir / "table_f2_roll24_weights.csv")
    df_f3 = pd.read_csv(tables_dir / "table_f3_roll24_friction.csv")
    df_f4 = pd.read_csv(tables_dir / "table_f4_roll24_retail.csv")

    hdr_f = [
        r" & & \multicolumn{4}{c}{Equal-Weighted (EW)} & \multicolumn{4}{c}{10\% Vol-Targeted (VT10)} \\",
        r"\cmidrule(lr){3-6} \cmidrule(lr){7-10}",
        r"Diagnostic Specification & Trades & Ann.Ret & SR & MaxDD & NW $t$ & Ann.Ret & SR & MaxDD & NW $t$ \\",
    ]
    body_f = [r"\multicolumn{10}{l}{\textit{Panel A: Right-Tail Trade Jackknife (Ex-Top 1 / 3 / 5 Winners)}} \\"]
    for r in df_f1.itertuples(index=False):
        body_f.append(
            f"\\quad {_esc(r.jackknife_sample)} & {int(r.remaining_trades)} & "
            f"{_fmt_num(r.ew_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.ew_sharpe, 3, True)} & {_fmt_num(r.ew_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.ew_nw_t, 2, True)}{_stars(float(r.ew_nw_p))}$ & "
            f"{_fmt_num(r.vt_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.vt_sharpe, 3, True)} & {_fmt_num(r.vt_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.vt_nw_t, 2, True)}{_stars(float(r.vt_nw_p))}$ \\\\"
        )
    body_f.append(r"\midrule")
    body_f.append(r"\multicolumn{10}{l}{\textit{Panel B: Cross-Commodity Weighting Scheme Sensitivity}} \\")
    for r in df_f2.itertuples(index=False):
        body_f.append(
            f"\\quad Weight: {_esc(r.weight_scheme)} & {int(r.trades)} & "
            f"{_fmt_num(r.ew_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.ew_sharpe, 3, True)} & {_fmt_num(r.ew_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.ew_nw_t, 2, True)}{_stars(float(r.ew_nw_p))}$ & "
            f"{_fmt_num(r.vt_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.vt_sharpe, 3, True)} & {_fmt_num(r.vt_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.vt_nw_t, 2, True)}{_stars(float(r.vt_nw_p))}$ \\\\"
        )
    body_f.append(r"\midrule")
    body_f.append(r"\multicolumn{10}{l}{\textit{Panel C: Transaction Cost \& Execution Delay Stress Test}} \\")
    for r in df_f3.itertuples(index=False):
        body_f.append(
            f"\\quad {_esc(r.friction_scenario)} & {int(r.trades)} & "
            f"{_fmt_num(r.ew_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.ew_sharpe, 3, True)} & {_fmt_num(r.ew_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.ew_nw_t, 2, True)}{_stars(float(r.ew_nw_p))}$ & "
            f"{_fmt_num(r.vt_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.vt_sharpe, 3, True)} & {_fmt_num(r.vt_max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.vt_nw_t, 2, True)}{_stars(float(r.vt_nw_p))}$ \\\\"
        )
    body_f.append(r"\midrule")
    body_f.append(r"\multicolumn{10}{l}{\textit{Panel D: Retail 1-Lot Constraint Summary (10,000 RMB and 8,369 RMB Accounts)}} \\")
    body_f.append(r"\quad Account / Gate & Trades & End Eq. & CAGR & SR & MaxDD & Min Eq. & Idle\% & Capt.\% & CER$_{\gamma=5}$ \\")
    body_f.append(r"\cmidrule(lr){1-10}")
    for r in df_f4.itertuples(index=False):
        gs = "Gate ON" if bool(r.risk_budget_gate_9_5pct) else "Gate OFF"
        body_f.append(
            f"\\quad {int(r.init_equity_rmb):,d} RMB ({gs}) & {int(r.retail_trades)} & "
            f"{_fmt_num(r.retail_end_eq_rmb, 0)} & {_fmt_num(r.retail_cagr_pct, 2, True)}\\% & "
            f"{_fmt_num(r.retail_sharpe, 3, True)} & {_fmt_num(r.retail_max_dd_pct, 2)}\\% & "
            f"{_fmt_num(r.retail_min_eq_intrabar, 0)} & {_fmt_num(r.capital_idle_days_pct, 1)}\\% & "
            f"{_fmt_num(r.signal_capture_pct, 1)}\\% & {_fmt_num(r.cer_gamma5_pct, 2, True)}\\% \\\\"
        )
    exported["Table_F"] = _write_tex(
        latex_dir,
        "table_f_roll24_diagnostics.tex",
        _wrap_table(
            "Complete Robustness Diagnostics for Rolling-24M Walk-Forward Differentiation Strategy (D3\\_DiffOnly\\_Roll24)",
            "tab:roll24_diag",
            "lr rrrr rrrr",
            hdr_f,
            body_f,
            r"Full diagnostic suite mirroring Tables~\ref{tab:jackknife}, \ref{tab:weights}, \ref{tab:friction}, and \ref{tab:retail} for \texttt{D3\_DiffOnly\_Roll24}, which restricts each fold's in-sample parameter selection window to the trailing 24 calendar months ($\max(\text{train\_end}-24\text{M}+1\text{d}, \text{2019-03-15})$) rather than the full expanding history from 2019-03-15. $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.",
        ),
    )

    # --------------------------------------------------------------------------
    # Table G: Single-Commodity & Macro-Period Subsample Heterogeneity
    # --------------------------------------------------------------------------
    df_g1 = pd.read_csv(tables_dir / "table_g1_commodity_heterogeneity.csv")
    df_g2 = pd.read_csv(tables_dir / "table_g2_macro_regime_subperiods.csv")

    hdr_g = [
        r"Group / Strategy & Subsample & Trades & EW Ann.Ret & EW SR & EW MaxDD & EW NW $t$ & VT10 Ann.Ret & VT10 SR & VT10 MaxDD \\",
    ]
    body_g = [r"\multicolumn{10}{l}{\textit{Panel A: Single-Commodity Attribution (12-Fold OOS, 2021--2026; Single-Asset Unlevered Track)}} \\"]
    for r in df_g1.itertuples(index=False):
        body_g.append(
            f"\\quad {_esc(r.strategy)} & {r.product} ({_esc(r.commodity_name)}) & {int(r.trades)} & "
            f"{_fmt_num(r.ann_ret_pct, 2, True)}\\% & {_fmt_num(r.sharpe, 3, True)} & {_fmt_num(r.max_dd_pct, 2)}\\% & "
            f"${_fmt_num(r.nw_t, 2, True)}{_stars(float(r.nw_p))}$ & -- & -- & -- \\\\"
        )
    body_g.append(r"\midrule")
    body_g.append(r"\multicolumn{10}{l}{\textit{Panel B: Macro-Regime Subsample Decomposition (Portfolio EW \& VT10 Tracks)}} \\")
    for reg_key in ("2021-2022_Inflation", "2023-2024_Range_Diff", "2025-2026_Recent"):
        sub = df_g2[df_g2["regime"] == reg_key]
        if len(sub) == 0:
            continue
        if reg_key != "2021-2022_Inflation":
            body_g.append(r"\addlinespace")
        for r in sub.itertuples(index=False):
            body_g.append(
                f"\\quad {_esc(r.strategy)} & {_esc(r.regime_label)} & {int(r.trades)} & "
                f"{_fmt_num(r.ew_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.ew_sharpe, 3, True)} & {_fmt_num(r.ew_max_dd_pct, 2)}\\% & "
                f"${_fmt_num(r.ew_nw_t, 2, True)}{_stars(float(r.ew_nw_p))}$ & "
                f"{_fmt_num(r.vt_ann_ret_pct, 2, True)}\\% & {_fmt_num(r.vt_sharpe, 3, True)} & {_fmt_num(r.vt_max_dd_pct, 2)}\\% \\\\"
            )
    n_reg = {
        k: int(df_g2.loc[df_g2["regime"] == k, "n_days"].iloc[0])
        for k in ("2021-2022_Inflation", "2023-2024_Range_Diff", "2025-2026_Recent")
        if (df_g2["regime"] == k).any()
    }
    exported["Table_G"] = _write_tex(
        latex_dir,
        "table_g_heterogeneity.tex",
        _wrap_table(
            "Cross-Commodity Attribution and Macro-Regime Subsample Heterogeneity (2021--2026 OOS)",
            "tab:heterogeneity",
            "llr rrrr rrr",
            hdr_g,
            body_g,
            f"Panel A decomposes 12-fold OOS unlevered excess returns across each of the four tradable commodities (MA, M, RB, FU). Panel B partitions the 2021--2026 OOS horizon into three distinct macro regimes: 2021--2022 commodity inflation cycle ($N={n_reg.get('2021-2022_Inflation', 0)}$ days), 2023--2024 range-bound differentiation ($N={n_reg.get('2023-2024_Range_Diff', 0)}$ days), and 2025--2026 recent sample ($N={n_reg.get('2025-2026_Recent', 0)}$ days). $^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$.",
        ),
    )

    return exported


if __name__ == "__main__":
    _paper_dir = Path(__file__).resolve().parent.parent
    _tables_dir = _paper_dir / "outputs" / "tables"
    _latex_dir = _tables_dir / "latex"
    out = export_all_latex_tables(_tables_dir, _latex_dir)
    print(f"Exported {len(out)} booktabs LaTeX tables to {_latex_dir}")
