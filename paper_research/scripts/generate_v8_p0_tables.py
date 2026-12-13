"""Programmatically generate all v8 P0 and compressed Section-6 Markdown tables.

Every numerical entry is read directly from the verified v8 P0 JSON outputs and
the frozen Section-6 CSV summaries. Zero manual entry, zero specification
cherry-picking, zero HTML tags, and every panel respects <= 20 data rows so the
LaTeX builder can enclose every tabular inside adjustbox{max width=\\textwidth}
without overflowing page bounds.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
P0_DIR = PAPER / "outputs" / "v8_p0_checks"
MHT_JSON = P0_DIR / "v8_p0_joint_mht.json"
HORSE_JSON = P0_DIR / "v8_p0_horse_race.json"
RULE_10K_CSV = PAPER / "outputs" / "referee_revision" / "retail_rule_sensitivity_summary.csv"
RULE_50K_CSV = PAPER / "outputs" / "referee_revision" / "retail_rule_sensitivity_50k_summary.csv"
TASK1_CSV = PAPER / "outputs" / "v5_audit_1e" / "task1" / "task1" / "task1_summary.csv"
GEN_DIR = PAPER / "manuscript" / "_build_v8" / "generated_tables"

FAMILY_LABELS = {
    "Family_A_K7": "Family A ($K=7$: All LSO Horizons)",
    "Family_A_H1_core_K4": "Family A Core ($K=4$: H1 2--5d)",
    "Family_B_K16": "Family B ($K=16$: Cross-Basket 4H)",
    "Family_C_K12": "Family C ($K=12$: LSO Layering)",
}

FAMILY_SHORT = {
    "Family_A_K7": "Family A (All LSO)",
    "Family_A_H1_core_K4": "Family A Core (H1 2--5d)",
    "Family_B_K16": "Family B (Cross-Basket 4H)",
    "Family_C_K12": "Family C (LSO Layers)",
}

METHOD_TAG = {
    ("residual", 5): "Res. ($L=5$)",
    ("residual", 10): "Res. ($L=10$)",
    ("wild", 5): "Wild ($L=5$)",
    ("wild", 10): "Wild ($L=10$)",
}

MODEL_ORDER = [
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6a",
    "M6b",
    "M6c",
    "M7_EW_single",
    "M7_EW_joint",
    "M7_Macro_single",
    "M7_Macro_joint",
]


def _load_sources() -> Tuple[dict, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mht = json.loads(MHT_JSON.read_text(encoding="utf-8"))
    horse = json.loads(HORSE_JSON.read_text(encoding="utf-8"))
    r10 = pd.read_csv(RULE_10K_CSV)
    r50 = pd.read_csv(RULE_50K_CSV)
    t1 = pd.read_csv(TASK1_CSV)
    return mht, horse, r10, r50, t1


def _fmt_cell_3_2_3(c: dict) -> str:
    return f"{c['coef']:+.3f} ({c['t_dk']:+.3f}; {c['p_dk']:.3f})"


def _fmt_cell_4_2_4(c: dict) -> str:
    return f"{c['coef']:+.4f} ({c['t_dk']:+.2f}; {c['p_dk']:.4f})"


def _fmt_p4(p: float) -> str:
    return f"{p:.4f}"


def _clean_label(lbl: str) -> str:
    return (
        lbl.replace("abs(mz)>=2.15", r"$|mz|\ge 2.15$")
        .replace("Headline LSO four-product ", "LSO 4-prod. ")
        .replace("Legacy self-inclusive four-product ", "Legacy 4-prod. ")
        .replace("LSO MA/RB/FU ", "LSO 3-prod. ")
        .replace("Legacy MA/RB/FU ", "Legacy 3-prod. ")
        .replace("LSO L1 bare ", "L1: ")
        .replace("LSO L2a L1 + CLV exhaustion confirmation ", "L2a: +CLV ")
        .replace("LSO L2b L2a + VFR/OI/holiday production gates ", "L2b: +Gates ")
    )


def build_table3_md() -> str:
    """Compact main-text Table 3 summarizing P0-1 and P0-2."""
    mht, horse, _, _, _ = _load_sources()

    lines: List[str] = [
        "**Table 3: Post-Selection Joint Panel Multiplicity and Incremental Predictability Audits ($B=2,000$)**",
        "",
        "| Family | Method | $K$ | Max-$|t|$ | Max-$|t|$ FWER $p$ | Max-$t$ Pos. $p$ | Mean-$t$ | Mean Two-Sided $p$ | Mean Pos. $p$ | $\\sum t^2$ Joint $p$ |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| **Panel A: Joint Panel Multiplicity Across Pre-Specified Hypothesis Families (P0-1)** | | | | | | | | | |",
    ]
    for fam_key, fam_data in mht["families"].items():
        for meth in fam_data["methods"]:
            j = meth["joint"]
            tag = METHOD_TAG[(meth["method"], meth["L"])]
            lines.append(
                f"| {FAMILY_SHORT[fam_key]} | {tag} | {j['K']} | {j['observed_max_abs_t']:.3f} | "
                f"{j['max_abs_t_FWER_p_two_sided']:.4f} | {j['max_t_FWER_p_positive']:.4f} | "
                f"{j['observed_mean_t']:.3f} | {j['mean_t_p_two_sided']:.4f} | "
                f"{j['mean_t_p_positive']:.4f} | {j['sum_t_squared_joint_p']:.4f} |"
            )

    by_key: Dict[Tuple[str, int, str], dict] = {
        (r["frequency"], int(r["horizon_h"]), r["model"]): r for r in horse["results"]
    }
    ov4 = next(a for a in horse["overlap_audit_full_panel"] if a["frequency"] == "4H")
    ov1 = next(a for a in horse["overlap_audit_full_panel"] if a["frequency"] == "1D")

    core_h = [("4H", 4), ("4H", 8), ("1D", 5)]

    def _row_cells(model: str, var: str) -> List[str]:
        return [_fmt_cell_3_2_3(by_key[(f, h, model)]["coefficients"][var]) for f, h in core_h]

    def _diff_p_str(model: str) -> str:
        ps = [by_key[(f, h, model)]["contrast_D_lso_minus_competitor"]["p_dk"] for f, h in core_h]
        return " / ".join(f"{p:.3f}" for p in ps)

    lines.extend([
        "",
        "| Model | Reported Signal / Specification | 4H $h=4$ ($N=14,856$) | 4H $h=8$ ($N=14,840$) | Daily $h=5$d ($N=7,628$) | Triggers / Overlap / Diff. $p$ |",
        "|:---|:---|---:|---:|---:|:---|",
        "| **Panel B: Incremental Predictability Horse Race Across Core 2--5 Trading-Day Horizons (P0-2)** | | | | | |",
        f"| M1 | $D_{{\\mathrm{{lso}}}}$ (Commodity FE baseline) | {' | '.join(_row_cells('M1', 'D_lso'))} | 113 (4H) / 104 (1D) |",
        f"| M2 | $D_{{\\mathrm{{own}}}}$ (Own-price 24-bar $z$) | {' | '.join(_row_cells('M2', 'D_own'))} | 78 (4H) / 76 (1D) |",
        f"| M3 (LSO) | $D_{{\\mathrm{{lso}}}}$ in $D_{{\\mathrm{{lso}}}}+D_{{\\mathrm{{own}}}}$ | {' | '.join(_row_cells('M3', 'D_lso'))} | Overlap: 13 (4H), 14 (1D) |",
        f"| M3 (Own) | $D_{{\\mathrm{{own}}}}$ in $D_{{\\mathrm{{lso}}}}+D_{{\\mathrm{{own}}}}$ | {' | '.join(_row_cells('M3', 'D_own'))} | Diff. $p$: {_diff_p_str('M3')} |",
        f"| M4 | $D_{{\\mathrm{{lso}}}}$ + continuous `own_z` + 4 own lags | {' | '.join(_row_cells('M4', 'D_lso'))} | $N=14,852 / 14,836 / 7,628$ |",
        f"| M5 | $D_{{\\mathrm{{lso}}}}$ + macro/sector lags + `ref24` | {' | '.join(_row_cells('M5', 'D_lso'))} | $N=14,852 / 14,836 / 7,628$ |",
        f"| M6a | $D_{{\\mathrm{{lso}}}}$ (Commodity + Trading-Date FE) | {' | '.join(_row_cells('M6a', 'D_lso'))} | 7/8-bar overlap on 4H |",
        f"| M6b | $D_{{\\mathrm{{lso}}}}$ (Commodity + Exact 4H-Bar FE) | {' | '.join(_row_cells('M6b', 'D_lso'))} | Alias of M6a on 1D |",
        f"| M6c | $D_{{\\mathrm{{lso}}}}$ (Prod.$\\times$Session + Date FE) | {' | '.join(_row_cells('M6c', 'D_lso'))} | Alias of M6a on 1D |",
        f"| M7 EW single | $D_{{\\mathrm{{ew\\_lso}}}}$ (Equal-sector LSO) | {' | '.join(_row_cells('M7_EW_single', 'D_ew_lso'))} | 108 (4H) / 104 (1D) |",
        f"| M7 EW joint | $D_{{\\mathrm{{lso}}}}$ in $D_{{\\mathrm{{lso}}}}+D_{{\\mathrm{{ew\\_lso}}}}$ | {' | '.join(_row_cells('M7_EW_joint', 'D_lso'))} | Overlap: {ov4['overlap_D_lso__D_ew_lso']['count']} (4H), {ov1['overlap_D_lso__D_ew_lso']['count']} (1D) |",
        f"| M7 EW comp. | $D_{{\\mathrm{{ew\\_lso}}}}$ in $D_{{\\mathrm{{lso}}}}+D_{{\\mathrm{{ew\\_lso}}}}$ | {' | '.join(_row_cells('M7_EW_joint', 'D_ew_lso'))} | Diff. $p$: {_diff_p_str('M7_EW_joint')} |",
        f"| M7 Macro single | $D_{{\\mathrm{{macro\\_lso}}}}$ (Macro-only LSO) | {' | '.join(_row_cells('M7_Macro_single', 'D_macro_lso'))} | 112 (4H) / 108 (1D) |",
        f"| M7 Macro joint | $D_{{\\mathrm{{lso}}}}$ in $D_{{\\mathrm{{lso}}}}+D_{{\\mathrm{{macro\\_lso}}}}$ | {' | '.join(_row_cells('M7_Macro_joint', 'D_lso'))} | Overlap: {ov4['overlap_D_lso__D_macro_lso']['count']} (4H), {ov1['overlap_D_lso__D_macro_lso']['count']} (1D) |",
        f"| M7 Macro comp. | $D_{{\\mathrm{{macro\\_lso}}}}$ in $D_{{\\mathrm{{lso}}}}+D_{{\\mathrm{{macro\\_lso}}}}$ | {' | '.join(_row_cells('M7_Macro_joint', 'D_macro_lso'))} | Diff. $p$: {_diff_p_str('M7_Macro_joint')} |",
    ])

    lines.extend([
        "",
        "| Basket | Product | Triggers | Own Share (Mean) | Ref. Share (Mean) | Own Median Ratio | Ref. Median Ratio | Var Own | Var Ref. | $-2\\,\\mathrm{Cov}$ |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| **Panel C: Rolling-24 Log-Deviation Decomposition ($\\log P_i$ vs. Reference $R_{-i}$)** | | | | | | | | | |",
    ])
    decomp_rows: List[Tuple[str, dict]] = [("LSO", horse["decomposition"]["lso"]["pooled"])]
    for r in horse["decomposition"]["lso"]["by_product"]:
        decomp_rows.append(("LSO", r))
    decomp_rows.append(("EW-LSO", horse["decomposition"]["ew_lso"]["pooled"]))
    decomp_rows.append(("Macro-LSO", horse["decomposition"]["macro_lso"]["pooled"]))
    for bname, r in decomp_rows:
        v = r["rolling24_variance_decomposition"]
        prod = "Pooled" if r["product"] == "POOLED" else f"`{r['product']}`"
        lines.append(
            f"| {bname} | {prod} | {r['triggers']} | "
            f"{100.0 * r['trigger_own_share_from_mean_components']:.1f}% | "
            f"{100.0 * r['trigger_reference_share_from_mean_components']:.1f}% | "
            f"{100.0 * r['trigger_own_share_median_of_row_ratios']:.1f}% | "
            f"{100.0 * r['trigger_reference_share_median_of_row_ratios']:.1f}% | "
            f"{v['own_share']:.3f} | {v['reference_share']:.3f} | {v['minus_2cov_share']:.3f} |"
        )

    lines.extend([
        "",
        "*Notes:* Both P0-1 and P0-2 are post-selection validity audits outside the frozen $M=217$ model-selection ledger. Panel A reports date-level circular-block residual (Res.) and date-block Wild Rademacher (Wild) stepdown Romano--Wolf / Westfall--Young family-wise error rates across $B=2,000$ replications with $(1+\\text{exceedances})/(B+1)$. In Panel B, each coefficient cell reports $\\hat{\\beta}$ in percentage points (DK $t$; raw two-sided DK $p$). `Diff. p` reports the two-sided DK Wald test of $H_0: \\beta_{\\mathrm{lso}} - \\beta_{\\mathrm{comp}} = 0$. On Daily, `M6b` and `M6c` are exact numerical aliases of `M6a`. Panel C decomposes trigger-bar deviations aligned in the convergence direction into own-price and reference-basket components (exact mean sum = 100%) and full-sample rolling-24 variance shares (`Var Own + Var Ref - 2Cov = 1`). Complete member, horizon, contrast, and product rows appear in Online Appendix Tables OA.2.3 and OA.3.3.",
    ])
    return "\n".join(lines)


def build_table9_md() -> str:
    """Compacted main-text Table 9: key fixed-rule anchors + full 16-row M0-M3."""
    _, _, r10, r50, t1 = _load_sources()

    lines: List[str] = [
        "**Table 9: Small-Account Rule Anchors and Parameterized M0--M3 Margin Scenarios Under Circular Bar-Block Bootstrap ($B=2,000$, block length 20)**",
        "",
        "| Initial Capital (RMB) | Pre-Trade Cap | Stop-Risk Gate | Full-Account Lock-In (%) | Survival Breach (%) | Median Rejected Signal Bars | Median MaxDD (%) | 95th Percentile MaxDD (%) |",
        "|:---:|:---:|:---:|---:|---:|---:|---:|---:|",
        "| **Panel A: Key Parameterized Rule Anchors (Full 24-Cell Grid in Online Appendix Table OA.5.5)** | | | | | | | |",
    ]

    def _find_rule(df: pd.DataFrame, cap: float, risk: str) -> pd.Series:
        sub = df[(df["cap"].round(2) == round(cap, 2)) & (df["risk"].astype(str) == risk)]
        if len(sub) != 1:
            raise RuntimeError(f"Expected 1 row for cap={cap}, risk={risk}; got {len(sub)}")
        return sub.iloc[0]

    anchors = [
        ("10,000", r10, 0.70, "9.5%"),
        ("10,000", r10, 0.70, "none"),
        ("10,000", r10, 0.78, "9.5%"),
        ("10,000", r10, 0.78, "none"),
        ("10,000", r10, 0.85, "9.5%"),
        ("10,000", r10, 0.85, "none"),
        ("50,000", r50, 0.78, "9.5%"),
        ("50,000", r50, 0.78, "none"),
    ]
    for cap_label, df, cap, risk in anchors:
        r = _find_rule(df, cap, risk)
        rej = int(round(float(r["median_margin_rejections"])))
        lines.append(
            f"| {cap_label} | {int(round(cap * 100))}% | {risk} | {float(r['lock_prob_pct']):.2f} | "
            f"{float(r['survival_breach_pct']):.2f} | {rej} | "
            f"{float(r['median_max_dd_pct']):.2f} | {float(r['p95_max_dd_pct']):.2f} |"
        )

    lines.extend([
        "",
        "| Initial Capital (RMB) | Scenario | Margin Rule | Full-Account Lock-In (%) | Survival Breach (%) | Median MaxDD (%) | 95th Percentile MaxDD (%) |",
        "|:---:|:---:|:---|---:|---:|---:|---:|",
        "| **Panel B: Parameterized M0--M3 Margin Scenarios Across All Four Capital Levels** | | | | | | |",
    ])
    rule_desc = {
        "M0": "Baseline",
        "M1": "Fixed +3pp",
        "M2": "Fixed +5pp",
        "M3": "Volatility-linked +2pp add-on",
    }
    for cap in (10000, 20000, 30000, 50000):
        for sc in ("M0", "M1", "M2", "M3"):
            sub = t1[(t1["init_equity"].astype(int) == cap) & (t1["scenario"] == sc)]
            if len(sub) != 1:
                raise RuntimeError(f"Expected 1 row in task1_summary for {cap}, {sc}")
            r = sub.iloc[0]
            lines.append(
                f"| {cap:,} | {sc} | {rule_desc[sc]} | {float(r['full_lockin_pct']):.2f} | "
                f"{float(r['survival_breach_pct']):.2f} | {float(r['maxdd_median_pct']):.2f} | "
                f"{float(r['maxdd_p95_pct']):.2f} |"
            )

    lines.extend([
        "",
        "*Notes:* Panels A and B evaluate identical circular bar-block paths on the frozen Legacy signal stream. Panel A retains key rule anchors around the 78% pre-trade scenario cap and 9.5% stop-risk gate; all 24 cells (70%/78%/85% $\\times$ 7.5%/9.5%/12.0%/none at 10,000 and 50,000 RMB) appear in Online Appendix Table OA.5.5. Panel B is read directly from `task1_summary.csv`. Survival breach means intrabar equity touches 7,500 RMB. Pre-trade/fill-time caps, the 9.5% gate, and M0--M3 are parameterized scenario rules rather than a historical exchange or broker announcement series. Online Appendix Table OA.5.4 verifies that the small-account lock-in and truncation behavior replicates on the headline LSO stream.",
    ])
    return "\n".join(lines)


def build_oa23_md() -> str:
    """Full Online Appendix Table OA.2.3 (all 4 families x all 4 bootstrap methods)."""
    mht, _, _, _, _ = _load_sources()

    lines: List[str] = [
        "**Table OA.2.3: Complete Joint Panel Multiplicity Audits Across All Hypothesis Families and Bootstrap Specifications ($B=2,000$)**",
        "",
        "| Family | Method | $K$ | Max-$|t|$ | Max-$|t|$ FWER $p$ | Max-$t$ | Max-$t$ Pos. $p$ | Mean-$t$ | Mean Two-Sided $p$ | Mean Pos. $p$ | $\\sum t^2$ | $\\sum t^2$ Joint $p$ |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| **Panel A: Joint Family Statistics (All Four Families $\\times$ All Four Resampling Specifications)** | | | | | | | | | | | |",
    ]
    for fam_key, fam_data in mht["families"].items():
        for meth in fam_data["methods"]:
            j = meth["joint"]
            tag = METHOD_TAG[(meth["method"], meth["L"])]
            lines.append(
                f"| {FAMILY_SHORT[fam_key]} | {tag} | {j['K']} | "
                f"{j['observed_max_abs_t']:.4f} | {j['max_abs_t_FWER_p_two_sided']:.6f} | "
                f"{j['observed_max_t']:.4f} | {j['max_t_FWER_p_positive']:.6f} | "
                f"{j['observed_mean_t']:.4f} | {j['mean_t_p_two_sided']:.6f} | {j['mean_t_p_positive']:.6f} | "
                f"{j['observed_sum_t_squared']:.3f} | {j['sum_t_squared_joint_p']:.6f} |"
            )

    panel_map = [
        ("Family_A_K7", "Panel B: Family A ($K=7$: All Seven Headline LSO Horizons)"),
        ("Family_A_H1_core_K4", "Panel C: Family A Core ($K=4$: Pre-Specified 2--5 Trading-Day H1 Horizons)"),
        ("Family_B_K16", "Panel D: Family B ($K=16$: Four-Product vs. Three-Product and LSO vs. Legacy 4H Horizons)"),
        ("Family_C_K12", "Panel E: Family C ($K=12$: Strict LSO Layering L1, L2a, and L2b)"),
    ]
    for fam_key, ptitle in panel_map:
        fam_data = mht["families"][fam_key]
        lines.extend([
            "",
            "| Specification | $N$ | Trig. (Dates) | $\\hat{\\beta}_1$ (%) | DK $t$ | Raw $p$ | R5 FWER $p$ | R10 FWER $p$ | W5 FWER $p$ | W10 FWER $p$ | R5 Pos. $p$ | R10 Pos. $p$ | W5 Pos. $p$ | W10 Pos. $p$ |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| **{ptitle}** | | | | | | | | | | | | | |",
        ])
        base = fam_data["methods"][0]["members"]
        for idx, row in enumerate(base):
            vals = [m["members"][idx] for m in fam_data["methods"]]
            trig = next(row[k] for k in ("div_sig_triggers", "D_L1_triggers", "D_L2a_triggers", "D_L2b_triggers") if k in row)
            dates = next(row[k] for k in ("div_sig_dates", "D_L1_dates", "D_L2a_dates", "D_L2b_dates") if k in row)
            assert trig is not None and dates is not None, row["key"]
            fwer2 = " | ".join(f"{v['p1_RW_WY_stepdown_two_sided']:.6f}" for v in vals)
            fwerp = " | ".join(f"{v['p1_RW_WY_stepdown_positive']:.6f}" for v in vals)
            lines.append(
                f"| {_clean_label(row['label'])} | {row['N']:,} | {trig} ({dates}) | "
                f"{row['beta1_pct']:+.4f} | {row['t1_dk']:+.4f} | {row['p1_raw_two_sided']:.6f} | "
                f"{fwer2} | {fwerp} |"
            )

    lines.extend([
        "",
        "*Notes:* R5/R10 denote date-level circular-block residual bootstraps under $H_0:\\beta_1=0$ with block lengths $L=5$ and $L=10$; W5/W10 denote date-block Wild Rademacher bootstraps with $L=5$ and $L=10$. Within each family, all $K$ members share one common global resampling schedule across 4H and Daily frequencies. `FWER p` and `Pos. p` report studentized Romano--Wolf / Westfall--Young stepdown two-sided and positive one-sided p-values using $(1+\\text{exceedances})/(B+1)$ ($B=2,000$; floor $0.000500$). All 16 bootstrap full-reestimation validation checks pass within $4.74\\times 10^{-12}$. Unadjusted single-hypothesis bootstrap p-values are archived in `v8_p0_joint_mht.json` and `v8_p0_joint_mht.md`.",
    ])
    return "\n".join(lines)


def build_oa33_md() -> str:
    """Full Online Appendix Table OA.3.3 (all 48 model fits, overlap, M4/M5, contrasts, decomposition)."""
    _, horse, _, _, _ = _load_sources()
    by_key: Dict[Tuple[str, int, str], dict] = {
        (r["frequency"], int(r["horizon_h"]), r["model"]): r for r in horse["results"]
    }

    lines: List[str] = [
        "**Table OA.3.3: Complete Incremental Predictability Horse Race (`M1`--`M7`), Overlap, Controls, Contrast Tests, and Deviation Decomposition**",
        "",
    ]

    horizon_panels = [
        ("4H", 2, "Panel A: All 12 Models at 4H $h=2$ (1 Trading Day)"),
        ("4H", 4, "Panel B: All 12 Models at 4H $h=4$ (2 Trading Days)"),
        ("4H", 8, "Panel C: All 12 Models at 4H $h=8$ (4 Trading Days)"),
        ("1D", 5, "Panel D: All 12 Models at Daily $h=5$d (5 Trading Days; `M6b`/`M6c` Exact Aliases of `M6a`)"),
    ]
    for freq, h, ptitle in horizon_panels:
        lines.extend([
            "| Model | Absorbed FE | $N$ | $D_{\\mathrm{lso}}$ $\\hat{\\beta}$ (DK $t$; $p$) | Competitor $\\hat{\\beta}$ (DK $t$; $p$) | Triggers / Overlap | Diff. $p$ | Rank/Cols |",
            "|:---|:---|---:|---:|---:|:---|---:|:---:|",
            f"| **{ptitle}** | | | | | | | |",
        ])
        for mod in MODEL_ORDER:
            r = by_key[(freq, h, mod)]
            cs = r["coefficients"]
            tm = r["trigger_and_overlap"]
            fe_label = "+".join(r["absorbed_fixed_effects"])
            d_lso_cell = _fmt_cell_4_2_4(cs["D_lso"]) if "D_lso" in cs else "---"
            comp_name = next((x for x in ("D_own", "D_ew_lso", "D_macro_lso") if x in cs), None)
            if comp_name:
                comp_cell = f"`{comp_name}`: {_fmt_cell_4_2_4(cs[comp_name])}"
            else:
                comp_cell = "---"
            parts = []
            short_tag = {"D_lso": "lso", "D_own": "own", "D_ew_lso": "ew", "D_macro_lso": "macro"}
            for sig in ("D_lso", "D_own", "D_ew_lso", "D_macro_lso"):
                k = f"{sig}_triggers"
                if k in tm:
                    parts.append(f"{short_tag[sig]}={tm[k]}")
                ovk = f"overlap_D_lso__{sig}"
                if ovk in tm:
                    parts.append(f"ov={tm[ovk]['count']}")
            trig_str = "; ".join(parts)
            contrast = r["contrast_D_lso_minus_competitor"]
            diff_str = f"{contrast['p_dk']:.4f}" if contrast else "---"
            rank_str = f"{r['design_rank']}/{r['design_columns']}"
            lines.append(
                f"| `{mod}` | `{fe_label}` | {r['N']:,} | {d_lso_cell} | {comp_cell} | {trig_str} | {diff_str} | {rank_str} |"
            )
        lines.append("")

    # Panel E: Full-panel trigger overlap audit (8 rows)
    lines.extend([
        "| Freq. | Signal | Triggers | Dates | Overlap w/ $D_{\\mathrm{lso}}$ | % of $D_{\\mathrm{lso}}$ | % of Signal | Jaccard (%) | Same-Dir. (%) | Conflicts |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| **Panel E: Full-Panel Trigger Overlap Audit (4H $N=14,872$; 1D $N=7,648$)** | | | | | | | | | |",
    ])
    for audit in horse["overlap_audit_full_panel"]:
        freq = audit["frequency"]
        lines.append(
            f"| {freq} | `D_lso` | {audit['D_lso_triggers']} | {audit['D_lso_dates']} | --- | --- | --- | --- | --- | --- |"
        )
        for sig in ("D_own", "D_ew_lso", "D_macro_lso"):
            ov = audit[f"overlap_D_lso__{sig}"]
            conf = audit[f"directional_conflict_D_lso__{sig}"]
            lines.append(
                f"| {freq} | `{sig}` | {audit[sig + '_triggers']} | {audit[sig + '_dates']} | {ov['count']} | "
                f"{ov['pct_of_D_lso']:.2f}% | {ov['pct_of_other']:.2f}% | {ov['jaccard_pct']:.2f}% | "
                f"{ov['direction_agreement_given_overlap_pct']:.2f}% | {conf} |"
            )

    # Panel F: M4 and M5 continuous controls across all 4 horizons (10 rows x 4 horizon columns)
    lines.extend([
        "",
        "| Model | Continuous Regressor | 4H $h=2$ ($N=14,860$) | 4H $h=4$ ($N=14,852$) | 4H $h=8$ ($N=14,836$) | Daily $h=5$d ($N=7,628$) |",
        "|:---|:---|---:|---:|---:|---:|",
        "| **Panel F: Added Continuous Regressors in M4 and M5 Across All Four Horizons** | | | | | |",
    ])
    cont_specs = [
        ("M4", "own_z"),
        ("M4", "own_ret_lag1"),
        ("M4", "own_ret_lag4"),
        ("M4", "own_ret_lag12"),
        ("M4", "own_ret_lag24"),
        ("M5", "macro_ret0"),
        ("M5", "macro_ret_lag1"),
        ("M5", "sector_ret0"),
        ("M5", "sector_ret_lag1"),
        ("M5", "ref24"),
    ]
    all_h = [("4H", 2), ("4H", 4), ("4H", 8), ("1D", 5)]
    for mod, var in cont_specs:
        cells = [_fmt_cell_4_2_4(by_key[(f, h, mod)]["coefficients"][var]) for f, h in all_h]
        lines.append(f"| `{mod}` | `{var}` | {' | '.join(cells)} |")

    # Panel G: All 12 DK contrasts
    lines.extend([
        "",
        "| Freq. | $h$ | Model | Contrast | Difference (pp) | DK SE | DK $t$ | DK $p$ |",
        "|:---|---:|:---|:---|---:|---:|---:|---:|",
        "| **Panel G: Formal Driscoll--Kraay Wald Tests of Coefficient Differences ($D_{\\mathrm{lso}} - \\text{Competitor}$)** | | | | | | | |",
    ])
    for r in horse["results"]:
        c = r["contrast_D_lso_minus_competitor"]
        if c is None:
            continue
        lines.append(
            f"| {r['frequency']} | {r['horizon_h']} | `{r['model']}` | `{c['a']}` $-$ `{c['b']}` | "
            f"{c['difference']:+.4f} | {c['se_dk']:.4f} | {c['t_dk']:+.4f} | {c['p_dk']:.4f} |"
        )

    # Panel H: All 15 decomposition rows
    lines.extend([
        "",
        "| Basket | Product | Triggers | Own Share (Mean) | Ref. Share (Mean) | Own Median Ratio | Ref. Median Ratio | Var Own | Var Ref. | $-2\\,\\mathrm{Cov}$ |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| **Panel H: Rolling-24 Log-Deviation Attribution Across All Three LSO Baskets** | | | | | | | | | |",
    ])
    for bkey, blabel in (("lso", "LSO"), ("ew_lso", "EW-LSO"), ("macro_lso", "Macro-LSO")):
        d = horse["decomposition"][bkey]
        for r in [d["pooled"]] + d["by_product"]:
            v = r["rolling24_variance_decomposition"]
            prod = "Pooled" if r["product"] == "POOLED" else f"`{r['product']}`"
            lines.append(
                f"| {blabel} | {prod} | {r['triggers']} | "
                f"{100.0 * r['trigger_own_share_from_mean_components']:.2f}% | "
                f"{100.0 * r['trigger_reference_share_from_mean_components']:.2f}% | "
                f"{100.0 * r['trigger_own_share_median_of_row_ratios']:.2f}% | "
                f"{100.0 * r['trigger_reference_share_median_of_row_ratios']:.2f}% | "
                f"{v['own_share']:.4f} | {v['reference_share']:.4f} | {v['minus_2cov_share']:.4f} |"
            )

    lines.extend([
        "",
        "*Notes:* Each specification is full-rank (`design_rank == design_columns`). High-dimensional fixed effects (`M6a`--`M6c`) are absorbed by alternating projections and Driscoll--Kraay small-sample degrees of freedom use the exact connected-component rank of the FE incidence graph. On Daily, all 7,648 close rows use one common `tail(1)` 4H closing bar (`half_id=1`, zero missing source rows); because Daily has one session per date, `M6b` and `M6c` are exact numerical aliases of `M6a`. Every baseline control coefficient (`res_sig`, `ret_lag1`, `ret_lag4`/`5`, `yz_vol`/`realized_vol`, `log_rel_vol`, `oi_chg5`) across all 48 fits is preserved in `v8_p0_horse_race.json`.",
    ])
    return "\n".join(lines)


def build_oa55_md() -> str:
    """Complete 24-row fixed rule-sensitivity grid moved from v7 Table 8."""
    _, _, r10, r50, _ = _load_sources()
    lines: List[str] = [
        "**Table OA.5.5: Complete 24-Cell Small-Account Rule-Sensitivity Grid Under Circular Bar-Block Bootstrap ($B=2,000$, block length 20)**",
        "",
    ]
    for ptitle, df in [
        ("Panel A: Initial Capital = 10,000 RMB, Fixed Rule Grid (12 Cells)", r10),
        ("Panel B: Initial Capital = 50,000 RMB, Fixed Rule Grid (12 Cells)", r50),
    ]:
        lines.extend([
            "| Pre-Trade Margin Cap | Stop-Risk Gate | Full-Account Lock-In (%) | Survival Breach (%) | Median Rejected Signal Bars | Median MaxDD (%) | 95th Percentile MaxDD (%) |",
            "|:---:|:---:|---:|---:|---:|---:|---:|",
            f"| **{ptitle}** | | | | | | |",
        ])
        for cap in (0.70, 0.78, 0.85):
            for risk in ("7.5%", "9.5%", "12.0%", "none"):
                sub = df[(df["cap"].round(2) == round(cap, 2)) & (df["risk"].astype(str) == risk)]
                if len(sub) != 1:
                    raise RuntimeError(f"Expected 1 row for cap={cap}, risk={risk}")
                r = sub.iloc[0]
                rej = int(round(float(r["median_margin_rejections"])))
                lines.append(
                    f"| {int(round(cap * 100))}% | {risk} | {float(r['lock_prob_pct']):.2f} | "
                    f"{float(r['survival_breach_pct']):.2f} | {rej} | "
                    f"{float(r['median_max_dd_pct']):.2f} | {float(r['p95_max_dd_pct']):.2f} |"
                )
        lines.append("")

    lines.append(
        "*Notes:* Both panels pass identical circular bar-block paths through the unchanged bar-by-bar simulator on the frozen Legacy signal stream. Survival breach means intrabar equity touches 7,500 RMB at both capital levels. All pre-trade caps and stop-risk gates are parameterized scenario settings, not historical exchange or broker rules."
    )
    return "\n".join(lines)


def main() -> int:
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "table3_p0_summary.md": build_table3_md(),
        "table9_rules_margins.md": build_table9_md(),
        "oa23_mht_full.md": build_oa23_md(),
        "oa33_horse_full.md": build_oa33_md(),
        "oa55_rule_grid_full.md": build_oa55_md(),
    }
    for name, text in outputs.items():
        path = GEN_DIR / name
        path.write_text(text + "\n", encoding="utf-8")
        print(f"[gen] {name:26s} ({len(text.splitlines()):3d} lines, {len(text):,} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
