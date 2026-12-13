"""Structural/numerical validation and compact tables for the two formal v8 P0 outputs."""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    mht = json.loads((HERE / "v8_p0_joint_mht.json").read_text(encoding="utf-8"))
    horse = json.loads((HERE / "v8_p0_horse_race.json").read_text(encoding="utf-8"))
    assert mht["formal_B2000"] is True and mht["config"]["B"] == 2000
    expected_k = {"Family_A_K7": 7, "Family_A_H1_core_K4": 4, "Family_B_K16": 16, "Family_C_K12": 12}
    for name, family in mht["families"].items():
        assert len(family["members_in_order"]) == expected_k[name]
        assert len(family["methods"]) == 4
        assert [(x["method"], x["L"]) for x in family["methods"]] == [
            ("residual", 5), ("residual", 10), ("wild", 5), ("wild", 10)]
        reference = None
        for method in family["methods"]:
            assert method["B"] == 2000 and len(method["members"]) == expected_k[name]
            observed = [(x["key"], x["beta1_pct"], x["t1_dk"], x["p1_raw_two_sided"]) for x in method["members"]]
            if reference is None:
                reference = observed
            assert observed == reference
            for row in method["members"]:
                for key, value in row.items():
                    if key.startswith("p1_"):
                        assert value is not None and 0.0 <= value <= 1.0, (name, method["method"], key, value)
            strongest = max(range(len(method["members"])), key=lambda j: abs(method["members"][j]["t1_dk"]))
            assert abs(method["members"][strongest]["p1_RW_WY_stepdown_two_sided"] - method["joint"]["max_abs_t_FWER_p_two_sided"]) < 1e-15
    assert len(mht["bootstrap_full_reestimation_validation"]) == 4
    assert sum(len(x["checks"]) for x in mht["bootstrap_full_reestimation_validation"]) == 16
    assert all(x["pass"] for x in mht["bootstrap_full_reestimation_validation"])
    assert len(horse["results"]) == 48
    models = {"M1", "M2", "M3", "M4", "M5", "M6a", "M6b", "M6c", "M7_EW_single", "M7_EW_joint", "M7_Macro_single", "M7_Macro_joint"}
    assert {r["model"] for r in horse["results"]} == models
    for model in models:
        assert sum(r["model"] == model for r in horse["results"]) == 4
    for row in horse["results"]:
        assert row["design_rank"] == row["design_columns"]
        for c in row["coefficients"].values():
            assert all(c[k] is not None for k in ("coef", "se_dk", "t_dk", "p_dk"))
            assert 0.0 <= c["p_dk"] <= 1.0
    h8 = next(r for r in horse["results"] if r["frequency"] == "4H" and r["horizon_h"] == 8 and r["model"] == "M1")
    assert abs(h8["coefficients"]["D_lso"]["coef"] - mht["reproduction_gate"]["headline_lso_4h_h8"]["beta1_pct"]) < 1e-9
    daily = [r for r in horse["results"] if r["frequency"] == "1D" and r["horizon_h"] == 5]
    m6a = next(r for r in daily if r["model"] == "M6a")["coefficients"]["D_lso"]
    for model in ("M6b", "M6c"):
        other = next(r for r in daily if r["model"] == model)["coefficients"]["D_lso"]
        assert all(abs(other[k] - m6a[k]) < 1e-12 for k in ("coef", "se_dk", "t_dk", "p_dk"))
    for basket, d in horse["decomposition"].items():
        for row in [d["pooled"]] + d["by_product"]:
            assert abs(row["trigger_own_share_from_mean_components"] + row["trigger_reference_share_from_mean_components"] - 1.0) < 1e-10
            v = row["rolling24_variance_decomposition"]
            assert abs(v["sum_of_three_shares"] - 1.0) < 1e-10
            assert row["mz_reconstruction_max_abs_error"] < 1e-9
    assert mht["integrity_final"]["status"] == horse["integrity_final"]["status"] == "PASS"
    hardening_differences = []
    before_path = HERE / "_horse_before_hardening.json"
    if before_path.exists():
        before = json.loads(before_path.read_text(encoding="utf-8"))
        assert len(before["results"]) == len(horse["results"])
        for old, new in zip(before["results"], horse["results"]):
            assert (old["frequency"], old["horizon_h"], old["model"]) == (new["frequency"], new["horizon_h"], new["model"])
            if old["N"] != new["N"] or old["trigger_and_overlap"] != new["trigger_and_overlap"]:
                hardening_differences.append({"model": new["model"], "frequency": new["frequency"], "h": new["horizon_h"], "field": "N/trigger metadata"})
            for var, old_c in old["coefficients"].items():
                new_c = new["coefficients"][var]
                for field in ("coef", "se_dk", "t_dk", "p_dk"):
                    if abs(old_c[field] - new_c[field]) > 1e-10:
                        hardening_differences.append({"model": new["model"], "frequency": new["frequency"], "h": new["horizon_h"], "variable": var, "field": field, "before": old_c[field], "after": new_c[field]})
            old_contrast, new_contrast = old["contrast_D_lso_minus_competitor"], new["contrast_D_lso_minus_competitor"]
            if (old_contrast is None) != (new_contrast is None):
                hardening_differences.append({"model": new["model"], "field": "contrast presence"})
            elif old_contrast is not None:
                for field in ("difference", "se_dk", "t_dk", "p_dk"):
                    if abs(old_contrast[field] - new_contrast[field]) > 1e-10:
                        hardening_differences.append({"model": new["model"], "frequency": new["frequency"], "h": new["horizon_h"], "field": "contrast " + field})
    if "daily_close_source_audit" in horse:
        assert horse["daily_close_source_audit"]["missing_source_rows"] == 0

    lines = [
        "# v8 P0-1 compact complete tables", "",
        "R5/R10=date-level circular-block residual bootstrap L=5/10; W5/W10=date-block Wild Rademacher L=5/10. All B=2000. p-values below are RW/WY stepdown FWER unless labelled raw.", "",
        "## Family joint tests", "",
        "| Family | Method | K | Max-abs-t | FWER p | Max-t | positive FWER p | Mean-t | Mean two-sided p | Mean positive p | Sum t2 | Quadratic p |",
        "|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for name, family in mht["families"].items():
        for method in family["methods"]:
            j = method["joint"]
            tag = ("R" if method["method"] == "residual" else "W") + str(method["L"])
            lines.append(f"| {name} | {tag} | {j['K']} | {j['observed_max_abs_t']:.6f} | {j['max_abs_t_FWER_p_two_sided']:.8f} | {j['observed_max_t']:.6f} | {j['max_t_FWER_p_positive']:.8f} | {j['observed_mean_t']:.6f} | {j['mean_t_p_two_sided']:.8f} | {j['mean_t_p_positive']:.8f} | {j['observed_sum_t_squared']:.6f} | {j['sum_t_squared_joint_p']:.8f} |")
    for name, family in mht["families"].items():
        lines += ["", f"## {name} all members", "",
                  "| Specification | beta1 % | DK t | raw two-sided p | R5 FWER | R10 FWER | W5 FWER | W10 FWER | R5 positive | R10 positive | W5 positive | W10 positive |",
                  "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
        base = family["methods"][0]["members"]
        for j, row in enumerate(base):
            vals = [m["members"][j] for m in family["methods"]]
            lines.append(f"| {row['label']} | {row['beta1_pct']:.6f} | {row['t1_dk']:.6f} | {row['p1_raw_two_sided']:.8f} | "
                         + " | ".join(f"{v['p1_RW_WY_stepdown_two_sided']:.8f}" for v in vals) + " | "
                         + " | ".join(f"{v['p1_RW_WY_stepdown_positive']:.8f}" for v in vals) + " |")
    (HERE / "v8_p0_mht_compact.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def cell(c):
        return f"{c['coef']:.6f} ({c['t_dk']:.4f}; {c['p_dk']:.8f})"

    full_overlap = {a["frequency"]: a for a in horse["overlap_audit_full_panel"]}
    hlines = [
        "# v8 P0-2 compact complete model tables", "",
        "Each coefficient cell is beta (DK t; raw two-sided DK p). Difference cells are D_lso minus competitor (DK t; p). N and trigger/overlap counts are estimation-sample values where available.", "",
        "| Frequency | h | Model | N | Trigger / overlap | D_lso | Competitor | Added continuous/factor variables | D_lso - competitor |",
        "|:--|--:|:--|--:|:--|:--|:--|:--|:--|",
    ]
    for r in horse["results"]:
        model, freq = r["model"], r["frequency"]
        cs, tm = r["coefficients"], r["trigger_and_overlap"]
        main = cell(cs["D_lso"]) if "D_lso" in cs else "—"
        comp_name = next((x for x in ("D_own", "D_ew_lso", "D_macro_lso") if x in cs), None)
        comp = f"{comp_name}: {cell(cs[comp_name])}" if comp_name else "—"
        additions = []
        for var in r["primary_variables"]:
            if var not in ("D_lso", "D_own", "D_ew_lso", "D_macro_lso"):
                additions.append(f"{var}: {cell(cs[var])}")
        counts = []
        for sig in ("D_lso", "D_own", "D_ew_lso", "D_macro_lso"):
            key = f"{sig}_triggers"
            if key in tm:
                counts.append(f"{sig}={tm[key]}")
            ovkey = f"overlap_D_lso__{sig}"
            if ovkey in tm:
                counts.append(f"overlap={tm[ovkey]['count']}")
        if model.endswith("single") and comp_name:
            audit = full_overlap[freq]
            counts.append(f"full-panel overlap={audit[f'overlap_D_lso__{comp_name}']['count']}")
        contrast = r["contrast_D_lso_minus_competitor"]
        diff = f"{contrast['difference']:.6f} ({contrast['t_dk']:.4f}; {contrast['p_dk']:.8f})" if contrast else "—"
        hlines.append(f"| {freq} | {r['horizon_h']} | {model} | {r['N']} | {'; '.join(counts)} | {main} | {comp} | {'<br>'.join(additions) if additions else '—'} | {diff} |")
    hlines += ["", "## Full-panel trigger overlap", "",
               "| Frequency | Signal | Triggers | Dates | Overlap with D_lso | % of D_lso | % of signal | Same-direction % of overlap |",
               "|:--|:--|--:|--:|--:|--:|--:|--:|"]
    for audit in horse["overlap_audit_full_panel"]:
        for sig in ("D_own", "D_ew_lso", "D_macro_lso"):
            ov = audit[f"overlap_D_lso__{sig}"]
            hlines.append(f"| {audit['frequency']} | {sig} | {audit[sig+'_triggers']} | {audit[sig+'_dates']} | {ov['count']} | {ov['pct_of_D_lso']:.6f} | {ov['pct_of_other']:.6f} | {ov['direction_agreement_given_overlap_pct']:.6f} |")
    hlines += ["", "## M7 rolling-24 deviation decomposition", "",
               "| Basket | Product | Triggers | Own share (mean components) | Reference share | Own median row ratio | Reference median row ratio | Variance own | Variance reference | -2Cov |",
               "|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for basket, d in horse["decomposition"].items():
        for row in [d["pooled"]] + d["by_product"]:
            v = row["rolling24_variance_decomposition"]
            hlines.append(f"| {basket} | {row['product']} | {row['triggers']} | {row['trigger_own_share_from_mean_components']:.6f} | {row['trigger_reference_share_from_mean_components']:.6f} | {row['trigger_own_share_median_of_row_ratios']:.6f} | {row['trigger_reference_share_median_of_row_ratios']:.6f} | {v['own_share']:.6f} | {v['reference_share']:.6f} | {v['minus_2cov_share']:.6f} |")
    (HERE / "v8_p0_horse_compact.md").write_text("\n".join(hlines) + "\n", encoding="utf-8")
    receipt = {
        "status": "PASS",
        "mht_families": expected_k,
        "mht_methods_per_family": 4,
        "B": 2000,
        "full_reestimation_validations": sum(len(x["checks"]) for x in mht["bootstrap_full_reestimation_validation"]),
        "horse_model_horizon_fits": len(horse["results"]),
        "horse_all_designs_full_rank": True,
        "daily_M6_aliases_verified": True,
        "decomposition_identities_verified": True,
        "hardening_numeric_identity_vs_pre_tail_fix": not hardening_differences,
        "hardening_numeric_differences": hardening_differences,
        "daily_close_source_audit": horse.get("daily_close_source_audit"),
        "protected_integrity": "PASS in both formal outputs",
    }
    (HERE / "v8_p0_validation.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
