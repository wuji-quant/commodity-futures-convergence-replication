# Anonymous replication manifest (v8)

Licensed quote-level observations are excluded. Synthetic inputs validate schema, joins, feature construction, and simulator arithmetic only. The 217-configuration model-selection ledger is frozen; post-selection audits (including P0 joint panel multiplicity and incremental horse-race audits) are not appended to it.

## Required verification

```bash
python -B scripts/make_sample_data.py --verify-only
python -B verify_pipeline.py
python -B paper_research/outputs/v8_p0_checks/v8_p0_validate.py
```

## Display map

| Manuscript display | Generating code / analysis | Intermediate summary / audit artifact |
|---|---|---|
| Table 1: universe and contract roles | `run_phase2_empirical.py`; `src/academic_engine.py::CONTRACT_SPECS` | `asset_role_manifest.csv`; `phase1_data_asset_summary.csv` |
| Table 2: baseline, LSO and three-product panels | `run_phase25_package.py`; `src/panel_econometrics.py`; LSO and chain-membership analyses | `table_e_panel_predictive_regressions.csv`; LSO and three-product panel summaries |
| Table 3: P0 joint panel multiplicity and horse race | `v8_p0_common.py`; `v8_p0_joint_mht.py`; `v8_p0_horse_race.py`; `generate_v8_p0_tables.py` | `v8_p0_joint_mht.json`; `v8_p0_horse_race.json`; `v8_p0_validation.json`; `table3_p0_summary.md` |
| Table 4: auxiliary walk-forward and basket sensitivity | `run_phase2_empirical.py`; LSO and three-product walk-forward analyses | `table_a_main_oos_performance.csv`; LSO Roll-24M/Expanding and three-product summaries |
| Table 5: threshold, filter-family, LSO and time-split audits | `run_referee_revision_checks.py`; `run_threshold_horizon_cbb.py`; `run_threshold_oos_loo.py`; LSO threshold analysis | `filter_grid_thresholds.csv`; `threshold_horizon_cbb.csv`; `max_supF_null.csv`; `threshold_oos_loo.csv`; LSO threshold summary |
| Table 6: friction, plateau, P0 quantiles and close-today stress | `run_friction_sweep_task5b.py`; `p0_3_plateau_and_quantiles.py`; `v5_audit_1e/task3/t31_close_today_check.py`; `t31_trade_examples.py` | `p0_2a_slippage_sweep.csv`; `table_c2c_breakeven.csv`; `p0_3a_parameter_plateau_2d.csv`; `p0_3a_plateau_summary.csv`; `p0_3c_dynamic_quantile_oos.csv`; `t31_close_today_check.json` |
| Table 7: account anatomy and integer-lot ladder | `run_capital_arithmetic_task4c.py`; `run_dynamic_intlot_task6c.py` | `table_10f_capital_arithmetic.csv`; `table_10i_dynamic_ladder.csv` |
| Table 8: bar-bootstrap counters and capital ladder | `run_retail_bootstrap_task4.py` | `table_11_unified_b2000_summary.csv` |
| Table 9: rule anchors and M0--M3 margin scenarios | `run_retail_rule_sensitivity.py`; `run_retail_50k_sensitivity.py`; `v5_audit_1e/task1/t1_lib.py`; `v5_audit_1e/task1/t1_run.py`; `generate_v8_p0_tables.py` | `retail_rule_sensitivity_summary.csv`; `retail_rule_sensitivity_50k_summary.csv`; `task1_summary.csv`; `task1_m3_regime.json`; `table9_rules_margins.md` |
| Table 10: CRRA sensitivity and exact break-even roots | `run_micro_friction_task5.py`; four-coefficient CER sensitivity analysis; `v5_audit_1e/task3/t32_breakeven_audit.py` | `table_11a_micro_scenarios.csv`; four-coefficient CER summary; `t32_summary.json`; `t32_breakeven_candidates.csv`; `t32_grid_cer_2dp_vs_unrounded.csv` |
| Figures 1--8 | `build_v8_figures.py` and the empirical scripts mapped above | Source aggregates above; vector assets in `paper_research/outputs/figures_v8/` |
| OA.1: search audit and DSR ordering | `run_model_search_audit_task2.py`; `run_dsr_audit_task2b.py` | `model_search_audit.csv`; `table_a_dsr_sensitivity_matrix.csv` |
| OA.2: equal-basket zero tuning, holdout and folds | `trial_audit.py`; `run_phase25_package.py` | `table_t2_zero_tuning_benchmark.csv`; holdout and fold summaries |
| OA.2.2: analytical power and MDE | `v7_power_mde.py` | `v7_power_mde.json`; `v7_power_portfolio.csv`; `v7_power_trades.csv`; `v7_power_panel.csv` |
| OA.2.3: joint panel multiplicity (4 families x 4 bootstraps) | `v8_p0_common.py`; `v8_p0_joint_mht.py`; `v8_p0_validate.py`; `generate_v8_p0_tables.py` | `v8_p0_joint_mht.json`; `v8_p0_joint_mht.md`; `v8_p0_mht_compact.md`; `oa23_mht_full.md` |
| OA.3: spanning, ablation and descriptive states | `run_factor_spanning_and_redraw_v2.py`; `run_mechanism_tests_task3.py` | `table_h_factor_spanning_tests.csv`; `d3_ablation_comparison.csv`; `table_b2_module_ablation.csv` |
| OA.3.3: incremental horse race and deviation attribution | `v8_p0_common.py`; `v8_p0_horse_race.py`; `v8_p0_validate.py`; `generate_v8_p0_tables.py` | `v8_p0_horse_race.json`; `v8_p0_horse_race.md`; `v8_p0_horse_compact.md`; `oa33_horse_full.md` |
| OA.4: baseline grid, split sample and LSO details | `run_referee_revision_checks.py`; `run_threshold_oos_loo.py`; LSO threshold analysis | `filter_grid_thresholds.csv`; `max_supF_null.csv`; `threshold_oos_loo.csv`; LSO and three-product threshold summaries |
| OA.5.1--OA.5.2: holiday, roll and close-today audits | `run_holiday_summary.py`; `causal_data_pipeline.py`; `v5_audit_1e/task3/t31_close_today_check.py`; `t31_trade_examples.py` | Holiday and stitching aggregates; `t31_close_today_check.json`; close-today trade examples |
| OA.5.3: M3 margin regime | `v5_audit_1e/task1/t1_lib.py`; `v5_audit_1e/task1/t1_run.py` | `task1_m3_regime.json`; `task1_summary.csv` |
| OA.5.4: LSO account consistency check | `v7_lso_account_check.py` | `v7_lso_account_check.json`; `v7_lso_dynamic_ladder.csv`; `v7_lso_natural_accounts.csv`; `v7_lso_m0_bootstrap.csv` |
| OA.5.5: complete 24-cell fixed rule-sensitivity grid | `run_retail_rule_sensitivity.py`; `run_retail_50k_sensitivity.py`; `generate_v8_p0_tables.py` | `retail_rule_sensitivity_summary.csv`; `retail_rule_sensitivity_50k_summary.csv`; `oa55_rule_grid_full.md` |
| OA.6.1: Sync distribution and rolling splits | Sync-distribution and rolling-quantile analysis | Sync mean/SD/percentile summary and P50/P60/P75 h=8 estimates |
| OA.6.2: upgraded random-walk placebo | `v5_audit_1e/task2/t2_lib.py`; `v5_audit_1e/task2/t2_run.py` | `upgrade_summary.json`; `realcheck.json`; `gate.json`; `gate_trigger_stats.csv`; `up_full_*.csv`; `up_equal105_*.csv`; `up_stats_*.csv` |
| OA.7 / build | `build_v8_figures.py`; `generate_v8_p0_tables.py`; `build_v8_latex.py`; `build_online_appendix_v8.py`; `build_title_page_v8.py`; `check_v8_gate.py`; `build_overleaf_v8.py`; `build_v8_anon_stage.py`; `v8_p0_common.py`; `v8_p0_joint_mht.py`; `v8_p0_horse_race.py`; `v8_p0_validate.py` | `v8_p0_joint_mht.json`; `v8_p0_horse_race.json`; `v8_p0_validation.json`; `v8_gate_report.json`; `v8_gate_report.md`; `anon_stage_report.json`; standalone title page, anonymous main and appendix TeX; Overleaf ZIP; staged anonymous replication directory |
