"""
v8 P0-2: incremental-predictive-power Horse Race (M1--M7).

All variants use frozen thresholds/gates and read-only empirical inputs.  The
script independently enforces both v7 Table 2 h=8 reproduction gates before any
regression result is written.  Outputs are JSON and Markdown beside this file.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import json
import time

import numpy as np
import pandas as pd

from v8_p0_common import (
    CTRL1,
    CTRL4,
    HERE,
    PRODUCTS,
    add_layers_and_horse_variables,
    fit_panel_dk,
    json_ready,
    load_gated_data,
    make_daily_horse_panel,
    rolling_z,
    trigger_metrics,
    verify_protection,
    write_json_md_stem,
)


def prepare_frames(data: dict) -> dict:
    p4 = add_layers_and_horse_variables(data)
    p4["session"] = np.where(p4["half_id"].to_numpy() == 0, "night", "day")
    p1 = make_daily_horse_panel(data, p4)
    for frame in (p4, p1):
        frame["product_session"] = frame["product"].astype(str) + "_" + frame["session"].astype(str)
    return {"4H": p4, "1D": p1}


def overlap_audit(frame: pd.DataFrame, frequency: str) -> dict:
    signals = ["D_lso", "D_own", "D_ew_lso", "D_macro_lso"]
    out = {"frequency": frequency, **trigger_metrics(frame, signals)}
    # Directional conflicts are reported separately from zero/nonzero overlap.
    base = frame["D_lso"].to_numpy()
    for sig in signals[1:]:
        other = frame[sig].to_numpy()
        both = (base != 0) & (other != 0)
        out[f"directional_conflict_D_lso__{sig}"] = int(np.sum(both & (base != other)))
    return out


def model_definitions(freq: str) -> list[dict]:
    z = ["res_sig"] + (CTRL4 if freq == "4H" else CTRL1)
    if freq == "4H":
        # ret_lag1/ret_lag4 in Z are exactly the expanded own lags.  They are
        # replaced, not duplicated, in M4; all other original controls remain.
        z4 = ["res_sig", "yz_vol", "log_rel_vol", "oi_chg5"]
    else:
        # Daily ret_lag1/ret_lag5 are daily returns, whereas M4's explicitly
        # requested own lags remain 1/4/12/24 4H-bar returns at the daily close.
        z4 = z
    own_lags = ["own_ret_lag1", "own_ret_lag4", "own_ret_lag12", "own_ret_lag24"]
    factors = ["macro_ret0", "macro_ret_lag1", "sector_ret0", "sector_ret_lag1", "ref24"]
    return [
        {"model": "M1", "label": "Headline LSO baseline", "x": ["D_lso"] + z,
         "primary": ["D_lso"], "signals": ["D_lso"], "absorb": ("product",)},
        {"model": "M2", "label": "Pure own-reversal baseline", "x": ["D_own"] + z,
         "primary": ["D_own"], "signals": ["D_own"], "absorb": ("product",)},
        {"model": "M3", "label": "Discrete head-to-head Horse Race", "x": ["D_lso", "D_own"] + z,
         "primary": ["D_lso", "D_own"], "signals": ["D_lso", "D_own"], "absorb": ("product",),
         "contrast": ("D_lso", "D_own")},
        {"model": "M4", "label": "Continuous own z + 1/4/12/24-bar own lags", "x": ["D_lso", "own_z"] + own_lags + z4,
         "primary": ["D_lso", "own_z"] + own_lags, "signals": ["D_lso"], "absorb": ("product",)},
        {"model": "M5", "label": "Macro/sector factors + 24-bar reference return", "x": ["D_lso"] + factors + z,
         "primary": ["D_lso"] + factors, "signals": ["D_lso"], "absorb": ("product",)},
        {"model": "M6a", "label": "Commodity FE + trading-date FE", "x": ["D_lso"] + z,
         "primary": ["D_lso"], "signals": ["D_lso"], "absorb": ("product", "trading_date")},
        {"model": "M6b", "label": "Commodity FE + exact time-bar FE", "x": ["D_lso"] + z,
         "primary": ["D_lso"], "signals": ["D_lso"], "absorb": ("product", "time_idx")},
        {"model": "M6c", "label": "Commodity x session FE + trading-date FE", "x": ["D_lso"] + z,
         "primary": ["D_lso"], "signals": ["D_lso"], "absorb": ("product_session", "trading_date")},
        {"model": "M7_EW_single", "label": "EW-LSO alternative alone", "x": ["D_ew_lso"] + z,
         "primary": ["D_ew_lso"], "signals": ["D_ew_lso"], "absorb": ("product",)},
        {"model": "M7_EW_joint", "label": "Headline + EW-LSO joint", "x": ["D_lso", "D_ew_lso"] + z,
         "primary": ["D_lso", "D_ew_lso"], "signals": ["D_lso", "D_ew_lso"], "absorb": ("product",),
         "contrast": ("D_lso", "D_ew_lso")},
        {"model": "M7_Macro_single", "label": "Macro-Only-LSO alternative alone", "x": ["D_macro_lso"] + z,
         "primary": ["D_macro_lso"], "signals": ["D_macro_lso"], "absorb": ("product",)},
        {"model": "M7_Macro_joint", "label": "Headline + Macro-Only-LSO joint", "x": ["D_lso", "D_macro_lso"] + z,
         "primary": ["D_lso", "D_macro_lso"], "signals": ["D_lso", "D_macro_lso"], "absorb": ("product",),
         "contrast": ("D_lso", "D_macro_lso")},
    ]


def run_models(frames: dict) -> list[dict]:
    rows = []
    for freq, horizons in (("4H", (2, 4, 8)), ("1D", (5,))):
        frame = frames[freq]
        for h in horizons:
            for definition in model_definitions(freq):
                fit = fit_panel_dk(
                    frame,
                    y_col=f"fwd_ret_h{h}",
                    x_cols=definition["x"],
                    horizon_h=h,
                    absorb_cols=definition["absorb"],
                    contrast_pair=definition.get("contrast"),
                )
                signals = definition["signals"]
                meta = trigger_metrics(fit["sample"], signals)
                alias = None
                if freq == "1D" and definition["model"] == "M6b":
                    alias = "Daily exact Time-Bar FE equals trading-date FE; numerically aliases M6a"
                if freq == "1D" and definition["model"] == "M6c":
                    alias = "Daily has one close session; Commodity x session FE + Date FE numerically aliases M6a"
                rows.append({
                    "frequency": freq, "horizon_h": h,
                    "model": definition["model"], "label": definition["label"],
                    "primary_variables": definition["primary"],
                    "x_columns": definition["x"],
                    "absorbed_fixed_effects": list(definition["absorb"]),
                    "absorb_group_counts": fit["absorb_group_counts"],
                    "fixed_effect_df": fit["df_fe"],
                    "fe_connected_components": fit["fe_connected_components"],
                    "N": fit["n_obs"], "T_DK": fit["t_periods"], "DK_lags": fit["dk_lags"],
                    "design_rank": fit["design_rank"], "design_columns": fit["design_columns"],
                    "design_condition": fit["design_condition"],
                    "trigger_and_overlap": meta,
                    "coefficients": {name: {**c, "reject_zero_two_sided_5pct": bool(c["p_dk"] <= 0.05)}
                                     for name, c in fit["coefs"].items()},
                    "contrast_D_lso_minus_competitor": fit["contrast"],
                    "daily_fixed_effect_alias": alias,
                })
                print(f"  {freq} h={h} {definition['model']}: N={fit['n_obs']}", flush=True)
    return rows


def _variance_parts(own: np.ndarray, ref: np.ndarray) -> dict:
    valid = np.isfinite(own) & np.isfinite(ref)
    own, ref = own[valid], ref[valid]
    spread = own - ref
    vo = float(np.var(own, ddof=1))
    vr = float(np.var(ref, ddof=1))
    cov = float(np.cov(own, ref, ddof=1)[0, 1])
    vs = float(np.var(spread, ddof=1))
    return {
        "N": int(len(own)),
        "var_own_centered": vo, "var_reference_centered": vr, "cov_own_reference": cov,
        "var_spread_numerator": vs,
        "own_share": vo / vs, "reference_share": vr / vs, "minus_2cov_share": -2.0 * cov / vs,
        "sum_of_three_shares": (vo + vr - 2.0 * cov) / vs,
    }


def decomposition(data: dict, frames: dict) -> dict:
    """Exact rolling-24 numerator and variance decompositions for M7 baskets."""
    out = {}
    p4 = frames["4H"]
    signal_by_basket = {"lso": "D_lso", "ew_lso": "D_ew_lso", "macro_lso": "D_macro_lso"}
    for basket, sig in signal_by_basket.items():
        records = []
        for p in PRODUCTS:
            a = data["aux"][p]
            own = pd.Series(a["y_log"])
            ref = pd.Series(a["refs"][basket])
            own_c = (own - own.rolling(24, min_periods=24).mean()).to_numpy(dtype=np.float64)
            ref_c = (ref - ref.rolling(24, min_periods=24).mean()).to_numpy(dtype=np.float64)
            own_c_full, ref_c_full = own_c, ref_c
            mz = rolling_z(a["y_log"] - a["refs"][basket], 24)
            mz_frozen = data["variants"][basket][p]["mz24_prior"]
            finite = np.isfinite(mz) & np.isfinite(mz_frozen)
            mz_error = float(np.max(np.abs(mz[finite] - mz_frozen[finite])))
            if mz_error > 1e-9:
                raise RuntimeError(f"Decomposition does not reconstruct frozen mz: {basket}/{p}: {mz_error}")
            sub = p4[p4["product"] == p].sort_values("time_idx")
            idx = sub["time_idx"].to_numpy(dtype=np.int64)
            trigger = sub[sig].to_numpy() != 0
            # p4 drops warmup rows; align every full-length feature by time_idx.
            own_c, ref_c = own_c_full[idx], ref_c_full[idx]
            sign = np.sign(mz[idx])
            own_dir = -sign * own_c
            ref_dir = sign * ref_c
            total_dir = own_dir + ref_dir
            tr = trigger & np.isfinite(total_dir) & (np.abs(total_dir) > 1e-14)
            ratio_own = own_dir[tr] / total_dir[tr]
            ratio_ref = ref_dir[tr] / total_dir[tr]
            pooled_mean_own = float(np.mean(own_dir[tr]))
            pooled_mean_ref = float(np.mean(ref_dir[tr]))
            pooled_mean_total = float(np.mean(total_dir[tr]))
            records.append({
                "product": p,
                "triggers": int(tr.sum()),
                "trigger_mean_own_directional_contribution": pooled_mean_own,
                "trigger_mean_reference_directional_contribution": pooled_mean_ref,
                "trigger_mean_total_absolute_directional_deviation": pooled_mean_total,
                "trigger_own_share_from_mean_components": pooled_mean_own / pooled_mean_total,
                "trigger_reference_share_from_mean_components": pooled_mean_ref / pooled_mean_total,
                "trigger_own_share_median_of_row_ratios": float(np.median(ratio_own)) if len(ratio_own) else None,
                "trigger_reference_share_median_of_row_ratios": float(np.median(ratio_ref)) if len(ratio_ref) else None,
                "mz_reconstruction_max_abs_error": mz_error,
                "rolling24_variance_decomposition": _variance_parts(own_c, ref_c),
                "_own_c": own_c, "_ref_c": ref_c, "_own_dir": own_dir, "_ref_dir": ref_dir,
                "_total_dir": total_dir, "_tr": tr,
            })
        own_all = np.concatenate([r["_own_dir"][r["_tr"]] for r in records])
        ref_all = np.concatenate([r["_ref_dir"][r["_tr"]] for r in records])
        total_all = np.concatenate([r["_total_dir"][r["_tr"]] for r in records])
        own_c_all = np.concatenate([r["_own_c"] for r in records])
        ref_c_all = np.concatenate([r["_ref_c"] for r in records])
        ratio_own = own_all / total_all
        ratio_ref = ref_all / total_all
        pooled = {
            "product": "POOLED",
            "triggers": int(len(total_all)),
            "trigger_mean_own_directional_contribution": float(np.mean(own_all)),
            "trigger_mean_reference_directional_contribution": float(np.mean(ref_all)),
            "trigger_mean_total_absolute_directional_deviation": float(np.mean(total_all)),
            "trigger_own_share_from_mean_components": float(np.mean(own_all) / np.mean(total_all)),
            "trigger_reference_share_from_mean_components": float(np.mean(ref_all) / np.mean(total_all)),
            "trigger_own_share_median_of_row_ratios": float(np.median(ratio_own)),
            "trigger_reference_share_median_of_row_ratios": float(np.median(ratio_ref)),
            "mz_reconstruction_max_abs_error": float(max(r["mz_reconstruction_max_abs_error"] for r in records)),
            "rolling24_variance_decomposition": _variance_parts(own_c_all, ref_c_all),
        }
        for r in records:
            for key in list(r):
                if key.startswith("_"):
                    del r[key]
        out[basket] = {"signal": sig, "pooled": pooled, "by_product": records,
                       "share_identity": "own_share + reference_share = 1 for trigger means; variance shares additionally include -2Cov"}
    return out


def f6(x) -> str:
    return "—" if x is None else f"{float(x):.6f}"


def p8(x) -> str:
    return "—" if x is None else f"{float(x):.8f}"


def make_markdown(payload: dict) -> str:
    lines = [
        "# v8 P0-2：增量预测力 Horse Race（M1–M7 完整结果）", "",
        "> 只读事后效度检验；未改过滤器、未搜索参数、未扩展 217 模型选择账本。所有系数单位：因变量为前瞻收益百分数时，系数为百分点；连续变量单位见口径。", "",
        "## 复现硬门", "",
        f"状态：**{payload['reproduction_gate']['status']}**。本脚本独立重建数据并通过两条硬门后才估计 M1–M7。", "",
        "| 规格 | beta1 (%) | DK SE | DK t | 原始双侧 p | N | 触发 | 日期 |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for key, label in (("headline_lso_4h_h8", "Headline LSO 4H h=8"), ("legacy_self_inclusive_4h_h8", "Legacy 4H h=8")):
        r = payload["reproduction_gate"][key]
        lines.append(f"| {label} | {r['beta1_pct']:.10f} | {r['se_dk']:.10f} | {r['t_dk']:.10f} | {r['p_dk']:.10f} | {r['N']} | {r['triggers']} | {r['trigger_dates']} |")
    lines += [
        "", "## 构造与识别口径", "",
        "- `own_z` 是仅由本品种累计 log 价格构造的 24-bar z-score；`D_own` 只把 LSO 的 mz 换成 own_z，Sync<0.46、|z|>=2.15、CLV、VFR、OI、Holiday 与方向规则完全不变。Z 保留原 `res_sig` 与五个基线控制。",
        "- M4 的 own_z 保留原始带符号尺度；自身滞后收益单位为百分数。4H 中扩展的 lag1/lag4 替代 Z 中完全相同的两列，避免伪共线；Daily 的 Z 日收益滞后与收盘处附加的 4H-bar 滞后同时保留。",
        "- M5 的宏观/行业当期与滞后收益及 ref24 均为百分数。M 没有经验证的农业同业链，行业因子置零且不以其他行业冒充；行业斜率由 MA/RB/FU 的可用变化识别。",
        "- M6a=商品+交易日 FE；M6b=商品+精确 4H-Bar FE；M6c=商品×日/夜盘 FE+交易日 FE。Daily 只有收盘一个 session，故 M6b/M6c 与 M6a 数值别名，原样报告而不伪称独立证据。",
        "- EW-LSO 对三个严格去自身行业篮子等权；Macro-Only LSO 使用同步去自身宏观篮子。并跑模型报告 D_lso 减竞争信号的 DK Wald 差检验。",
        "- 高维 FE 用交替投影吸收；DK 小样本自由度按 FE 关联图连通分量计算吸收秩。每行报告设计秩/列数；秩不足会直接报错而非输出伪估计。Daily M4/M5 变量按品种×日期整行 tail(1) 取同一收盘 bar，不逐列跳过 NaN。",  "",
        "## 全样本触发重合审计", "",
        "| 频率 | 信号 | 触发 | 日期 | 与 D_lso 重合 | 占 D_lso % | 占本信号 % | Jaccard % | 同向占重合 % | 方向冲突数 |",
        "|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for audit in payload["overlap_audit_full_panel"]:
        freq = audit["frequency"]
        for sig in ("D_lso", "D_own", "D_ew_lso", "D_macro_lso"):
            if sig == "D_lso":
                lines.append(f"| {freq} | {sig} | {audit[sig+'_triggers']} | {audit[sig+'_dates']} | — | — | — | — | — | — |")
            else:
                o = audit[f"overlap_D_lso__{sig}"]
                lines.append(f"| {freq} | {sig} | {audit[sig+'_triggers']} | {audit[sig+'_dates']} | {o['count']} | {f6(o['pct_of_D_lso'])} | {f6(o['pct_of_other'])} | {f6(o['jaccard_pct'])} | {f6(o['direction_agreement_given_overlap_pct'])} | {audit['directional_conflict_D_lso__'+sig]} |")
    lines += [
        "", "## M1–M7 关键系数长表（不挑选规格）", "",
        "每一模型×期限的全部新增/竞争变量均列出；所有原始控制变量系数另完整保存在 JSON 的 `coefficients` 中。", "",
        "| 频率 | h | 模型 | 吸收 FE | N | 变量 | 系数 | DK SE | DK t | 双侧 p | p<=.05拒绝 | 该变量触发 | 与D_lso重合 | D_lso减竞争变量差p | 设计秩/列数 |",
        "|:--|--:|:--|:--|--:|:--|--:|--:|--:|--:|:--:|--:|--:|--:|:--:|",
    ]
    for r in payload["results"]:
        for var in r["primary_variables"]:
            c = r["coefficients"][var]
            tm = r["trigger_and_overlap"]
            trig = tm.get(f"{var}_triggers")
            ov = tm.get(f"overlap_D_lso__{var}", {})
            diffp = r["contrast_D_lso_minus_competitor"]["p_dk"] if var == "D_lso" and r["contrast_D_lso_minus_competitor"] else None
            lines.append(
                f"| {r['frequency']} | {r['horizon_h']} | {r['model']} | {'+'.join(r['absorbed_fixed_effects'])} | {r['N']} | {var} | "
                f"{f6(c['coef'])} | {f6(c['se_dk'])} | {f6(c['t_dk'])} | {p8(c['p_dk'])} | {'是' if c['reject_zero_two_sided_5pct'] else '否'} | {trig if trig is not None else '—'} | "
                f"{ov.get('count', '—')} | {p8(diffp)} | {r['design_rank']}/{r['design_columns']} |"
            )
    lines += ["", "## M7：log P_i 与 R_-i 对偏离的贡献拆解", "",
              "触发贡献按 convergence-direction 符号对齐：own=`-sign(mz)*centered(logP_i)`，reference=`+sign(mz)*centered(R_-i)`；两者之和为总方向偏离。主占比是触发均值成分之比，因此二者精确相加为 1；行比率中位数另列。方差拆解含 `own + reference - 2Cov = 1`，协方差项不强行美化。", "",
              "| 篮子 | 品种 | 触发 | 触发Own占比(均值成分) | 触发Ref占比(均值成分) | Own行比率中位数 | Ref行比率中位数 | 方差Own占比 | 方差Ref占比 | -2Cov占比 |",
              "|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for basket, d in payload["decomposition"].items():
        for r in [d["pooled"]] + d["by_product"]:
            v = r["rolling24_variance_decomposition"]
            lines.append(
                f"| {basket} | {r['product']} | {r['triggers']} | {f6(r['trigger_own_share_from_mean_components'])} | {f6(r['trigger_reference_share_from_mean_components'])} | "
                f"{f6(r['trigger_own_share_median_of_row_ratios'])} | {f6(r['trigger_reference_share_median_of_row_ratios'])} | "
                f"{f6(v['own_share'])} | {f6(v['reference_share'])} | {f6(v['minus_2cov_share'])} |"
            )
    lines += ["", "## 只读完整性", "", "```json", json.dumps(payload["integrity_final"], ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    start = time.time()
    data = load_gated_data(horse=True)
    print("[HARD GATE PASS] independent Horse Race reproduction of v7 Table 2", flush=True)
    if args.gate_only:
        print(json.dumps(json_ready(data["gate"]), ensure_ascii=False, indent=2))
        return 0
    frames = prepare_frames(data)
    overlaps = [overlap_audit(frames["4H"], "4H"), overlap_audit(frames["1D"], "1D")]
    results = run_models(frames)
    decomp = decomposition(data, frames)
    payload = {
        "analysis": "v8 P0-2 incremental predictive power Horse Race; read-only post-selection validity audit",
        "reproduction_gate": data["gate"],
        "config": {
            "horizons": {"4H": [2, 4, 8], "1D": [5]},
            "thresholds_unchanged": {"sync_lt": 0.46, "abs_z_gte": 2.15, "rolling_bars": 24},
            "standard_errors": "Driscoll-Kraay Bartlett HAC with v7 bandwidth and full absorbed-FE small-sample adjustment",
            "M5_M_sector_rule": "sector factor=0 because no validated agricultural peer chain; no unrelated-sector substitution",
            "M7_contrast": "D_lso minus alternative, two-sided DK Wald",
            "model_selection_ledger_expanded": False,
        },
        "overlap_audit_full_panel": overlaps,
        "daily_close_source_audit": {
            "method": "one entire tail(1) row per product/date after sorting by time_idx/half_id; no column-wise NaN skipping",
            "rows": int(len(frames["1D"])),
            "missing_source_rows": int(frames["1D"]["daily_source_time_idx"].isna().sum()),
            "source_half_id_counts": {str(k): int(v) for k, v in frames["1D"]["daily_source_half_id"].value_counts(dropna=False).items()},
        },
        "results": results,
        "decomposition": decomp,
    }
    payload["integrity_final"] = verify_protection(data["protection"])
    payload["elapsed_seconds"] = time.time() - start
    markdown = make_markdown(payload)
    if not args.no_write:
        write_json_md_stem("v8_p0_horse_race", payload, markdown)
        print(f"Wrote {HERE / 'v8_p0_horse_race.json'} and .md", flush=True)
    else:
        print(markdown)
    print(f"DONE in {time.time()-start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
