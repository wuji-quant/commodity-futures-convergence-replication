"""
v8 P0-1: pre-specified joint multiple-testing families.

Read-only empirical inputs; outputs are written only beside this script.  The
main estimator is a fixed-regressor, date-level circular-block residual bootstrap
under H0: beta1=0.  Sensitivity uses date-block Wild Rademacher weights shared
synchronously across commodities and bars.  B=2,000 and L=5,10 are the defaults
and are used for the formal deliverable.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from v8_p0_common import (
    BASE_X4,
    CTRL1,
    CTRL4,
    HERE,
    PRODUCTS,
    _within_demean,
    add_layers_and_horse_variables,
    fit_panel_dk,
    json_ready,
    load_gated_data,
    trigger_metrics,
    verify_protection,
    write_json_md_stem,
)


@dataclass
class Spec:
    key: str
    label: str
    frequency: str
    horizon: int
    frame: pd.DataFrame
    signal: str
    basket: str
    layer: str = "production"


class Prepared:
    def __init__(self, spec: Spec, global_dates: np.ndarray, half_ids: list):
        self.spec = spec
        xcols = [spec.signal, "res_sig"] + (CTRL4 if spec.frequency == "4H" else CTRL1)
        self.xcols = xcols
        self.ycol = f"fwd_ret_h{spec.horizon}"
        self.fit = fit_panel_dk(spec.frame, self.ycol, xcols, spec.horizon, absorb_cols=("product",))
        sub = self.fit["sample"]
        self.sub = sub
        y = sub[self.ycol].to_numpy(dtype=np.float64)
        X = sub[xcols].to_numpy(dtype=np.float64)
        ent = sub["product"].to_numpy()
        self.ydm, self.Xdm, self.G_entities = _within_demean(y, X, ent)
        self.N, self.K = self.Xdm.shape
        self.XtX_inv = np.linalg.pinv(self.Xdm.T @ self.Xdm)
        self.beta = self.XtX_inv @ (self.Xdm.T @ self.ydm)
        self.A = self.XtX_inv @ self.Xdm.T
        self.Xr = self.Xdm[:, 1:]
        self.br = np.linalg.pinv(self.Xr.T @ self.Xr) @ (self.Xr.T @ self.ydm)
        self.e0 = self.ydm - self.Xr @ self.br
        _, self.t_inv = np.unique(sub["time_idx"].to_numpy(), return_inverse=True)
        self.T_time = int(self.t_inv.max()) + 1
        self.L_dk = int(self.fit["dk_lags"])
        self.dof = ((self.N - 1.0) / max(self.N - self.K - self.G_entities, 1.0)) * (
            self.T_time / max(self.T_time - 1.0, 1.0)
        )
        a1 = self.XtX_inv[:, 0]
        self.w = self.Xdm @ a1
        rows = np.arange(self.N)
        self.W_time = sparse.csr_matrix((self.w, (rows, self.t_inv)), shape=(self.N, self.T_time))
        self.G_time = np.zeros((self.T_time, self.K), dtype=np.float64)
        np.add.at(self.G_time, self.t_inv, self.w[:, None] * self.Xdm)
        self.ent_inv = pd.factorize(ent, sort=True)[0]
        self.entity_masks = [self.ent_inv == g for g in range(self.G_entities)]

        # Verify the optimized bootstrap representation against the frozen DK fit.
        c = self.fit["coefs"][spec.signal]
        if abs(self.beta[0] - c["coef"]) > 1e-9:
            raise RuntimeError(f"Optimized/frozen coefficient mismatch: {spec.key}")

        self.global_dates = global_dates
        self.date_to_global = {str(d): i for i, d in enumerate(global_dates)}
        self.row_global = np.asarray([self.date_to_global[str(d)] for d in sub["trading_date"]], dtype=np.int64)
        if spec.frequency == "4H":
            self.slots = [(p, half) for half in half_ids for p in PRODUCTS]
            self.slot_to_id = {key: i for i, key in enumerate(self.slots)}
            self.row_slot = np.asarray([self.slot_to_id[(p, half)] for p, half in zip(sub["product"], sub["half_id"])], dtype=np.int64)
        else:
            self.slots = [(p, None) for p in PRODUCTS]
            self.slot_to_id = {key: i for i, key in enumerate(self.slots)}
            self.row_slot = np.asarray([self.slot_to_id[(p, None)] for p in sub["product"]], dtype=np.int64)
        self.e0mat = np.full((len(global_dates), len(self.slots)), np.nan, dtype=np.float64)
        self.e0mat[self.row_global, self.row_slot] = self.e0
        self.active_slots = np.flatnonzero(np.isfinite(self.e0mat).any(axis=0))
        self.complete_donor_date = np.isfinite(self.e0mat[:, self.active_slots]).all(axis=1)
        self.slot_rows = [np.flatnonzero(self.row_slot == s) for s in range(len(self.slots))]
        self.meta = trigger_metrics(sub, [spec.signal])
        self.observed = {
            "key": spec.key,
            "label": spec.label,
            "frequency": spec.frequency,
            "horizon_h": spec.horizon,
            "basket": spec.basket,
            "layer": spec.layer,
            **self.meta,
            "t_periods_DK": self.T_time,
            "dk_lags": self.L_dk,
            "beta1_pct": float(self.beta[0]),
            "se1_dk": float(c["se_dk"]),
            "t1_dk": float(c["t_dk"]),
            "p1_raw_two_sided": float(c["p_dk"]),
        }

    def draw_residual_matrix(self, sched: np.ndarray, method: str) -> np.ndarray:
        nb = sched.shape[0]
        if method == "wild":
            E = self.e0[None, :] * sched[:, self.row_global]
        else:
            E = np.empty((nb, self.N), dtype=np.float64)
            for s, rows in enumerate(self.slot_rows):
                if not len(rows):
                    continue
                # Every schedule value is a globally shared, availability-
                # eligible donor date.  No product-specific donor remapping.
                donor_dates = sched[:, self.row_global[rows]]
                E[:, rows] = self.e0mat[donor_dates, s]
        if not np.isfinite(E).all():
            raise RuntimeError(f"Non-finite bootstrap residual for {self.spec.key}")
        return E

    def bootstrap_t(self, schedule: np.ndarray, method: str, batch_size: int) -> np.ndarray:
        B = schedule.shape[0]
        out = np.empty(B, dtype=np.float64)
        for lo in range(0, B, batch_size):
            hi = min(B, lo + batch_size)
            E = self.draw_residual_matrix(schedule[lo:hi], method)
            for mask in self.entity_masks:
                E[:, mask] -= E[:, mask].mean(axis=1, keepdims=True)
            beta_delta = E @ self.A.T
            q = (self.W_time.T @ E.T).T
            q -= beta_delta @ self.G_time.T
            S = np.einsum("bt,bt->b", q, q)
            for lag in range(1, self.L_dk + 1):
                weight = 1.0 - lag / (self.L_dk + 1.0)
                S += 2.0 * weight * np.einsum("bt,bt->b", q[:, lag:], q[:, :-lag])
            se = np.sqrt(np.maximum(self.dof * S, 1e-30))
            out[lo:hi] = beta_delta[:, 0] / se
        if not np.isfinite(out).all():
            raise RuntimeError(f"Non-finite bootstrap t for {self.spec.key}")
        return out


def make_schedule(method: str, L: int, B: int, T: int, seed: int, donor_global: np.ndarray | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    nblocks = int(math.ceil(T / L))
    if method == "residual":
        if donor_global is None or not len(donor_global):
            raise RuntimeError("No common availability-eligible donor dates")
        D = len(donor_global)
        starts = rng.integers(0, D, size=(B, nblocks), endpoint=False)
        offsets = np.arange(L, dtype=np.int64)[None, None, :]
        donor_positions = (starts[:, :, None] + offsets) % D
        donor_positions = donor_positions.reshape(B, nblocks * L)[:, :T]
        return donor_global[donor_positions].astype(np.int32)
    if method == "wild":
        draws = rng.choice(np.asarray([-1, 1], dtype=np.int8), size=(B, nblocks))
        return np.repeat(draws, L, axis=1)[:, :T]
    raise ValueError(method)


def plus_one_p(boot: np.ndarray, observed: float, side: str) -> float:
    B = len(boot)
    if side == "two":
        count = int(np.sum(np.abs(boot) >= abs(observed)))
    elif side == "positive":
        count = int(np.sum(boot >= observed))
    else:
        raise ValueError(side)
    return (1.0 + count) / (B + 1.0)


def stepdown(boot: np.ndarray, observed: np.ndarray, side: str) -> np.ndarray:
    """Romano--Wolf/Westfall--Young studentized stepdown adjusted p-values."""
    K = len(observed)
    obs_order = np.argsort(-np.abs(observed) if side == "two" else -observed)
    boot_order = np.abs(boot[:, obs_order]) if side == "two" else boot[:, obs_order]
    adjusted = np.empty(K, dtype=np.float64)
    running = 0.0
    B = boot.shape[0]
    for j in range(K):
        maxstat = boot_order[:, j:].max(axis=1)
        target = abs(observed[obs_order[j]]) if side == "two" else observed[obs_order[j]]
        raw = (1.0 + int(np.sum(maxstat >= target))) / (B + 1.0)
        running = max(running, raw)
        adjusted[obs_order[j]] = running
    return adjusted


def family_outputs(prepared: dict[str, Prepared], keys: list[str], boots: dict[str, np.ndarray], B: int) -> tuple[list[dict], dict]:
    obs_t = np.asarray([prepared[k].observed["t1_dk"] for k in keys], dtype=np.float64)
    mat = np.column_stack([boots[k] for k in keys])
    adj2 = stepdown(mat, obs_t, "two")
    adj1 = stepdown(mat, obs_t, "positive")
    members = []
    for j, k in enumerate(keys):
        row = dict(prepared[k].observed)
        row.update({
            "p1_bootstrap_two_sided": plus_one_p(mat[:, j], obs_t[j], "two"),
            "p1_bootstrap_positive": plus_one_p(mat[:, j], obs_t[j], "positive"),
            "p1_RW_WY_stepdown_two_sided": float(adj2[j]),
            "p1_RW_WY_stepdown_positive": float(adj1[j]),
            "reject_stepdown_two_sided_5pct": bool(adj2[j] <= 0.05),
            "reject_stepdown_positive_5pct": bool(adj1[j] <= 0.05),
        })
        members.append(row)
    maxabs_obs = float(np.max(np.abs(obs_t)))
    maxpos_obs = float(np.max(obs_t))
    mean_obs = float(np.mean(obs_t))
    quad_obs = float(np.sum(obs_t ** 2))
    maxabs_boot = np.max(np.abs(mat), axis=1)
    maxpos_boot = np.max(mat, axis=1)
    mean_boot = np.mean(mat, axis=1)
    quad_boot = np.sum(mat ** 2, axis=1)
    joint = {
        "K": len(keys),
        "observed_max_abs_t": maxabs_obs,
        "max_abs_t_FWER_p_two_sided": plus_one_p(maxabs_boot, maxabs_obs, "two"),
        "observed_max_t": maxpos_obs,
        "max_t_FWER_p_positive": plus_one_p(maxpos_boot, maxpos_obs, "positive"),
        "observed_mean_t": mean_obs,
        "mean_t_p_two_sided": plus_one_p(mean_boot, mean_obs, "two"),
        "mean_t_p_positive": plus_one_p(mean_boot, mean_obs, "positive"),
        "observed_sum_t_squared": quad_obs,
        "sum_t_squared_joint_p": plus_one_p(quad_boot, quad_obs, "positive"),
    }
    return members, joint


def validate_against_full_reestimation(prepared: dict[str, Prepared], schedule: np.ndarray, method: str) -> dict:
    """Independent slow-path check: rebuild y* and rerun full absorbed OLS+DK."""
    checks = []
    for key in ("lso4_4h_h8", "legacy3_4h_h4", "L2a_4h_h2", "lso4_1d_h5"):
        prep = prepared[key]
        E = prep.draw_residual_matrix(schedule[:1], method)
        ystar = prep.Xr @ prep.br + E[0]
        frame = prep.sub.copy()
        frame["_ystar_bootstrap"] = ystar
        direct = fit_panel_dk(frame, "_ystar_bootstrap", prep.xcols, prep.spec.horizon, absorb_cols=("product",))
        t_direct = float(direct["coefs"][prep.spec.signal]["t_dk"])
        t_fast = float(prep.bootstrap_t(schedule[:1], method, 1)[0])
        orth = float(np.max(np.abs(prep.Xr.T @ prep.e0)))
        error = abs(t_direct - t_fast)
        checks.append({"key": key, "t_full_reestimate": t_direct, "t_fast": t_fast,
                       "abs_error": error, "restricted_score_orthogonality_max": orth})
        if error > 1e-8 or orth > 1e-7:
            raise RuntimeError(f"Bootstrap full-reestimation validation failed: {checks[-1]}")
    return {"method": method, "pass": True, "checks": checks}


def build_specs(data: dict) -> tuple[dict[str, Spec], dict[str, list[str]]]:
    p4l = data["p4_lso"]
    p4g = data["p4_legacy"]
    p1l = data["p1_lso"]
    # Family C/horse attachment is used here only for the three frozen layers.
    # Build its two auxiliary signal panels without invoking any ledger/search.
    if "p4_own" not in data:
        data["p4_own"] = __import__("v8_p0_common").build_4h_panel_dataset(data["u"], data["variants"]["own"], horizons=(1, 2, 4, 8))
        data["p4_ew_lso"] = __import__("v8_p0_common").build_4h_panel_dataset(data["u"], data["variants"]["ew_lso"], horizons=(1, 2, 4, 8))
        data["p4_macro_lso"] = __import__("v8_p0_common").build_4h_panel_dataset(data["u"], data["variants"]["macro_lso"], horizons=(1, 2, 4, 8))
    p4layers = add_layers_and_horse_variables(data)
    specs: dict[str, Spec] = {}

    def add(key, label, freq, h, frame, signal, basket, layer="production"):
        specs[key] = Spec(key, label, freq, h, frame, signal, basket, layer)

    for h in (1, 2, 4, 8):
        add(f"lso4_4h_h{h}", f"Headline LSO four-product 4H h={h}", "4H", h, p4l, "div_sig", "LSO four")
    for h in (1, 3, 5):
        add(f"lso4_1d_h{h}", f"Headline LSO four-product Daily h={h}d", "1D", h, p1l, "div_sig", "LSO four")
    for h in (1, 2, 4, 8):
        add(f"legacy4_4h_h{h}", f"Legacy self-inclusive four-product 4H h={h}", "4H", h, p4g, "div_sig", "Legacy four")
        add(f"lso3_4h_h{h}", f"LSO MA/RB/FU 4H h={h}", "4H", h, p4l[p4l["product"] != "M"], "div_sig", "LSO three")
        add(f"legacy3_4h_h{h}", f"Legacy MA/RB/FU 4H h={h}", "4H", h, p4g[p4g["product"] != "M"], "div_sig", "Legacy three")
    for layer, sig, label in (("L1", "D_L1", "L1 bare abs(mz)>=2.15, low Sync"),
                              ("L2a", "D_L2a", "L2a L1 + CLV exhaustion confirmation"),
                              ("L2b", "D_L2b", "L2b L2a + VFR/OI/holiday production gates")):
        for h in (1, 2, 4, 8):
            add(f"{layer}_4h_h{h}", f"LSO {label} 4H h={h}", "4H", h, p4layers, sig, "LSO four", layer)

    fam_a = [f"lso4_4h_h{h}" for h in (1, 2, 4, 8)] + [f"lso4_1d_h{h}" for h in (1, 3, 5)]
    fam_core = [f"lso4_4h_h{h}" for h in (4, 8)] + [f"lso4_1d_h{h}" for h in (3, 5)]
    fam_b = []
    for basket in ("lso4", "legacy4", "lso3", "legacy3"):
        fam_b += [f"{basket}_4h_h{h}" for h in (1, 2, 4, 8)]
    fam_c = [f"{layer}_4h_h{h}" for layer in ("L1", "L2a", "L2b") for h in (1, 2, 4, 8)]
    return specs, {"Family_A_K7": fam_a, "Family_A_H1_core_K4": fam_core, "Family_B_K16": fam_b, "Family_C_K12": fam_c}


def f6(x) -> str:
    return "—" if x is None else f"{float(x):.6f}"


def p8(x) -> str:
    return "—" if x is None else f"{float(x):.8f}"


def make_markdown(payload: dict) -> str:
    lines = [
        "# v8 P0-1：主面板联合多重检验（完整结果）", "",
        "> 本文件是只读事后效度检验，不是模型选择试验。未修改稿件、v2–v7 存档、原始数据、过滤器或 217 模型选择账本。", "",
        "## 复现硬门", "",
        f"状态：**{payload['reproduction_gate']['status']}**。两支脚本均在任何结果输出前独立执行同一硬门。", "",
        "| 规格 | beta1 (%) | DK SE | DK t | 原始双侧 p | N | 触发 | 触发交易日 |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for key, label in (("headline_lso_4h_h8", "Headline LSO 4H h=8"), ("legacy_self_inclusive_4h_h8", "Legacy 4H h=8")):
        r = payload["reproduction_gate"][key]
        lines.append(f"| {label} | {r['beta1_pct']:.10f} | {r['se_dk']:.10f} | {r['t_dk']:.10f} | {r['p_dk']:.10f} | {r['N']} | {r['triggers']} | {r['trigger_dates']} |")
    lines += [
        "", "## 口径", "",
        f"- 每个家族、每种方法均使用 B={payload['config']['B']}；p 值采用加一修正 `(1+exceedances)/(B+1)`，最小可能值为 `{1/(payload['config']['B']+1):.10f}`。",
        "- 主口径：固定回归元、各规格在 H0: beta1=0 下重估受限模型，按共同可用交易日历做循环重叠区块残差自助。每一目标日期的全部品种/时段槽位严格使用同一来源日期；donor block 仅取能完整覆盖全部规格各自面板掩码的日期，任何缺失直接报错，不做逐品种换日、补值或填零。", 
        "- 敏感性：固定顺序、非重叠交易日区块 Wild Rademacher 权重；同一区块内所有日期、品种和 4H 时段共用一个 ±1 权重。",
        "- 同一家族内所有期限/品种篮子/层级共用同一全局重抽样 schedule；4H 与 Daily 也按同一交易日 schedule 联合重抽样。",
        "- DK t 在每个 bootstrap 样本中重新计算，带宽沿用该规格 v7 DK 规则。Stepdown 为 studentized Romano–Wolf / Westfall–Young；双侧列按 |t| 排序，正向列按 t 排序并实施单调化。",
        "- Family C 是低同步样本中的离散方向触发预测回归：L1=Sync<0.46 且 |mz|>=2.15；L2a=L1+对应方向蜡烛/CLV 确认；L2b=L2a+VFR+OI+Holiday，且程序逐元素断言 L2b==D_lso。",
        "- Mean-t 同时给出双侧与正向 p；二次型为 sum(t_k^2)。四种重抽样口径全部列出，不从中择优。", "",
        "## 家族层面联合检验", "",
        "| 家族 | 方法 | L | K | Max-abs-t 观测 | Max-abs-t FWER p | Max-t 观测 | Max-t 正向 FWER p | Mean-t 观测 | Mean-t 双侧 p | Mean-t 正向 p | sum(t^2) 观测 | 二次型 p |",
        "|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for fname, family in payload["families"].items():
        for method in family["methods"]:
            j = method["joint"]
            lines.append(
                f"| {fname} | {method['method']} | {method['L']} | {j['K']} | {f6(j['observed_max_abs_t'])} | {p8(j['max_abs_t_FWER_p_two_sided'])} | "
                f"{f6(j['observed_max_t'])} | {p8(j['max_t_FWER_p_positive'])} | {f6(j['observed_mean_t'])} | {p8(j['mean_t_p_two_sided'])} | "
                f"{p8(j['mean_t_p_positive'])} | {f6(j['observed_sum_t_squared'])} | {p8(j['sum_t_squared_joint_p'])} |"
            )
    for fname, family in payload["families"].items():
        lines += ["", f"## {fname}：全部成员", ""]
        for method in family["methods"]:
            lines += [
                f"### {method['method']}，L={method['L']}，seed={method['seed']}", "",
                "| 规格 | N | 触发 | 日期 | beta1 (%) | DK t | 原始双侧 p | 自助双侧 p | RW/WY 双侧 FWER p | RW/WY 正向 FWER p | 双侧5%拒绝 |",
                "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--:|",
            ]
            for r in method["members"]:
                sigkey = "div_sig" if r["layer"] == "production" else f"D_{r['layer']}"
                trig = r.get(f"{sigkey}_triggers")
                dates = r.get(f"{sigkey}_dates")
                lines.append(
                    f"| {r['label']} | {r['N']} | {trig} | {dates} | {f6(r['beta1_pct'])} | {f6(r['t1_dk'])} | {p8(r['p1_raw_two_sided'])} | "
                    f"{p8(r['p1_bootstrap_two_sided'])} | {p8(r['p1_RW_WY_stepdown_two_sided'])} | {p8(r['p1_RW_WY_stepdown_positive'])} | "
                    f"{'是' if r['reject_stepdown_two_sided_5pct'] else '否'} |"
                )
            lines.append("")
    lines += ["## 只读完整性", "", "```json", json.dumps(payload["integrity_final"], ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--boots", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=100)
    args = ap.parse_args()
    if args.boots <= 0:
        raise ValueError("B must be positive")
    start = time.time()
    data = load_gated_data(horse=False)
    print("[HARD GATE PASS] v7 Table 2 LSO and Legacy h=8 exactly match at published rounding", flush=True)
    if args.gate_only:
        print(json.dumps(json_ready(data["gate"]), ensure_ascii=False, indent=2))
        return 0
    specs, families = build_specs(data)
    global_dates = np.sort(data["u"]["4H"]["MA"]["trading_date"].unique())
    half_ids = sorted(data["u"]["4H"]["MA"]["half_id"].unique().tolist())
    print(f"Preparing {len(specs)} unique specifications; family memberships={sum(map(len, families.values()))}", flush=True)
    prepared = {k: Prepared(specs[k], global_dates, half_ids) for k in specs}
    # Cross-check all known v7 LSO headline rows, beyond the two mandatory h=8 gates.
    expected = {
        "lso4_4h_h1": (0.056, 0.509, 0.611), "lso4_4h_h2": (0.249, 1.496, 0.135),
        "lso4_4h_h4": (0.547, 2.057, 0.040), "lso4_4h_h8": (0.764, 2.047, 0.041),
        "lso4_1d_h1": (0.208, 1.220, 0.223), "lso4_1d_h3": (0.616, 2.033, 0.042),
        "lso4_1d_h5": (0.770, 2.063, 0.039),
    }
    crosschecks = {}
    for key, (b, t, p) in expected.items():
        o = prepared[key].observed
        passed = round(o["beta1_pct"], 3) == b and round(o["t1_dk"], 3) == t and round(o["p1_raw_two_sided"], 3) == p
        crosschecks[key] = {"pass": passed, "observed": [o["beta1_pct"], o["t1_dk"], o["p1_raw_two_sided"]], "v7_rounded": [b, t, p]}
    if not all(x["pass"] for x in crosschecks.values()):
        raise RuntimeError("Full Table 2 LSO cross-check failed: " + json.dumps(crosschecks))

    eligible = np.ones(len(global_dates), dtype=bool)
    for prep in prepared.values():
        eligible &= prep.complete_donor_date
    donor_global = np.flatnonzero(eligible)
    if not len(donor_global):
        raise RuntimeError("No common complete-mask donor dates across the pre-specified families")
    donor_receipt = {
        "rule": "intersection of dates with complete restricted-residual masks for every unique specification; no fallback",
        "donor_dates": int(len(donor_global)),
        "recipient_calendar_dates": int(len(global_dates)),
        "first_donor_date": str(global_dates[donor_global[0]]),
        "last_donor_date": str(global_dates[donor_global[-1]]),
        "block_acceptance_rate_pct": 100.0,
    }
    print("Common complete-mask donor receipt: " + json.dumps(donor_receipt), flush=True)

    payload = {
        "analysis": "v8 P0-1 joint multiple-hypothesis testing; read-only post-selection validity audit",
        "config": {
            "B": args.boots, "L": [5, 10], "methods": ["date-level circular block residual", "date-block Wild Rademacher"],
            "batch_size": args.batch_size, "plus_one_p_value_correction": True,
            "random_schedule_shared_within_family_and_across_frequencies": True,
            "common_complete_mask_donor_receipt": donor_receipt,
            "model_selection_ledger_expanded": False,
        },
        "reproduction_gate": data["gate"],
        "full_table2_lso_crosschecks": crosschecks,
        "bootstrap_full_reestimation_validation": [],
        "families": {},
    }
    for method in ("residual", "wild"):
        for L in (5, 10):
            seed = 20261213 + 1009 * L + (0 if method == "residual" else 100000)
            schedule = make_schedule(method, L, args.boots, len(global_dates), seed, donor_global=donor_global)
            print(f"[{method} L={L}] schedule={schedule.shape}; running {len(prepared)} specs", flush=True)
            validation = validate_against_full_reestimation(prepared, schedule, method)
            validation["L"] = L
            payload["bootstrap_full_reestimation_validation"].append(validation)
            boots = {}
            for i, key in enumerate(prepared, 1):
                t0 = time.time()
                boots[key] = prepared[key].bootstrap_t(schedule, method, args.batch_size)
                print(f"  {i:02d}/{len(prepared)} {key}: {time.time()-t0:.2f}s", flush=True)
            for fname, keys in families.items():
                members, joint = family_outputs(prepared, keys, boots, args.boots)
                entry = payload["families"].setdefault(fname, {"members_in_order": keys, "methods": []})
                entry["methods"].append({
                    "method": method, "L": L, "B": args.boots, "seed": seed,
                    "members": members, "joint": joint,
                })
    payload["integrity_final"] = verify_protection(data["protection"])
    payload["elapsed_seconds"] = time.time() - start
    payload["formal_B2000"] = args.boots == 2000
    markdown = make_markdown(payload)
    if not args.no_write:
        if args.boots != 2000:
            raise RuntimeError("Refusing to write formal output with B != 2000; use --no-write for pilot runs")
        write_json_md_stem("v8_p0_joint_mht", payload, markdown)
        print(f"Wrote {HERE / 'v8_p0_joint_mht.json'} and .md", flush=True)
    else:
        print(markdown)
    print(f"DONE in {time.time()-start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
