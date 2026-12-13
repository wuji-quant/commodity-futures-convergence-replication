"""
Shared read-only data, reproduction-gate, and panel-econometrics utilities for v8 P0.

No function in this module writes outside paper_research/outputs/v8_p0_checks.
The two entry-point scripts independently execute the v7 Table 2 hard gates before
producing any result file.  All signal parameters remain frozen.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import hashlib
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_research.src.academic_engine import (  # noqa: E402
    TRADABLE_UNIVERSE,
    load_academic_universe,
)
from paper_research.src.panel_econometrics import (  # noqa: E402
    _within_demean,
    build_1d_panel_dataset,
    build_4h_panel_dataset,
    panel_fe_ols_dk_nw,
)
from paper_research.src.strategies_academic import (  # noqa: E402
    _causal_dlog_from_price,
    _chain_sector_basket,
    build_features_for_timeframe_v2,
)

PRODUCTS = tuple(TRADABLE_UNIVERSE)
CTRL4 = ["ret_lag1", "ret_lag4", "yz_vol", "log_rel_vol", "oi_chg5"]
CTRL1 = ["ret_lag1", "ret_lag5", "realized_vol", "log_rel_vol", "oi_chg5"]
BASE_X4 = ["div_sig", "res_sig"] + CTRL4
BASE_X1 = ["div_sig", "res_sig"] + CTRL1
HORIZONS4 = (1, 2, 4, 8)
HORIZONS1 = (1, 3, 5)
PARAMS = {"sync_th": 0.46, "z_th": 2.15, "tp_yz": 5.4}
V7_CORE = [
    "paper_research/manuscript/paper_v7_jfm.md",
    "paper_research/manuscript/paper_v7_jfm.tex",
    "paper_research/manuscript/paper_v7_online_appendix.md",
    "paper_research/manuscript/online_appendix_v7.tex",
    "paper_research/manuscript/cover_letter_jfm.md",
    "paper_research/manuscript/paper_v7_jfm_overleaf.zip",
    "paper_research/manuscript/replication_package_anon.zip",
    "paper_research/outputs/v7_final_checks/v7_lso_account_check.json",
    "paper_research/outputs/v7_final_checks/v7_power_mde.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def capture_protection() -> dict:
    """Capture v2--v6 archived hashes, v7 core hashes, and data baseline state."""
    archived = json.loads((PAPER / "outputs/v7_final_checks/protected_archive_baseline.json").read_text(encoding="utf-8-sig"))
    archive_hashes = {r["path"]: sha256_file(ROOT / r["path"]) for r in archived}
    v7_hashes = {rel: sha256_file(ROOT / rel) for rel in V7_CORE if (ROOT / rel).exists()}
    baseline = json.loads((PAPER / "outputs/readonly_baseline_snapshot.json").read_text(encoding="utf-8"))
    data_state = {}
    for rel, meta in baseline.items():
        p = ROOT / rel
        if not p.exists():
            raise RuntimeError(f"Read-only baseline file missing: {rel}")
        st = p.stat()
        data_state[rel] = [int(st.st_size), int(st.st_mtime_ns)]
    return {"archived_v2_v6": archive_hashes, "v7_core": v7_hashes, "data_state": data_state}


def verify_protection(before: dict) -> dict:
    """Fail on any protected-file/data modification; return precise audit counts."""
    archived = json.loads((PAPER / "outputs/v7_final_checks/protected_archive_baseline.json").read_text(encoding="utf-8-sig"))
    changed_archive = []
    for r in archived:
        p = ROOT / r["path"]
        if not p.exists() or sha256_file(p) != before["archived_v2_v6"][r["path"]]:
            changed_archive.append(r["path"])
        elif sha256_file(p) != r["sha256"].upper():
            changed_archive.append(r["path"] + " (differs from frozen v7 receipt)")
    changed_v7 = []
    for rel, digest in before["v7_core"].items():
        p = ROOT / rel
        if not p.exists() or sha256_file(p) != digest:
            changed_v7.append(rel)
    missing, changed_data = [], []
    for rel, (size, mtime_ns) in before["data_state"].items():
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
        else:
            st = p.stat()
            if int(st.st_size) != size or int(st.st_mtime_ns) != mtime_ns:
                changed_data.append(rel)
    if changed_archive or changed_v7 or missing or changed_data:
        raise RuntimeError(
            f"Protected read-only violation: archive={changed_archive[:3]}, v7={changed_v7[:3]}, "
            f"missing={missing[:3]}, data_changed={changed_data[:3]}"
        )
    return {
        "status": "PASS",
        "archived_v2_v6_hash_files": len(before["archived_v2_v6"]),
        "v7_core_hash_files": len(before["v7_core"]),
        "readonly_baseline_files": len(before["data_state"]),
        "changed": [],
    }


def rolling_z(x: np.ndarray, w: int = 24) -> np.ndarray:
    s = pd.Series(x)
    return ((s - s.rolling(w, min_periods=w).mean()) / (s.rolling(w, min_periods=w).std() + 1e-9)).to_numpy()


def build_variant_features(u: dict, base: dict) -> tuple[dict, dict]:
    """Strict LSO reconstruction plus pre-specified horse-race alternatives."""
    variants = {k: {} for k in ("lso", "own", "ew_lso", "macro_lso")}
    aux = {}
    for p in PRODUCTS:
        raw = u["4H"][p]
        f0 = base[p]
        dlr = {}
        for q in ("MA", "EG", "M", "RB", "FU", "FG", "SA"):
            dlr[q] = _causal_dlog_from_price(raw[f"peer_{q}_adj_close"].to_numpy(dtype=np.float64))
        for q in ("SC", "JM"):
            dlr[q] = _causal_dlog_from_price(raw[f"{q}_d1_adj_close"].to_numpy(dtype=np.float64))
        dom, d_dom = _chain_sector_basket([dlr["RB"], dlr["JM"], dlr["FG"]])
        glob, d_glob = _chain_sector_basket([dlr["SC"], dlr["FU"]])
        chem, d_chem = _chain_sector_basket([dlr["MA"], dlr["EG"], dlr["SA"]])
        if p == "RB":
            dom, d_dom = _chain_sector_basket([dlr["JM"], dlr["FG"]])
        elif p == "FU":
            glob, d_glob = _chain_sector_basket([dlr["SC"]])
        elif p == "MA":
            chem, d_chem = _chain_sector_basket([dlr["EG"], dlr["SA"]])
        macro = 0.40 * dom + 0.35 * glob + 0.25 * chem
        d_macro = 0.40 * d_dom + 0.35 * d_glob + 0.25 * d_chem
        if p == "RB":
            ref = 0.70 * dom + 0.30 * macro
            sector, d_sector = dom, d_dom
            sector_available = True
        elif p == "FU":
            ref = 0.75 * glob + 0.25 * macro
            sector, d_sector = glob, d_glob
            sector_available = True
        elif p == "MA":
            ref = 0.60 * chem + 0.20 * dom + 0.20 * glob
            sector, d_sector = chem, d_chem
            sector_available = True
        else:
            ref = macro
            # No validated agricultural peer chain exists for M.  Its industry
            # factor is therefore unavailable (zero with availability=False),
            # rather than substituting an economically unrelated sector.
            sector = np.zeros_like(macro)
            d_sector = np.zeros_like(d_macro)
            sector_available = False
        refs = {
            "lso": ref,
            "ew_lso": (dom + glob + chem) / 3.0,
            "macro_lso": macro,
        }
        for name in ("lso", "ew_lso", "macro_lso"):
            f = dict(f0)
            f["mz24_prior"] = rolling_z(f0["y_log"] - refs[name], 24)
            variants[name][p] = f
        f_own = dict(f0)
        f_own["mz24_prior"] = np.asarray(f0["mz24_own"], dtype=np.float64)
        variants["own"][p] = f_own

        ac = np.asarray(f0["ac"], dtype=np.float64)
        s_ac = pd.Series(ac)
        ref_s = pd.Series(ref)
        aux[p] = {
            "refs": refs,
            "y_log": np.asarray(f0["y_log"], dtype=np.float64),
            "macro_ret0": np.asarray(d_macro, dtype=np.float64) * 100.0,
            "macro_ret_lag1": pd.Series(d_macro).shift(1).to_numpy(dtype=np.float64) * 100.0,
            "sector_ret0": np.asarray(d_sector, dtype=np.float64) * 100.0,
            "sector_ret_lag1": pd.Series(d_sector).shift(1).to_numpy(dtype=np.float64) * 100.0,
            "sector_available": sector_available,
            "ref24": (ref_s - ref_s.shift(24)).to_numpy(dtype=np.float64) * 100.0,
            "own_ret_lag1": ((s_ac / s_ac.shift(1)) - 1.0).to_numpy(dtype=np.float64) * 100.0,
            "own_ret_lag4": ((s_ac / s_ac.shift(4)) - 1.0).to_numpy(dtype=np.float64) * 100.0,
            "own_ret_lag12": ((s_ac / s_ac.shift(12)) - 1.0).to_numpy(dtype=np.float64) * 100.0,
            "own_ret_lag24": ((s_ac / s_ac.shift(24)) - 1.0).to_numpy(dtype=np.float64) * 100.0,
        }
    return variants, aux


def _fit_and_triggers(panel: pd.DataFrame, freq: str, h: int) -> tuple[dict, dict]:
    xcols = BASE_X4 if freq == "4H" else BASE_X1
    ycol = f"fwd_ret_h{h}"
    fit = panel_fe_ols_dk_nw(panel, y_col=ycol, x_cols=xcols, horizon_h=h, diff_test_pair=("div_sig", "res_sig"))
    sub = panel[[ycol] + xcols + ["trading_date"]].dropna()
    trig = sub["div_sig"] != 0
    meta = {
        "N": int(fit["n_obs"]),
        "triggers": int(trig.sum()),
        "trigger_dates": int(sub.loc[trig, "trading_date"].nunique()),
        "resonance_triggers": int((sub["res_sig"] != 0).sum()),
    }
    return fit, meta


def reproduction_gates(p4_lso: pd.DataFrame, p4_legacy: pd.DataFrame) -> dict:
    """Mandatory v7 Table 2 gates; rounding is exactly that printed in v7."""
    fit_l, meta_l = _fit_and_triggers(p4_lso, "4H", 8)
    fit_g, meta_g = _fit_and_triggers(p4_legacy, "4H", 8)
    cl, cg = fit_l["coefs"]["div_sig"], fit_g["coefs"]["div_sig"]
    general_l = fit_panel_dk(p4_lso, "fwd_ret_h8", BASE_X4, 8, absorb_cols=("product",))["coefs"]["div_sig"]
    general_g = fit_panel_dk(p4_legacy, "fwd_ret_h8", BASE_X4, 8, absorb_cols=("product",))["coefs"]["div_sig"]
    parity = {}
    for label, frozen, general in (("lso", cl, general_l), ("legacy", cg, general_g)):
        parity[label] = {field: abs(float(frozen[field]) - float(general[field]))
                         for field in ("coef", "se_dk", "t_dk", "p_dk")}
    checks = {
        "general_implementation_numeric_parity": max(v for row in parity.values() for v in row.values()) < 1e-9,
        "headline_beta_0p001": round(cl["coef"], 3) == 0.764,
        "headline_t_0p001": round(cl["t_dk"], 3) == 2.047,
        "headline_p_0p001": round(cl["p_dk"], 3) == 0.041,
        "headline_triggers_113": meta_l["triggers"] == 113,
        "headline_dates_98": meta_l["trigger_dates"] == 98,
        # v7 Legacy follows source CSV beta=1.0105 (four decimals), then the
        # compact Table 2 display 1.011 (three decimals).  Direct one-step
        # rounding of the unrounded binary float would erase that documented
        # two-stage display convention.
        "legacy_beta_csv_0p0001": round(cg["coef"], 4) == 1.0105,
        "legacy_beta_table2_display_1p011": Decimal(f"{cg['coef']:.4f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP) == Decimal("1.011"),
        "legacy_t_0p01": round(cg["t_dk"], 2) == 2.71,
        "legacy_p_0p0001": round(cg["p_dk"], 4) == 0.0068,
        "legacy_triggers_105": meta_g["triggers"] == 105,
        "legacy_dates_94": meta_g["trigger_dates"] == 94,
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "general_vs_frozen_absolute_errors": parity,
        "headline_lso_4h_h8": {"beta1_pct": cl["coef"], "se_dk": cl["se_dk"], "t_dk": cl["t_dk"], "p_dk": cl["p_dk"], **meta_l},
        "legacy_self_inclusive_4h_h8": {"beta1_pct": cg["coef"], "se_dk": cg["se_dk"], "t_dk": cg["t_dk"], "p_dk": cg["p_dk"], **meta_g},
    }
    if not all(checks.values()):
        raise RuntimeError("v7 Table 2 reproduction hard gate FAILED; aborting before v8 results: " + json.dumps(report, ensure_ascii=False))
    return report


def load_gated_data(horse: bool = False) -> dict:
    """Run pre-integrity audit, construct frozen panels, and enforce both gates."""
    protection = capture_protection()
    verify_protection(protection)
    u = load_academic_universe(include_15m=False)
    legacy = build_features_for_timeframe_v2(u["4H"], "4H")
    variants, aux = build_variant_features(u, legacy)
    p4_legacy = build_4h_panel_dataset(u, legacy, horizons=HORIZONS4)
    p4_lso = build_4h_panel_dataset(u, variants["lso"], horizons=HORIZONS4)
    gate = reproduction_gates(p4_lso, p4_legacy)
    out = {
        "u": u,
        "legacy": legacy,
        "variants": variants,
        "aux": aux,
        "p4_legacy": p4_legacy,
        "p4_lso": p4_lso,
        "p1_lso": build_1d_panel_dataset(u, variants["lso"], horizons=HORIZONS1),
        "gate": gate,
        "protection": protection,
    }
    if horse:
        out["p1_legacy"] = build_1d_panel_dataset(u, legacy, horizons=HORIZONS1)
        for name in ("own", "ew_lso", "macro_lso"):
            out[f"p4_{name}"] = build_4h_panel_dataset(u, variants[name], horizons=HORIZONS4)
            out[f"p1_{name}"] = build_1d_panel_dataset(u, variants[name], horizons=HORIZONS1)
    out["integrity_after_load"] = verify_protection(protection)
    return out


def add_layers_and_horse_variables(data: dict) -> pd.DataFrame:
    """Attach pre-specified L1/L2a/L2b triggers and horse-race regressors."""
    p4 = data["p4_lso"].copy()
    extra = []
    for p in PRODUCTS:
        f = data["variants"]["lso"][p]
        a = data["aux"][p]
        n = int(f["n"])
        d = pd.DataFrame({
            "product": p,
            "time_idx": np.arange(n, dtype=np.int64),
            "ac": f["ac"], "ao": f["ao"], "clv": f["clv"],
            "vol_ok": f["yz_rmb"] >= 3.6 * f["rt_fric_2t"],
            "oi_ok": f["oi_ok"], "pre_holiday": f["obj_pre_block"],
            "own_z": f["mz24_own"],
        })
        for col in ("macro_ret0", "macro_ret_lag1", "sector_ret0", "sector_ret_lag1", "ref24",
                    "own_ret_lag1", "own_ret_lag4", "own_ret_lag12", "own_ret_lag24"):
            d[col] = a[col]
        extra.append(d)
    p4 = p4.merge(pd.concat(extra, ignore_index=True), on=["product", "time_idx"], how="left", validate="one_to_one")
    for name, target in (("own", "D_own"), ("ew_lso", "D_ew_lso"), ("macro_lso", "D_macro_lso")):
        sig = data[f"p4_{name}"][["product", "time_idx", "div_sig"]].rename(columns={"div_sig": target})
        p4 = p4.merge(sig, on=["product", "time_idx"], how="left", validate="one_to_one")
    p4 = p4.rename(columns={"div_sig": "D_lso", "res_sig": "res_sig"})
    sgn = np.sign(p4["mz"].to_numpy(dtype=np.float64))
    bull = (p4["ac"] > p4["ao"]) & (p4["clv"] >= 0.52)
    bear = (p4["ac"] < p4["ao"]) & (p4["clv"] <= 0.48)
    confirm = np.where(sgn < 0, bull, np.where(sgn > 0, bear, False))
    extreme = (p4["sync_ratio"] < 0.46) & (np.abs(p4["mz"].to_numpy(dtype=np.float64)) >= 2.15)
    direction = -sgn
    gate = p4["vol_ok"] & p4["oi_ok"] & (~p4["pre_holiday"])
    p4["D_L1"] = direction * extreme
    p4["D_L2a"] = direction * (extreme & confirm)
    p4["D_L2b"] = direction * (extreme & confirm & gate)
    if not np.array_equal(p4["D_L2b"].to_numpy(), p4["D_lso"].to_numpy()):
        raise RuntimeError("Frozen L2b reconstruction differs from Headline D_lso")
    return p4.sort_values(["time_idx", "product"]).reset_index(drop=True)


def make_daily_horse_panel(data: dict, p4horse: pd.DataFrame) -> pd.DataFrame:
    """Frozen daily LSO panel plus signals/regressors aggregated from 4H bars."""
    p1 = data["p1_lso"].copy().rename(columns={"div_sig": "D_lso"})
    for name, target in (("own", "D_own"), ("ew_lso", "D_ew_lso"), ("macro_lso", "D_macro_lso")):
        sig = data[f"p1_{name}"][["product", "trading_date", "div_sig"]].rename(columns={"div_sig": target})
        p1 = p1.merge(sig, on=["product", "trading_date"], how="left", validate="one_to_one")
    cols = ["product", "trading_date", "own_z", "macro_ret0", "macro_ret_lag1", "sector_ret0",
            "sector_ret_lag1", "ref24", "own_ret_lag1", "own_ret_lag4", "own_ret_lag12", "own_ret_lag24"]
    # Take one entire physical closing row.  GroupBy.last() would skip NaN
    # independently by column and could mix different bars.  tail(1) preserves
    # NaN and guarantees one common source bar for every M4/M5 variable.
    ordered = p4horse.sort_values(["product", "trading_date", "time_idx", "half_id"])
    last = ordered.groupby(["product", "trading_date"], sort=False).tail(1)[
        cols + ["time_idx", "half_id"]
    ].rename(columns={"time_idx": "daily_source_time_idx", "half_id": "daily_source_half_id"})
    if last.duplicated(["product", "trading_date"]).any():
        raise RuntimeError("Daily close tail(1) did not produce one source row per product/date")
    p1 = p1.merge(last, on=["product", "trading_date"], how="left", validate="one_to_one")
    p1["session"] = "daily_close"
    return p1.sort_values(["time_idx", "product"]).reset_index(drop=True)


def _ids(x: Iterable) -> np.ndarray:
    return pd.factorize(np.asarray(list(x) if not isinstance(x, np.ndarray) else x), sort=True)[0]


def _demean_groups(y: np.ndarray, X: np.ndarray, groups: Sequence[np.ndarray], tol: float = 1e-11) -> tuple[np.ndarray, np.ndarray]:
    """Exact (to numerical tolerance) multiway FE absorption by alternating projections."""
    yd = np.asarray(y, dtype=np.float64).copy()
    xd = np.asarray(X, dtype=np.float64).copy()
    for _ in range(1000):
        largest = 0.0
        for g in groups:
            ng = int(g.max()) + 1
            cnt = np.maximum(np.bincount(g, minlength=ng).astype(np.float64), 1.0)
            my = np.bincount(g, weights=yd, minlength=ng) / cnt
            mx = np.column_stack([np.bincount(g, weights=xd[:, j], minlength=ng) / cnt for j in range(xd.shape[1])])
            largest = max(largest, float(np.max(np.abs(my))), float(np.max(np.abs(mx))))
            yd -= my[g]
            xd -= mx[g]
        if largest < tol:
            break
    else:
        raise RuntimeError("Fixed-effects alternating projection did not converge")
    return yd, xd


def fit_panel_dk(
    df: pd.DataFrame,
    y_col: str,
    x_cols: Sequence[str],
    horizon_h: int,
    absorb_cols: Sequence[str] = ("product",),
    time_col: str = "time_idx",
    contrast_pair: tuple[str, str] | None = None,
) -> dict:
    """FE OLS with v7-compatible DK HAC, including high-dimensional absorbed FE."""
    needed = list(dict.fromkeys([y_col] + list(x_cols) + list(absorb_cols) + [time_col, "trading_date", "product"]))
    if "half_id" in df.columns and "half_id" not in needed:
        needed.append("half_id")
    sub = df[needed].dropna().copy().sort_values([time_col, "product"]).reset_index(drop=True)
    y = sub[y_col].to_numpy(dtype=np.float64)
    X = sub[list(x_cols)].to_numpy(dtype=np.float64)
    groups = [_ids(sub[c].to_numpy()) for c in absorb_cols]
    if len(groups) == 1 and absorb_cols[0] == "product":
        # Bit-for-bit-compatible v7 path for every commodity-FE specification.
        # Alternating projection is reserved for genuinely multiway FE.
        ydm, Xdm, _ = _within_demean(y, X, sub["product"].to_numpy())
    else:
        ydm, Xdm = _demean_groups(y, X, groups)
    N, K = Xdm.shape
    xtx = Xdm.T @ Xdm
    design_rank = int(np.linalg.matrix_rank(xtx))
    singular = np.linalg.svd(Xdm, compute_uv=False)
    design_condition = float(singular[0] / max(singular[-1], 1e-30))
    if design_rank < K:
        raise RuntimeError(f"Unidentified absorbed design: rank={design_rank} < K={K}; x={list(x_cols)}")
    XtX_inv = np.linalg.pinv(xtx)
    beta = XtX_inv @ (Xdm.T @ ydm)
    resid = ydm - Xdm @ beta
    _, t_inv = np.unique(sub[time_col].to_numpy(), return_inverse=True)
    T = int(t_inv.max()) + 1
    scores = Xdm * resid[:, None]
    ht = np.zeros((T, K), dtype=np.float64)
    np.add.at(ht, t_inv, scores)
    auto = int(math.floor(4.0 * ((T / 100.0) ** (2.0 / 9.0))))
    L = min(max(int(horizon_h), auto), max(T - 2, 0))
    S = ht.T @ ht
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma = ht[lag:].T @ ht[:-lag]
        S += w * (gamma + gamma.T)
    group_counts = [int(g.max()) + 1 for g in groups]
    # Rank of the absorbed FE dummy system.  For two-way FE this is G1+G2-C,
    # where C is the number of connected components in the incidence graph.
    if len(groups) == 1:
        fe_connected_components = 1
        # Match the frozen v7 within-estimator DOF convention exactly: its
        # denominator is N-K-G (not N-K-(G-1)).
        df_fe = group_counts[0]
    elif len(groups) == 2:
        g0, g1 = groups
        offset = group_counts[0]
        parent = list(range(offset + group_counts[1]))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for a, b in zip(g0, g1):
            union(int(a), offset + int(b))
        fe_connected_components = len({find(i) for i in range(len(parent))})
        df_fe = int(sum(group_counts) - fe_connected_components)
    else:
        raise NotImplementedError("This v8 audit only uses one- or two-way absorbed FE")
    dof = ((N - 1.0) / max(N - K - df_fe, 1.0)) * (T / max(T - 1.0, 1.0))
    V = dof * (XtX_inv @ S @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(V), 1e-30))
    tval = beta / se
    df_dk = max(T - 1, 1)
    pval = 2.0 * stats.t.sf(np.abs(tval), df=df_dk)
    coefs = {
        name: {"coef": float(beta[j]), "se_dk": float(se[j]), "t_dk": float(tval[j]), "p_dk": float(pval[j])}
        for j, name in enumerate(x_cols)
    }
    contrast = None
    if contrast_pair is not None:
        a, b = contrast_pair
        c = np.zeros(K)
        c[list(x_cols).index(a)] = 1.0
        c[list(x_cols).index(b)] = -1.0
        est = float(c @ beta)
        cse = float(math.sqrt(max(c @ V @ c, 1e-30)))
        ct = est / cse
        contrast = {"a": a, "b": b, "difference": est, "se_dk": cse, "t_dk": ct,
                    "p_dk": float(2.0 * stats.t.sf(abs(ct), df=df_dk))}
    return {
        "n_obs": int(N), "t_periods": T, "dk_lags": int(L), "df_fe": df_fe,
        "fe_connected_components": int(fe_connected_components),
        "design_rank": design_rank, "design_columns": int(K), "design_condition": design_condition,
        "coefs": coefs, "contrast": contrast, "sample": sub,
        "absorb_cols": list(absorb_cols), "absorb_group_counts": group_counts,
    }


def trigger_metrics(sample: pd.DataFrame, signals: Sequence[str]) -> dict:
    out = {"N": int(len(sample))}
    for sig in signals:
        mask = sample[sig].to_numpy() != 0
        out[f"{sig}_triggers"] = int(mask.sum())
        out[f"{sig}_dates"] = int(sample.loc[mask, "trading_date"].nunique())
    if "D_lso" in signals:
        base = sample["D_lso"].to_numpy() != 0
        for sig in signals:
            if sig == "D_lso":
                continue
            other = sample[sig].to_numpy() != 0
            inter = base & other
            union = base | other
            out[f"overlap_D_lso__{sig}"] = {
                "count": int(inter.sum()),
                "pct_of_D_lso": float(100.0 * inter.sum() / max(base.sum(), 1)),
                "pct_of_other": float(100.0 * inter.sum() / max(other.sum(), 1)),
                "jaccard_pct": float(100.0 * inter.sum() / max(union.sum(), 1)),
                "direction_agreement_given_overlap_pct": float(100.0 * np.mean(
                    sample.loc[inter, "D_lso"].to_numpy() == sample.loc[inter, sig].to_numpy()
                )) if inter.any() else None,
            }
    return out


def json_ready(obj):
    """Convert NumPy/Pandas objects without rounding away real numbers."""
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_ready(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    return obj


def write_json_md_stem(stem: str, payload: dict, markdown: str) -> None:
    (HERE / f"{stem}.json").write_text(json.dumps(json_ready(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    (HERE / f"{stem}.md").write_text(markdown, encoding="utf-8")
