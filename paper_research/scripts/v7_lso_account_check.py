"""
paper_research/scripts/v7_lso_account_check.py
================================================================================
Reproduce the frozen headline LSO Roll-24M stream and evaluate the unmodified
small-account simulators. No strategy, filter, parameter, or ledger is added.

Reproduction gates (all mandatory before any account result is written):
- full-sample LSO divergence triggers = 113 (MA 25, M 50, RB 22, FU 16), resonance = 34;
- LSO Roll-24M trades = 63, EW Sharpe = 0.870, VT10 Sharpe = 0.944;
- Legacy Roll-24M trades = 69, EW Sharpe = 0.739, VT10 Sharpe = 0.787.

The LSO reference is constructed in memory from the existing causal feature
inputs. The production engine and all frozen parameters are unchanged. Outputs
are written only under outputs/v7_final_checks. Bootstrap caches are isolated
from every legacy cache.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_research.src.academic_engine import load_academic_universe
from paper_research.src.strategies_academic import (
    _causal_dlog_from_price,
    _chain_sector_basket,
    build_all_academic_features,
    gen_d3_signals_academic,
)
from paper_research.src.walk_forward_academic import (
    run_retail_stitched_oos,
    run_strategy_walk_forward_academic,
)
from paper_research.experiments.p0_robustness.p0_4_retail_counterfactuals import simulate_dynamic_intlot_oos

OUT = PAPER / "outputs" / "v7_final_checks"
OUT.mkdir(parents=True, exist_ok=True)
CAPS = (10_000.0, 20_000.0, 30_000.0, 50_000.0, 100_000.0, 250_000.0)


def rolling_z(x: np.ndarray, w: int = 24) -> np.ndarray:
    s = pd.Series(x)
    return ((s - s.rolling(w, min_periods=w).mean()) / (s.rolling(w, min_periods=w).std() + 1e-9)).to_numpy()


def lso_features(u: dict, base: dict) -> dict:
    """Strictly remove each target's own return from its reference at each bar."""
    feats = {}
    for p in ("MA", "M", "RB", "FU"):
        df = u["4H"][p]
        dlr = {}
        for q in ("MA", "EG", "M", "RB", "FU", "FG", "SA"):
            dlr[q] = _causal_dlog_from_price(df[f"peer_{q}_adj_close"].to_numpy(dtype=np.float64))
        for q in ("SC", "JM"):
            dlr[q] = _causal_dlog_from_price(df[f"{q}_d1_adj_close"].to_numpy(dtype=np.float64))
        dom, _ = _chain_sector_basket([dlr["RB"], dlr["JM"], dlr["FG"]])
        glob, _ = _chain_sector_basket([dlr["SC"], dlr["FU"]])
        chem, _ = _chain_sector_basket([dlr["MA"], dlr["EG"], dlr["SA"]])
        if p == "RB":
            dom, _ = _chain_sector_basket([dlr["JM"], dlr["FG"]])
        elif p == "FU":
            glob, _ = _chain_sector_basket([dlr["SC"]])
        elif p == "MA":
            chem, _ = _chain_sector_basket([dlr["EG"], dlr["SA"]])
        macro = 0.40 * dom + 0.35 * glob + 0.25 * chem
        if p == "RB":
            ref = 0.70 * dom + 0.30 * macro
        elif p == "FU":
            ref = 0.75 * glob + 0.25 * macro
        elif p == "MA":
            ref = 0.60 * chem + 0.20 * dom + 0.20 * glob
        else:
            ref = macro
        f = dict(base[p])
        f["mz24_prior"] = rolling_z(f["y_log"] - ref, 24)
        feats[p] = f
    return feats


def trigger_audit(feats: dict) -> dict:
    sigs = gen_d3_signals_academic(feats, {"sync_th": 0.46, "z_th": 2.15, "tp_yz": 5.4}, mode="full")
    div, res = {}, {}
    for p, s in sigs.items():
        f = feats[p]
        sync = f["sync_ratio"]
        mz = f["mz24_prior"]
        gate = ((f["yz_rmb"] >= 3.6 * f["rt_fric_2t"]) & (~f["obj_pre_block"]) & f["oi_ok"]
                & np.isfinite(mz) & np.isfinite(f["yz_raw"]) & (f["yz_raw"] > 0))
        long = gate & (sync < 0.46) & (mz <= -2.15) & (f["ac"] > f["ao"]) & (f["clv"] >= 0.52)
        short = gate & (sync < 0.46) & (mz >= 2.15) & (f["ac"] < f["ao"]) & (f["clv"] <= 0.48)
        div[p] = int(np.sum(long | short))
        pc1 = f["pc1_imp5"]
        rl = gate & (sync >= 0.46) & (pc1 >= 0.85) & (f["pc1_load"] >= 0.12) & (f["rel_vol"] >= 1.35) & ((f["ac"] - f["ao"]) >= 0.80 * f["yz_adj"]) & (f["clv"] >= 0.65)
        rs = gate & (sync >= 0.46) & (pc1 <= -0.85) & (f["pc1_load"] >= 0.12) & (f["rel_vol"] >= 1.35) & ((f["ao"] - f["ac"]) >= 0.80 * f["yz_adj"]) & (f["clv"] <= 0.35)
        res[p] = int(np.sum(rl | rs))
    return {"divergence": div, "resonance": res,
            "divergence_total": int(sum(div.values())), "resonance_total": int(sum(res.values()))}


def metrics(stitched: dict) -> dict:
    ew, vt = stitched["ew_metrics"], stitched["vt10_metrics"]
    return {"trades": len(stitched["trade_list"]),
            "ew_ann_ret_pct": ew["ann_ret_pct"], "ew_sharpe": ew["sharpe"], "ew_max_dd_pct": ew["max_dd_pct"],
            "vt_ann_ret_pct": vt["ann_ret_pct"], "vt_sharpe": vt["sharpe"], "vt_max_dd_pct": vt["max_dd_pct"]}


def assert_close(actual: float, expected: float, tol: float, label: str) -> None:
    if abs(float(actual) - expected) > tol:
        raise RuntimeError(f"LSO reproduction gate failed for {label}: {actual} != {expected}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args()
    u = load_academic_universe(include_15m=False)
    base = build_all_academic_features(u)
    lso = lso_features(u, base["4H"])
    audit = trigger_audit(lso)
    expected_div = {"MA": 25, "M": 50, "RB": 22, "FU": 16}
    if audit["divergence"] != expected_div or audit["resonance_total"] != 34:
        raise RuntimeError(f"LSO trigger reproduction gate failed: {audit}")

    stitched = run_strategy_walk_forward_academic("D3_DiffOnly", u, {"4H": lso}, window_mode="rolling24")
    m = metrics(stitched)
    assert m["trades"] == 63, f"LSO trade count gate failed: {m['trades']}"
    assert_close(m["ew_sharpe"], 0.870, 0.00051, "LSO EW Sharpe")
    assert_close(m["vt_sharpe"], 0.944, 0.00051, "LSO VT10 Sharpe")
    assert_close(m["ew_ann_ret_pct"], 2.83, 0.0051, "LSO EW annual return")
    assert_close(m["vt_ann_ret_pct"], 5.17, 0.0051, "LSO VT10 annual return")
    assert_close(m["ew_max_dd_pct"], 4.51, 0.0051, "LSO EW MaxDD")
    assert_close(m["vt_max_dd_pct"], 8.32, 0.0051, "LSO VT10 MaxDD")

    legacy = run_strategy_walk_forward_academic("D3_DiffOnly", u, base, window_mode="rolling24")
    lm = metrics(legacy)
    assert lm["trades"] == 69, f"Legacy trade count gate failed: {lm['trades']}"
    assert_close(lm["ew_sharpe"], 0.739, 0.00051, "Legacy EW Sharpe")
    assert_close(lm["vt_sharpe"], 0.787, 0.00051, "Legacy VT10 Sharpe")

    with open(OUT / "v7_lso_roll24_frozen.pkl", "wb") as f:
        pickle.dump(stitched, f)
    with open(OUT / "v7_legacy_roll24_frozen.pkl", "wb") as f:
        pickle.dump(legacy, f)
    pd.DataFrame({"date": stitched["oos_ew_net"].index, "ew": stitched["oos_ew_net"].to_numpy(),
                  "vt10": stitched["oos_vt10_net"].to_numpy()}).to_csv(OUT / "v7_lso_daily_returns.csv", index=False)
    pd.DataFrame({"date": legacy["oos_ew_net"].index, "ew": legacy["oos_ew_net"].to_numpy(),
                  "vt10": legacy["oos_vt10_net"].to_numpy()}).to_csv(OUT / "v7_legacy_daily_returns.csv", index=False)
    pd.DataFrame(stitched["trade_list"]).to_csv(OUT / "v7_lso_trades.csv", index=False)
    pd.DataFrame(legacy["trade_list"]).to_csv(OUT / "v7_legacy_trades.csv", index=False)

    ladder = []
    for track in ("EW", "VT10"):
        for cap in CAPS:
            r = simulate_dynamic_intlot_oos(stitched, u["4H"], cap, sizing_mode=track)
            ladder.append({"track": track, "capital_rmb": cap, "trades": int(r["trades"]),
                           "zero_lot_skips": int(r["zero_lot_skips"]),
                           "signal_capture_pct": round(float(r["signal_capture_pct"]), 2),
                           "end_equity_rmb": round(float(r["end_equity_rmb"]), 2),
                           "max_dd_pct": round(float(r["max_dd_pct"]), 2),
                           "cer_gamma5_pct": round(float(r["cer_gamma5_pct"]), 2)})
    natural = []
    for cap, gate, label in [(10_000.0, True, "10k gate ON"), (10_000.0, False, "10k gate OFF"), (50_000.0, True, "50k gate ON")]:
        r = run_retail_stitched_oos(stitched, u["4H"], init_equity=cap, slippage_ticks=2.0, comm_mult=1.0, use_risk_gate=gate)
        natural.append({"scenario": label, "capital_rmb": cap, "risk_gate": gate,
                        "trades": int(r["trades"]), "end_equity_rmb": r["end_equity"],
                        "max_dd_pct": r["max_dd_pct"],
                        "funding_rejections": int(r["margin_skips"] + r["pretrade_margin_filtered"]),
                        "margin_skips": int(r["margin_skips"]),
                        "pretrade_margin_filtered": int(r["pretrade_margin_filtered"]),
                        "cer_gamma5_pct": r["cer_gamma5_pct"]})
    pd.DataFrame(ladder).to_csv(OUT / "v7_lso_dynamic_ladder.csv", index=False)
    pd.DataFrame(natural).to_csv(OUT / "v7_lso_natural_accounts.csv", index=False)

    bootstrap_rows = []
    if not args.skip_bootstrap:
        from paper_research.src.retail_bootstrap import prepare_stream
        from paper_research.scripts import run_retail_bootstrap_task4 as r4
        pre = prepare_stream(u["4H"], stitched)
        r4.CACHE_DIR = OUT / "lso_bootstrap_cache"
        r4.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        r4.RESUME = False
        for cap in (10_000.0, 50_000.0):
            d = r4.run_bootstrap(pre, 20, cap, True, 2_000, 20261211)
            bootstrap_rows.append({"capital_rmb": cap, "n_boot": len(d), "block_len": 20,
                                   "full_lockin_pct": round(100 * d["full_lock_any"].mean(), 2),
                                   "survival_breach_pct": round(100 * d["broke_7500"].mean(), 2),
                                   "median_maxdd_pct": round(float(d["max_dd_pct"].median()), 2),
                                   "p95_maxdd_pct": round(float(d["max_dd_pct"].quantile(0.95)), 2),
                                   "median_end_equity_rmb": round(float(d["end_equity"].median()), 1)})
        pd.DataFrame(bootstrap_rows).to_csv(OUT / "v7_lso_m0_bootstrap.csv", index=False)

    report = {"trigger_audit": audit, "lso_metrics": m, "legacy_metrics": lm,
              "dynamic_ladder": ladder, "natural_accounts": natural, "m0_bootstrap": bootstrap_rows,
              "ledger_status": "post-selection consistency check; not an additional model-selection trial"}
    (OUT / "v7_lso_account_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[gate] LSO triggers and 63-trade stream reproduced; Legacy 69-trade stream reproduced")
    print(pd.DataFrame(ladder).to_string(index=False))
    print(pd.DataFrame(natural).to_string(index=False))
    if bootstrap_rows:
        print(pd.DataFrame(bootstrap_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
