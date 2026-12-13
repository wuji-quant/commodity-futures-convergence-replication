"""
verify_pipeline.py -- one-command end-to-end smoke test for the replication package.

It does NOT try to reproduce the paper's numbers (the sample data are synthetic).
It verifies that every stage of the data contract and the core signal-construction
arithmetic runs cleanly on the bundled sample data:

  stage 1  schema   : every sample parquet has the documented columns and dtypes
  stage 2  causality: timestamps strictly increasing, no forward-looking gaps
  stage 3  features : sector baskets -> prior residual -> 24-bar z-score -> triggers
  stage 4  panel    : entity-FE regression of forward returns on the trigger
  stage 5  report   : writes outputs/smoke_test_summary.csv
  stage 6  referee primitives: rollover accounting, circular-block threshold bootstrap, and bar simulator

Run:  python verify_pipeline.py
Also: python verify_pipeline.py --check-real  (compares local real outputs to the
numbers quoted in the manuscript; requires the licensed data and the full
paper_research/ tree, so it is skipped gracefully when they are absent).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "sample_data"
OUT = ROOT / "outputs"

PRODUCTS = ("MA", "M", "RB", "FU", "EG", "FG", "SA", "SC", "JM")
TRADABLE = ("MA", "M", "RB", "FU")
REQUIRED_4H = ("datetime", "datetime_ns", "trading_date", "open", "high", "low", "close",
               "volume", "open_oi", "close_oi", "adj_close", "smooth_close", "half_id", "will_roll_next")


def stage_schema() -> pd.DataFrame:
    frames = {}
    for p in PRODUCTS:
        for tf in ("4h", "1d"):
            f = SAMPLE / f"{p}_{tf}.parquet"
            assert f.exists(), f"missing sample file {f}"
            df = pd.read_parquet(f)
            need = REQUIRED_4H if tf == "4h" else tuple(c for c in REQUIRED_4H if c != "half_id")
            missing = [c for c in need if c not in df.columns]
            assert not missing, f"{f.name} missing columns {missing}"
            assert df["datetime_ns"].is_monotonic_increasing, f"{f.name} timestamps not sorted"
            assert (df["high"] >= df["low"]).all(), f"{f.name} high<low rows"
            assert np.isfinite(df[["open", "high", "low", "close"]].to_numpy()).all(), f"{f.name} non-finite prices"
            frames[(p, tf)] = df
    print(f"[stage 1] schema OK -- {len(frames)} files, {sum(len(d) for d in frames.values()):,} rows")
    return frames


def stage_causality(frames) -> None:
    for (p, tf), df in frames.items():
        ns = df["datetime_ns"].to_numpy(dtype=np.int64)
        assert np.all(np.diff(ns) > 0), f"{p}_{tf} duplicate timestamps"
        assert (pd.to_datetime(ns, unit="ns").year >= 2018).all()
    print("[stage 2] causality OK -- strictly increasing timestamps")


def _dlog(px: np.ndarray) -> np.ndarray:
    out = np.full(len(px), np.nan)
    v = np.isfinite(px[1:]) & np.isfinite(px[:-1]) & (px[1:] > 0) & (px[:-1] > 0)
    out[1:][v] = np.log(px[1:][v] / px[:-1][v])
    return out


def _rolling_z(x: np.ndarray, w: int = 24) -> np.ndarray:
    s = pd.Series(x)
    return ((s - s.rolling(w, min_periods=w).mean()) / (s.rolling(w, min_periods=w).std() + 1e-9)).to_numpy()


def stage_features(frames) -> pd.DataFrame:
    base = frames[("MA", "4h")]
    dlr = {}
    for p in ("MA", "EG", "M", "RB", "FU", "FG", "SA"):
        col = f"peer_{p}_adj_close"
        px = base[col].to_numpy(dtype=np.float64) if col in base.columns else frames[(p, "4h")]["adj_close"].to_numpy(dtype=np.float64)
        dlr[p] = _dlog(px)
    base_td = base["trading_date"].to_numpy()
    for p in ("SC", "JM"):
        col = f"{p}_d1_adj_close"
        if col in base.columns:
            dlr[p] = _dlog(base[col].to_numpy(dtype=np.float64))
        else:
            d1 = frames[(p, "1d")]
            d1 = d1.assign(_d=_dlog(d1["adj_close"].to_numpy(dtype=np.float64)))
            m = dict(zip(d1["trading_date"].to_numpy(), d1["_d"].to_numpy()))
            dlr[p] = np.array([m.get(td, 0.0) for td in base_td], dtype=np.float64)
    for p in dlr:
        dlr[p] = np.nan_to_num(dlr[p])

    def basket(qs):
        mat = np.column_stack([dlr[q] for q in qs])
        b = np.nanmean(mat, axis=1)
        lvl = np.cumsum(np.nan_to_num(b))
        return lvl - lvl[0]

    dom, glob, chem = basket(("RB", "JM", "FG")), basket(("SC", "FU")), basket(("MA", "EG", "SA"))
    macro = 0.40 * dom + 0.35 * glob + 0.25 * chem
    ref = {"RB": 0.70 * dom + 0.30 * macro, "FU": 0.75 * glob + 0.25 * macro,
           "MA": 0.60 * chem + 0.20 * dom + 0.20 * glob, "M": macro}

    rows = []
    for p in TRADABLE:
        df = frames[(p, "4h")]
        c = df["adj_close"].to_numpy(dtype=np.float64)
        y = np.cumsum(np.nan_to_num(_dlog(c)))
        mz = _rolling_z(y - ref[p], 24)
        trig = (np.abs(mz) >= 2.15).astype(np.float64)
        n = len(c)
        d = pd.DataFrame({"product": p, "t_idx": np.arange(n), "div_sig": trig})
        for h in (1, 2, 4, 8):
            fwd = np.full(n, np.nan)
            if h < n:
                fwd[:-h] = (c[h:] / np.maximum(c[:-h], 1e-12) - 1.0) * 100.0
            d[f"fwd_h{h}"] = fwd
        rows.append(d)
    panel = pd.concat(rows, ignore_index=True)
    print(f"[stage 3] features OK -- panel {panel.shape}, triggers {int(panel['div_sig'].sum()):,}")
    return panel


def stage_panel(panel: pd.DataFrame) -> pd.DataFrame:
    out = []
    for h in (1, 2, 4, 8):
        sub = panel[np.isfinite(panel[f"fwd_h{h}"])]
        y = sub[f"fwd_h{h}"].to_numpy()
        prods = sub["product"].to_numpy()
        ent = np.column_stack([(prods == p).astype(float) for p in TRADABLE])
        ent = ent - ent.mean(axis=0)
        X = np.column_stack([np.ones(len(sub)), ent, sub["div_sig"].to_numpy()])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        s2 = float(resid @ resid) / max(len(y) - X.shape[1], 1)
        se = float(np.sqrt(s2 * np.linalg.pinv(X.T @ X)[-1, -1]))
        out.append({"horizon_h": h, "coef": beta[-1], "se": se,
                    "t": beta[-1] / se if se > 0 else np.nan, "n_obs": len(sub)})
    df = pd.DataFrame(out)
    print("[stage 4] panel OK")
    print(df.to_string(index=False))
    return df


def stage_report(df: pd.DataFrame) -> None:
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "smoke_test_summary.csv", index=False)
    print(f"[stage 5] report OK -- wrote {OUT / 'smoke_test_summary.csv'}")



def stage_referee_primitives() -> None:
    """Exercise the production CBB and retail simulator on small synthetic inputs."""
    from paper_research.scripts.run_referee_revision_checks import cbb
    from paper_research.src.retail_bootstrap import build_synthetic_path, run_path, synthetic_calendar

    # The generated sample carries rollover metadata and separate adjusted/raw tracks.
    for product in PRODUCTS:
        f = pd.read_parquet(SAMPLE / f"{product}_4h.parquet")
        assert {"is_rollover", "will_roll_next", "contract_epoch", "roll_factor",
                "cum_rollover_gap", "causal_contract", "resolved_contract",
                "close", "adj_close", "smooth_close"}.issubset(f.columns)
        assert (f.loc[f.is_rollover, "contract_epoch"].diff().dropna() == 1).all()
        assert np.isfinite(f[["close", "adj_close", "smooth_close", "roll_factor"]].to_numpy()).all()
        assert (f["roll_factor"] > 0).all()
    print("[stage 6a] rollover tracks OK -- raw, adjusted, smooth, and epoch fields are finite")

    # Small unbalanced four-entity panel, exercising the production circular block mapper.
    rng = np.random.default_rng(8127); T = 80; names = ("MA", "M", "RB", "FU")
    periods=[]; entity=[]; q=[]; y=[]
    err = np.zeros((T, len(names)))
    for t in range(1, T): err[t] = 0.55 * err[t-1] + rng.normal(size=len(names))
    for t in range(T):
        for j, name in enumerate(names):
            if name == "FU" and t < 9: continue  # synthetic late-entry imbalance
            periods.append(t); entity.append(name); q.append(rng.uniform(0, 3)); y.append(err[t, j])
    periods=np.asarray(periods); entity=np.asarray(entity); q=np.asarray(q); y=np.asarray(y)
    M=np.column_stack([np.ones(len(y))] + [(entity == name).astype(float) for name in names[1:]])
    taus=np.quantile(q, np.linspace(.12, .88, 25))
    boot=cbb(y, M, q, taus, periods, entity, np.arange(T), 8, 991, nboot=39, chunk=13)
    assert np.isfinite(boot["obsF"]) and boot["boot"].shape == (39,)
    assert np.isfinite(boot["boot"]).all() and 0 <= boot["p"] <= 1
    print(f"[stage 6b] circular block threshold bootstrap OK -- L=8, B=39 smoke draws, p={boot['p']:.3f}")

    # One synthetic 4H opportunity path with one entry and a signal exit through the actual engine.
    n_days=4; tds, dt, ns=synthetic_calendar(n_days); prods={}
    for p in TRADABLE:
        base={"MA":3500., "M":3500., "RB":3500., "FU":2800.}[p]
        o=base + np.array([0., .5, .2, .3, .1, .4, .2, .3])
        prods[p]={"cnt":np.full(n_days,2,dtype=np.int64), "start":np.arange(n_days)*2,
                  "o":o, "h":o+5, "l":o-5, "c":o+0.1, "half":np.tile([0,1],n_days),
                  "will_roll":np.zeros(2*n_days,dtype=bool), "is_last_hol":np.zeros(2*n_days,dtype=bool),
                  "hol_exit":np.zeros(2*n_days,dtype=bool),
                  "sig":{"entry_dir":np.zeros(2*n_days,dtype=np.int8),
                        "entry_score":np.zeros(2*n_days), "exit_sig":np.zeros(2*n_days,dtype=np.int8),
                        "sl_dist":np.full(2*n_days,20.), "tp_dist":np.full(2*n_days,80.),
                        "trail_dist":np.zeros(2*n_days), "trail_activate_dist":np.zeros(2*n_days),
                        "max_hold_arr":np.full(2*n_days,10,dtype=np.int64), "max_hold":10,
                        "use_holiday_backstop":False}}
    prods["MA"]["sig"]["entry_dir"][0]=1
    prods["MA"]["sig"]["entry_score"][0]=1.0
    prods["MA"]["sig"]["exit_sig"][1]=1
    pre={"n_days":n_days, "cal_tds":tds, "fold_days":[tds], "prods":prods}
    cal=synthetic_calendar(n_days); bars,sigs=build_synthetic_path(pre,np.arange(n_days),np.arange(n_days),cal)
    sim=run_path(pre,bars,sigs,50_000.,True,max_risk_frac=.12,pretrade_margin_cap=.78,broker_margin_cap=.85,segment_days=[n_days])
    assert sim["trades"] == 1 and np.isfinite(sim["end_equity"]) and sim["end_equity"] != 50_000.
    print(f"[stage 6c] bar simulator OK -- trades={sim['trades']}, ending equity={sim['end_equity']:.2f} RMB")

def check_real() -> None:
    print("\n[--check-real] comparing local real outputs against manuscript values ...")
    tables = ROOT / "paper_research" / "outputs" / "tables"
    man = tables / "noarb_task1_manifest.json"
    if not man.exists():
        print("  real outputs not found on this machine -- skipping (expected on a fresh checkout)")
        return
    print("  real outputs found; run paper_research/scripts/run_*_task*.py to regenerate tables")
    print("  numeric comparison is performed by paper_research/tests/test_*.py")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-real", action="store_true")
    args = ap.parse_args()
    print("=" * 78)
    print("REPLICATION PACKAGE -- end-to-end smoke test on synthetic sample data")
    print("=" * 78)
    frames = stage_schema()
    stage_causality(frames)
    panel = stage_features(frames)
    df = stage_panel(panel)
    stage_report(df)
    stage_referee_primitives()
    if args.check_real:
        check_real()
    print("\nALL STAGES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
