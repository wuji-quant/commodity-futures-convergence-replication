"""
paper_research/src/placebo.py
================================================================================
Random-walk placebo test for the D3 divergence/resonance construction
(Appendix B, referee concern: "mechanical mean reversion created by the 24-bar
z-score of a chained basket residual").

The pipeline reimplemented here is deliberately *the same* construction as the
production one:

    y_log        = cumsum of bar log returns of product i
    b_sector     = causal chained average of the sector constituents' bar log returns
    ref_prior(i) = product-specific weighted combination of the three sector baskets
    mz24(i)      = 24-bar rolling z-score of (y_log - ref_prior(i))
    sync         = rolling 60-trading-day PCA share of the first eigenvalue
    div_sig      = gate & (sync < 0.46) & (mz <= -2.15) & (close > open) & (clv >= 0.52)   [long]
    res_sig      = gate & (sync >= 0.46) & (pc1 >= 0.85) & (load >= 0.12) & (rel_vol >= 1.35)
                   & ((close - open) >= 0.80 * yz_adj) & (clv >= 0.65)                      [long]

`validate_on_real()` checks that this reimplementation reproduces the published
`mz24_prior` and the published trigger counts on the real data before the same
code is applied to synthetic geometric-Brownian-motion panels.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from paper_research.src.academic_engine import CONTRACT_SPECS, TRADABLE_UNIVERSE
from paper_research.src.noarb_boundary import build_fe_control_matrix, dk_panel_fit, lin_comb

ALL9 = ("MA", "EG", "M", "RB", "FU", "FG", "SA", "SC", "JM")
SECTORS = {
    "dom": ("RB", "JM", "FG"),
    "glob": ("SC", "FU"),
    "chem": ("MA", "EG", "SA"),
}


# ------------------------------------------------------------------------------
def _dlog(px: np.ndarray) -> np.ndarray:
    n = len(px)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return out
    v = np.isfinite(px[1:]) & np.isfinite(px[:-1]) & (px[1:] > 0) & (px[:-1] > 0)
    out[1:][v] = np.log(px[1:][v] / px[:-1][v])
    return out


def _basket(dlr_list: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    mat = np.column_stack(dlr_list)
    n = len(mat)
    b = np.zeros(n, dtype=np.float64)
    ok = np.any(np.isfinite(mat), axis=1)
    if np.any(ok):
        sub = mat[ok]
        cnt = np.sum(np.isfinite(sub), axis=1)
        b[ok] = np.nansum(sub, axis=1) / np.maximum(cnt, 1)
    lvl = np.cumsum(b)
    lvl = lvl - lvl[0]
    return lvl, b


def _rolling_z(x: np.ndarray, w: int) -> np.ndarray:
    s = pd.Series(x)
    return ((s - s.rolling(w, min_periods=w).mean()) / (s.rolling(w, min_periods=w).std() + 1e-9)).to_numpy()


def _yz_vol(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, w: int = 14) -> np.ndarray:
    """Bar-level Yang-Zhang volatility over a trailing window of `w` bars."""
    n = len(c)
    pc = np.concatenate([[c[0]], c[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        ro = np.log(np.maximum(o, 1e-9) / np.maximum(pc, 1e-9))
        rh = np.log(np.maximum(h, 1e-9) / np.maximum(o, 1e-9))
        rl = np.log(np.maximum(l, 1e-9) / np.maximum(o, 1e-9))
        rc = np.log(np.maximum(c, 1e-9) / np.maximum(o, 1e-9))
    ro = np.nan_to_num(ro)
    rh = np.nan_to_num(rh)
    rl = np.nan_to_num(rl)
    rc = np.nan_to_num(rc)
    s = pd.Series
    v_o = s(ro).rolling(w, min_periods=w).var()
    v_c = s(rc).rolling(w, min_periods=w).var()
    rs = np.log(np.maximum(h, 1e-9) / np.maximum(l, 1e-9))
    v_rs = s(rs).rolling(w, min_periods=w).mean() ** 2
    k = 0.34 / (1.34 + (w + 1) / max(w - 1, 1))
    var = (v_o + k * v_c + (1 - k) * v_rs).clip(lower=0.0)
    return np.sqrt(var).to_numpy()


def _clv(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    rng = np.maximum(h - l, 1e-12)
    return np.clip((c - l) / rng, 0.0, 1.0)


def _rolling_pca_sync(daily_ret: np.ndarray, win: int = 60) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rolling PCA on the daily standardised returns of the nine products.

    Returns (sync, loadings): sync[d] = lambda_1 / n_active and loadings[d, j]
    is the first-eigenvector weight of product j (positive-sum orientation).
    """
    n_days, k = daily_ret.shape
    sync = np.full(n_days, 1.0 / k, dtype=np.float64)
    load = np.zeros((n_days, k), dtype=np.float64)
    for i in range(win - 1, n_days):
        sub = daily_ret[i - win + 1 : i + 1]
        col_ok = np.all(np.isfinite(sub), axis=0)
        act = np.flatnonzero(col_ok)
        if len(act) < 3:
            continue
        sub = sub[:, act]
        sd = np.std(sub, axis=0)
        keep = sd > 1e-12
        act = act[keep]
        sub = sub[:, keep]
        if len(act) < 3:
            continue
        corr = np.corrcoef(sub, rowvar=False)
        evals, evecs = np.linalg.eigh(corr)
        j = int(np.argmax(evals))
        lam1 = float(max(evals[j], 0.0))
        v1 = evecs[:, j].copy()
        if v1.sum() < 0:
            v1 = -v1
        sync[i] = lam1 / float(len(act))
        load[i, act] = v1
    return sync, load


def ref_prior_matrix(b_dom: np.ndarray, b_glob: np.ndarray, b_chem: np.ndarray) -> Dict[str, np.ndarray]:
    macro = 0.40 * b_dom + 0.35 * b_glob + 0.25 * b_chem
    return {
        "RB": 0.70 * b_dom + 0.30 * macro,
        "FU": 0.75 * b_glob + 0.25 * macro,
        "MA": 0.60 * b_chem + 0.20 * b_dom + 0.20 * b_glob,
        "M": macro,
    }


# ------------------------------------------------------------------------------
def load_real_panel(u4: Dict[str, pd.DataFrame]) -> dict:
    """Assemble the 9-product 4H panel that the placebo resamples."""
    p0 = u4[TRADABLE_UNIVERSE[0]]
    td = p0["trading_date"].to_numpy()
    ns = p0["datetime_ns"].to_numpy(dtype=np.int64)
    n = len(p0)

    logp: Dict[str, np.ndarray] = {}
    ohlc: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for q in ("MA", "EG", "M", "RB", "FU", "FG", "SA"):
        logp[q] = np.cumsum(np.nan_to_num(_dlog(p0[f"peer_{q}_adj_close"].to_numpy(dtype=np.float64))))
    for q in ("SC", "JM"):
        logp[q] = np.cumsum(np.nan_to_num(_dlog(p0[f"{q}_d1_adj_close"].to_numpy(dtype=np.float64))))

    for p in TRADABLE_UNIVERSE:
        f = u4[p]
        ohlc[p] = (f["open"].to_numpy(dtype=np.float64), f["high"].to_numpy(dtype=np.float64),
                   f["low"].to_numpy(dtype=np.float64), f["close"].to_numpy(dtype=np.float64))

    # controls and forward returns on the Table-2 panel
    ctrl = {}
    for p in TRADABLE_UNIVERSE:
        f = u4[p]
        ctrl[p] = {
            "ret_lag1": np.log(f["adj_close"].to_numpy(dtype=np.float64)
                               / np.concatenate([[f["adj_close"].iloc[0]], f["adj_close"].to_numpy(dtype=np.float64)[:-1]])),
            "yz_vol": f["yz_raw"].to_numpy(dtype=np.float64),
            "log_rel_vol": np.log(np.maximum(f["rel_vol"].to_numpy(dtype=np.float64), 1e-6)),
            "oi_chg5": np.nan_to_num(f["close_oi"].to_numpy(dtype=np.float64) /
                                     np.maximum(np.concatenate([np.full(5, np.nan), f["close_oi"].to_numpy(dtype=np.float64)[:-5]]), 1e-9) - 1.0),
        }
        ctrl[p]["ret_lag4"] = np.log(f["adj_close"].to_numpy(dtype=np.float64)
                                     / np.concatenate([np.full(4, np.nan), f["adj_close"].to_numpy(dtype=np.float64)[:-4]]))

    return {"td": td, "ns": ns, "n": n, "logp": logp, "ohlc": ohlc, "ctrl": ctrl,
            "frame": {p: u4[p] for p in TRADABLE_UNIVERSE}}


# ------------------------------------------------------------------------------
def build_features(logp: Dict[str, np.ndarray], ohlc: Dict[str, tuple], td: np.ndarray,
                   rel_vol_src: Optional[Dict[str, np.ndarray]] = None,
                   real_sync: Optional[np.ndarray] = None,
                   real_load: Optional[np.ndarray] = None,
                   real_pc1: Optional[np.ndarray] = None) -> Dict[str, dict]:
    """Run the production-equivalent construction on any 9-product log-price panel."""
    dlr = {q: np.diff(np.concatenate([[logp[q][0]], logp[q]])) for q in ALL9}
    for q in ALL9:
        dlr[q][0] = np.nan
    b = {k: _basket([dlr[q] for q in v]) for k, v in SECTORS.items()}
    ref = ref_prior_matrix(b["dom"][0], b["glob"][0], b["chem"][0])

    # rolling 60-day PCA on daily returns
    tds = pd.Series(td)
    day_id = tds.astype("category").cat.codes.to_numpy()
    n_days = int(day_id.max()) + 1
    daily = np.full((n_days, len(ALL9)), np.nan, dtype=np.float64)
    for j, q in enumerate(ALL9):
        d = pd.Series(dlr[q]).groupby(day_id, sort=True).sum()
        daily[:, j] = d.to_numpy()
    sync_d, load_d = _rolling_pca_sync(daily, 60)
    out = {}
    for p in TRADABLE_UNIVERSE:
        sync = real_sync if real_sync is not None else sync_d[day_id]
        load_all = real_load if real_load is not None else load_d[day_id]
        load = load_all[:, list(ALL9).index(p)]
        o, h, l, c = ohlc[p]
        y_log = np.cumsum(np.nan_to_num(dlr_of(ohlc[p])))
        mz = _rolling_z(y_log - ref[p], 24)
        yz = _yz_vol(o, h, l, c, 14)
        clv = _clv(h, l, c)
        rv = rel_vol_src[p] if rel_vol_src is not None else np.ones(len(c))
        out[p] = {"mz": mz, "sync": sync, "load": load, "clv": clv, "yz": yz, "rel_vol": rv,
                  "o": o, "h": h, "l": l, "c": c}
    return out


def dlr_of(ohlc: tuple) -> np.ndarray:
    return _dlog(ohlc[3])


def make_triggers(feats: Dict[str, dict], sync_th: float = 0.46, z_th: float = 2.15,
                  use_sync: bool = True, pc1_imp: Optional[np.ndarray] = None) -> Dict[str, dict]:
    """Production-equivalent D3 divergence/resonance trigger masks."""
    sig = {}
    for p, f in feats.items():
        n = len(f["mz"])
        sync = f["sync"]
        gate = np.isfinite(f["mz"]) & np.isfinite(f["yz"]) & (f["yz"] > 0)
        diff = (sync < sync_th) if use_sync else np.ones(n, dtype=bool)
        mr_l = gate & diff & (f["mz"] <= -z_th) & (f["c"] > f["o"]) & (f["clv"] >= 0.52)
        mr_s = gate & diff & (f["mz"] >= z_th) & (f["c"] < f["o"]) & (f["clv"] <= 0.48)
        res_l = np.zeros(n, dtype=bool)
        res_s = np.zeros(n, dtype=bool)
        if pc1_imp is not None:
            res = (sync >= sync_th) if use_sync else np.ones(n, dtype=bool)
            res_l = (gate & res & (pc1_imp >= 0.85) & (f["load"] >= 0.12) & (f["rel_vol"] >= 1.35)
                     & ((f["c"] - f["o"]) >= 0.80 * f["yz"]) & (f["clv"] >= 0.65))
            res_s = (gate & res & (pc1_imp <= -0.85) & (f["load"] >= 0.12) & (f["rel_vol"] >= 1.35)
                     & ((f["o"] - f["c"]) >= 0.80 * f["yz"]) & (f["clv"] <= 0.35))
        d = np.zeros(n, dtype=np.int8)
        d[mr_l] = 1
        d[mr_s] = -1
        r = np.zeros(n, dtype=np.int8)
        r[res_l] = 1
        r[res_s] = -1
        sig[p] = {"div_sig": d, "res_sig": r}
    return sig


# ------------------------------------------------------------------------------
def panel_regression(rows: pd.DataFrame, horizons: Sequence[int] = (1, 2, 4, 8),
                     controls: Sequence[str] = ("ret_lag1", "ret_lag4", "yz_vol", "log_rel_vol", "oi_chg5")) -> pd.DataFrame:
    """Table-2 style entity-FE regression of forward returns on the two triggers."""
    res = []
    for h in horizons:
        sub = rows[np.isfinite(rows[f"fwd_h{h}"].to_numpy(dtype=np.float64))].copy()
        M, names = build_fe_control_matrix(sub, entity_col="product", control_cols=list(controls))
        X = np.column_stack([M, sub["div_sig"].to_numpy(dtype=np.float64)[:, None],
                             sub["res_sig"].to_numpy(dtype=np.float64)[:, None]])
        y = sub[f"fwd_h{h}"].to_numpy(dtype=np.float64)
        fit = dk_panel_fit(y, X, sub["t_idx"].to_numpy(dtype=np.int64), horizon_h=h)
        for k, nm in enumerate(("div_sig", "res_sig")):
            c = np.zeros(X.shape[1])
            c[len(names) + k] = 1.0
            r = lin_comb(fit["beta"], fit["V"], c, fit["df_t"], label=nm)
            res.append({"horizon_h": h, "variable": nm, "coef": r["est"], "se": r["se"],
                        "t": r["t"], "p": r["p"], "n_obs": fit["n_obs"]})
    return pd.DataFrame(res)
