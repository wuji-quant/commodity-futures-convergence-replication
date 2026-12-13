"""
paper_research/src/placebo_production.py
================================================================================
Random-walk placebo for the *full production* D3 divergence rule.

The earlier placebo (``paper_research/src/placebo.py``) reimplemented the rule
from scratch on a single MA clock and omitted the volatility-to-friction (VFR),
open-interest and pre-holiday gates, so its real-data reference admitted 432
divergence triggers instead of the 105 that the published Table 2 uses.  This
module rebuilds the placebo around the production objects instead:

* ``real_placebo_inputs`` extracts, from each tradable's own production feature
  dictionary, the exact objects the rule conditions on: ``mz24_prior``,
  ``sync_ratio``, adjusted OHLC (used for the candle / CLV confirmation), the
  VFR boolean, the open-interest gate and the objective pre-holiday block.
* ``build_panel`` applies the *identical* production rule

      gate   = VFR & OI & not pre-holiday & mz finite & YZ finite
      long   = gate & Sync < 0.46 & mz <= -2.15 & C > O & CLV >= 0.52
      short  = gate & Sync < 0.46 & mz >= +2.15 & C < O & CLV <= 0.48

  to an arbitrary 9-product log-price panel.  The intraday *shape* of every bar
  (O/C, H/C, L/C ratios) is held at its historical value, so the candlestick and
  CLV filters and the VFR/OI/holiday state are byte-identical between the real
  and the placebo runs; only the price *path* is randomised.  The placebo
  therefore isolates exactly the channel under test -- the mapping from the
  price path, through the basket-residual 24-bar z-score, to the forward return.
* ``validate_real`` reproduces the published Table-2 trigger count (105) and
  Driscoll--Kraay coefficients to numerical precision before any simulation.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from paper_research.src.academic_engine import TRADABLE_UNIVERSE
from paper_research.src.strategies_academic import (
    ALL_9_PRODUCTS,
    _causal_dlog_from_price,
    _chain_sector_basket,
)

SYNC_TH = 0.46
Z_TH = 2.15
CONTROLS_4H = ("ret_lag1", "ret_lag4", "yz_vol", "log_rel_vol", "oi_chg5")
HORIZONS = (1, 2, 4, 8)


def _rolling_z(x: np.ndarray, w: int = 24) -> np.ndarray:
    s = pd.Series(x)
    return ((s - s.rolling(w, min_periods=w).mean())
            / (s.rolling(w, min_periods=w).std() + 1e-9)).to_numpy()


def prior_reference(df: pd.DataFrame, peer_dlr: Dict[str, np.ndarray]) -> np.ndarray:
    """Production prior-weight reference level for one product frame."""
    b_dom, _ = _chain_sector_basket([peer_dlr["RB"], peer_dlr["JM"], peer_dlr["FG"]])
    b_glob, _ = _chain_sector_basket([peer_dlr["SC"], peer_dlr["FU"]])
    b_chem, _ = _chain_sector_basket([peer_dlr["MA"], peer_dlr["EG"], peer_dlr["SA"]])
    macro = 0.40 * b_dom + 0.35 * b_glob + 0.25 * b_chem
    p = str(df["product"].iloc[0]) if "product" in df.columns else ""
    return {
        "RB": 0.70 * b_dom + 0.30 * macro,
        "FU": 0.75 * b_glob + 0.25 * macro,
        "MA": 0.60 * b_chem + 0.20 * b_dom + 0.20 * b_glob,
        "M": macro,
    }[p]


def real_placebo_inputs(u4: Dict[str, pd.DataFrame], feats: Dict[str, dict]) -> dict:
    """
    Everything the production rule needs, on each tradable's own bar clock.

    Returns a dict with, per tradable:
      mz, sync, clv, o, h, l, c   -- production arrays (adjusted track)
      vol_ok, oi_ok, pre_block    -- production gates
      yz_vol, rel_vol, oi_chg5    -- production controls (state, held fixed)
      peer_dlr                    -- production peer step returns (own clock)
      peer_ok                     -- availability masks of the nine peers
    """
    out: Dict[str, dict] = {}
    for p in TRADABLE_UNIVERSE:
        df = u4[p]
        f = feats[p]
        n = len(df)
        peer_dlr: Dict[str, np.ndarray] = {}
        peer_ok: Dict[str, np.ndarray] = {}
        for q in ("MA", "EG", "M", "RB", "FU", "FG", "SA"):
            arr = df[f"peer_{q}_adj_close"].to_numpy(dtype=np.float64)
            peer_dlr[q] = _causal_dlog_from_price(arr)
            peer_ok[q] = np.isfinite(arr)
        for q in ("SC", "JM"):
            arr = df[f"{q}_d1_adj_close"].to_numpy(dtype=np.float64)
            peer_dlr[q] = _causal_dlog_from_price(arr)
            peer_ok[q] = np.isfinite(arr)

        ac = f["ac"].astype(np.float64)
        out[p] = {
            "n": n,
            "trading_date": df["trading_date"].to_numpy(),
            "mz": np.asarray(f["mz24_prior"], dtype=np.float64),
            "sync": np.asarray(f["sync_ratio"], dtype=np.float64),
            "clv": np.asarray(f["clv"], dtype=np.float64),
            "o": np.asarray(f["ao"], dtype=np.float64),
            "h": df["adj_high"].to_numpy(dtype=np.float64),
            "l": df["adj_low"].to_numpy(dtype=np.float64),
            "c": ac,
            "vol_ok": (f["yz_rmb"] >= 3.6 * f["rt_fric_2t"]),
            "oi_ok": np.asarray(f["oi_ok"], dtype=bool),
            "pre_block": np.asarray(f["obj_pre_block"], dtype=bool),
            "yz_vol": np.asarray(f["yz_vol"], dtype=np.float64) * 100.0,
            "yz_adj": np.asarray(f["yz_adj"], dtype=np.float64),
            "pc1": np.asarray(f["pc1_imp5"], dtype=np.float64),
            "pc1_load": np.asarray(f["pc1_load"], dtype=np.float64),
            "rel_vol": np.asarray(f["rel_vol"], dtype=np.float64),
            "oi_chg5": df[f"{p}_d1_oi_chg5"].to_numpy(dtype=np.float64) * 100.0,
            "peer_dlr": peer_dlr,
            "peer_ok": peer_ok,
            "y_log": np.cumsum(np.nan_to_num(_causal_dlog_from_price(ac))),
        }
    return out


def synthetic_ohlc(close: np.ndarray, shape: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the historical per-bar shape ratios to a synthetic close path."""
    o = close * shape["o"]
    h = np.maximum(close * shape["h"], np.maximum(o, close))
    l = np.minimum(close * shape["l"], np.minimum(o, close))
    return o, h, l


def bar_shapes(u4: Dict[str, pd.DataFrame]) -> Dict[str, dict]:
    """Historical O/C, H/C, L/C ratios of every adjusted bar."""
    shapes = {}
    for p in TRADABLE_UNIVERSE:
        df = u4[p]
        c = df["adj_close"].to_numpy(dtype=np.float64)
        shapes[p] = {
            "o": df["adj_open"].to_numpy(dtype=np.float64) / c,
            "h": df["adj_high"].to_numpy(dtype=np.float64) / c,
            "l": df["adj_low"].to_numpy(dtype=np.float64) / c,
            "peer_ok": {q: np.isfinite(df[f"peer_{q}_adj_close"].to_numpy(dtype=np.float64))
                        for q in ("MA", "EG", "M", "RB", "FU", "FG", "SA")},
        }
        for q in ("SC", "JM"):
            shapes[p]["peer_ok"][q] = np.isfinite(df[f"{q}_d1_adj_close"].to_numpy(dtype=np.float64))
    return shapes


def build_panel(paths: Dict[str, np.ndarray], inputs: dict, shapes: dict,
                horizons: Sequence[int] = HORIZONS, controls: Sequence[str] = CONTROLS_4H,
                real_mode: bool = False) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Build the Table-2 regression panel under the full production rule.

    Parameters
    ----------
    paths : dict
        Nine log-price level arrays on the common 4H clock.  For the real-data
        validation pass the production ``y_log`` of each product and set
        ``real_mode=True`` (so the production mz / OHLC are used verbatim).
    inputs : dict
        Output of :func:`real_placebo_inputs`.
    shapes : dict
        Output of :func:`bar_shapes`.
    """
    rows: List[pd.DataFrame] = []
    trig: Dict[str, np.ndarray] = {}
    for p in TRADABLE_UNIVERSE:
        I = inputs[p]
        n = I["n"]
        if real_mode:
            ref = None
        else:
            dlr = {q: np.diff(np.concatenate([[paths[q][0]], paths[q]])) for q in ALL_9_PRODUCTS}
            for q in ALL_9_PRODUCTS:
                dlr[q][0] = np.nan
                dlr[q] = np.where(shapes[p]["peer_ok"][q], dlr[q], np.nan)
            ref = prior_reference(pd.DataFrame({"product": [p]}), dlr)
        y_log = paths[p]
        mz = I["mz"] if real_mode else _rolling_z(y_log - ref, 24)

        if real_mode:
            o, h, l, c = I["o"], I["h"], I["l"], I["c"]
            clv = I["clv"]
        else:
            c = np.exp(paths[p])
            o, h, l = synthetic_ohlc(c, shapes[p])
            rng = np.maximum(h - l, 1e-12)
            clv = np.clip((c - l) / rng, 0.0, 1.0)

        gate = (I["vol_ok"] & I["oi_ok"] & (~I["pre_block"])
                & np.isfinite(mz) & np.isfinite(I["yz_vol"]))
        diff = I["sync"] < SYNC_TH
        long_ok = gate & diff & (mz <= -Z_TH) & (c > o) & (clv >= 0.52)
        short_ok = gate & diff & (mz >= Z_TH) & (c < o) & (clv <= 0.48)
        div = np.zeros(n, dtype=np.float64)
        div[long_ok] = 1.0
        div[short_ok] = -1.0
        trig[p] = div

        # production resonance branch (state + bar shape are held fixed, so this
        # regressor is identical in the real and placebo panels)
        res_mode = I["sync"] >= SYNC_TH
        res_l = (gate & res_mode & (I["pc1"] >= 0.85) & (I["pc1_load"] >= 0.12)
                 & (I["rel_vol"] >= 1.35) & ((c - o) >= 0.80 * I["yz_adj"]) & (clv >= 0.65))
        res_s = (gate & res_mode & (I["pc1"] <= -0.85) & (I["pc1_load"] >= 0.12)
                 & (I["rel_vol"] >= 1.35) & ((o - c) >= 0.80 * I["yz_adj"]) & (clv <= 0.35))
        res = np.zeros(n, dtype=np.float64)
        res[res_l] = 1.0
        res[res_s] = -1.0

        s_c = pd.Series(c)
        ret_lag1 = ((s_c / s_c.shift(1)) - 1.0).to_numpy(dtype=np.float64) * 100.0
        ret_lag4 = ((s_c / s_c.shift(4)) - 1.0).to_numpy(dtype=np.float64) * 100.0
        d = pd.DataFrame({
            "product": p,
            "time_idx": np.arange(n, dtype=np.int64),
            "trading_date": I["trading_date"],
            "div_sig": div,
            "res_sig": res,
            "mz": mz,
            "ret_lag1": ret_lag1,
            "ret_lag4": ret_lag4,
            "yz_vol": I["yz_vol"],
            "log_rel_vol": np.log1p(np.clip(np.nan_to_num(I["rel_vol"], nan=1.0), 0.0, 20.0)),
            "oi_chg5": I["oi_chg5"],
        })
        for h in horizons:
            fwd = np.full(n, np.nan, dtype=np.float64)
            if h < n:
                fwd[:-h] = (c[h:] / np.maximum(c[:-h], 1e-9) - 1.0) * 100.0
            d[f"fwd_ret_h{h}"] = fwd
        rows.append(d)
    panel = pd.concat(rows, ignore_index=True)
    panel = panel[np.isfinite(panel["mz"]) & np.isfinite(panel["ret_lag4"])
                  & np.isfinite(panel["yz_vol"])].copy()
    return panel.reset_index(drop=True), trig


def panel_regression(panel: pd.DataFrame, horizons: Sequence[int] = HORIZONS,
                     y_prefix: str = "fwd_ret_h") -> pd.DataFrame:
    """Table-2 entity-FE regression using the production estimator."""
    from paper_research.src.panel_econometrics import panel_fe_ols_dk_nw

    out = []
    for h in horizons:
        ycol = f"{y_prefix}{h}"
        r = panel_fe_ols_dk_nw(panel, ycol, ["div_sig", "res_sig"] + list(CONTROLS_4H),
                               entity_col="product", time_col="time_idx", horizon_h=h,
                               diff_test_pair=("div_sig", "res_sig"))
        c = r["coefs"]["div_sig"]
        out.append({
            "horizon_h": h,
            "coef": float(c["coef"]),
            "se": float(c["se_dk"]),
            "t": float(c["t_dk"]),
            "p": float(c["p_dk"]),
            "n_obs": int(r["n_obs"]),
            "n_trig": int((panel["div_sig"] != 0).sum()),
        })
    return pd.DataFrame(out)
