"""
paper_research/scripts/v7_power_mde.py
================================================================================
Analytical power and minimum detectable effects for the frozen v6/v7 objects.
No regression, backtest, bootstrap, placebo, or new strategy is run.

Inputs are the already reproduced frozen daily-return and trade CSVs. The LSO
panel DK SE is inferred arithmetically from its published beta/t ratio because
the compact headline table reports beta and DK t but not a separate SE column.
Legacy DK SE is the published 0.373 value.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_research.src.academic_engine import ANN_TRADING_DAYS

OUT = PAPER / "outputs" / "v7_final_checks"
Z = 2.8016
ALPHA = 0.05
T = 1_426
TARGET_POWER = 0.80


def two_sided_normal_power(ncp: float) -> float:
    zcrit = float(stats.norm.ppf(1 - ALPHA / 2))
    return float(stats.norm.cdf(ncp - zcrit) + stats.norm.cdf(-ncp - zcrit))


def two_sided_nct_power(ncp: float, df: int) -> float:
    crit = float(stats.t.ppf(1 - ALPHA / 2, df))
    return float(stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp))


def psr_nonnormal(sr_daily: float, n: int, skew: float, kurt_raw: float) -> float:
    denom2 = 1.0 - skew * sr_daily + ((kurt_raw - 1.0) / 4.0) * sr_daily ** 2
    if denom2 <= 0:
        return float("nan")
    return float(stats.norm.cdf(sr_daily * np.sqrt(n - 1) / np.sqrt(denom2)))


def nonnormal_power_two_sided(sr_daily: float, n: int, skew: float, kurt_raw: float) -> float:
    denom2 = 1.0 - skew * sr_daily + ((kurt_raw - 1.0) / 4.0) * sr_daily ** 2
    if denom2 <= 0:
        return float("nan")
    ncp = sr_daily * np.sqrt(n - 1) / np.sqrt(denom2)
    return two_sided_normal_power(float(ncp))


def nonnormal_mde(n: int, skew: float, kurt_raw: float) -> float:
    ann = ANN_TRADING_DAYS
    def objective(sr_ann: float) -> float:
        return nonnormal_power_two_sided(sr_ann / np.sqrt(ann), n, skew, kurt_raw) - TARGET_POWER
    return float(optimize.brentq(objective, 0.0, 20.0, xtol=1e-12))


def portfolio_rows() -> list[dict]:
    rows = []
    for spec, filename in [("Legacy Roll-24M", "v7_legacy_daily_returns.csv"), ("Headline LSO Roll-24M", "v7_lso_daily_returns.csv")]:
        df = pd.read_csv(OUT / filename)
        for track in ("EW", "VT10"):
            col = track.lower()
            r = df[col].to_numpy(dtype=np.float64)
            r = r[np.isfinite(r)]
            n = len(r)
            sr_daily = float(np.mean(r) / np.std(r, ddof=1))
            sr_ann = float(sr_daily * np.sqrt(ANN_TRADING_DAYS))
            skew = float(stats.skew(r, bias=False))
            kurt = float(stats.kurtosis(r, fisher=False, bias=False))
            ncp = sr_daily * np.sqrt(n - 1)
            normal_mde = float(Z * np.sqrt(ANN_TRADING_DAYS / (n - 1)))
            nn_mde = nonnormal_mde(n, skew, kurt)
            rows.append({
                "object": "portfolio", "specification": spec, "track": track, "n": n,
                "years": n / ANN_TRADING_DAYS, "observed_sharpe": sr_ann,
                "skew": skew, "kurtosis_raw": kurt,
                "normal_mde_sharpe": normal_mde,
                "normal_implied_power_two_sided": two_sided_normal_power(ncp),
                "nonnormal_mde_sharpe": nn_mde,
                "nonnormal_implied_power_two_sided": nonnormal_power_two_sided(sr_daily, n, skew, kurt),
                "nonnormal_implied_psr": psr_nonnormal(sr_daily, n, skew, kurt),
            })
    return rows


def trade_rows() -> list[dict]:
    rows = []
    for spec, filename in [("Legacy Roll-24M", "v7_legacy_trades.csv"), ("Headline LSO Roll-24M", "v7_lso_trades.csv")]:
        df = pd.read_csv(OUT / filename)
        r = df["net_ret_ex"].to_numpy(dtype=np.float64)
        r = r[np.isfinite(r)]
        n = len(r)
        mu, sd = float(np.mean(r)), float(np.std(r, ddof=1))
        se = sd / np.sqrt(n)
        mde = Z * se
        ncp = mu / se
        rows.append({"object": "trade", "specification": spec, "n": n,
                     "observed_mean_trade_return": mu, "sample_sd_trade_return": sd,
                     "mde_mean_trade_return": mde, "observed_over_mde": mu / mde,
                     "implied_power_two_sided_nct": two_sided_nct_power(ncp, n - 1)})
    return rows


def panel_rows() -> list[dict]:
    rows = []
    for spec, beta, se, source in [
        ("Legacy self-inclusive", 1.011, 0.373, "published Table 2 DK SE"),
        ("Headline strict LSO", 0.764, 0.764 / 2.047, "arithmetic from published beta=0.764 and DK t=2.047"),
    ]:
        ncp = beta / se
        rows.append({"object": "panel", "specification": spec, "horizon": "4H h=8",
                     "observed_beta_pp": beta, "dk_se_pp": se, "se_source": source,
                     "mde_panel_pp": Z * se, "observed_over_mde": beta / (Z * se),
                     "implied_power_two_sided_normal": two_sided_normal_power(ncp)})
    return rows


def main() -> int:
    portfolio = portfolio_rows()
    trades = trade_rows()
    panel = panel_rows()
    # Frozen-distribution identity check against the v6 OA.1 DSR inputs.
    legacy = {(r["track"]): r for r in portfolio if r["specification"] == "Legacy Roll-24M"}
    assert abs(legacy["EW"]["skew"] - 1.03) < 0.0051, legacy["EW"]["skew"]
    assert abs(legacy["EW"]["kurtosis_raw"] - 18.89) < 0.0051, legacy["EW"]["kurtosis_raw"]
    assert abs(legacy["VT10"]["skew"] - 0.98) < 0.0051, legacy["VT10"]["skew"]
    assert abs(legacy["VT10"]["kurtosis_raw"] - 18.08) < 0.0051, legacy["VT10"]["kurtosis_raw"]
    for r in portfolio:
        if r["specification"] == "Legacy Roll-24M":
            expected = 0.739 if r["track"] == "EW" else 0.787
        else:
            expected = 0.870 if r["track"] == "EW" else 0.944
        assert abs(r["observed_sharpe"] - expected) < 0.00051, (r, expected)

    report = {"alpha_two_sided": ALPHA, "target_power": TARGET_POWER, "z_sum": Z,
              "trading_days": T, "years": T / ANN_TRADING_DAYS,
              "portfolio": portfolio, "trades": trades, "panel": panel,
              "method_note": "Normal MDE uses z(0.975)+z(0.80)=2.8016. Nonnormal portfolio MDE solves two-sided power=0.80 using the Bailey--Lopez de Prado skewness/raw-kurtosis Sharpe standard-error adjustment; PSR is reported separately. LSO DK SE is beta/t because the compact table does not print a separate SE column."}
    (OUT / "v7_power_mde.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(portfolio).to_csv(OUT / "v7_power_portfolio.csv", index=False)
    pd.DataFrame(trades).to_csv(OUT / "v7_power_trades.csv", index=False)
    pd.DataFrame(panel).to_csv(OUT / "v7_power_panel.csv", index=False)
    lines = ["# Analytical Power and Minimum Detectable Effects", "", "## Portfolio annualized Sharpe", "",
             "| Specification | Track | Observed SR | Normal MDE SR | Normal power | Nonnormal MDE SR | Nonnormal power | Nonnormal PSR | Skew | Raw kurtosis |",
             "|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in portfolio:
        lines.append(f"| {r['specification']} | {r['track']} | {r['observed_sharpe']:.3f} | {r['normal_mde_sharpe']:.3f} | {r['normal_implied_power_two_sided']:.3f} | {r['nonnormal_mde_sharpe']:.3f} | {r['nonnormal_implied_power_two_sided']:.3f} | {r['nonnormal_implied_psr']:.3f} | {r['skew']:.2f} | {r['kurtosis_raw']:.2f} |")
    lines.extend(["", "## Individual trades", "", "| Specification | N | Mean (%) | SD (%) | MDE mean (%) | Mean/MDE | NCT power |",
                  "|:---|---:|---:|---:|---:|---:|---:|"])
    for r in trades:
        lines.append(f"| {r['specification']} | {r['n']} | {100*r['observed_mean_trade_return']:.4f} | {100*r['sample_sd_trade_return']:.4f} | {100*r['mde_mean_trade_return']:.4f} | {r['observed_over_mde']:.3f} | {r['implied_power_two_sided_nct']:.3f} |")
    lines.extend(["", "## Panel h=8", "", "| Specification | Beta (pp) | DK SE (pp) | MDE (pp) | Beta/MDE | Normal power |",
                  "|:---|---:|---:|---:|---:|---:|"])
    for r in panel:
        lines.append(f"| {r['specification']} | {r['observed_beta_pp']:.3f} | {r['dk_se_pp']:.6f} | {r['mde_panel_pp']:.6f} | {r['observed_over_mde']:.3f} | {r['implied_power_two_sided_normal']:.3f} |")
    (OUT / "v7_power_mde.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
