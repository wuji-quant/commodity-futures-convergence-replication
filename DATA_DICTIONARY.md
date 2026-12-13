# Data Dictionary and Empirical Design Reference

**Package:** `replication_package/` — documentation companion to
*Cross-Market Price Divergence, Empirical No-Arbitrage Boundaries, and Contract Indivisibility as a
Limit to Arbitrage in Chinese Commodity Futures* (JFM-style manuscript).

This document is the technical reference a referee needs in order to audit the empirical design:
it defines every stored field, the rollover state machine, the two price adjustment tracks, the
factor and signal formulas, and the walk-forward protocol. Nothing here is a result — results are
in the manuscript and in the archival tables under `paper_research/outputs/`.

> **Data note.** The real study uses licensed Chinese futures data that cannot be redistributed.
> The package's `sample_data/` is a synthetic panel written in exactly the schema documented below.
> All definitions, formulas, and protocols in this file apply identically to the real data and to
> the sample data.

---

## 1. Data provenance, clocks, and hygiene

### 1.1 Source series

| Dataset | Frequency | Stored under (archive) | Notes |
|---|---|---|---|
| `MA`, `EG` | 1H and 1D | `paper_research/data_ext/{PROD}_{1h,1d}.parquet` | Causally stitched backward from single-contract archives through the December 2020 verification boundary. |
| `SC`, `JM` | **1D only** | `paper_research/data_ext/{PROD}_1d.parquet` | Causally stitched single-contract archives; used only as lagged `D−1` information peers (no intraday bars). |
| `M`, `RB`, `FU`, `FG`, `SA` | 1H and 1D | `data_low_margin/clean/{PROD}_{1h,1d}.parquet` | Clean verified continuous files. |
| `MA`, `EG` 15m control | 15m | `research_v3_advanced_wf/data_verified/` (other products' 15m control series load from `data_low_margin/clean/`) | Used only for the high-frequency control strategy. |

* Raw quotes come from licensed vendor feeds (main-continuous series plus single-contract archives).
* Timestamps are Beijing time (Asia/Shanghai, UTC+8).
* The common estimation sample is **2018-12-10 → 2026-11-23** with daily macro/PCA warm-up from
  **2018-07-16**; `SA` enters causally on its listing date **2019-12-06**.
* The 4H analysis clock is synthesised in memory from 1H bars (see §2.7) and is never written back
  to the archived real-data parquet files. (The synthetic generator in `scripts/make_sample_data.py`
  may materialise convenience 4H blocks plus the derived feature block for smoke-testing; those
  extra columns are described in §2.6 and are not part of the 32-column contract.)

### 1.2 Timestamp encoding

| Field | Encoding | Convention |
|---|---|---|
| `datetime` | string `YYYY-MM-DD HH:MM:SS` | **Bar-open** wall clock in Asia/Shanghai (UTC+8). Daily bars use `00:00:00` of the trading date. |
| `datetime_ns` | int64 | True Unix epoch nanoseconds (UTC instant) of `datetime`. Example: `2018-12-10 00:00:00` Beijing → `1544371200000000000` (= 2018-12-09 16:00 UTC). |
| `close_datetime` | string `YYYY-MM-DD HH:MM:SS` | **Bar-close** wall clock in Asia/Shanghai. |
| `close_ts_ns` | int64 | True Unix epoch nanoseconds of the physical bar close. Always `> datetime_ns`. |

Physical bar length is frequency- and session-dependent:

* 1m → +60 s; 5m → +300 s; 15m → +900 s.
* 30m → +1800 s, except the `10:00` bar which closes at `10:15` (+900 s).
* 1H → +3600 s, except the `11:00` bar (closes `11:30`), the SC `02:00` bar (closes `02:30`),
  the pre-2019-12-11 CZCE `23:00` bars (`MA/FG/SA`, close `23:30`) and the pre-2019-04-01 DCE
  `23:00` bar (`M`, close `23:30`).
* 1D → open `00:00`, close `15:00` (+15 h).

`close_ts_ns` (not `datetime_ns`) is the key used for strict causal peer alignment and for proving
that no future information enters a bar (§7, invariants).

### 1.3 Causal data-hygiene rules applied by `clean_raw_series`

1. Normalise timestamps to Asia/Shanghai strings and int64 ns; sort by `datetime_ns`.
2. Drop duplicate `datetime_ns` (keep last).
3. Drop rows with non-finite or non-positive OHLC, negative volume, or `high < low`.
4. Clamp `high = max(high, open, close)` and `low = min(low, open, close)` (count reported in the
   cleaning metadata).
5. Keep only legal exchange sessions for that product/date (historical night-session regimes are
   respected).
6. Drop synthetic "shell" bars (`volume == 0` and `open == high == low == close`).
7. Assign `close_ts_ns`/`close_datetime` and then `trading_date`:
   * night-session bars (Beijing hour ≥ 21) → the **next** trading date;
   * `SC` after-midnight bars (00:00–02:59) → the **current** session's trading date;
   * all other bars → their calendar date, snapped to the next valid trading date when needed.
8. Run the rollover state machine (§3) and emit the 32-column schema.

Cleaning counters (`dup_dropped`, `bad_price_dropped`, `ohlc_clamped`, `ghost_dropped`,
`shell_dropped`, rollover counts) are returned alongside every series and stored in the Phase-1
integrity report.

---

## 2. The 32-column dual-track schema

The canonical column list is `STANDARD_CLEAN_COLS` in `src/causal_data_pipeline.py`. It has been
verified against the archived parquet files (e.g. `paper_research/data_ext/EG_1d.parquet`,
32 columns, identical order and dtypes). The schema is a *dual-track* design:

* **Raw execution track** (`open/high/low/close`, `volume`, `open_oi`, `close_oi`) — **never**
  adjusted; used for fills, stop/target anchoring, margin, P&L and return denominators.
* **Adjusted signal track** (`adj_*`, `smooth_*`) — causally adjusted for rollover; used **only**
  for indicator/volatility/signal construction.

### 2.1 Timestamps and calendar (5)

| # | Field | Parquet dtype | Definition |
|---|---|---|---|
| 1 | `datetime` | string | Bar-open timestamp, `YYYY-MM-DD HH:MM:SS`, Asia/Shanghai (UTC+8). |
| 2 | `datetime_ns` | int64 | Unix epoch ns (UTC instant) of `datetime`. |
| 3 | `close_datetime` | string | Bar-close timestamp, `YYYY-MM-DD HH:MM:SS`, Asia/Shanghai. |
| 4 | `close_ts_ns` | int64 | Unix epoch ns (UTC instant) of `close_datetime`. |
| 5 | `trading_date` | string | Exchange trading date `YYYY-MM-DD` to which the bar belongs (night sessions map to the next trading day). Primary join key for D-1 macro alignment. |

### 2.2 Contract lineage (6)

| # | Field | Parquet dtype | Definition |
|---|---|---|---|
| 6 | `symbol` | string | Continuous quote-series identifier requested from the vendor, e.g. `KQ.m@CZCE.MA` (main-continuous series). Constant within a dataset. |
| 7 | `underlying_symbol` | string | The **actual deliverable contract** quoted on that bar, e.g. `CZCE.MA605`. Transitions are the primary rollover signal. |
| 8 | `data_source` | string | Lineage label: e.g. `tqsdk_main_serial` (main-continuous feed), `tqsdk_single_stitched` (single-contract stitched archive). Used to relax the lagged-label rollover fix (see §3.1). |
| 9 | `causal_contract` | string | Causal contract-epoch label for the bar. Normally equals `underlying_symbol`; during the window between a detected physical rollover and the delayed symbol label catching up it reads `"{symbol}->NEXT_EP{k}"`, i.e. it announces the next epoch without using the future label. |
| 10 | `resolved_contract` | string | Contract name that the bar's `contract_epoch` resolves to: the **last** `underlying_symbol` observed inside that epoch. This is the contract that execution, margin and P&L use. It is an epoch **identifier** computed with knowledge of the epoch's full span, never a price or signal input; it lets the engine assert that entry and exit happen in the same deliverable contract. |
| 11 | `contract_epoch` | int64 | Monotone integer epoch id, `0` on the series' first bar and `+1` at each flagged rollover. The fundamental unit of "same contract" for every calculation. |

### 2.3 Raw execution track `P_raw` (7)

| # | Field | Parquet dtype | Definition |
|---|---|---|---|
| 12 | `open` | double | Raw single-contract bar-open price, exchange quote units (RMB/t for `MA/M/RB/FU/FG/SA/JM`; RMB/bbl for `SC`). |
| 13 | `high` | double | Raw bar high. |
| 14 | `low` | double | Raw bar low. |
| 15 | `close` | double | Raw bar close. |
| 16 | `volume` | int64 | Contracts (lots) traded during the bar. One lot = `mult` physical units. |
| 17 | `open_oi` | int64 | Open interest (lots) at bar open. |
| 18 | `close_oi` | int64 | Open interest (lots) at bar close. |

Contract specifications (`mult`, `tick`, `margin_rate`, fee schedule) live in
`src/academic_engine.py::CONTRACT_SPECS` and are reproduced in the manuscript's Table 1.

### 2.4 Causal rollover flags (6)

| # | Field | Parquet dtype | Definition |
|---|---|---|---|
| 19 | `is_rollover` | bool | `True` only on the first bar of a new `contract_epoch`. All other bars `False`. |
| 20 | `roll_detect_reason` | string | One of `init`, `same_contract`, `awaiting_label_catchup`, `underlying_symbol_switch`, `oi_surge_phys_roll_lagged_symbol`, `suppressed_delayed_symbol_catchup` (see §3.1). |
| 21 | `rollover_gap` | double | On a rollover bar: `open_t − close_{t−1}` in raw price units (the discontinuity induced by the contract switch). Exactly `0.0` on non-rollover bars. |
| 22 | `is_external_gap` | bool | Diagnostic: on a **non-rollover** bar, `abs(open_t / close_{t−1} − 1) >= 0.02` (a ≥2% unexplained open gap; used for audit, not for adjustment). |
| 23 | `roll_factor` | double | Cumulative **multiplicative** back-adjustment factor: product of `close_{s−1}/open_s` over all rollover bars `s ≤ t` (1.0 before the first rollover). |
| 24 | `cum_rollover_gap` | double | Cumulative **additive** rollover gap: `Σ_{s≤t, rollover} rollover_gap_s`; used by the gap-smoothed track. |

### 2.5 Adjusted signal track (8)

| # | Field | Parquet dtype | Definition |
|---|---|---|---|
| 25 | `adj_open` | double | `open × roll_factor` — ratio back-adjusted, causal, level anchored to the pre-rollover scale (series start). |
| 26 | `adj_high` | double | `high × roll_factor`. |
| 27 | `adj_low` | double | `low × roll_factor`. |
| 28 | `adj_close` | double | `close × roll_factor`. |
| 29 | `smooth_open` | double | `open − cum_rollover_gap` — additive gap-smoothed price, **same units/scale as raw**. |
| 30 | `smooth_high` | double | `high − cum_rollover_gap`. |
| 31 | `smooth_low` | double | `low − cum_rollover_gap`. |
| 32 | `smooth_close` | double | `close − cum_rollover_gap`. |

Both adjustment tracks are **strictly causal** (they use only information at or before the bar) and
differ only in scale conventions: `adj_*` preserves pure percentage returns across contracts;
`smooth_*` stays in raw price units. Inside a single `contract_epoch` the two differ from raw only
by an additive/multiplicative constant, so first differences are identical. The execution engine
uses `smooth_*` differences and divides by the **raw previous close** (see §5.9), which is why raw
denominators and adjusted numerators never mix adjustment bases.

### 2.6 Derived analysis-clock fields (not part of the archived 32 columns)

These are computed in memory by `src/academic_engine.py::build_base_bar_features` and used by the
signals. They are persisted only when a script dumps its feature frame.

| Field | Definition |
|---|---|
| `will_roll_next` | `is_rollover.shift(−1, fill_value=False)` on the analysis clock. Flags the **last bar of an epoch**; the engine force-closes any position at that bar's close and refuses new entries on it, guaranteeing `entry_contract == exit_contract`. |
| `yz_vol` | 14-bar Yang–Zhang (2000) range volatility estimator from adjusted OHLC (unitless). |
| `yz_adj` | `yz_vol × adj_close` (adjusted price units). |
| `yz_raw` | `yz_vol × close` (raw price units) — the unit for stop/target distances. |
| `yz_rmb` | `yz_raw × mult` (RMB per lot) — the unit for the volatility-to-friction gate. |
| `atr14_raw` | Wilder ATR(14) as a percentage of adjusted close, multiplied back by raw close (raw price units). |
| `atr14_rmb` | `atr14_raw × mult` (RMB/lot). |
| `rel_vol` | Bar volume / (trailing 20-bar mean volume **within the same session half** — grouped by `half_id` on 4H bars, by `hm` on intraday bars — shifted one bar, `+1` in the denominator; first 5 bars allowed). |
| `clv` | Close-location value `(adj_close − adj_low) / (adj_high − adj_low)`, clipped to `[0, 1]`. |
| `oi_chg5` | Same-`contract_epoch` 5-**day** open-interest change computed on the daily series, `(close_oi_d − close_oi_{d−5}) / close_oi_{d−5}` if the epoch is unchanged, else 0; then lagged to each intraday bar strictly to day `d−1`. |
| `obj_pre_holiday_block`, `obj_force_holiday_exit`, `obj_is_last_pre_holiday_bar` | Objective statutory-holiday masks derived from the exchange calendar (see §2.8). |
| `legacy_pre_holiday_block`, `legacy_force_holiday_exit` | Legacy hard-coded Gregorian-window masks (kept only as the reproducible "bad practice" benchmark). |

### 2.7 4H session-bar synthesis

`synthesize_session_4h_v2` aggregates 1H bars into **half-day** bars (the paper's "4H" clock):

* `half_id = 0` (night): bars with `21:00 ≤ hm` or `hm < 03:00`;
* `half_id = 1` (day): 1H bars at `09:00, 10:00, 11:00, 13:00, 14:00`;
* group key `(trading_date, half_id)`;
* OHLC = first open / max high / min low / last close; `volume` = sum;
  `open_oi` = first, `close_oi` = last;
* `datetime` / `datetime_ns` = first 1H bar's open; `close_datetime` / `close_ts_ns` = last 1H
  bar's close;
* **assertion:** a 4H bar never crosses a `contract_epoch` boundary
  (`max epoch nunique per (trading_date, half_id) == 1`), and the rollover count of the 1H and 4H
  frames is identical.

The day 4H bar therefore opens at `09:00` and closes at `15:00`; the night 4H bar opens at `21:00`
and closes at the last legal night-session bar close (`23:00` in the modern regime, `23:30` for
CZCE products before 2019-12-11 and for `M` before 2019-04-01). The 4H clock applies to the seven
intraday products (`MA`, `EG`, `M`, `RB`, `FU`, `FG`, `SA`); `SC` and `JM` are daily-only inputs.

### 2.8 Objective statutory-holiday masks

The holiday calendar is built from exchange trading-date gaps. Any closure of **≥ 5 consecutive
calendar days** is a statutory long holiday. For each such closure:

* the last **K = 3** trading days before the closure are blocked for new entries
  (`obj_pre_holiday_block`);
* the last **2** trading sessions before the closure are force-exit sessions
  (`obj_force_holiday_exit`, last one flagged `obj_is_last_pre_holiday_bar`).

The legacy benchmark instead hard-codes Gregorian windows (`Jan 22–Feb 3`, `Apr 28–May 2`,
`Sep 27–Oct 2`) and is retained only to document the incidental-calendar artifact discussed in the
manuscript.

---

## 3. Rollover state machine and dual-track adjustment

Implementation: `src/causal_data_pipeline.py::detect_rollovers_causal_state_machine`.

### 3.1 Detection rules

State: `cur_ep` (current epoch, starts 0), `awaiting` (product symbol whose delayed label update is
pending, initially `None`).

For each bar `i ≥ 1` after the first:

1. **`init`** — first bar: epoch 0, `resolved_contract = underlying_symbol_0`,
   `causal_contract = underlying_symbol_0`.
2. **Same `underlying_symbol` as bar `i−1`** (no label change):
   * If the dataset is not single-contract-stitched, the bar is a session open (any bar for `1D`;
     `hm ∈ {21:00, 09:00}` for intraday), **and** open interest jumps `oi_pct ≥ 0.80` together
     with `(|open_t − close_{t−1}| / close_{t−1} ≥ 0.03)` **or** `|ΔOI| > volume_t`, then the
     physical rollover is flagged one step early:
     `is_rollover = True`, `reason = oi_surge_phys_roll_lagged_symbol`, `cur_ep += 1`,
     `causal_contract = "{symbol}->NEXT_EP{cur_ep}"`, `awaiting = symbol`.
   * Otherwise `is_rollover = False`; reason `same_contract` if nothing is pending, else
     `awaiting_label_catchup`.
3. **`underlying_symbol` changes**:
   * If `awaiting == underlying_symbol_{i−1}` **and** `|oi_pct| < 0.25`, the change is just the
     delayed vendor label catching up to an already-detected physical roll: suppress the duplicate
     flag (`is_rollover = False`, `reason = suppressed_delayed_symbol_catchup`, clear `awaiting`).
   * Otherwise a genuine contract switch: `is_rollover = True`, `cur_ep += 1`,
     `reason = underlying_symbol_switch`.

Then:

* `contract_epoch = cur_ep` for every bar;
* `resolved_contract = last underlying_symbol observed within the epoch` (i.e. the epoch's
  dominant contract, used for execution/margin);
* `causal_contract` is the epoch label (with the `->NEXT_EP{k}` convention above).

### 3.2 `will_roll_next` and the execution guard

On each analysis clock, `will_roll_next = is_rollover.shift(−1)`. It marks the last bar before a
contract change. The execution engine then:

* **closes any open position at that bar's close** with reason `ROLLOVER_CLOSE`;
* **blocks new entries** signalled on that bar.

This is what makes the assertion `entry_contract == exit_contract` hold for every trade.

### 3.3 Causal back-adjustment formulas

Let `O_t`, `C_t` be raw open/close and let `t ∈ R` be rollover bars. Define at the rollover bar the
roll ratio

```text
ρ_t = C_{t−1} / O_t                      (only at rollover bars; otherwise 1)
roll_factor_t = Π_{s ≤ t} ρ_s             (multiplicative, causal)
adj_X_t      = X_t × roll_factor_t        for X ∈ {open, high, low, close}
```

and the additive smoother

```text
g_t = rollover_gap_t = (O_t − C_{t−1}) · 1[t ∈ R]      (0 otherwise)
cum_rollover_gap_t = Σ_{s ≤ t} g_s
smooth_X_t = X_t − cum_rollover_gap_t
```

Properties:

* `adj_*` removes the level jump while preserving percentage returns across epochs;
* `smooth_*` removes the level jump while remaining in raw price units;
* both are computable at time `t` from data up to `t` — no hindsight re-scaling;
* within one epoch, `smooth_X_t − smooth_Y_t = X_t − Y_t` and `adj_X_t/adj_Y_t = X_t/Y_t`, so
  intra-epoch differences/ratios are unaffected by the adjustment convention.

### 3.4 Execution contract discipline

* Entry/exit, stop-loss, take-profit, margin checks and P&L use **raw** prices only and are
  asserted to occur inside one `contract_epoch` (the engine asserts both epoch equality and
  `resolved_contract` equality at every close).
* Return denominators use the **lagged raw close** (or raw entry price on the entry bar) — never an
  adjusted price — so the paper's excess-return series has no post-adjustment denominator bias.
* Position is forced flat before every contract switch (§3.2) and before every statutory
  holiday closure; therefore no overnight delivery/rollover risk is assumed.

---

## 4. Commodity factor definitions

Implementation: `scripts/run_factor_spanning_and_redraw_v2.py::build_causal_commodity_factors`.
These five factors are used in the Table 4 spanning regressions; they are constructed on the full
nine-commodity universe, at **daily** frequency, over the OOS sample
**2021-01-04 → 2026-11-23 (T = 1,426 trading days)**, with a warm-up history back to 2018-01-01 (or
listing date).

### 4.1 Notation

For product `p` and trading day `t`:

```text
A_{p,t}   = adj_close of product p on day t
r_{p,t}   = A_{p,t} / A_{p,t−1} − 1                     (daily return)
x12_{p,t} = A_{p,t−1} / A_{p,t−245} − 1                 (12-month / 244-day trend, d−1)
x3_{p,t}  = A_{p,t−1} / A_{p,t−64}  − 1                 (3-month / 63-day trend, d−1)
σ_{p,t}   = std(r_{p,s}, s = t−60 … t−1) × √244        (annualised 60-day vol, d−1)
c_{p,t}   = ln(max(roll_factor_{p,t−1}, 1e−12) / max(roll_factor_{p,t−245}, 1e−12))
                                                        (realised 12-month roll-yield proxy)
```

Weights are **rebalanced monthly on the first trading day of each calendar month** using
characteristics observed at the prior month-end close (strictly `d−1`), and held fixed within the
month. Cross-sectional sorts require at least **6** names with a finite signal, otherwise the
factor return is 0 for that day.

### 4.2 Factor formulas

**MKT — equal-weighted market factor**

```text
MKT_t = (1 / |V_t|) · Σ_{p ∈ V_t} r_{p,t} ,    V_t = {p : r_{p,t} finite}
```
Equal-weighted excess return across the nine commodities; long-only basket, no sorting.

**TSMOM — 12-month time-series momentum, inverse-volatility weighted**

```text
raw_w_{p,τ}  = sign(x12_{p,τ}) / max(σ_{p,τ}, 0.05)
w^{TS}_{p,τ} = raw_w_{p,τ} / Σ_q |raw_w_{q,τ}|          (gross exposure normalised to 1)
TSMOM_t      = Σ_p w^{TS}_{p,τ(t)} · r_{p,t}
```
where `τ(t)` is the most recent rebalance date. Requires ≥ 6 valid names, otherwise zero.

**XSMOM — 3-month cross-sectional momentum (top-3 minus bottom-3)**

At each rebalance `τ`, rank names by `x3_{p,τ}`; assign

```text
w^{XS}_{p,τ} = +1/3 if p among top 3,  −1/3 if p among bottom 3,  0 otherwise
XSMOM_t = Σ_p w^{XS}_{p,τ(t)} · r_{p,t}
```
Requires ≥ 6 valid names.

**Carry — 12-month realised roll-yield carry (top-3 minus bottom-3)**

```text
rank on c_{p,τ}
w^{CA}_{p,τ} = +1/3 if p among top 3,  −1/3 if p among bottom 3,  0 otherwise
Carry_t = Σ_p w^{CA}_{p,τ(t)} · r_{p,t}
```
Because multi-maturity curves are unavailable, `c` is the realised log change of the cumulative
roll factor over the trailing 244 days — positive when the dominant contract has rolled "up the
curve" (net backwardation roll yield) and negative in contango. Requires ≥ 6 valid names.

**VOL — 60-day realised volatility (top-3 minus bottom-3)**

```text
rank on σ_{p,τ}
w^{VO}_{p,τ} = +1/3 if p among top 3,  −1/3 if p among bottom 3,  0 otherwise
VOL_t = Σ_p w^{VO}_{p,τ(t)} · r_{p,t}
```
Requires ≥ 6 valid names.

All factor returns are **gross of transaction costs** and are rebalanced only monthly; the
decomposition moments reported in the manuscript (annualised mean/vol/Sharpe at 244 days) are
stored in `paper_research/outputs/tables/table_h_factor_summary.csv`.

### 4.3 Spanning regressions

For each portfolio track (`EW`, `VT10`) and each specification,
`r^{port}_t = α + Σ_k β_k f_{k,t} + ε_t` is estimated by OLS with Newey–West (1987) HAC standard
errors, Bartlett kernel, **L = 7** lags (`T = 1,426`). Reported `α` is annualised as
`α_ann = α_daily × 244`; `t(α)` and each `t(β_k)` are HAC. The three specifications are the
five-factor model `{MKT, TSMOM, XSMOM, Carry, VOL}`, the three-factor core `{MKT, TSMOM, XSMOM}`,
and a tradable-universe benchmark regression using the matched-track
`{BM_BuyHold, BM_TSMOM, BM_XSMOM}` simulators.

---

## 5. The D3 cross-market divergence signal

Primary model: **`D3_DiffOnly`** (manuscript: *Adaptive Divergence (Roll-24M)* when run with a
rolling 24-month training window). Implementation: `src/strategies_academic.py`
(`build_features_for_timeframe_v2`, `gen_d3_signals_academic`) plus
`src/academic_engine.py::build_9prod_daily_macro_v2` (synchronization metrics).

### 5.1 Sector baskets

Constructed on the **target product's own 4H clock**. The seven intraday peers (`MA`, `EG`, `M`,
`RB`, `FU`, `FG`, `SA`) are aligned by physical bar close (`peer.close_ts_ns ≤ target.close_ts_ns`,
via backward `merge_asof`; no future bars). The two daily-only peers `SC` and `JM` enter as their
**strictly lagged `D−1` daily adjusted closes** (aligned on `d1_trading_date < bar.trading_date`
and `d1_close_ts_ns < bar.datetime_ns`):

| Basket | Constituents | Construction |
|---|---|---|
| Domestic construction-ferrous `B_Dom` | `RB`, `FG` (intraday) + `JM` (`D−1`) | Average of available peer bar log returns, then cumulated into a chain-linked log index (zero level jump when a constituent lists late). |
| Global energy `B_Glob` | `FU` (intraday) + `SC` (`D−1`) | Same. |
| Onshore chemicals `B_Chem` | `MA`, `EG`, `SA` (intraday) | Same. |

*Design note.* Under the baseline prior and equal schemes, the target product's own return is
included in its own sector basket (the identity peer is simply the product itself); for `M`, which
is in no basket, the reference is the macro composite only. The leave-self-out construction applies
only to the rolling-OLS/ridge robustness schemes, and the rolling-PCR robustness scheme uses the
eight other commodities as regressors.

For each tradable product `i ∈ {MA, M, RB, FU}`, define the log price level (from adjusted closes)

```text
y_{i,t} = Σ_{s ≤ t} ln(A_{i,s} / A_{i,s−1})
```

and the sector macro composite

```text
M_t = 0.40 · B_Dom,t + 0.35 · B_Glob,t + 0.25 · B_Chem,t .
```

### 5.2 Prior reference weights (baseline)

The economic-prior reference basket `R_{i,t}` encodes physical supply-chain linkages:

| Product | Reference basket `R_{i,t}` |
|---|---|
| `RB` (rebar) | `0.70 · B_Dom + 0.30 · M_t` |
| `FU` (fuel oil) | `0.75 · B_Glob + 0.25 · M_t` |
| `MA` (methanol) | `0.60 · B_Chem + 0.20 · B_Dom + 0.20 · B_Glob` |
| `M` (soybean meal) | `M_t` |

Alternative schemes used in the robustness tables: parameter-free equal weights
`R^eq_t = (B_Dom + B_Glob + B_Chem)/3`; own price only (`R = 0`); and strictly-in-sample
leave-self-out rolling OLS / ridge / two-component PCA regressions fitted inside each training
window.

### 5.3 Divergence score `mz24_prior`

```text
d_{i,t}      = y_{i,t} − R_{i,t}                      (cross-market log-price residual)
mz24_prior_{i,t} = (d_{i,t} − mean(d_{i,t−23..t})) / std(d_{i,t−23..t})
```

A trailing **24-bar** (≈12 trading days on the 4H clock) rolling z-score with `min_periods = 24`;
`mean`/`std` are the rolling sample moments (pandas default: `std` uses `ddof = 1`). Defined only
after the warm-up. Variants: `mz24_equal` (equal-weight reference), `mz24_own` (own-price z-score,
no peer basket).

### 5.4 Synchronization gate (rolling 60-day PCA absorption ratio)

Daily, on the nine-commodity universe from 2018-07-16:

1. Standardise each product's daily log return:
   `z1_{p,d} = ln(A_{p,d}/A_{p,d−1}) / max(vol20_{p,d}, 0.003)`, clipped to `[−4, 4]`, where
   `vol20` is the trailing 20-day return standard deviation (min 10 observations).
2. On each day `d`, take the **rolling 60-day correlation matrix** of `z1` for all products with a
   complete finite 60-day window (at least 3 active names; columns with zero variance dropped).
3. Let `λ_{1,d}` be the largest eigenvalue and `v_{1,d}` its eigenvector (sign-normalised so
   `Σ v_1 ≥ 0`). The **absorption/synchronization ratio** is

   ```text
   Sync_d = λ_{1,d} / K_d = λ_{1,d} / Σ_{k=1}^{K_d} λ_{k,d}
   ```

   (equality holds because `Σλ_k = trace = K_d` for a correlation matrix).
4. The five-day common-factor impulse and asset loading are

   ```text
   PC1Imp5_d = v_{1,d} · s5_d / sqrt(max(λ_{1,d}, 1)) ,
   s5_{p,d}  = (ln(A_{p,d}/A_{p,d−5}) / (vol20_{p,d} · √5)) clipped ±4 ,
   ```

   and `|v_{1,i,d}|` is the absolute PC1 loading of product `i`.

5. **Strict D−1 alignment:** every daily metric enters the 4H decision bar lagged to the previous
   trading day (`d1_trading_date < bar.trading_date` **and**
   `d1_close_ts_ns < bar.datetime_ns`; asserted in `align_daily_macro_to_intraday`). The gate
   variable used at bar `t` is therefore `Sync_{t−1}`.

### 5.5 Entry rules

All entries require the shared gates:

```text
G_vol : yz_rmb_{i,t} ≥ 3.6 × RT_friction_rmb_i,t
        with RT = 2·commission + 2·(2 ticks)·tick·mult   (round trip at the 2-tick/side baseline)
G_oi  : oi_chg5_{i,t} > −0.18                          (same-epoch 5-day OI change, lagged d−1)
G_hol : not obj_pre_holiday_block_t                    (statutory K = 3 pre-holiday block)
finite: mz_{i,t} finite, yz_raw_{i,t} finite and > 0
```

**Divergence mean-reversion branch** (active only when `Sync_{t−1} < θ`):

* **Long** if `mz24_prior_{i,t} ≤ −z_th` **and** `A_t > O_t` **and** `CLV_t ≥ 0.52`
* **Short** if `mz24_prior_{i,t} ≥ +z_th` **and** `A_t < O_t` **and** `CLV_t ≤ 0.48`

**Macro-resonance momentum branch** (only in the `D3_Full` model; active when
`Sync_{t−1} ≥ θ`):

* **Long** if `PC1Imp5_{t−1} ≥ +0.85` **and** `|v_{1,i}| ≥ 0.12` **and** `rel_vol_t ≥ 1.35`
  **and** `(A_t − O_t) ≥ 0.80 · YZ^{adj}_t` **and** `CLV_t ≥ 0.65`
* **Short** symmetric with `PC1Imp5_{t−1} ≤ −0.85`, `(O_t − A_t) ≥ 0.80 · YZ^{adj}_t`,
  `CLV_t ≤ 0.35`

`D3_DiffOnly` disables the resonance branch entirely; it is the paper's headline model.
Baseline parameters: `θ = sync_th = 0.46`, `z_th = 2.15`, `tp_yz ∈ {5.4, 6.2}`.

### 5.6 Exit rules, stops, and holding limits

| Rule | Definition |
|---|---|
| Divergence exit | inside the low-sync regime: `exit = +1` (close longs) when `mz24_prior_t ≥ +0.65`; `exit = −1` (close shorts) when `mz24_prior_t ≤ −0.65`. A long entered in the left tail is therefore held through the mean and released only once the residual reaches the **opposite inner band** `+0.65` (and symmetrically for shorts); the fixed stop/target usually binds first. |
| Holiday exit | `exit = 2` on force-exit sessions; closes any position (objective calendar only). |
| Stop-loss | `SL = 2.8 × yz_raw_t`, anchored to the raw fill price and rounded away from the position by one tick. |
| Profit target | MR trades: `TP = tp_yz × yz_raw_t` (`tp_yz = 5.4` or `6.2`). Resonance trades: no fixed TP. |
| Trailing stop | Resonance branch only: `trail = 4.5 × yz_raw_t`, activated after `1.30 × trail` favourable excursion; trails the best raw price. |
| Max holding | 20 bars (4H clock), then `TIME_EXIT` at the next open. |
| Rollover | forced `ROLLOVER_CLOSE` at the last bar of each epoch (§3.2). |
| Intrabar priority | `SL_GAP ≻ SL_DUAL ≻ SL ≻ TP_GAP ≻ TP`: a bar that touches both stop and target resolves pessimistically at the stop; stop gap fills at the open. |
| Limit-lock discipline | `high == low` bars block **entries and exits** (including gap-stop exits); no fill is assumed on a locked bar. |

### 5.7 Signal ranking and seasonal weights

When more signals compete for one position slot (retail mutex simulators), ranking uses
`entry_score`:

```text
diff branch      : score = |mz_{i,t}| × w^{seas}_{i,t}
resonance branch : score = |PC1Imp5| × Sync × 2.0 × w^{seas}_{i,t}
```

Under the economic-prior weighting scheme the following **seasonal multipliers** scale the signal
rank **score only** (they are not applied to the reference basket; unit seasonality under
`equal`/rolling schemes):

| Product | Seasonal multiplier `w^{seas}` |
|---|---|
| `M` | 1.20 for Jun–Aug; 1.15 for Mar–Apr; 0.95 otherwise |
| `RB` | 1.20 for Mar–Apr and Sep–Oct; 1.10 for Dec–Jan; 0.95 otherwise |
| `FU` | 1.15 for Oct and Jan; 1.00 otherwise |
| `MA` | 1.10 for Sep–Dec; 1.00 otherwise |

### 5.8 Weighting-scheme alternatives (Table 5 robustness)

| Scheme | Reference construction |
|---|---|
| `prior` (baseline) | §5.2 economic-prior weights; seasonal multipliers applied to the signal score (§5.7). |
| `equal` | `R = (B_Dom + B_Glob + B_Chem)/3`; `mz24_equal`; unit seasonality. |
| `rolling_ols` | For each product, the 4H product log return is regressed by OLS on its three sector return factors (the product's **own sector basket is computed excluding itself**, the other two baskets unchanged) over the training window only; the fitted betas are applied to the corresponding sector **level** factors to form the reference `R_t = Σ_s β_s B^{ex-self}_{s,t}`. Fallback: equal `1/3` sector weights if fewer than 30 finite training observations. |
| `rolling_ridge` | Same self-excluding sector-return regression on standardised regressors with an L2 penalty `λ = 0.25 · T` (`ridge_alpha = 0.25`), betas rescaled back to return units before forming `R`. Training-window only. |
| `rolling_pca` | Two-component principal-component regression (PCR) of the product's 4H log return on the **eight leave-self-out peer log returns** (standardised), estimated inside the training window; the fitted mapping is applied to peer **log-price levels** to form `R`. Requires ≥ 60 complete training rows (late-listed `SA` is zero-filled only in the fallback branch). |

In all schemes the residual is standardised over the trailing 24 bars to `mz`; the rolling schemes
are re-fitted once per fold, never inside the OOS window.

### 5.9 Execution and return accounting

Signals are generated at bar `t` **close** and executed at bar `t+1` **open** in the raw contract
(no same-bar fills). Fill prices include discrete tick slippage per side
(`slip_pts = slippage_ticks × tick`; baseline 2 ticks/side), and commissions follow
`CONTRACT_SPECS` (ratio or fixed, plus a small add-on).

The institutional (continuous) excess return of product `p` at bar `t` is

```text
r^{ex}_{p,t} = (P^{exec}_{p,t} − P^{exec}_{p,t−1}) / P^{raw}_{p,t−1}
```

computed from gap-free smoothed prices inside the epoch and the lagged **raw** price denominator;
bar returns are compounded into daily returns. The two institutional tracks are:

* **EW** — equal weight `1/4` across `MA, M, RB, FU`;
* **VT10** — strictly causal 10% volatility targeting:

```text
r^{pre}_t   = (1/4) Σ_p [0.10 / max(σ̂^{EWMA60}_{p,d−1}, 0.08)] · r^{ex}_{p,t}
σ̂^{agg}_t  = sqrt(244 · Var_EWMA60(r^{pre}))_{t−1}      (com = 60, min_periods = 20, lagged one day)
w^{agg}_t  = clip(0.10 / max(σ̂^{agg}_{t−1}, 0.025), 0.25, 4.0)
r^{VT10}_t = w^{agg}_t · r^{pre}_t
```

with strictly prior-day 60-day EWMA volatilities; the first-fold in-sample warm-up series is used
only for days before the OOS start, so day 1 of OOS already has a lagged, looking-backward
volatility estimate.

> *Implementation note for auditors.* The manuscript's Section 3.3 states the aggregate clamp in
> the algebraically suggestive form `min(2.5, 0.10/max(σ, 0.03))`. The executable implementation —
> and therefore every reported VT10 number — is the clamp given above
> (`clip(0.10/max(σ, 0.025), 0.25, 4.0)`, from
> `src/academic_engine.py::apply_causal_vol_target`). Both conventions are reported here so a
> replication with the code can be matched exactly and the prose formula can be reconciled.

### 5.10 Retail / indivisibility simulators (Tables 9–10)

Frozen OOS signals are replayed through two discrete capital simulators for each initial capital
`W_0 ∈ {8,369; 10k; 20k; 30k; 50k; 100k; 250k; 500k; 1,000k}` RMB:

1. **Fixed one-lot mutex**: at most one contract at a time; entry requires the estimated initial
   margin to satisfy `≤ 0.78 × cash_t` (pre-trade ceiling) and the post-fill margin to satisfy
   `≤ 0.85 × cash_t` (broker ceiling), plus an optional ex-ante stop-risk budget
   `SL_RMB + friction ≤ κ · W_t` (`κ = 9.5%` baseline, scanned 6%–13% and off).
2. **Dynamic integer-lot**: target notional from continuous `VT10`/`EW` sizing, rounded down to
   `⌊W_target,p,t / (P^{open,raw}_{p,t+1} · mult_p)⌋` lots under an 85% aggregate margin cap; can
   truncate to zero lots for small accounts.

Micro-contract counterfactuals rerun the same simulation at `mult/5 = 2 t` and `mult/10 = 1 t` per
lot with proportional commissions/ticks (the revision script `run_micro_friction_task5.py`
additionally stresses non-proportional spreads, rigid fees, and non-fills).
Welfare is evaluated with CRRA certainty-equivalent return

```text
CER_γ = [ (1/T) Σ_{d=1}^{T} (1 + r_d)^{1−γ} ]^{1/(1−γ)} · 244 − 1 ,   γ ∈ {2, 5, 10}
```

The survival floor is 7,500 RMB; "margin lock-in" is a run of ≥ 10 margin-blocked signals and
"terminal unable" means the account can no longer meet the minimum one-lot initial margin.

---

## 6. Twelve-fold walk-forward design

### 6.1 Fold layout (`FOLDS_12` in `src/walk_forward_academic.py`)

Twelve non-overlapping semi-annual OOS windows spanning **1,426 trading days**
(2021-01-04 → 2026-11-23). `T_end` is the last trading day used for training in each fold.

| Fold | OOS start | OOS end (calendar) | `T_end` | Expanding IS start | Rolling-24M IS start |
|---|---|---|---|---|---|
| `2021H1` | 2021-01-01 | 2021-06-30 | 2020-12-31 | 2019-03-15 | 2019-03-15 *(nominal 2019-01-01, floored)* |
| `2021H2` | 2021-07-01 | 2021-12-31 | 2021-06-30 | 2019-03-15 | 2019-07-01 |
| `2022H1` | 2022-01-01 | 2022-06-30 | 2021-12-31 | 2019-03-15 | 2020-01-01 |
| `2022H2` | 2022-07-01 | 2022-12-31 | 2022-06-30 | 2019-03-15 | 2020-07-01 |
| `2023H1` | 2023-01-01 | 2023-06-30 | 2022-12-31 | 2019-03-15 | 2021-01-01 |
| `2023H2` | 2023-07-01 | 2023-12-31 | 2023-06-30 | 2019-03-15 | 2021-07-01 |
| `2024H1` | 2024-01-01 | 2024-06-30 | 2023-12-31 | 2019-03-15 | 2022-01-01 |
| `2024H2` | 2024-07-01 | 2024-12-31 | 2024-06-30 | 2019-03-15 | 2022-07-01 |
| `2025H1` | 2025-01-01 | 2025-06-30 | 2024-12-31 | 2019-03-15 | 2023-01-01 |
| `2025H2` | 2025-07-01 | 2025-12-31 | 2025-06-30 | 2019-03-15 | 2023-07-01 |
| `2026H1` | 2026-01-01 | 2026-06-30 | 2025-12-31 | 2019-03-15 | 2024-01-01 |
| `2026H2` | 2026-07-01 | **2026-11-23** | 2026-06-30 | 2019-03-15 | 2024-07-01 |

Two training-window modes are run for every model:

* `expanding` — IS = `[2019-03-15, T_end]` (anchored expanding window);
* `rolling24` — IS = `[max(T_end − 24 months + 1 day, 2019-03-15), T_end]` (24-month rolling window).

The realised per-fold parameter selections are recorded in
[`logs/fold_selection_log.csv`](logs/fold_selection_log.csv) (design-derived template, as the
header comment states).

### 6.2 Candidate grid and selection rule

The D3 grid `CANDIDATE_GRIDS["D3_Macro_Policy_PCA"]` contains exactly **8** pre-registered
candidates:

```text
sync_th ∈ {0.42, 0.46}  ×  z_th ∈ {1.90, 2.15}  ×  tp_yz ∈ {5.4, 6.2}
```

For each fold, each candidate is backtested on the IS window with the same execution engine and
frictions, and scored by `score_is_candidate` (`min_trades = 12` for `full`/`diff_only`, `5` for
`res_only`):

```text
if trades < min_trades:            score = −1e6 + trades
elif ann_ret ≤ 0 or PF < 1:        score = ann_ret/5 + (PF − 1)
else:                              score = 0.45·Sharpe + 0.35·min(Calmar, 5) + 0.20·(PF − 1)
```

The winning candidate (strict `>` tie-break, i.e. the first grid cell attaining the maximum) is
frozen and applied to the fold's OOS window. There is **no re-selection, re-fitting, or
hyper-parameter updating inside the OOS window**.

### 6.3 No-look-ahead statement (model selection uses training data only)

Every choice that shapes OOS output is made strictly inside the fold's training window or from
information already public at the signal date:

1. **Hyper-parameters** — selected only on `[train_start, train_end]` by the rule in §6.2.
2. **Basket weighting schemes** — rolling OLS / ridge / PCA weights are estimated only on training
   observations, then applied forward.
3. **Constant-free quantile rules** — thresholds are empirical quantiles of `|mz|` and `Sync`
   computed on the trailing 24-month in-sample window only.
4. **Volatility targeting** — uses prior-day 60-day EWMA volatilities and (for the very first OOS
   days) fold-1 in-sample warm-up observations preceding the OOS start.
5. **Macro state** — `Sync`, PC1 impulse and loadings are rolling backward-looking PCA objects;
   they enter 4H bars lagged to `d−1`.
6. **Holiday filters** — derived from the exchange calendar mechanically, with no fitted
   parameters.
7. **Execution frictions** — fixed at the 2-tick/1× fee baseline for both IS and OOS; no OOS
   friction tuning.

OOS data are used only for (i) computing the reported OOS performance and (ii) the explicitly
labeled OOS resampling/ bootstrap inference.

---

## 7. Integrity invariants a referee can re-check

These are enforced as assertions in the code and/or reported in the Phase-1/2 audit files:

1. **32 columns exactly**, in `STANDARD_CLEAN_COLS` order, for every archived series.
2. **No missing trading days** in the phase-1 audit (`missing_tds = 0` for all series).
3. **Single contract epoch per 4H bar** (`nunique(contract_epoch) == 1` per
   `(trading_date, half_id)`); 1H and 4H rollover counts identical.
4. **Causal peer alignment**: `peer.close_ts_ns ≤ target.close_ts_ns` for every aligned peer price.
5. **Causal macro alignment**: `d1_trading_date < bar.trading_date` **and**
   `d1_close_ts_ns < bar.datetime_ns` for every merged daily macro value.
6. **Rollover execution guard**: every trade closes with `entry_contract == exit_contract` and
   `entry_epoch == exit_epoch` (asserted in the engine); positions are flat before every switch.
7. **OI gate uses same-epoch OI only** (no cross-epoch open-interest changes are interpreted).
8. **No same-bar fills**: signal at bar `t` close → fill at `t+1` open (or later for the delay
   stress tests).
9. **Limit-lock discipline**: `high == low` bars block both entries and exits; gap stop orders are
   carried to the next tradable bar rather than filled on the locked bar.
10. **Read-only workspace guard**: every production script verifies the protected workspace
    snapshot before and after running (`verify_workspace_snapshot`).
11. **JSON/CSV manifests**: each empirical task writes a manifest (`phase2_full_results.json`,
    `phase25_manifest.json`, `noarb_task1_manifest.json`, `t2_manifest.json`, …) recording seeding,
    row counts, and auditor status.
