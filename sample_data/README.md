# `sample_data/` — fully synthetic smoke-test dataset

> ## ⚠️ READ THIS FIRST
>
> **Every number in `sample_data/` is artificial.** The files are a schema-perfect
> *synthetic replica* of the study's licensed 9-product Chinese commodity-futures
> dataset. They are produced by [`scripts/make_sample_data.py`](../scripts/make_sample_data.py)
> from a **fixed RNG seed (`SEED = 20261212`)** and contain **no real market data**:
> no price, volume, open-interest, contract or macro series was copied from,
> resampled from, or calibrated to any licensed vendor data or to any file in the
> private research workspace. They exist **only** so that reviewers can run the
> pipeline end-to-end without purchasing data.
>
> **Do not interpret any statistic computed on these files as market evidence.**
> They are not a bootstrap, surrogate, perturbation or anonymisation of the real
> data; they are a simulated stand-in. Results produced on `sample_data/` are
> smoke-test results and must never be reported as empirical findings.

---

## 1. Files

Nine products × two timeframes = 18 parquet files, named exactly like the study's
canonical per-product files:

| product | name | role | 4H file | 1D file |
|---|---|---|---|---|
| MA | Methanol (CZCE) | **tradable** | `MA_4h.parquet` | `MA_1d.parquet` |
| M | Soybean Meal (DCE) | **tradable** | `M_4h.parquet` | `M_1d.parquet` |
| RB | Rebar (SHFE) | **tradable** | `RB_4h.parquet` | `RB_1d.parquet` |
| FU | Fuel Oil (SHFE) | **tradable** | `FU_4h.parquet` | `FU_1d.parquet` |
| EG | Ethylene Glycol (DCE) | information-only | `EG_4h.parquet` | `EG_1d.parquet` |
| FG | Flat Glass (CZCE) | information-only | `FG_4h.parquet` | `FG_1d.parquet` |
| SA | Soda Ash (CZCE) | information-only | `SA_4h.parquet` | `SA_1d.parquet` |
| SC | Crude Oil (INE) | information-only | `SC_4h.parquet` | `SC_1d.parquet` |
| JM | Coking Coal (DCE) | information-only | `JM_4h.parquet` | `JM_1d.parquet` |

Common sample span: **2018-12-10 → 2026-11-23** (1,930 trading days).
4H bars: 3,807 per product = 2 half-day bars × 1,930 days − 53 one-bar days
(the first delivered day and the first day after each long statutory holiday,
where the pre-holiday night session is cancelled).
Total size: **9.6 MB** (zstd-15 compressed parquet, well under the 10 MB budget).

| file | shape | date range | size |
|---|---|---|---|
| `{MA,M,RB,FU}_4h.parquet` | (3807, 76) | 2018-12-10 → 2026-11-23 | 0.76–0.78 MB |
| `{EG,FG,SA,SC,JM}_4h.parquet` | (3807, 55) | 2018-12-10 → 2026-11-23 | 0.54–0.62 MB |
| `{MA,M,RB,FU}_1d.parquet` | (1930, 74) | 2018-12-10 → 2026-11-23 | 0.48–0.49 MB |
| `{EG,FG,SA,SC,JM}_1d.parquet` | (1930, 53) | 2018-12-10 → 2026-11-23 | 0.30–0.34 MB |

---

## 2. Schema

### 2.1 Canonical 32-column dual-track schema (all files, exact order)

Identical to the real `paper_research/data_ext/*_1d.parquet` schema, column for
column and dtype for dtype:

```
datetime            str        "YYYY-MM-DD HH:MM:SS" Beijing wall clock
datetime_ns         int64      Beijing wall clock as int64 ns since UTC epoch
close_datetime      str        physical bar-close wall-clock time
close_ts_ns         int64      physical bar-close as int64 ns
trading_date        str        "YYYY-MM-DD" causal trading date
symbol              str        e.g. "KQ.m@CZCE.MA"
underlying_symbol   str        label of the contract quoted on this bar, e.g. "CZCE.MA905"
data_source         str        "tqsdk_main_serial" (1D) / "tqsdk_single_stitched" (4H)
causal_contract     str        contract known to the state machine at this bar
resolved_contract   str        contract resolved for this contract_epoch
contract_epoch      int64      0-based epoch index, incremented by the causal rollover
open, high, low, close          float64  RAW contract prices (tick rounded)
volume                          int64
open_oi, close_oi               int64
is_rollover         bool
roll_detect_reason  str        "init" / "same_contract" / "underlying_symbol_switch"
rollover_gap        float64    open_t - close_{t-1} on rollover bars, else 0
is_external_gap     bool       non-rollover bar with |open/prev_close - 1| >= 2%
roll_factor         float64    cumulative multiplicative back-adjustment (starts at 1.0)
cum_rollover_gap    float64    cumulative additive rollout gap (starts at 0.0)
adj_open/high/low/close        float64  raw × roll_factor  (signal track)
smooth_open/high/low/close     float64  raw − cum_rollover_gap (alternative signal track)
```

Notes:
* the dual track is **causally anchored at the first delivered bar**
  (`roll_factor = 1`, `cum_rollover_gap = 0`, `contract_epoch = 0`,
  `roll_detect_reason = "init"`), exactly like a standalone clean parquet.
* `datetime_ns` is strictly increasing and `int64`.
* 1D `datetime` is `00:00:00` and `close_datetime` is `15:00:00` (same convention
  as the real files); 4H bars carry the physical session timestamps
  (night bar `datetime = <prev calendar day> 21:00:00`, `close_datetime = 23:00:00`;
  day bar `09:00:00 → 15:00:00`).

### 2.2 4H extras

| column | dtype | meaning |
|---|---|---|
| `half_id` | int64 | **0 = night session**, **1 = day session** |
| `hm` | str | bar-start clock, `"21:00"` (night) or `"09:00"` (day) |

### 2.3 Derived block (tested against the real feature builders)

The files are *already feature-materialised* so that
`paper_research/src/strategies_academic.py::build_features_for_timeframe_v2`
and `paper_research/src/academic_engine.py` run on them without recomputation.

**All 18 files** append, in this order:

```
yz_vol, yz_adj, yz_raw, yz_rmb            Yang–Zhang 14-bar volatility (on adj_*), RMB = raw × mult
atr14_raw, atr14_rmb                      Wilder ATR(14) mapped to raw price / RMB
rel_vol, clv                              session-volume ratio (20-bar, shifted) and close-location value
will_roll_next                            is_rollover.shift(-1), False on last bar
obj_pre_holiday_block                     objective pre-long-holiday block (last 3 td before a >=5-day closure)
obj_force_holiday_exit                    objective forced pre-holiday exit mask
legacy_pre_holiday_block                  legacy hard-coded pre-holiday mask (ablation control)
legacy_force_holiday_exit                 legacy hard-coded force-exit mask (ablation control)
peer_{MA,EG,M,RB,FU,FG,SA}_adj_close      causally aligned peer adj_close (same bar / same day)
h1_allow_long                             causal 1H-regime long-permission flag (computed on the file's own bars)
```

**Tradable products only** (`MA, M, RB, FU`) additionally carry the D-1 macro
block, inserted before the peer columns, mirroring
`academic_engine.build_9prod_daily_macro_v2` / `align_daily_macro_to_intraday`:

```
{P}_d1_adj_close, {P}_d1_z1, {P}_d1_s5, {P}_d1_s10, {P}_d1_vol20,
{P}_d1_ewma60_vol, {P}_d1_hv20, {P}_d1_hv_ratio,
{P}_d1_bull_ma5, {P}_d1_bull_ma20, {P}_d1_bear_ma20, {P}_d1_bear_strong,
{P}_d1_ret12m, {P}_d1_ret3m, {P}_d1_oi_chg5,
macro_sync_ratio, macro_pc1_imp5, macro_pc1_imp10,
SC_d1_adj_close, JM_d1_adj_close,
{P}_pc1_load
```

All D-1 columns are aligned with the same strict rule as the real pipeline
(`d1_trading_date < bar.trading_date`, `d1_close_ts_ns < bar.datetime_ns`); the
macro panel itself is warmed up on unshipped synthetic history from 2017-06-01,
so no delivered column contains a NaN.

Information-only products do **not** carry the macro block: no model component
indexes `{EG,FG,SA,SC,JM}_d1_*` (they enter the models only as peers, which are
materialised as `peer_*_adj_close`), and the 10 MB budget is binding.
`SC_d1_adj_close` / `JM_d1_adj_close` are present in every *tradable* file, as
required by the feature builder.

**Derived float dtype = `float32`.** The canonical 32 columns keep their exact
real dtypes (`float64`/`int64`/`bool`/`str`); only the appended derived float
columns are stored as `float32` so the whole 9 × 2 sample fits in the 10 MB
budget. Every consumer in the pipeline immediately coerces them with
`.to_numpy(dtype=np.float64)`, so downstream numerics are unaffected. Boolean
flags are stored as `bool` (bit-packed), not float.

No column anywhere in `sample_data/` contains NaN or ±Inf.

---

## 3. How the data were simulated

1. **Calendar** — weekdays between 2018-12-10 and 2026-11-23 minus a rough
   Chinese statutory-holiday set (see `HOLIDAY_RANGES` in the generator);
   1,930 trading days. An unshipped warm-up period from 2017-06-01 provides
   history for 244-day / 60-day rolling features.
2. **Factor structure** — a market factor, six sector factors
   (chem / agri / ferrous / ferrous-const / energy / energy-global) and
   product-specific idiosyncratic returns; product betas, a slowly varying
   systemic-comovement regime and a slowly varying idiosyncratic-volatility
   regime make the rolling PCA eigenvalue concentration (`macro_sync_ratio`)
   behave like the real panel (mean ≈ 0.41, range ≈ 0.24–0.60 versus
   0.40 / 0.25–0.54 in the real 4H panel).
3. **Price paths** — geometric random walk with weak mean reversion, tick-rounded
   OHLC with intraday wicks, session-open gap jumps, volume with session
   seasonality, and open-interest random walks that jump at contract rolls.
4. **Timeframe construction** — 4H bars are simulated directly on the session
   grid (night 21:00–23:00, day 09:00–15:00; the night bar belongs to the next
   *trading date*). 1D bars are the exact aggregation of the 4H path, so the two
   timeframes are mutually consistent (same OHLC/volume/roll schedule).
5. **Contract rolls** — each exchange's delivery-month cycle
   (CZCE/DCE: Jan-May-Sep; SHFE: Jan-May-Oct; INE: monthly) with a causal
   `lead_days` rule; a random contango/backwardation gap is applied on the roll
   bar. The 32-column rollover state machine is a verbatim port of
   `paper_research/src/causal_data_pipeline.py::detect_rollovers_causal_state_machine`.
6. **Price levels** — the delivered sample is rescaled so the **median** 4H close
   equals the documented study level: MA 2400, M 3200, RB 3600, FU 2800,
   EG 4500, FG 1800, SA 1900, SC 550, JM 1400. Realised ranges wander around
   these anchors like commodity prices do (e.g. MA 1417–3187, RB 2400–5844).
7. **Derived features** — Yang–Zhang volatility, Wilder ATR, session volume
   ratio, CLV, objective/legacy holiday masks, 60-day rolling PCA macro panel and
   causal peer alignment are all recomputed from the synthetic prices with the
   same formulas as `academic_engine.py`.

### Reproducibility

```bash
cd replication_package
python scripts/make_sample_data.py                  # regenerate all 18 files
python scripts/make_sample_data.py --verify-only    # validate existing files
```

* Seed: **20261212** (module constant `SEED`).
* Runtime: ≈ 6 s on a laptop; regeneration is **bit-identical** (parquet file
  hashes are stable across runs on the same pandas/pyarrow versions).
* Requirements: `numpy`, `pandas>=3.0`, `pyarrow` (no network, no credentials).

Regenerating overwrites the 18 parquet files in place; `--verify-only` performs
the full acceptance battery (schema/order, dtypes, zero NaN, strictly increasing
`datetime_ns`, OHLC sanity, 4H session/one-bar-day sanity, file set, total size).

---

## 4. Validation performed (generator self-checks + external checks)

* **Canonical schema** — for the four `paper_research/data_ext` products the first
  32 columns are *identical in name, order and dtype* to the real files. The five
  `data_low_margin/clean` products were stored on disk with a 28-column subset
  (no `causal_contract`/`resolved_contract`/`contract_epoch`/`roll_detect_reason`);
  the sample files use the full canonical 32-column schema expected by the
  pipeline for **all** products.
* **Real feature-builder acceptance (the decisive test)** — loading the sample
  universe and running the unmodified `paper_research` code:
  * `build_features_for_timeframe_v2(u4h, "4H")` → OK for all four tradable assets;
  * `build_features_for_timeframe_v2(u1d, "1D")` → OK;
  * `build_all_academic_features({"4H": u4h, "1H": u1d})` → OK;
  * `build_4h_panel_dataset(...)` → (15,136, 22) panel; `build_1d_panel_dataset(...)`
    → (7,648, 25) panel (real caches: 14,872 × 22 and 7,648 × 25).
  No KeyError, no NaN/Inf in the materialised parquet columns (the residual NaNs
  visible inside the *feature dictionaries* are the builders' own rolling-window
  warm-ups, exactly as on the real data — the panel builders drop them).
* **Package-level smoke test** — `python verify_pipeline.py` (from
  `replication_package/`) passes all five stages on these files: schema, causality,
  feature construction (1,105 divergence triggers), entity-FE panel regression and
  report writing.
* **Internal consistency** — 1D OHLCV is the exact aggregation of 4H; roll dates
  agree 1:1 between the two timeframes; adjusted/smoothed returns are continuous
  across rollovers; `datetime_ns` strictly increasing; `high >= low`,
  `high >= max(open, close)`, `low <= min(open, close)`; all prices positive.

---

## 5. Known approximations / deviations from the licensed data

These are deliberate, documented shortcuts; none affects schema compatibility:

1. **Roll-detection reason codes.** The state machine is the real one, but only
   `init` / `same_contract` / `underlying_symbol_switch` occur. The real MA/EG
   series additionally exhibit label-lag paths
   (`oi_surge_phys_roll_lagged_symbol`, `awaiting_label_catchup`,
   `suppressed_delayed_symbol_catchup`); those are not simulated.
2. **Session grid.** All products share one 4H grid with a 21:00–23:00 night
   session (close at 23:00). The real SC night session runs to 02:30 and some
   historical night sessions ended at 23:30; the sample uses the common grid for
   simplicity. One-bar days only occur after holiday gaps (53 days per product).
3. **No late listings.** All nine products span the full 2018-12-10 → 2026-11-23
   window. In reality EG was listed 2018-12-10, SC 2018-03-27 and SA 2019-12-06;
   product-specific start dates are not modelled.
4. **Rough holiday calendar.** The closure set is hand-approximated (no official
   exchange calendar file is bundled). It is close enough for the objective
   holiday-mask logic but is not authoritative.
5. **Derived block is a compatibility subset.** It contains exactly the columns
   the published feature builders index, not the full ~200-column enriched frame
   `load_academic_universe` produces in memory. Omitted helper columns
   (`atr14_adj`, `atr14_pct`, `sess_vol_ma20`, `obj_is_last_pre_holiday_bar`,
   `d1_trading_date`, `d1_datetime_ns`, `d1_close_ts_ns`,
   `macro_pca_n_active`, the other products' `*_d1_*` blocks) are recomputable
   from the shipped columns or are internal to the macro builder. The macro
   block is materialised only for the four tradable products (see §2.3).
6. **Derived floats are `float32`** (see §2.3) to respect the size budget.
   The canonical 32 columns are dtype-exact.
7. **`macro_*` values are simulated**, not external. `data_source` is a plausible
   tqsdk label, not a real provenance record.
8. **No fundamental / warehouse-receipt / term-structure inputs.** The paper's
   auxiliary alternative-data files are not represented; only the 4H/1D bar
   universe is shipped.
