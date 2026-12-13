# Anonymous Replication Package (v8)

This package accompanies a Journal of Futures Markets manuscript on conditional
convergence, joint panel multiplicity, incremental horse-race audits, basket
construction, and contract indivisibility in Chinese commodity futures. It
contains de-identified scripts, documentation, derived intermediate summaries,
post-selection P0 validity-audit code and outputs, and a fully synthetic sample
panel.

## Privacy and data boundary

- No licensed or commercial quote-level observations are included.
- The 18 parquet files in `sample_data/` are deterministic synthetic data from
  `scripts/make_sample_data.py`; they contain no real market information.
- No large caches, author identifiers, school names, personal email addresses,
  local absolute paths, credentials, or environment files are included.
- Synthetic smoke-test estimates are not the manuscript's empirical estimates.

## Required verification

From the root of this staged package (or a clean temporary copy), run:

```bash
python -B scripts/make_sample_data.py --verify-only
python -B verify_pipeline.py
python -B paper_research/outputs/v8_p0_checks/v8_p0_validate.py
```

All three commands must exit with status 0. The first validates 18 synthetic
files. The second checks schema/causality, features, a toy panel, rollover
metadata, a small circular-block threshold-bootstrap smoke test, and one
bar-simulator path. The third verifies all formal P0 joint multiplicity and
incremental horse-race JSON/Markdown deliverables (`B=2,000`, 4 families x 4
bootstraps, 48 model x horizon fits, full-panel trigger overlap, and deviation
decompositions). No network connection, commercial feed, credential, or LaTeX
engine is required.

## Audit partition

The frozen model-selection ledger has 217 configurations (99 baseline and 118
extended). LSO reconstruction, chain-membership checks, rolling-Sync regressions,
the upgraded placebo, analytical power/MDE, the LSO account consistency check,
and the post-selection P0 joint multiplicity (`v8_p0_joint_mht.py`) and
incremental horse-race (`v8_p0_horse_race.py`) audits are post-selection validity
audits, not additional strategy-selection trials. Close-today, margin, and
risk-aversion scenarios are downstream counterfactuals on the frozen Legacy
signal stream. `MANIFEST.md` maps all 25 manuscript displays to scripts and
summaries.
