# Changelog

This changelog is maintained automatically by [commitizen](https://commitizen-tools.github.io/commitizen/) on version bumps.
Entries above `v0.1.0` are generated from [Conventional Commits](https://www.conventionalcommits.org).

## v0.2.1 (2026-10-20)

### Fix

- keep scale_df minmax working with duplicate column names
- **plot**: accept pandas Series in make_linspace

## v0.2.0 (2026-10-20)

### Feat

- add a pydantic-validated, git-traced experiment scaffold
- validate public API arguments with pydantic validate_call
- load SE_API_URL through pydantic-settings
- validate SolarEdge input data with pydantic on load

## v0.1.2 (2026-10-20)

### Fix

- test research-bib checker in tests/ and run it via uv

## v0.1.1 (2026-10-20)

### Fix

- explain a missing SE_API_URL instead of raising KeyError
- point get_yield FutureWarning at the user's call site
- correct type annotations so ty passes
- add timeout to SolarEdge API requests
- make matplotlib decision-boundary plot run on matplotlib 3.10
- use positional iloc in report_anomaly for pandas 3
- read SolarEdge API URL from SE_API_URL instead of hard-coding it
- support pandas 3 and current scipy

### Refactor

- move anomaly_panels smoke script out of tests/
- move package to src layout
- move timing benchmark to scripts/

## v0.1.0 (2024-02-22)

Baseline release, tagged retroactively on the last commit before the project adopted
Conventional Commits. History up to this tag used free-form messages (`UPDATE:`, `MINOR:`,
`REFACTOR:`, or plain sentences), which commitizen cannot parse, so it is summarised by hand.

### Feat

- Fleet-calibrated contamination tuning: global detector on pooled module data, per-module
  contamination estimate from the pooled score spread, local per-module detectors (2022-07)
- Previous time samples as features and an anomaly report printout (2022-08)
- SolarEdge module-level daily yield case study in `data/se_daily.json`

### Refactor

- Restructured package, plotting performance and documentation (2022-08)
- Moved source data to `data/`, linted, froze requirements (2023-10)

### Docs

- README introduction of the framework (2024-02)
