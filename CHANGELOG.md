# Changelog

This changelog is maintained automatically by [commitizen](https://commitizen-tools.github.io/commitizen/) on version bumps.
Entries above `v0.1.0` are generated from [Conventional Commits](https://www.conventionalcommits.org).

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
