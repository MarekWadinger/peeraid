# CLAUDE.md

Research code for **PeerAID, peer alarms for wind and PV fleets at the operator's alarm budget**: which fleet peer
monitor finds the most fault stops within the alarms per unit and year an operator can check (monitors compared at an
equal false-alarm rate on recorded wind turbine stops), and whether a threshold set in advance holds that budget.
Manuscript: [`paper/journal/main.tex`](paper/journal/main.tex) (Control Engineering Practice, Elsevier; elsarticle two-column, at most 20 pages,
no supplement).

## The method

N homogeneous units (PV strings, inverters or modules; wind turbines) in peer groups (a string; one group per wind
farm). Each valid day the **peer deficit** d = E/m − 1 (unit energy over the same-day peer-group median; days of low
fleet energy are skipped), x = d − b with a per-unit baseline b (median of the unit's own d over 90 valid days). An
**outage alarm** without on-delay (x < −0.5 on one valid day; rolling 90-day baseline) and, apart from it, a
**lasting-loss alert** (7-day median of x < −0.05, deadband close at −0.025; baseline frozen while the unit is in alarm; the code
says "persistent" or "lasting-loss alarm"). Beside them: a monthly slow-loss report (−3 %), fleet-wide event folding
(≥ 30 % of a group on one day → one event) and an instrument diagnostic alarm (≥ 2 missing days while ≥ 50 % of peers
report). All thresholds are ours.

Code: [`simple_rule.py`](src/anomalydetection/simple_rule.py) (peer deficit, protected baseline), [`alarm_types.py`](src/anomalydetection/alarm_types.py) (`unit_alarm_episodes`,
`slow_loss_reports`, `fleet_wide_events`, `data_alarms`), [`peer.py`](src/anomalydetection/peer.py) (peer residuals and groups), [`competitors.py`](src/anomalydetection/competitors.py)
(published competitors), [`episodes.py`](src/anomalydetection/episodes.py) (episodes and ticket metrics). Results index, protocol (equal false-alarm rate)
and disclosures: [`research/results/FINAL_EXPERIMENT.md`](research/results/FINAL_EXPERIMENT.md).

## Layout and commands

- [`src/anomalydetection/`](src/anomalydetection/): library code (uv + ruff + ty). `make help` lists targets; `make validate` before pushing.
- `experiments/<name>.py` + `<name>.toml`: experiments; `make experiment EXP=<name>` writes
  `results/<name>/<run_id>/` (config, meta with the git commit, result).
- [`results/`](results/): recorded runs and summary tables. [`results/COMMIT_MAP.tsv`](results/COMMIT_MAP.tsv) maps the commit in a run's `results/<experiment>/<run_id>/meta.json` to
  the commit in this repository with the same code.
- [`scripts/`](scripts/): data fetchers (public sets go to `data/external/`), bibliography checks and the paper figure scripts.
- [`data/se_daily.json`](data/se_daily.json): SolarEdge module daily yields, test and smoke-run data (CC0, see [`DATA_LICENSE.md`](DATA_LICENSE.md)).
- [`paper/journal/main.tex`](paper/journal/main.tex): the manuscript. `make journal` rebuilds tables ([`paper/tables.py`](paper/tables.py)), figures and the PDF
  from the stored runs.
- [`research/`](research/): bibliography ([`bib/`](research/bib/), merged into [`references.bib`](research/references.bib)), the results index and the AI-use policy.
- `experiments/*_prestatement.md`, `*_preregistration.md`: analysis plans, each committed before its run.

## Code conventions

- **pydantic everywhere.** Every public function carries `@validated` from `anomalydetection._validation`, with
  constrained annotations (`Fraction`, `PositiveInt`, `ScaleOption`, `ExistingFile`, …);
  [`tests/test_validation_contract.py`](tests/test_validation_contract.py) fails otherwise. Data, settings and experiment configs/results are pydantic
  models with `extra="forbid"`.
- **No absolute paths** in code or configs ([`tests/test_no_local_paths.py`](tests/test_no_local_paths.py)): data via `data/external`, sibling
  repositories via `settings.Paths`, extra interpreters in `.venv-*/`.
- Commit path-limited (`git commit -- <paths>`); Conventional Commits.

## AI use (Elsevier policy; details in [`research/AI_USE.md`](research/AI_USE.md))

- Human authors only; they are accountable for all content.
- AI may help organise and draft text; the author reviews and substantially reworks it, and the manuscript discloses
  the use in its declaration section.
- Every reported number comes from a script and config in this repository.
- Figures are drawn from data by scripts; no generative-AI images.
- Do not send operator maintenance data to AI tools unless the data owner's agreement allows it.
- Never upload a manuscript under review (someone else's) to an AI tool.

## Research rules

- Every citation is verified (DOI via Crossref/doi.org, or arXiv/OpenReview); standards without a DOI go in
  [`bib/00_standards.bib`](research/bib/00_standards.bib) once their title and edition are seen in a primary source.
- One entry per paper across `bib/0*.bib`; [`scripts/check_research_bib.py`](scripts/check_research_bib.py) (pre-commit) enforces it and regenerates
  [`references.bib`](research/references.bib).
