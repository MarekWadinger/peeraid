# PeerAID

**Peer alarms for wind and PV fleets at the operator's alarm budget.** Fault detection for fleets of wind turbines and
photovoltaic strings: each unit's daily energy is compared with its peers', and an outage alarm runs apart from a
lasting-loss alert, so that an active alert cannot hide a new outage.

[![CI](https://github.com/MarekWadinger/peeraid/actions/workflows/ci.yml/badge.svg)](https://github.com/MarekWadinger/peeraid/actions/workflows/ci.yml)

Code, run records and manuscript for *Loss-Tolerant Peer Alarms for Fault Detection in Wind and Photovoltaic Fleets at
the Operator's Alarm Budget* (Marek Wadinger, Slovak University of Technology in Bratislava; manuscript in
[`paper/journal/main.tex`](paper/journal/main.tex)).

The repository compares PeerAID with published fleet peer monitors at an equal false-alarm rate on recorded fault stops
of three public wind farms (Hill of Towie, Kelmarsh, Penmanshiel) and on PV fleets from PVDAQ with injected faults, and
tests whether a threshold set in advance holds the operator's alarm budget, including on a withheld farm-year.

## The method

Each valid day the **peer deficit** d = E/m − 1 compares a unit's energy E with the median m of its peer group (a
string, or one wind farm); days of low fleet energy are skipped. A per-unit baseline (median of the unit's own d over 90
valid days) is subtracted. Two separate unit alarms run on it:

- an **outage alarm** without on-delay (one valid day below −50 %, rolling baseline), and
- a **lasting-loss alert** (7-day median below −5 %, closes at −2.5 %, baseline frozen while the unit is in alarm).

Beside them: a monthly slow-loss report, fleet-wide event folding and an instrument diagnostic alarm for missing data.
All thresholds are ours. Code: [`simple_rule.py`](src/anomalydetection/simple_rule.py),
[`alarm_types.py`](src/anomalydetection/alarm_types.py), [`peer.py`](src/anomalydetection/peer.py); the paper's settings are `unit_alarm_episodes(..., outage_baseline="rolling",
persistent_baseline="frozen")`; the published competitors are in [`competitors.py`](src/anomalydetection/competitors.py).

## Reproduce

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and, for the PDF, a TeX distribution with `latexmk`.

```bash
git clone https://github.com/MarekWadinger/peeraid.git
cd peeraid
make install   # uv sync --all-groups + pre-commit hooks
make journal   # tables, figures and paper/journal/main.pdf from the stored runs
```

- `results/<experiment>/<run>/`: every run's config, result and the git commit it ran on.
  [`research/results/FINAL_EXPERIMENT.md`](research/results/FINAL_EXPERIMENT.md) maps the paper's tables, figures and
  numbers to their runs, and [`results/COMMIT_MAP.tsv`](results/COMMIT_MAP.tsv) maps each run's commit to the commit in
  this repository with the same code. Absolute local paths in code, analysis plans and run records were made relative to the repository root; that is the
  only change from the files as they were.
- `experiments/<name>.py` + `<name>.toml`: the experiments (`make experiment EXP=<name>` re-runs one);
  `*_prestatement.md` and `*_preregistration.md` are the analysis plans, each committed before its run.
- Public data sets are fetched by `scripts/fetch_*.py` into `data/external/`. `make data` downloads the Hill of
  Towie years 2016 to 2024 that two figures are drawn from (about 0.6 GB and 10 minutes per year); without them
  `make journal` keeps the committed figures.
- The CARE check ([`experiments/care_repro.py`](experiments/care_repro.py)) runs the benchmark's own code in a separate environment: clone
  [EnergyFaultDetector](https://github.com/AEFDI/EnergyFaultDetector) at commit `43ee4a2`, then
  `uv venv .venv-efd --python 3.12` and
  `SETUPTOOLS_SCM_PRETEND_VERSION=0.0+43ee4a2 uv pip install --python .venv-efd ./EnergyFaultDetector`.
- The safeband competitor is read from a checkout next to this repository (`../adaptive-interpretable-ad`); its test
  is skipped without it.
- [`data/se_daily.json`](data/se_daily.json) (daily yields of 156 SolarEdge modules) is test and smoke-run data; the paper does not use it.

## History

The history is condensed. Up to `v0.2.1` it is the package's original development; working notes and internal project
guides were left out, and the code is unchanged. After `v0.2.1`, each commit stands for a commit of the development
history at which runs kept in [`results/`](results/) were recorded, with the exact code those runs used and the original date; the
work in between is squashed into it. A few tooling commits and the release commit record no runs. Runs are kept when
the analyses behind the paper's numbers cite them, so [`results/`](results/) also holds runs of earlier designs, of the 2021
per-unit contamination method (tag `method-2021`) and of an earlier SolarEdge case study, which served as comparisons
during development and are not reported in the paper. Exploratory experiments outside that trace are not part of this
repository, and a few earlier summary files (`results/jam_summary/heldout_*`, [`results/care_native/`](results/care_native/), [`results/review/J_care.csv`](results/review/J_care.csv),
[`results/v6/care.csv`](results/v6/care.csv), `results/bench/*ali*`) cite runs that are not included. The paper uses none of them. Two analysis plans were written inside working notes
that are not public; their text is in [`round4_prestatement.md`](experiments/round4_prestatement.md) and
[`round5_prestatement.md`](experiments/round5_prestatement.md), placed in the commits where it was first committed.

## Development

```bash
make help       # list all targets
make validate   # lint + typecheck + test + security
make test-cov   # tests with coverage report
make pre-commit # run every hook on all files
```

Public functions validate their arguments with pydantic (`@validated`), so a bad call fails fast with a
`ValidationError` naming the argument. Commits follow [Conventional Commits](https://www.conventionalcommits.org)
(enforced by a commitizen hook). On every push to `main`, the bump workflow versions the package and updates
[CHANGELOG.md](CHANGELOG.md).

## License

Code under MIT ([LICENSE](LICENSE)); the data in [`data/`](data/) and the run records under CC0 1.0
([DATA_LICENSE.md](DATA_LICENSE.md)).
