# PeerAID

**Peer alarms for wind and PV fleets that find the most faults within the alarms an operator can check.**

[![CI](https://github.com/MarekWadinger/peeraid/actions/workflows/ci.yml/badge.svg)](https://github.com/MarekWadinger/peeraid/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

![PeerAID: an outage alarm and a lasting-loss alert, each with its own baseline, find the most fault stops within the same alarm budget](docs/peeraid.png)

PeerAID compares each unit's daily energy with the median of its peers (the other turbines of a farm, or the strings
of a combiner box). It needs no weather data and no power curve. An **outage alarm** fires on the first day a unit
falls below half of its usual share, and a separate **lasting-loss alert** tracks smaller deficits, so a standing loss
never hides a new outage.

## Results

On 293 recorded fault stops of three public wind farms, with every method tuned to the same **2 alarms per
turbine-year**:

| Method | Fault stops found |
| --- | --- |
| **PeerAID** | **69 %** |
| Peer rule (Leloux et al. 2014) | 61 % |
| Prediction rule (Papatheou et al. 2015) | 44 % |
| Duration rule (Mendonca Severiano et al. 2026) | 37 % |

- PeerAID leads the peer rule at every budget from 0.5 to 3.3 false alarms per turbine-year, also with thresholds set
  a year in advance and on a withheld farm-year.
- A two-day on-delay drops PeerAID to 46 %: most fault stops last only one or two days.
- A threshold re-set each year from last year's alarm count holds the budget, but only once a counting period has
  about 38 alarms, so farm-years must be pooled.

Full results, with confidence intervals, are in the manuscript ([`paper/journal/main.tex`](paper/journal/main.tex)).

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MarekWadinger/peeraid.git
cd peeraid
make install   # uv sync --all-groups and the pre-commit hooks
```

## Quick start

```python
import numpy as np
import pandas as pd

from anomalydetection.alarm_types import unit_alarm_episodes

# Daily energy of one wind farm: rows are days, columns are turbines.
rng = np.random.default_rng(0)
days = pd.date_range("2024-01-01", periods=400)
wind = rng.gamma(2.0, 10.0, len(days))  # shared weather
energy = pd.DataFrame(
    {f"T{k:02d}": wind * rng.normal(1, 0.02, len(days)) for k in range(10)}, index=days
)
energy.loc["2025-01-10":"2025-01-11", "T03"] = 0.0  # a two-day stop

X = pd.concat({"Values": energy}, axis=1)  # the column level the library reads
history, monitor = X.loc[:"2024-12-31"], X.loc["2025-01-01":]
alarms = unit_alarm_episodes(
    history,
    monitor,
    groups="fleet",
    outage_baseline="rolling",
    persistent_baseline="frozen",
)
print(alarms)
#   unit       open      close    type
# 0  T03 2025-01-10 2025-01-12  outage
```

`groups="fleet"` makes the whole farm one peer group; `groups="string"` groups PV units by their name prefix. The
monthly slow-loss report, fleet-wide event folding and the missing-data alarm are `slow_loss_reports`,
`fleet_wide_events` and `data_alarms` in [`alarm_types.py`](src/anomalydetection/alarm_types.py). The published
competitors are in [`competitors.py`](src/anomalydetection/competitors.py).

## Reproduce the paper

```bash
make journal   # tables, figures and paper/journal/main.pdf from the stored runs (needs latexmk)
make data      # optional: raw Hill of Towie years for two figures (about 0.6 GB, 10 min per year)
make experiment EXP=<name>   # re-run one experiment
```

Every number in the paper traces to a stored run: [`FINAL_EXPERIMENT.md`](research/results/FINAL_EXPERIMENT.md) maps
each table, figure and number to its run in `results/<experiment>/<run>/`, which holds the run's config, result and
code commit. The analysis plans (`experiments/*_prestatement.md`) were committed before their runs.

| Path | Contents |
| --- | --- |
| [`src/anomalydetection/`](src/anomalydetection/) | The library: PeerAID, the competitors, metrics |
| [`experiments/`](experiments/) | Experiments and their analysis plans |
| [`results/`](results/) | Stored runs |
| [`scripts/`](scripts/) | Data fetchers and figure scripts |
| [`paper/`](paper/) | Manuscript, tables and figures |

Data: Hill of Towie, Penmanshiel and Kelmarsh wind farms and PVDAQ PV systems, all public, fetched by
`scripts/fetch_*.py` into `data/external/`.

## Development

```bash
make validate   # lint, type check, tests and security audit
make help       # all targets
```

Commits follow [Conventional Commits](https://www.conventionalcommits.org); a workflow versions each push to `main`
and updates the [changelog](CHANGELOG.md).

## Citation

If you use PeerAID, please cite the repository ([`CITATION.cff`](CITATION.cff)); the paper reference will follow on
publication.

## License

Code under the [MIT licence](LICENSE); data in [`data/`](data/) and the run records under CC0 1.0
([DATA_LICENSE.md](DATA_LICENSE.md)).
