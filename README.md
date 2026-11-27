# Fleet peer monitoring at the operator's alarm budget

[![CI](https://github.com/MarekWadinger/pv-contamination-tuning-ad/actions/workflows/ci.yml/badge.svg)](https://github.com/MarekWadinger/pv-contamination-tuning-ad/actions/workflows/ci.yml)

Code and manuscript for *Fleet peer monitoring at the operator's alarm budget: monitors compared at an equal
false-alarm rate on recorded wind turbine stops* (M. Wadinger, M. Kvasnica; for Control Engineering Practice).

A fleet of nominally identical units (wind turbines, PV strings, inverters or modules) is monitored on daily energy.
Each valid day, a unit's **peer deficit** is its energy over the same-day median of its peer group, minus one; days of
low fleet energy are skipped. The deficit is taken relative to a per-unit baseline (the median of the unit's own
deficit over its last 90 valid days), and two separate alarms run on it:

- an undelayed **outage alarm**: opens on one valid day more than 0.5 below the baseline (rolling baseline);
- a **lasting-loss alarm**: opens when the 7-day median is more than 0.05 below the baseline and closes at 0.025
  (protected baseline that does not learn while the unit is in alarm).

Beside them: a monthly slow-loss report, fleet-wide event folding and a data alarm. Because the two alarms are
separate, a standing lasting-loss alarm cannot hide a new outage. The paper compares this monitor with published fleet
monitors at an equal false-alarm rate per turbine-year on 293 recorded fault stops of three public wind farms, and
tests whether a threshold set in advance holds the operator's alarm budget. All thresholds are ours.

Having an issue? Report an [Issue](https://github.com/MarekWadinger/pv-contamination-tuning-ad/issues) or feel free to contribute.

## 🛠 Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MarekWadinger/pv-contamination-tuning-ad.git
cd pv-contamination-tuning-ad
make install   # uv sync --all-groups + pre-commit hooks
```

Reproduce the paper: `make journal` (tables, figures and `paper/journal/main.pdf` from the stored result runs). The
figure PDFs are committed. Two figures (`baselines_t13`, `masking`) read the raw Hill of Towie data; `make data`
downloads it (~0.6 GB and ~10 min per year, 2016-2024), and without it `make journal` keeps the committed PDFs.

The case-study data (156 SolarEdge modules, daily yields, 2021-06-17 to 2022-02-16) ships in [`data/se_daily.json`](data/se_daily.json)
and is the only copy: the SolarEdge data API it came from is dead, so
`uv run python -m anomalydetection.se_api_download` (with `SE_API_URL` from `.env.example`) documents provenance only.

## Usage: the fleet peer monitor

The monitor lives in [`src/anomalydetection/simple_rule.py`](src/anomalydetection/simple_rule.py) (peer deficit and baselines) and
[`src/anomalydetection/alarm_types.py`](src/anomalydetection/alarm_types.py) (the alarm types). Inputs are daily frames with columns `(feature, unit)`;
`feature="Values"` is the daily energy. Pass `outage_baseline="rolling", persistent_baseline="frozen"` for the
paper's final form (the code calls the lasting-loss alarm `"persistent"`).

```python
from anomalydetection.alarm_types import (
    data_alarms,
    fleet_wide_events,
    slow_loss_reports,
    unit_alarm_episodes,
)
from anomalydetection.anomaly_detection import json_to_df

df = json_to_df("data/se_daily.json")  # days x (feature, module)
history, monitor = (
    df.iloc[:60],
    df.iloc[60:],
)  # warm-up history, then the monitored days

# outage and lasting-loss alarm episodes: columns unit, open, close, type ("outage" or "persistent")
episodes = unit_alarm_episodes(
    history, monitor, outage_baseline="rolling", persistent_baseline="frozen"
)
events, folded = fleet_wide_events(
    episodes, units=list(df["Values"].columns)
)  # >= 30 % of a group on one day
reports = slow_loss_reports(history, monitor)  # monthly slow-loss report lines
missing = data_alarms(
    monitor
)  # unit missing >= 2 days while >= 50 % of its peers report
```

Peer groups default to the string (`groups="string"`, read from the unit name); pass `groups="fleet"` for one group
(a wind farm) or a dict unit → group. The competitors are in [`competitors.py`](src/anomalydetection/competitors.py) and [`peer.py`](src/anomalydetection/peer.py); episode and ticket
metrics in [`episodes.py`](src/anomalydetection/episodes.py).

## The 2021 reference method

The project began with the 2021 method (Wadinger, ŠVK 2021, see [`publications/svk_2021.pdf`](publications/svk_2021.pdf)): a global detector fitted on the pooled fleet, then a local
detector per unit with a contamination estimated from the fleet. In the paper it is only a reference row. Its usage
follows.

### 1. Preprocessing and feature engineering on input data

Optional parameters:

- `max_na_fraction: float = 0.1`: maximum fraction of NAs in column to be considered valid.
- `name_set: str | None = None`: name specific for columns of sets.
- `level_set: int = 3`: specifies what level of entities in columns to use.
- `weight_yields: float = 10`: multiplies yield values.

```python
from anomalydetection.anomaly_detection import json_to_df

df = json_to_df("data/se_daily.json")
```

Works with `pd.DataFrame` too:

```python
from anomalydetection.anomaly_detection import json_to_df
from anomalydetection.core.load import get_se_as_df

data = get_se_as_df("data/se_daily.json")
df = json_to_df(data)
```

### 2. Split the dataset into train set and test set

Optional parameters:

- `train_size: float = 0.8`: fraction of dataset to be used for training the anomaly detection model.
- `random_state_num: int = 42`: random seed used to initialize generator.
- `shuffle: bool = True`: shuffle the data before splitting.

```python
from anomalydetection.anomaly_detection import train_test_split

df_train, df_test = train_test_split(df)
```

### 3. Train ensemble of outlier classifiers for all modules with estimated outlier rate

Optional parameters:

- `classifier: str = "K Nearest Neighbors"`: name of anomaly detection algorithm.
- `outliers_rate: float = 0.0046`: proportion of training set to be considered outlier.
- `random_state_num: int = 42`: random seed used to initialize generator.
- `plot_est_heatmap: bool = False`: plots 2d contourf of estimators detection scores.

```python
from anomalydetection.anomaly_detection import train_model

clf_models = train_model(df_train)
```

### 4. Return dfs containing outlier tags and outlier scores for test set

Optional parameters:

- `negative_aware: bool = False`: whether to differentiate between positive/negative deviation of anomaly.
- `weight_yields: float = 10`: multiplies yield values. Must be the same as in `json_to_df`.

```python
from anomalydetection.anomaly_detection import evaluate_model

df_outliers, df_scores = evaluate_model(clf_models, df_test)
```

### Output processing

#### List significantly anomalous modules

Optional parameters:

- `min_anomalies: int = 10`: minimum number of outliers in column to be displayed.

```python
from anomalydetection.anomaly_detection import list_most_anomalous

most_anomalous = list_most_anomalous(df_outliers, min_anomalies=10)
```

#### Plot time-series and SMA of significantly anomalous modules

Optional parameters:

- `window: int = 7`: length of moving window.
- `min_anomalies: int = 10`: minimum number of outliers in column to be displayed.
- `scale: str | None = None`: scaling option (`"min"`, `"max"`, `"minmax"`, `"minmin"`, `"maxmax"`).

```python
from anomalydetection.anomaly_detection import plot_anomaly

plot_anomaly(df_outliers, df_scores, window=7, min_anomalies=10)
```

#### Report printout

```python
from anomalydetection.anomaly_detection import report_anomaly

report_anomaly(df_outliers)
```

### Keep the model ensemble

```python
from anomalydetection.core.model import load_model, save_model

save_model(clf_models, "clf_models.joblib")
clf_models = load_model("clf_models.joblib")
```

### Tidy detection

Too much programming? We have you covered. Any optional args from before are legit.

```python
from anomalydetection.anomaly_detection import tidy_detection

df_outliers, df_scores = tidy_detection("data/se_daily.json")
```

## 🧪 Development

```bash
make help       # list all targets
make validate   # lint + typecheck + test + security
make test-cov   # tests with coverage report
make pre-commit # run every hook on all files
make worktree NAME=feat/x  # new branch from the current HEAD (or BASE=<ref>) in its own worktree (one per parallel session)
make experiment EXP=smoke  # run experiments/smoke.py with smoke.toml into results/smoke/<run_id>/
```

Public functions validate their arguments with pydantic (`@validated`), so a bad call fails fast with a
`ValidationError` naming the argument. Experiments live in `experiments/<name>.py` (`Config`, `Result`,
`run`) with parameters in `<name>.toml`; every run records its config, git commit and package versions.

Commits follow [Conventional Commits](https://www.conventionalcommits.org) (enforced by a commitizen hook).
On every push to `main`, the bump workflow versions the package and updates [CHANGELOG.md](CHANGELOG.md).

## 📄 License

MIT. See [LICENSE](LICENSE).
