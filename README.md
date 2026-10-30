# Anomaly Detection for PV Systems with Contamination Self-Tuning

[![CI](https://github.com/MarekWadinger/pv-contamination-tuning-ad/actions/workflows/ci.yml/badge.svg)](https://github.com/MarekWadinger/pv-contamination-tuning-ad/actions/workflows/ci.yml)

Our framework provides robust anomaly detection capabilities tailored for photovoltaic (PV) systems, addressing both abrupt and gradual changes while dynamically adjusting for contamination.

An accurate estimation of contamination rates is crucial for effective anomaly detection, yet often challenging to obtain. To overcome this challenge, our framework adopts a two-tiered approach:

1. Global Modeling: We first establish a global model of the PV system's behavior, enabling the assessment of individual panel deviations from this overarching pattern.
2. Local Estimation: Next, we delve into the specific behavior of individual PV panels, incorporating estimated contamination levels. This approach enhances detection accuracy while mitigating biases.

Our framework is versatile, suitable for various scenarios where uniform signal behavior and consistent measurement are expected.

The paper's current method (separate outage and lasting-loss alarms on the peer deficit) lives in
`src/anomalydetection/simple_rule.py` and `src/anomalydetection/alarm_types.py`; the library described below is the 2021 method.

Having an issue? Report an [Issue](https://github.com/MarekWadinger/pv-contamination-tuning-ad/issues) or feel free to contribute.

## 🛠 Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MarekWadinger/pv-contamination-tuning-ad.git
cd pv-contamination-tuning-ad
make install   # uv sync --all-groups + pre-commit hooks
```

The case-study data (156 SolarEdge modules, daily yields, 2021-06-17 to 2022-02-16) ships in `data/se_daily.json`
and is the only copy: the SolarEdge data API it came from is dead, so
`uv run python -m anomalydetection.se_api_download` (with `SE_API_URL` from `.env.example`) documents provenance only.

Reproduce the paper: `make journal` (tables, figures and `paper/journal/main.pdf` from the stored result runs).

## Usage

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

## Output processing

### List significantly anomalous modules

Optional parameters:

- `min_anomalies: int = 10`: minimum number of outliers in column to be displayed.

```python
from anomalydetection.anomaly_detection import list_most_anomalous

most_anomalous = list_most_anomalous(df_outliers, min_anomalies=10)
```

### Plot time-series and SMA of significantly anomalous modules

Optional parameters:

- `window: int = 7`: length of moving window.
- `min_anomalies: int = 10`: minimum number of outliers in column to be displayed.
- `scale: str | None = None`: scaling option (`"min"`, `"max"`, `"minmax"`, `"minmin"`, `"maxmax"`).

```python
from anomalydetection.anomaly_detection import plot_anomaly

plot_anomaly(df_outliers, df_scores, window=7, min_anomalies=10)
```

### Report printout

```python
from anomalydetection.anomaly_detection import report_anomaly

report_anomaly(df_outliers)
```

## Keep the model ensemble

```python
from anomalydetection.core.model import load_model, save_model

save_model(clf_models, "clf_models.joblib")
clf_models = load_model("clf_models.joblib")
```

## Tidy detection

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
make worktree NAME=feat/x  # new branch from origin/main in its own worktree (one per parallel session)
make experiment EXP=smoke  # run experiments/smoke.py with smoke.toml into results/smoke/<run_id>/
```

Public functions validate their arguments with pydantic (`@validated`), so a bad call fails fast with a
`ValidationError` naming the argument. Experiments live in `experiments/<name>.py` (`Config`, `Result`,
`run`) with parameters in `<name>.toml`; every run records its config, git commit and package versions.

Commits follow [Conventional Commits](https://www.conventionalcommits.org) (enforced by a commitizen hook).
On every push to `main`, the bump workflow versions the package and updates [CHANGELOG.md](CHANGELOG.md).

## 📄 License

MIT. See [LICENSE](LICENSE).
