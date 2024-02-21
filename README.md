# Anomaly Detection for Photovoltaics with Contamination Self-Tuning

Our framework provides robust anomaly detection capabilities tailored for photovoltaic (PV) systems, addressing both abrupt and gradual changes while dynamically adjusting for contamination.

An accurate estimation of contamination rates is crucial for effective anomaly detection, yet often challenging to obtain. To overcome this challenge, our framework adopts a two-tiered approach:

1. Global Modeling: We first establish a global model of the PV system's behavior, enabling the assessment of individual panel deviations from this overarching pattern.
2. Local Estimation: Next, we delve into the specific behavior of individual PV panels, incorporating estimated contamination levels. This approach enhances detection accuracy while mitigating biases.

Our framework is versatile, suitable for various scenarios where uniform signal behavior and consistent measurement are expected. 

Having an issue? Report an [Issue](https://github.com/MarekWadinger/pv-containation-tuning-ad) or feel free to contribute.


## Usage
### 1. Preprocessing and feature engineering on input data.
Optional parameters:
* max_na_fraction: float = 0.1
    maximum fraction of NAs in column to be considered valid.
*  name_set: str = None
    name specific for columns of sets.
*  level_set: int = 3
    specifies what level of entities in columns to use.
*  weight_yields: float = 10
    multiplies yield values.
```python
from anomalydetection.anomaly_detection import json_to_df

df = json_to_df("se_daily.json")
```

Works with pd.DataFrame too!

```python
from anomalydetection import se_api_process
from anomalydetection.anomaly_detection import json_to_df

data = se_api_process.get_se_as_df("src/anomalydetection/se_daily.json")
df = json_to_df(data)
```
### 2. Split the dataset into train set and test set.
Optional parameters:
*  train_size: float = 0.8
float, fraction of dataset to be used for training
anomaly detection model.
*  random_state_num: int = 42
int, random seed used to initialize generator.
*  shuffle: bool = True
bool, shuffle the data before splitting.
```python
from anomalydetection.anomaly_detection import train_test_split

df_train, df_test = train_test_split(df)
```

### 3. Train ensemble of outlier classifiers for all Modules with estimated outlier rate.
Optional parameters:
* classifier: str = "K Nearest Neighbors"
represents name of anomaly detection algorithm.
* outliers_rate: float = 0.0046
proportion of training set to be considered outlier.
* random_state_num: int = 42
random seed used to initialize generator.
* plot_est_heatmap: bool = False
plots 2d contourf of estimators detection scores.
```python
from anomalydetection.anomaly_detection import train_model

clf_models = train_model(df_train)
```
### 4. Return dfs containing outlier tags and outlier scores for test set.
Optional parameters:
* negative_aware: bool = False
whether to differentiate between positive/negative deviation of anomaly.
* weight_yields: float = 10
multiplies yield values. Must be the same as in json_to_df.
```python
from anomalydetection.anomaly_detection import evaluate_model

df_outliers, df_scores = evaluate_model(clf_models, df_test)
```
## Output processing
### List significantly anomalous Modules
Optional parameters:
* min_anomalies: int = 10
minimum number of outliers in column to be displayed.
```python
from anomalydetection.anomaly_detection import list_most_anomalous

most_anomalous = list_most_anomalous(df_outliers, min_anomalies=10)
```
### Plot time-series and SMA of significantly anomalous Modules
Optional parameters:
* window: int = 7
length of moving window.
* min_anomalies: int = 10
minimum number of outliers in column to be displayed.
* scale: Union[str, None] = None
specifies scaling option ("min", "max", "minmax", "minmin", "maxmax")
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
### Save model ensemble
```python
from anomalydetection.anomaly_detection import save_model

save_model(clf_models, "clf_models.joblib")
```
### Load model ensemble
```python
from anomalydetection.anomaly_detection import load_model

clf_models = load_model("clf_models.joblib")
```
## Tidy detection
Too much programming? We have you covered. Any optional args from before
are legit.
```python
from anomalydetection.anomaly_detection import tidy_detection

df_outliers, df_scores = tidy_detection("se_daily.json")
```
