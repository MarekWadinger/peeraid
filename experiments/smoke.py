"""Scaffold smoke test: the original pipeline on the case-study data (not a paper result).

Copy this file and smoke.toml to start a new experiment. Run: make experiment EXP=smoke
"""

from pydantic import FilePath, NonNegativeInt, PositiveFloat, PositiveInt

from anomalydetection.anomaly_detection import json_to_df
from anomalydetection.core.model import evaluate_model, train_model
from anomalydetection.core.preprocess import train_test_split
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


class Config(ExperimentConfig):
    data: FilePath
    classifier: str = "K Nearest Neighbors"
    outliers_rate: PositiveFloat = 0.0046


class Result(ExperimentResult):
    n_units: PositiveInt
    n_test_days: PositiveInt
    n_outliers: NonNegativeInt


def run(config: Config) -> Result:
    df_train, df_test = train_test_split(json_to_df(str(config.data)), random_state_num=config.seeds[0])
    models = train_model(df_train, classifier=config.classifier, outliers_rate=config.outliers_rate)
    df_outliers, _ = evaluate_model(models, df_test)
    return Result(n_units=len(models), n_test_days=len(df_test), n_outliers=int(df_outliers.sum().sum()))
