"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from time import time
from warnings import warn

import numpy as np
import pandas as pd
import plotly.express as px
from pydantic import PositiveFloat, PositiveInt
from sklearn.preprocessing import MinMaxScaler

from anomalydetection._validation import Fraction, NonNegative, OpenFraction, ScaleOption, validated
from anomalydetection.core.load import get_se_as_df
from anomalydetection.core.model import evaluate_model, train_model
from anomalydetection.core.plot import get_plot_anomaly
from anomalydetection.core.preprocess import (
    drop_missing,
    filter_cols_by_level,
    filter_cols_by_name,
    train_test_split,
)
from anomalydetection.core.reporting import report_anomaly


@validated
def get_yield(
    df: pd.DataFrame,
    name_set: str | None = None,
    level_set: PositiveInt = 3,
    weight_yields: PositiveFloat = 10,
) -> pd.DataFrame:
    """Return product of row-wise division.

    Perform row-wise division between sets and corresponding set.

    Parameters
        ----------
        df:
            pd.DataFrame with column names containing: r".*[name_subset]/..*"
            and r".*[name_set]/..*".
        name_set:
            string, name specific for columns of sets.
        level_set:
            int that specifies what level of entities to use.
        weight_yields:
            float that multiplies yield values.

    Returns
        -------
        pd.DataFrame with product of row-wise division
            with the same shape as df_sets.
    """
    if name_set:
        df_sets = filter_cols_by_name(df, name_set)

        text = (
            "\nUsing names to specify columns to work with is deprecated "
            "in a future version. \nUse level_subset of subset instead."
        )

        warn(text, FutureWarning, stacklevel=3)  # get_yield is only called via json_to_df
    elif level_set:
        df_sets = filter_cols_by_level(df, level_set)
    else:
        raise ValueError("Specify either name_subset and name_set or level_subset.")

    df_supersets = df_sets.T.groupby(df_sets.columns.str.replace(r"\d+$", "", regex=True)).sum().T
    df_supersets.columns = df_supersets.columns.str.replace(r".*\s", "", regex=True).values

    yields_sets: list[float] = []
    with np.errstate(divide="ignore", invalid="ignore"):
        # Works with arrays for speed
        for superset_num in df_supersets:
            # Returns array of modules belonging to given string
            curr_sets = filter_cols_by_name(df_sets, superset_num).T.values
            yields_sets = [
                *yields_sets,
                *np.divide(curr_sets, df_supersets[superset_num].values) * weight_yields * curr_sets.shape[0],
            ]

    df = pd.DataFrame(
        np.transpose(yields_sets),
        index=df_sets.index,
        columns=df_sets.columns.str.replace(r"(?:^|^.*)[ ]", "Yield ", regex=True),
    )

    df = df.replace(np.nan, 0)
    return df


@validated
def json_to_df(
    data: pd.DataFrame | str | None = None,
    max_na_fraction: Fraction = 0.1,
    name_set: str | None = None,
    level_set: PositiveInt = 3,
    weight_yields: PositiveFloat = 10,
) -> pd.DataFrame:
    """Return dfs containing modules and yields.

    Performs preprocessing, feature engineering on input data.

    Parameters
        ----------
        data:
            string containing relative or absolute path to json file
            or pd.DataFrame.
        max_na_fraction:
            float maximum fraction of NAs in column to be considered valid.
        name_set:
            string, name specific for columns of sets.
        level_set:
            int that specifies what level of entities to use.
        weight_yields:
            float that multiplies yield values.

    Returns
        -------
        df_modules:
            pd.DataFrame with subset of input df containing only modules.
        df_yields:
            pd.DataFrame with individual modules contribution toward
            whole production on string.
    """
    if isinstance(data, pd.DataFrame):
        df = data
    elif isinstance(data, str):
        df = get_se_as_df(data)
    else:
        raise TypeError("Wrong data type.")
    """
    if sum(df.columns.str.contains(get_idx_regex(1) + "$")) and sum(
            df.columns.str.contains(get_idx_regex(2) + "$")
    ):
        df = drop_faulty_telemetry(df)
    """
    df.index.name = "_time"

    if len(set(df.columns.values)) == 0:
        df = df.set_axis(["1.1." + str(i) for i, _ in enumerate(df.columns)], axis="columns")

    # All NaN values shall be removed
    df = drop_missing(df, max_na_fraction)

    # Get absolute and relative daily production
    if name_set:
        df_modules = filter_cols_by_name(df, name_set)
        df_yields = get_yield(df, name_set=name_set, weight_yields=weight_yields)
    elif level_set:
        df_modules = filter_cols_by_level(df, level_set)
        df_yields = get_yield(df, level_set=level_set, weight_yields=weight_yields)
    else:
        raise ValueError("Specify either name_subset and name_set or level_subset.")

    dict_map = {"Values": df_modules, "Yields": df_yields}
    df = pd.concat(dict_map.values(), axis=1, keys=dict_map.keys())

    d = dict(
        zip(
            df.columns.get_level_values(1),
            df.columns.get_level_values(1).str.replace(r".*\s", "", regex=True).values,
            strict=True,
        )
    )
    df = df.rename(columns=d, level=1)

    return df


@validated
def list_most_anomalous(df_outliers: pd.DataFrame, min_anomalies: NonNegative = 10) -> list:
    """

    :param df_outliers:
    :param min_anomalies:
    :return:
    """
    df_anomaly = df_outliers.sum()[df_outliers.sum() > 0]
    most_anomalous = []
    if min_anomalies < 1:
        df_anomaly = df_anomaly / len(df_outliers)
    for i in df_anomaly.index.values:
        if any(df_anomaly[i] > min_anomalies):
            most_anomalous.append(i)

    return most_anomalous


@validated
def get_most_anomalous(df_outliers: pd.DataFrame, min_anomalies: NonNegative = 10) -> dict:
    """

    :param df_outliers:
    :param min_anomalies:
    :return:
    """
    df_anomaly = df_outliers.sum()[df_outliers.sum() > 0]
    most_anomalous = {}
    for i in df_anomaly.sort_values(ascending=False).index.values:
        if df_anomaly[i] > min_anomalies:
            most_anomalous[i] = df_anomaly[i]

    return most_anomalous


@validated
def get_most_anomalous_days(df_scores: pd.DataFrame, min_cum_score: NonNegative = 30) -> dict:
    """

    :param df_scores:
    :param min_cum_score:
    :return:
    """
    df_anomaly = df_scores.sum(axis=1).sort_values(ascending=False)
    df_anomaly.index = pd.DatetimeIndex(df_anomaly.index).tz_localize(None)
    most_anomalous = {}
    for i in df_anomaly.index.values:
        if df_anomaly[i] > min_cum_score:
            most_anomalous[i] = df_anomaly[i]

    return most_anomalous


@validated
def get_sma(
    df: pd.DataFrame | pd.Series,
    window: PositiveInt = 7,
):
    """Get simple moving average of input dataframe specified by window.

    Parameters
        ----------
        df:
            pd.DataFrame with floats as the elements.
        window:
            int length of moving window.

    Returns
        -------
        pd.DataFrame with the shape of df and NaNs in window - 1 rows.
    """
    return df.rolling(window=window).mean()


@validated
def scale_df(df_floats: pd.DataFrame, scale: ScaleOption | None = None):
    """Return scaled pd.DataFrame.

    Parameters
        ----------
        df_floats:
            pd.DataFrame with floats as the elements.
        scale:
            str defining scaling option.

    Returns
        -------
        scaled pd.DataFrame.
        scaler object.
    """
    if scale == "max":
        df_scaled = df_floats / df_floats.max()
        scaler = None
    elif scale == "min":
        df_scaled = df_floats / df_floats.min()
        scaler = None
    elif scale == "maxmax":
        df_scaled = df_floats / df_floats.max().max()
        scaler = None
    elif scale == "minmin":
        df_scaled = df_floats / df_floats.min().min()
        scaler = None
    elif scale == "minmax":
        scaler = MinMaxScaler(feature_range=(0, 1))
        # numpy, not the frame: sklearn >= 1.6 rejects the duplicate column names evaluate_model produces
        scaled = scaler.fit_transform(df_floats.to_numpy())
        df_scaled = pd.DataFrame(scaled, index=df_floats.index, columns=df_floats.columns)
    else:
        df_scaled = df_floats.copy()
        scaler = None

    return df_scaled, scaler


@validated
def plot_daily_anomaly(
    df_scores: pd.DataFrame,
):
    """

    :param df_scores:
    :return:
    """
    df_daily_scores = df_scores.sum(axis=1).reset_index()
    fig = px.line(
        df_daily_scores.rename(columns={0: "Outlier Score"}).dropna(),
        x="_time",
        y="Outlier Score",
        title="Daily sum of outlier scores",
        labels={"_time": "Date of observation"},
    )

    fig.update_layout(legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))

    fig.add_hline(0)

    # plotly.offline.plot(fig)
    fig.show()


@validated
def plot_daily_anomaly_count(
    df_scores: pd.DataFrame,
):
    """

    :param df_scores:
    :return:
    """
    df_daily_scores = df_scores.sum(axis=1).reset_index()
    fig = px.line(
        df_daily_scores.rename(columns={0: "Outliers Count"}).dropna(),
        x="_time",
        y="Outliers Count",
        title="Daily Overview of Outliers",
        labels={"_time": "Date of observation"},
        line_shape="hv",
    )

    fig.update_layout(legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))

    fig.add_hline(0)

    # plotly.offline.plot(fig)
    fig.show()


@validated
def plot_anomaly(
    df_outliers: pd.DataFrame,
    df_scores: pd.DataFrame,
    window: PositiveInt = 7,
    min_anomalies: NonNegative = 10,
    scale: ScaleOption | None = None,
):
    """Return timeline plot containing modules with at last 5 anomalous
    observations.

    Parameters
        ----------
        df_outliers:
            pd.DataFrame in wide format containing outlier labels.
        df_scores:
            pd.DataFrame in wide format containing outlier scores.
        window:
            int length of moving window
        min_anomalies:
            int minimum number of anomalies to printout.
        scale:
            str specifying scaling option.
    """
    most_anomalous = list_most_anomalous(df_outliers, min_anomalies)

    df_scores_scaled, _ = scale_df(df_scores[most_anomalous].sort_index(), scale)

    df_sma_scores = get_sma(df_scores_scaled, window=window)

    # df_sma_scores, scaler = scale_df(df_sma_scores, scale)

    get_plot_anomaly(df_outliers, df_scores_scaled, df_sma_scores)


@validated
def tidy_detection(
    data: pd.DataFrame | str | None = None,
    max_na_fraction: Fraction = 0.1,
    name_set: str | None = None,
    level_set: PositiveInt = 3,
    weight_yields: PositiveFloat = 10,
    train_size: OpenFraction = 0.8,
    random_state_num: int = 42,
    shuffle: bool = True,
    classifier: str = "K Nearest Neighbors",
    outliers_rate: PositiveFloat = 0.0046,
    plot_est_heatmap: bool = False,
    report: bool = False,
    plot: bool = False,
    window: PositiveInt = 7,
    min_anomalies: NonNegative = 10,
    scale: ScaleOption | None = None,
):
    """Return dfs containing modules and yields.

    Performs preprocessing, feature engineering on input data.

    Parameters
        ----------
        data:
            string containing relative or absolute path to json file
            or pd.DataFrame.
        max_na_fraction:
            float maximum fraction of NAs in column to be considered valid.
        name_set:
            string, name specific for columns of sets.
        level_set:
            int that specifies what level of entities to use.
        weight_yields:
                float that multiplies yield values.
        train_size:
            float, fraction of dataset to be used for training
            anomaly detection model.
        random_state_num:
            int, random seed used to initialize generator.
        shuffle:
            shuffle the data before splitting.
        classifier:
            string representing name of anomaly detection algorithm.
        outliers_rate:
            proportion of training set to be considered outlier.
        plot_est_heatmap:
            plots 2d contourf of estimators detection scores.
        report:
            bool that specifies whether to print out report.
        plot:
            plots 2d contourf of anomaly detection scores.
        window:
            int length of moving window.
        min_anomalies:
            int minimum number of anomalies to printout.
        scale:
            str specifying scaling option.
    Returns
        -------
        df_outliers:
            pd.DataFrame containing outlier labels.
        df_scores:
            pd.DataFrame containing outlier scores.
    """
    df = json_to_df(data, max_na_fraction, name_set, level_set, weight_yields)

    df_train, _ = train_test_split(df, train_size, random_state_num, shuffle)

    models = train_model(df_train, classifier, outliers_rate, random_state_num, plot_est_heatmap)

    df_outliers, df_scores = evaluate_model(models, df, True, weight_yields)

    if report:
        report_anomaly(df_outliers)

    if plot:
        plot_anomaly(df_outliers, df_scores, window, min_anomalies, scale)

    return df_outliers, df_scores


@validated
def main(report: bool = True):
    """

    :param report:
    :return:
    """
    tic = time()

    data = get_se_as_df("se_daily.json")

    df = json_to_df(data)

    df = pd.concat({key: df.shift(key) for key in range(0, 10)}, names=["Time Shift"], axis=1).dropna()

    df_train, df_test = train_test_split(df, train_size=0.5, random_state_num=1)

    # TODO:
    clf_models = train_model(df_train, plot_est_heatmap=True, outliers_rate=0.020, classifier="IForest")

    df_outliers, df_scores = evaluate_model(clf_models, df_test, negative_aware=False, weight_yields=10)

    plot_anomaly(df_outliers, df_scores, window=7, min_anomalies=10, scale="min")

    df_outliers, df_scores = evaluate_model(clf_models, df, negative_aware=False, weight_yields=10)

    plot_daily_anomaly(df_scores)

    plot_daily_anomaly_count(df_outliers)

    plot_anomaly(df_outliers, df_scores, window=7, min_anomalies=10, scale="min")

    if report:
        report_anomaly(df_outliers)

    print(f"Execution time: {time() - tic:.2f} seconds")


if __name__ == "__main__":
    main()
