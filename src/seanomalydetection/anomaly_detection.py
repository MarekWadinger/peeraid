# -*- coding: utf-8 -*-
# Copyright (c) 2021 Marek Wadinger

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from typing import Union
from typing import Dict
from time import time

import numpy as np
import pandas as pd

from warnings import warn

import plotly.express as px
import plotly

from pandas.core.frame import DataFrame

from sklearn.model_selection import train_test_split as tt_split
from sklearn.preprocessing import MinMaxScaler

from pyod.models.copod import COPOD
from pyod.models.cblof import CBLOF
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.pca import PCA
from pyod.models.ocsvm import OCSVM
from pyod.models.rod import ROD

from joblib import dump, load

from src.seanomalydetection.se_api_process import get_se_as_df
from src.seanomalydetection.anomaly_plot import plot_outlier_detection_plotly


class Report:
    pass


def list_na_columns(df: pd.DataFrame, max_na_fraction: float = 0.1) \
        -> np.ndarray:
    """List invalid columns due to number of NAs over given threshold.

    Parameters
        ----------
        df:
            pd.DataFrame
        max_na_fraction:
            float maximum fraction of NAs in column to be considered valid.

    Returns
        -------
        np.ndarray listing names of invalid columns.
    """
    if max_na_fraction >= 1:
        max_na_fraction = max_na_fraction / 100

    sum_na_cols = df.isna().sum()

    return sum_na_cols[sum_na_cols / df.shape[0] > max_na_fraction].index.values


def dropna_columns(df: pd.DataFrame, max_na_fraction: float = 0.1) \
        -> pd.DataFrame:
    """Drop invalid columns due to number of NAs over given threshold.

    Parameters
        ----------
        df:
            pd.DataFrame
        max_na_fraction:
            float maximum fraction of NAs in column to be considered valid.

    Returns
        -------
        pd.DataFrame without invalid columns.
    """
    cols_to_drop = list_na_columns(df, max_na_fraction)

    return df.drop(columns=cols_to_drop)


def drop_missing(df: pd.DataFrame, max_na_fraction: float = 0.1) \
        -> pd.DataFrame:
    """Drop invalid columns given max number of NAs allowed and rows with NAs.

    Parameters
        ----------
        df:
            pd.DataFrame
        max_na_fraction:
            float maximum fraction of NAs in column to be considered valid.

    Returns
        -------
        pd.DataFrame with dropped invalid columns and NA entries.
    """
    df = dropna_columns(df, max_na_fraction=max_na_fraction)
    df = df[df != 0]

    return df.dropna()


def drop_faulty_telemetry(df: pd.DataFrame):
    """Drop outages which might result in great negative impact on performance.
        Outage is specified as deviation between measured value on Inverter and
        sum of values on Strings belonging to it.

        Parameters
            ----------
            df:
                pd.DataFrame

        Returns
            -------
            pd.DataFrame with dropped outages.
        """
    df_strings = filter_cols_by_level(df, 2)
    df_inverters = filter_cols_by_level(df, 1)

    df_diffs = np.divide(df_strings.sum(axis=1),
                         df_inverters.squeeze())

    df = df[df_diffs.between((df_diffs.dropna().mean()
                              - 3 * df_diffs.dropna().std()),
                             (df_diffs.dropna().mean()
                              + 3 * df_diffs.dropna().std()))]

    return df


def filter_cols_by_name(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return df with columns containing name.

    Parameters
        ----------
        df:
            pd.DataFrame with columns containing name.
        name:
            string, name specific for columns to filter.

    Returns
        -------
        pd.DataFrame with product of row-wise division
            with the same shape as df_subsets.
    """
    # old behavior
    # return df[[i for i in df if name in i]]
    return df.loc[:, df.columns.str.contains(name)]


def get_idx_regex(level: int):
    """Return nesting level of entity as regular expression defined as numbers
        separated by punctuation mark.

        Examples
            ----------
            level = 2 (1.6)
                "[\s]\d*[\.\-\,\;\_]\d*$"
            level = 3 (1.6.17)
                "[\s]\d*[\.\-\,\;\_]\d*[\.\-\,\;\_]\d*$"

        Parameters
            ----------
            level:
                int specifying nesting level of set
                (number of ints separated by punctuation mark)

        Returns
            -------
            pd.DataFrame with product of row-wise division
                with the same shape as df_subsets.
        """
    return "(?:^| )\d+(?:[\.\-\,\;\_]\d+){" + str(level-1) + "}"


def filter_cols_by_level(df: pd.DataFrame, level: int) -> pd.DataFrame:
    """Return df with set of columns with nesting defined by level.

    Parameters
        ----------
        df:
            pd.DataFrame with columns containing name.
        level:
            int specifying nesting level of set.

    Returns
        -------
        pd.DataFrame with product of row-wise division
            with the same shape as df_subsets.
    """
    return df.loc[:, df.columns.str.contains(get_idx_regex(level) + "$")]


def get_yield(
        df: pd.DataFrame,
        name_set: str = None,
        level_set: int = 3,
        weight_yields: float = 10,
) -> pd.DataFrame:
    """Return product of row-wise division.

    Perform row-wise division between sets and corresponding set.

    Parameters
        ----------
        df:
            pd.DataFrame with column names containing: ".*[name_subset]\..*"
            and ".*[name_set]\..*".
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

        text = "\nUsing names to specify columns to work with is deprecated " \
               "in a future version. \nUse level_subset of subset instead."
        warn(text, FutureWarning)
    elif level_set:
        df_sets = filter_cols_by_level(df, level_set)
    else:
        raise ValueError("Specify either name_subset and name_set "
                         "or level_subset.")

    df_supersets = df_sets.groupby(df_sets.columns.str.replace("\d+$",
                                                               "",
                                                               regex=True),
                                   axis=1).sum()
    df_supersets.columns = df_supersets.columns.str.replace(".*\s",
                                                            "",
                                                            regex=True).values

    yields_sets = []
    with np.errstate(divide="ignore", invalid="ignore"):
        # Works with arrays for speed
        for superset_num in df_supersets:
            # Returns array of modules belonging to given string
            curr_sets = filter_cols_by_name(df_sets, superset_num).T.values
            yields_sets = [*yields_sets,
                           *np.divide(curr_sets, df_supersets[superset_num].values)
                           * weight_yields * curr_sets.shape[0]]

    df = pd.DataFrame(np.transpose(yields_sets),
                      index=df_sets.index,
                      columns=df_sets.columns.str.replace(r"(?:^|^.*)[ ]",
                                                          "Yield ",
                                                          regex=True))

    df = df.replace(np.nan, 0)
    return df


def json_to_df(
        data: Union[DataFrame, str] = None,
        max_na_fraction: float = 0.1,
        name_set: str = None,
        level_set: int = 3,
        weight_yields: float = 10,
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
    if isinstance(data, pd.core.frame.DataFrame):
        df = data
    elif isinstance(data, str):
        df = get_se_as_df(data)
    else:
        raise TypeError("Wrong data type.")

    if sum(df.columns.str.contains(get_idx_regex(1) + "$")) and \
       sum(df.columns.str.contains(get_idx_regex(2) + "$")):
        df = drop_faulty_telemetry(df)

    df.index.name = "_time"

    if len(set(df.columns.values)) == 0:
        df.set_axis(["1.1." + str(i) for i in range(df.columns.__len__())],
                    axis="columns",
                    inplace=True)

    df = drop_missing(df, max_na_fraction)

    if name_set:
        df_modules = filter_cols_by_name(df, name_set)
        df_yields = get_yield(df, name_set=name_set,
                              weight_yields=weight_yields)
    elif level_set:
        df_modules = filter_cols_by_level(df, level_set)
        df_yields = get_yield(df, level_set=level_set,
                              weight_yields=weight_yields)
    else:
        raise ValueError("Specify either name_subset and name_set "
                         "or level_subset.")

    dict_map = {"Values": df_modules, "Yields": df_yields}
    df = pd.concat(dict_map.values(), axis=1, keys=dict_map.keys())

    d = dict(zip(df.columns.levels[1],
                 df.columns.levels[1].str.replace(".*\s",
                                                  "",
                                                  regex=True).values))
    df = df.rename(columns=d, level=1)

    return df


def train_test_split(
        df: pd.DataFrame,
        train_size: float = 0.8,
        random_state_num: int = 42,
        shuffle: bool = True,
):
    """Performs train, test split on dataset.

        Parameters
            ----------
            df:
                pd.DataFrame with floats as the elements.
            train_size:
                float, fraction of dataset to be used for training
                anomaly detection model.
            random_state_num:
                int, random seed used to initialize generator.
            shuffle:
                shuffle the data before splitting.

        Returns
            -------
            pd.DataFrames.
        """
    if train_size >= 1:
        train_size = train_size / 100
    if random_state_num:
        random_state = np.random.RandomState(random_state_num)
    else:
        random_state = None

    df_train, df_test = tt_split(df,
                                 train_size=train_size,
                                 random_state=random_state,
                                 shuffle=shuffle)

    return df_train, df_test


def pick_model(
        classifier: str = "K Nearest Neighbors",
        outliers_rate: float = 0.0046,
        random_state_num: int = 42
):
    """Return classifier object.

    Parameters
        ----------
        classifier:
            string representing name of anomaly detection algorithm.
        outliers_rate:
            proportion of training set to be considered outlier.
        random_state_num:
            int, random seed used to initialize generator.

    Returns
        -------
        classifier object for outlier detection.
    """
    if outliers_rate >= 1:
        outliers_rate = outliers_rate / 100

    if random_state_num:
        random_state = np.random.RandomState(random_state_num)
    else:
        random_state = None

    classifiers = {
        "Average KNN (AKNN)":
            KNN(method="mean", contamination=outliers_rate),
        "Cluster-based Local Outlier Factor (CBLOF)":
            CBLOF(contamination=outliers_rate, check_estimator=False,
                  random_state=random_state),
        "Copula based Outlier Detection (COPOD)":
            COPOD(contamination=outliers_rate),
        "Histogram-base Outlier Detection (HBOS)":
            HBOS(contamination=outliers_rate),
        "Isolation Forest (IForest)":
            IForest(contamination=outliers_rate, random_state=random_state),
        "K Nearest Neighbors (KNN)":
            KNN(contamination=outliers_rate, n_neighbors=20, n_jobs=-1),
        "One-Class SVM (OCSVM)":
            OCSVM(contamination=outliers_rate),
        "Principal component analysis (PCA)":
            PCA(contamination=outliers_rate),
        "Rotation-based Outlier Detector (ROD)":
            ROD(contamination=outliers_rate),
    }

    if classifier != "all":
        clf_name = ""
        for name in classifiers.keys():
            if classifier in name:
                clf_name = name
                break
        if clf_name:
            clf = classifiers.get(clf_name)

        else:
            raise NameError(
                "Unknown classifier. "
                "Please use one of those:\n\n{}."
                .format(",\n".join(classifiers.keys()))
            )

    else:
        raise Warning(
            "This option is currently unsupported."
            "\nPlease use one of those classifiers:\n\n{}."
            .format(",\n".join(classifiers.keys()))
        )
        # for i, (clf_name, clf) in enumerate(classifiers.items()):
        #    # fit model
        #    clf.fit(df_train)
        #    # prediction of a datapoint category outlier or inlier
        #    y_labels = clf.predict(df_scaled)
        #    plot_outlier_detection(df_scaled, y_labels, clf, clf_name, scaler)

    return clf


def fit_model(
        df_floats: pd.DataFrame,
        classifier: str = "K Nearest Neighbors",
        outliers_rate: float = 0.0046,
        random_state_num: int = 42
):
    """Return fitted classifier object.

    Parameters
        ----------
        df_floats:
            pd.DataFrame with floats as the elements.
        classifier:
            string representing name of anomaly detection algorithm.
        outliers_rate:
            proportion of training set to be considered outlier.
        random_state_num:
            int, random seed used to initialize generator.

    Returns
        -------
        fitted classifier object for outlier detection.
    """
    if df_floats.shape[0] < 10:
        raise Warning("Not enough measurements. "
                      "Please use DataFrame with at last 10 measurements.")

    clf = pick_model(classifier, outliers_rate, random_state_num)
    clf.fit(df_floats)

    return clf


def estimate_outliers_rate(
        df_floats,
        classifier: str = "K Nearest Neighbors",
        outliers_rate: float = 0.0046,
        random_state_num: int = 42,
        plot_est_heatmap: bool = False
) -> Dict[str, float]:
    """Return estimated outliers rates for all entities in dataframe.

    Parameters
        ----------
        df_floats:
            pd.DataFrame with floats as the elements.
        classifier:
            string representing name of anomaly detection algorithm.
        outliers_rate:
            proportion of training set to be considered outlier.
        random_state_num:
            int, random seed used to initialize generator.
        plot_est_heatmap:
            plots 2d contourf of estimators detection scores.
    Returns
        -------
        pd.Series containing estimated outliers rates assigned to entities.
    """
    df_modules_l = df_floats.stack()
    clf = fit_model(df_modules_l,
                    classifier, outliers_rate, random_state_num)

    y_labels = clf.predict(df_modules_l)
    y_scores = clf.decision_function(df_modules_l)

    if plot_est_heatmap:
        plot_outlier_detection_plotly(df_modules_l,
                                      y_labels,
                                      clf,
                                      classifier,
                                      None)

    df_modules_l = df_modules_l.assign(outlier_score=y_scores).reset_index()

    df_scores_temp = df_modules_l.pivot("_time",
                                        "level_1",
                                        "outlier_score")

    # outlier_rates = pd.Series(index=df_scores_temp.columns)
    outlier_rates = {}

    for i in df_scores_temp.columns.values:
        mean_score = df_scores_temp[i].mean()
        std_score_all = df_scores_temp.std().mean()
        outs = df_scores_temp[i][df_scores_temp[i]
                                 < mean_score
                                 - 3 * std_score_all].count()
        outs = outs + df_scores_temp[i][df_scores_temp[i]
                                        > mean_score
                                        + 3 * std_score_all].count()
        outs = outs / df_scores_temp.__len__()

        # Upper and lower bound handling.
        if outs > 0.5:
            outs = 0.5
        elif outs == 0:
            outs = 0.00001

        outlier_rates[i] = outs

    return outlier_rates


def train_model(
        df_train: pd.DataFrame,
        classifier: str = "K Nearest Neighbors",
        outliers_rate: float = 0.0046,
        random_state_num: int = 42,
        plot_est_heatmap: bool = False
) -> Union[Union[ROD, IForest, CBLOF, COPOD,
                 KNN, OCSVM, PCA, HBOS],
           Dict[str, Union[ROD, IForest, CBLOF, COPOD,
                           KNN, OCSVM, PCA, HBOS]]]:
    """Return trained ensemble of classifiers.

    Parameters
        ----------
        df_train:
            pd.DataFrame with floats as the elements.
        classifier:
            string representing name of anomaly detection algorithm.
        outliers_rate:
            proportion of training set to be considered outlier.
        random_state_num:
            int, random seed used to initialize generator.
        plot_est_heatmap:
            plots 2d contourf of estimators detection scores.

    Returns
        -------
        pd.Series containing colassifiers assigned to entity.
    """

    outs = estimate_outliers_rate(df_train,
                                  classifier,
                                  outliers_rate,
                                  random_state_num,
                                  plot_est_heatmap)

    models = {}
    for i in outs.keys():
        # id_num = i.replace("Module ", "")
        clf = fit_model(df_train.xs(i, level=1, axis=1),
                        classifier, outs[i], random_state_num)

        models[i] = clf

    return models


def evaluate_model(
        models: Union[Union[ROD, IForest, CBLOF, COPOD,
                            KNN, OCSVM, PCA, HBOS],
                      Dict[str, Union[ROD, IForest, CBLOF, COPOD,
                                      KNN, OCSVM, PCA, HBOS]]],
        df_test: pd.DataFrame,
        negative_aware: bool = False,
        weight_yields: float = 10,
):
    """Return dfs containing outlier tags and outlier scores.

    Parameters
        ----------
        models:
            pd.Series containing ensemble of models for specified entities.
        df_test:
            pd.DataFrame.
        negative_aware:
            bool whether or not to differentiate between positive/negative
            deviation of anomaly.
        weight_yields:
            float that multiplies yield values.

    Returns
        -------
        df_outliers:
            pd.DataFrame containing outlier labels.
        df_scores:
            pd.DataFrame containing outlier scores.
    """

    list_columns = df_test["Values"].columns.values

    df_outliers = pd.DataFrame(index=df_test.index, columns=list_columns)
    df_scores = pd.DataFrame(index=df_test.index, columns=list_columns)

    for i in list_columns:
        # id_num = i.replace("Module ", "")

        y_labels = models[i].predict(df_test.xs(i, level=1, axis=1))

        y_scores = models[i].decision_function(df_test.xs(i, level=1, axis=1))

        df_outliers[i] = y_labels
        df_scores[i] = y_scores

    if negative_aware:
        df_scores[df_test["Yields"] < weight_yields] = -df_scores

    return df_outliers, df_scores


def report_anomaly(df_outliers: pd.DataFrame) -> Report:
    """Return report object and prints out reporting.

    Parameters
        ----------
        df_outliers:
            pd.DataFrame in wide format containing outlier labels.

    Returns
        -------
        Report object with reporting entities.
    """
    if df_outliers.astype(bool).sum().sum() > 0:
        report_obj = Report()
        report_obj.anomaly_rate = round((df_outliers.values == 1).sum()
                                        / df_outliers.size * 100, 2)

        report_obj.bad_module = df_outliers.astype(bool).sum().idxmax()
        sum_bad_module_anomaly = df_outliers[report_obj.bad_module].sum()
        sum_bad_module = df_outliers[report_obj.bad_module].count()
        report_obj.bad_module_rate = round(sum_bad_module_anomaly
                                           / sum_bad_module * 100, 2)

        report_obj.bad_day = df_outliers.astype(bool).sum(axis=1).idxmax()
        sum_bad_day_anomaly = df_outliers.loc[report_obj.bad_day].sum()
        sum_bad_day = df_outliers.loc[report_obj.bad_day].count()
        report_obj.bad_day_rate = round(sum_bad_day_anomaly
                                        / sum_bad_day * 100, 2)

        print(
            """\nREPORT\
            \n--------------------
            \nAnomaly rate of all modules in dataset is {:.2f}%.\
            \n\n{} requires your attention!\
            \n{:.2f}% of observations of module were considered outliers.\
            \n\n{} is the most suspicious day.\
            \n{:.2f}% of observations of that day were considered outliers.\
            \n\nCheck out the returned dataframe with anomalous observations.\
            \n--------------------\
            """.format(
                report_obj.anomaly_rate,
                report_obj.bad_module,
                report_obj.bad_module_rate,
                report_obj.bad_day.strftime("%Y-%m-%d"),
                report_obj.bad_day_rate,
            )
        )

    else:
        report_obj = Report()
        print(
            """\nREPORT\
                    \n--------------------\
                    \nCongrats, your modules work just fine. :)"""
        )

    return report_obj


def list_most_anomalous(df_outliers: pd.DataFrame, min_anomalies: int = 10) \
        -> list:
    df_anomaly = df_outliers.sum()[df_outliers.sum() > 0]
    most_anomalous = []
    for i in df_anomaly.index.values:
        if df_anomaly[i] > min_anomalies:
            most_anomalous.append(i)

    return most_anomalous


def get_most_anomalous(df_outliers: pd.DataFrame, min_anomalies: int = 10) \
        -> Dict:
    df_anomaly = df_outliers.sum()[df_outliers.sum() > 0]
    most_anomalous = {}
    for i in df_anomaly.sort_values(ascending=False).index.values:
        if df_anomaly[i] > min_anomalies:
            most_anomalous[i] = df_anomaly[i]

    return most_anomalous


def get_most_anomalous_days(df_scores: pd.DataFrame, min_cum_score: int = 30) \
        -> Dict:
    df_anomaly = df_scores.sum(axis=1).sort_values(ascending=False)
    df_anomaly.index = df_anomaly.index.tz_localize(None)
    most_anomalous = {}
    for i in df_anomaly.index.values:
        if df_anomaly[i] > min_cum_score:
            most_anomalous[i] = df_anomaly[i]

    return most_anomalous


def get_sma(
        df: Union[pd.DataFrame, pd.Series],
        window: int = 7,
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


def scale_df(df_floats: pd.DataFrame, scale: str = None):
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
        scaled = scaler.fit_transform(df_floats)
        df_scaled = pd.DataFrame(scaled,
                                 index=df_floats.index,
                                 columns=df_floats.columns)
    else:
        df_scaled = df_floats.copy()
        scaler = None

    return df_scaled, scaler


def plot_daily_anomaly(df_scores: pd.DataFrame, ):
    df_daily_scores = df_scores.sum(axis=1).reset_index()
    fig = px.line(
        df_daily_scores.rename(columns={0: "Outlier Score"}).dropna(),
        x="_time",
        y="Outlier Score",
        title=f"Daily sum of outlier scores",
        labels={"_time": "Date of observation"}
    )

    fig.update_layout(legend=dict(
        yanchor="top",
        y=0.99,
        xanchor="left",
        x=0.01
    ))

    fig.add_hline(0)

    # plotly.offline.plot(fig)
    fig.show()

    return


def plot_anomaly(
        df_outliers: pd.DataFrame,
        df_scores: pd.DataFrame,
        window: int = 7,
        min_anomalies: int = 10,
        scale: Union[str, None] = None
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

    df_scores_scaled, scaler = scale_df(df_scores[most_anomalous].sort_index(),
                                        scale)

    df_sma_scores = get_sma(df_scores_scaled, window=window)

    # df_sma_scores, scaler = scale_df(df_sma_scores, scale)

    if not df_sma_scores.empty:
        fig = px.line(
            pd.melt(df_sma_scores.reset_index(), id_vars="_time",
                    var_name="Module ID", value_name="Outlier Score").dropna(),
            x="_time",
            y="Outlier Score",
            color="Module ID",
            #title=f"Daily outlier score "
            #      f"({window}-day moving average) of anomalous modules",
            labels={"_time": "Date of observation"}
        )
        fig2 = px.line(
            pd.melt(df_scores_scaled.reset_index(), id_vars="_time",
                    var_name="Module ID", value_name="Outlier Score").dropna(),
            x="_time",
            y="Outlier Score",
            color="Module ID",
        )
        fig3 = px.scatter(
            pd.melt(df_scores_scaled[df_outliers == True].reset_index(),
                    id_vars="_time",
                    var_name="Module ID",
                    value_name="Outlier Score").dropna(),
            x="_time",
            y="Outlier Score",
            color="Module ID",
            size=pd.melt(df_scores_scaled[df_outliers == True].reset_index(),
                    id_vars="_time",
                    var_name="Module ID",
                    value_name="Outlier Score").dropna()["Outlier Score"].abs(),
            size_max=10,
        )
        fig2.update_traces(dict(line_width=0.4))
        for i in range(0, len(fig2.data)):
            fig.add_trace(fig2.data[i])
        for i in range(0, len(fig3.data)):
            fig.add_trace(fig3.data[i])

        fig.add_hline(0)

        fig.update_layout(
            autosize=True,
            height=700,
            width=1300,
            bargap=0,
            hovermode='closest',
            showlegend=True,
            legend_x=1.2,
            # title='Heatmap of outlier score classified by ' + clf_name,
            template="simple_white",
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='#E5ECF6',
            scene=dict(
                xaxis=dict(
                    backgroundcolor='#E5ECF6',
                    gridcolor='white',
                    linecolor='white',
                    gridwidth=2,
                    showbackground=True,
                    ticks='',
                    zerolinecolor='white',
                ),
                yaxis=dict(
                    backgroundcolor='#E5ECF6',
                    gridcolor='white',
                    linecolor='white',
                    gridwidth=2,
                    showbackground=True,
                    ticks='',
                    zerolinecolor='white',
                ),

            ),
            ternary=dict(
                aaxis=dict(gridcolor='white', linecolor='white'),
                baxis=dict(gridcolor='white', linecolor='white'),
                bgcolor='#E5ECF6',
                caxis=dict(gridcolor='white', linecolor='white'),
            ),
            xaxis=dict(
                zeroline=False,
                showgrid=True,
                gridcolor='white',
                zerolinecolor='white',
            ),
            yaxis=dict(
                zeroline=True,
                showgrid=True,
                gridcolor='white',
                zerolinecolor='black',
            ),
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
        ))

        # plotly.offline.plot(fig)
        #fig.update_layout(template="simple_white",paper_bgcolor='rgba(0,0,0,
        # 0)',
        #                  plot_bgcolor='rgba(0,0,0,0)')
        fig.show()

    return


def save_model(clf, file_path: str = "clf_models.joblib"):
    """Saves the model ensemble into file path.

    Parameters
        ----------
        clf:
            classifier models ensemble.
        file_path:
            str containing absolute|relative path to file
            with it's name.

    Returns
        -------
        joblib file
    """
    dump(clf, file_path)
    return


def load_model(file_path):
    """Load the model ensemble from file path.

        Parameters
            ----------
            file_path:
                str containing absolute|relative path to file
                with it's name.

        Returns
            -------
            dict representing the models ensemble.
        """
    return load(file_path)


def tidy_detection(
        data: Union[DataFrame, str] = None,
        max_na_fraction: float = 0.1,
        name_set: str = None,
        level_set: int = 3,
        weight_yields: float = 10,
        train_size: float = 0.8,
        random_state_num: int = 42,
        shuffle: bool = True,
        classifier: str = "K Nearest Neighbors",
        outliers_rate: float = 0.0046,
        plot_est_heatmap: bool = False,
        report: bool = False,
        plot: bool = False,
        window: int = 7,
        min_anomalies: int = 10,
        scale: Union[str, None] = None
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
            bool that specifies whether or not to print out report.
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
    df = json_to_df(data, max_na_fraction,
                    name_set, level_set,
                    weight_yields)

    df_train, df_test = train_test_split(df, train_size,
                                         random_state_num, shuffle)

    models = train_model(df_train, classifier, outliers_rate, random_state_num,
                         plot_est_heatmap)

    df_outliers, df_scores = evaluate_model(models, df, True, weight_yields)

    if report:
        report_anomaly(df_outliers)

    if plot:
        plot_anomaly(df_outliers, df_scores, window, min_anomalies, scale)

    return df_outliers, df_scores


if __name__ == "__main__":
    tic = time()

    data = get_se_as_df("se_daily.json")

    df = json_to_df(data)

    df_train, df_test = train_test_split(df, train_size=0.5, random_state_num=1)

    clf_models = train_model(df_train, plot_est_heatmap=True,
                             outliers_rate=0.025)

    df_outliers, df_scores = evaluate_model(clf_models, df_test,
                                            negative_aware=True,
                                            weight_yields=10)

    #plot_anomaly(df_outliers, df_scores, window=7, min_anomalies=10)

    df_outliers, df_scores = evaluate_model(clf_models, df,
                                            negative_aware=True,
                                            weight_yields=10)
    #plot_outlier_detection_plotly(df_modules_l,y_labels, clf, classifier, None)

    #plot_daily_anomaly(df_scores)


    plot_anomaly(df_outliers, df_scores, window=7, min_anomalies=15
    )

    report_anomaly(df_outliers)

    print("Execution time: {} seconds".format(time() - tic))
