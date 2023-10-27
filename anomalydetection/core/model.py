"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""
from typing import Union, Dict

import numpy as np
import pandas as pd
from joblib import dump, load

from pyod.models.copod import COPOD
from pyod.models.cblof import CBLOF
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.pca import PCA
from pyod.models.ocsvm import OCSVM
from pyod.models.rod import ROD

from anomalydetection.core.plot import plot_outlier_detection_plotly


def pick_model(
        classifier: str = "K Nearest Neighbors",
        outliers_rate: float = 0.0046,
        random_state_num: int | None = 42,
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
        random_state = np.random.seed(random_state_num)
    else:
        random_state = None

    classifiers = {
        "Average KNN (AKNN)": KNN(method="mean", contamination=outliers_rate),
        "Cluster-based Local Outlier Factor (CBLOF)": CBLOF(
            contamination=outliers_rate, check_estimator=False,
            random_state=random_state
        ),
        "Copula based Outlier Detection (COPOD)": COPOD(
            contamination=outliers_rate),
        "Histogram-base Outlier Detection (HBOS)": HBOS(
            contamination=outliers_rate),
        "Isolation Forest (IForest)": IForest(
            contamination=outliers_rate, random_state=random_state
        ),
        "K Nearest Neighbors (KNN)": KNN(contamination=outliers_rate,
                                         n_neighbors=20, n_jobs=-1),
        "One-Class SVM (OCSVM)": OCSVM(contamination=outliers_rate),
        "Principal component analysis (PCA)": PCA(contamination=outliers_rate),
        "Rotation-based Outlier Detector (ROD)": ROD(
            contamination=outliers_rate),
    }

    if classifier != "all":
        clf_name = ""
        for name in classifiers:
            if classifier in name:
                clf_name = name
                break
        if clf_name:
            clf = classifiers.get(clf_name)

        else:
            raise NameError(
                "Unknown classifier. "
                "Please use one of those:\n\n{}.".format(
                    ",\n".join(classifiers.keys()))
            )

    else:
        raise Warning(
            "This option is currently unsupported."
            "\nPlease use one of those classifiers:\n\n{}.".format(
                ",\n".join(classifiers.keys()))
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
        random_state_num: int | None = 42,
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
        raise Warning(
            "Not enough measurements. "
            "Please use DataFrame with at last 10 measurements."
        )

    clf = pick_model(classifier, outliers_rate, random_state_num)
    clf.fit(df_floats)

    return clf


def estimate_outliers_rate(
        df_floats: pd.DataFrame,
        classifier: str = "K Nearest Neighbors",
        outliers_rate: float = 0.0046,
        random_state_num: int | None = 42,
        plot_est_heatmap: bool = False,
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
    clf = fit_model(df_modules_l, classifier, outliers_rate, random_state_num)

    y_labels = clf.predict(df_modules_l)
    y_scores = clf.decision_function(df_modules_l)

    if plot_est_heatmap:
        plot_outlier_detection_plotly(df_modules_l, y_labels, clf, classifier)

    df_modules_l = df_modules_l.assign(outlier_score=y_scores).reset_index()

    df_scores_temp = df_modules_l.pivot(
        index="_time", columns="level_1", values="outlier_score")

    # outlier_rates = pd.Series(index=df_scores_temp.columns)
    outlier_rates = {}

    for entity in df_scores_temp.columns.values:
        mean_score = df_scores_temp[entity].mean()
        std_score_all = df_scores_temp.std().mean()
        outs = df_scores_temp[entity][
            df_scores_temp[entity] < mean_score - 3 * std_score_all].count()
        outs = outs + df_scores_temp[entity][
            df_scores_temp[entity] > mean_score + 3 * std_score_all].count()
        outs = outs / len(df_scores_temp)

        # Upper and lower bound handling.
        if outs > 0.5:
            outs = 0.5
        elif outs == 0:
            outs = 0.00001

        outlier_rates[entity] = outs

    return outlier_rates


def train_model(
        df_train: pd.DataFrame,
        classifier: str = "K Nearest Neighbors",
        outliers_rate: float = 0.0046,
        random_state_num: int | None = 42,
        plot_est_heatmap: bool = False,
) -> Union[
    Union[ROD, IForest, CBLOF, COPOD, KNN, OCSVM, PCA, HBOS],
    Dict[str, Union[ROD, IForest, CBLOF, COPOD, KNN, OCSVM, PCA, HBOS]],
]:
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
        pd.Series containing classifiers assigned to entity.
    """

    outs = estimate_outliers_rate(
        df_train, classifier, outliers_rate, random_state_num, plot_est_heatmap
    )

    models = {}
    for entity, outlier_rate in outs.items():
        # id_num = i.replace("Module ", "")
        clf = fit_model(df_train.xs(entity, level=-1, axis=1), classifier,
                        outlier_rate, random_state_num)

        models[entity] = clf

    return models


def evaluate_model(
        models: Union[
            Union[ROD, IForest, CBLOF, COPOD, KNN, OCSVM, PCA, HBOS],
            Dict[str, Union[ROD, IForest, CBLOF, COPOD, KNN, OCSVM, PCA, HBOS]],
        ],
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
            bool whether to differentiate between positive/negative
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

    # TODO: Test Hotfix
    # list_columns = df_test["Values"].columns.values
    list_columns = list(df_test.columns.get_level_values(-1))

    df_outliers = pd.DataFrame(index=df_test.index, columns=list_columns)
    df_scores = pd.DataFrame(index=df_test.index, columns=list_columns)

    for i in list_columns:
        # id_num = i.replace("Module ", "")

        y_labels = models[i].predict(df_test.xs(i, level=-1, axis=1))

        y_scores = models[i].decision_function(df_test.xs(i, level=-1, axis=1))

        df_outliers[i] = y_labels
        df_scores[i] = y_scores

    if negative_aware:
        df_scores.loc[(df_test.xs("Yields", level=0, axis=1) < weight_yields).values] = -df_scores

    return df_outliers, df_scores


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


def load_model(file_path):
    """Load the model ensemble from file path.

    Parameters
        ----------
        file_path:
            str containing absolute|relative path to file
            with it's name.

    Returns
        -------
        dict representing the models' ensemble.
    """
    return load(file_path)
