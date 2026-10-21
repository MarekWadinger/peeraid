"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from joblib import dump, load
from pydantic import Field, PositiveFloat
from pyod.models.cblof import CBLOF
from pyod.models.copod import COPOD
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from pyod.models.knn import KNN
from pyod.models.ocsvm import OCSVM
from pyod.models.pca import PCA
from pyod.models.rod import ROD
from scipy.stats import norm

from anomalydetection._validation import ExistingFile, NonNegative, validated
from anomalydetection.core.plot import plot_outlier_detection_plotly

type Detector = ROD | IForest | CBLOF | COPOD | KNN | OCSVM | PCA | HBOS

MAD_TO_SIGMA = 1.4826
"""Consistency constant: 1.4826 * MAD estimates the standard deviation of a normal sample."""

MIN_CONTAMINATION = 1e-5
"""Lower clip: PyOD rejects 0. Any c < 1 / (n - 1) labels exactly one training sample (the maximum) and puts the
threshold a fraction c (n - 1) of the top score gap below the training maximum, the c -> 0 limit; 1e-5 is that
limit up to 0.0017 of the gap for daily data (n = 171) and stays below 0.01 of it for n <= 1000."""

MAX_CONTAMINATION = 0.5
"""Upper clip: without labels "normal" is identified only as the majority of a unit's samples, and PyOD accepts
contamination in (0, 0.5]. On the default path (median centre, upper tail) p_i <= 1/2, so it never binds."""

Contamination = Annotated[float, Field(gt=0, le=MAX_CONTAMINATION)]
"""Contamination a PyOD detector accepts, in (0, 0.5]."""


@validated
def pick_model(
    classifier: str = "K Nearest Neighbors",
    outliers_rate: PositiveFloat = 0.0046,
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
            int, random seed passed as ``random_state`` to every detector that
            accepts one (CBLOF, IForest, PCA); None leaves them unseeded.

    Returns
        -------
        classifier object for outlier detection.
    """
    if outliers_rate >= 1:
        outliers_rate = outliers_rate / 100

    random_state = random_state_num

    classifiers = {
        "Average KNN (AKNN)": KNN(method="mean", contamination=outliers_rate),
        "Cluster-based Local Outlier Factor (CBLOF)": CBLOF(
            contamination=outliers_rate, check_estimator=False, random_state=random_state
        ),
        "Copula based Outlier Detection (COPOD)": COPOD(contamination=outliers_rate),
        "Histogram-base Outlier Detection (HBOS)": HBOS(contamination=outliers_rate),
        "Isolation Forest (IForest)": IForest(contamination=outliers_rate, random_state=random_state),
        "K Nearest Neighbors (KNN)": KNN(contamination=outliers_rate, n_neighbors=20, n_jobs=-1),
        "One-Class SVM (OCSVM)": OCSVM(contamination=outliers_rate),
        "Principal component analysis (PCA)": PCA(contamination=outliers_rate, random_state=random_state),
        "Rotation-based Outlier Detector (ROD)": ROD(contamination=outliers_rate),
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
                "Unknown classifier. Please use one of those:\n\n{}.".format(",\n".join(classifiers.keys()))
            )

    else:
        raise Warning(
            "This option is currently unsupported.\nPlease use one of those classifiers:\n\n{}.".format(
                ",\n".join(classifiers.keys())
            )
        )
        # for i, (clf_name, clf) in enumerate(classifiers.items()):
        #    # fit model
        #    clf.fit(df_train)
        #    # prediction of a datapoint category outlier or inlier
        #    y_labels = clf.predict(df_scaled)
        #    plot_outlier_detection(df_scaled, y_labels, clf, clf_name, scaler)

    return clf


@validated
def fit_model(
    df_floats: pd.DataFrame,
    classifier: str = "K Nearest Neighbors",
    outliers_rate: PositiveFloat = 0.0046,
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
        raise Warning("Not enough measurements. Please use DataFrame with at last 10 measurements.")

    clf = pick_model(classifier, outliers_rate, random_state_num)
    clf.fit(df_floats)

    return clf


@validated
def estimate_contamination(
    scores: pd.DataFrame,
    k: PositiveFloat = 3.0,
    dispersion: Literal["median", "mean"] = "median",
    two_sided: bool = False,
    common_mode: bool = True,
    prior: Contamination | None = None,
    prior_strength: NonNegative = 0.0,
    null: Literal["fleet", "gaussian", "log-gaussian"] = "fleet",
) -> pd.Series:
    """Return each unit's contamination estimated from a fleet score matrix.

    Detector-agnostic: any time x unit matrix of anomaly scores (higher = more
    anomalous) works. Steps, for score s_t,i of unit i at time t (math and
    proofs: research/proposition.md):

    1. Common mode: r_t,i = s_t,i - median_j s_t,j (fleet-wide events cancel).
    2. Fleet dispersion: centre_i = median_t r_t,i, spread_i = 1.4826 * MAD_t r_t,i,
       sigma = median_i spread_i, which tolerates up to (N - 1) / 2 faulty units.
    3. Exceedances: p_i = share of unit i's non-missing samples with
       (r_t,i - centre_i) / sigma > k (or |.| > k when two-sided).
    4. Null correction: alpha = the exceedance share of a clean unit;
       x_i = (p_i - alpha) / (1 - alpha) estimates the share in excess of it.
    5. Operator prior (beta-binomial posterior mean): x_i <- (n_i x_i + m c0) / (n_i + m),
       n_i = non-missing samples, m = prior_strength, c0 = prior.
    6. Clip to [MIN_CONTAMINATION, MAX_CONTAMINATION], last.

    The null tail of distance-type scores is far heavier than a normal one
    (PyOD KNN scores: about 0.05-0.1 at k = 3 against 1 - Phi(3) = 0.00135), so
    k is a nominal threshold, not a false-alarm rate. The default therefore
    estimates alpha from the fleet: alpha = median_i p_i, consistent while more
    than half the units are clean. If every unit carries faults, the estimate is
    each unit's excess over the median unit.

    Parameters
        ----------
        scores:
            pd.DataFrame, index = time, columns = unique unit names.
        k:
            float, exceedance threshold in units of the fleet dispersion.
        dispersion:
            "median" = median of per-unit robust spreads around per-unit
            medians (revised); "mean" = mean of per-unit standard deviations
            around per-unit means, as in 2021 (ablation only).
        two_sided:
            count the lower tail as well (ablation only; scores are
            "higher = worse", so the revised estimator uses the upper tail).
        common_mode:
            remove the per-time cross-unit median before step 2.
        prior:
            operator's guess c0 of the contamination, in (0, 0.5];
            None = no shrinkage.
        prior_strength:
            pseudo-observations m behind the prior; 0 = no shrinkage.
        null:
            how alpha is set (ablation knob): "fleet" = median_i p_i (default);
            "gaussian" = 1 - Phi(k), doubled when two-sided; "log-gaussian" =
            the Gaussian alpha on log scores (needs positive scores; values
            <= 0 are raised to the smallest positive score).

    Returns
        -------
        pd.Series, unit -> estimated contamination.
    """
    if null == "log-gaussian":
        scores = scores.clip(lower=scores[scores > 0].min().min()).transform(np.log)
    residuals = scores.sub(scores.median(axis=1), axis=0) if common_mode else scores
    if dispersion == "median":
        centre = residuals.median()
        sigma = (MAD_TO_SIGMA * residuals.sub(centre).abs().median()).median()
    else:
        centre = residuals.mean()
        sigma = residuals.std().mean()
    if not sigma > 0:
        raise ValueError("fleet score dispersion is zero; contamination is undefined")

    z = residuals.sub(centre) / sigma
    exceeds = (z > k) | (z < -k) if two_sided else z > k
    n = scores.notna().sum()
    share = exceeds.sum() / n

    alpha = share.median() if null == "fleet" else (2 if two_sided else 1) * norm.sf(k)
    excess = (share - alpha) / (1 - alpha)
    if prior is not None:
        excess = (n * excess + prior_strength * prior) / (n + prior_strength)

    return excess.clip(lower=MIN_CONTAMINATION, upper=MAX_CONTAMINATION)


@validated
def fleet_score(scores: pd.DataFrame) -> pd.Series:
    """Return the fleet-wide score: the per-time cross-unit median.

    This is the common-mode component that ``estimate_contamination``
    removes; chart it on its own to see fleet-wide events.

    Parameters
        ----------
        scores:
            pd.DataFrame, index = time, columns = units.

    Returns
        -------
        pd.Series indexed by time.
    """
    return scores.median(axis=1)


@validated
def estimate_outliers_rate(
    df_floats: pd.DataFrame,
    classifier: str = "K Nearest Neighbors",
    outliers_rate: PositiveFloat = 0.0046,
    random_state_num: int | None = 42,
    plot_est_heatmap: bool = False,
    **estimator_kwargs: Any,
) -> dict[str, float]:
    """Return estimated outliers rates for all entities in dataframe.

    Fits one global detector on the pooled data of all entities, pivots its
    decision scores to time x entity and passes them to ``estimate_contamination``.

    Parameters
        ----------
        df_floats:
            pd.DataFrame, columns = MultiIndex (feature, entity).
        classifier:
            string representing name of anomaly detection algorithm.
        outliers_rate:
            contamination of the global detector; it does not change its
            decision scores, so it does not reach the estimate.
        random_state_num:
            int, random seed passed to detectors that accept one.
        plot_est_heatmap:
            plots 2d contourf of estimators detection scores.
        **estimator_kwargs:
            passed to ``estimate_contamination`` (k, dispersion, two_sided,
            common_mode, prior, prior_strength, null).
    Returns
        -------
        dict, entity -> estimated outliers rate.
    """
    df_modules_l = df_floats.stack(future_stack=True)
    clf = fit_model(df_modules_l, classifier, outliers_rate, random_state_num)

    if plot_est_heatmap:
        plot_outlier_detection_plotly(df_modules_l, clf.predict(df_modules_l), clf, classifier)

    scores = pd.Series(clf.decision_function(df_modules_l), index=df_modules_l.index).unstack()

    return estimate_contamination(scores, **estimator_kwargs).to_dict()


@validated
def train_model(
    df_train: pd.DataFrame,
    classifier: str = "K Nearest Neighbors",
    outliers_rate: PositiveFloat = 0.0046,
    random_state_num: int | None = 42,
    plot_est_heatmap: bool = False,
    **estimator_kwargs: Any,
) -> dict[str, Detector]:
    """Return trained ensemble of classifiers.

    Parameters
        ----------
        df_train:
            pd.DataFrame, columns = MultiIndex (feature, entity).
        classifier:
            string representing name of anomaly detection algorithm.
        outliers_rate:
            contamination of the global detector (see ``estimate_outliers_rate``).
        random_state_num:
            int, random seed passed to detectors that accept one.
        plot_est_heatmap:
            plots 2d contourf of estimators detection scores.
        **estimator_kwargs:
            passed to ``estimate_contamination``.

    Returns
        -------
        dict, entity -> detector fitted with that entity's estimated rate.
    """

    outs = estimate_outliers_rate(
        df_train, classifier, outliers_rate, random_state_num, plot_est_heatmap, **estimator_kwargs
    )

    models = {}
    for entity, outlier_rate in outs.items():
        clf = fit_model(df_train.xs(entity, level=-1, axis=1), classifier, outlier_rate, random_state_num)

        models[entity] = clf

    return models


@validated
def evaluate_model(
    models: dict[str, Detector],
    df_test: pd.DataFrame,
    negative_aware: bool = False,
    weight_yields: PositiveFloat = 10,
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
            pd.DataFrame containing outlier labels, one column per entity.
        df_scores:
            pd.DataFrame containing outlier scores, one column per entity.
    """
    units = df_test.columns.get_level_values(-1).unique()

    labels, scores = {}, {}
    for unit in units:
        df_unit = df_test.xs(unit, level=-1, axis=1)
        labels[unit] = models[unit].predict(df_unit)
        scores[unit] = models[unit].decision_function(df_unit)

    df_outliers = pd.DataFrame(labels, index=df_test.index, columns=units)
    df_scores = pd.DataFrame(scores, index=df_test.index, columns=units)

    if negative_aware:
        low_yield = df_test.xs("Yields", level=0, axis=1)[units] < weight_yields
        df_scores = df_scores.mask(low_yield, -df_scores)

    return df_outliers, df_scores


@validated
def save_model(clf, file_path: str | Path = "clf_models.joblib"):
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


@validated
def load_model(file_path: ExistingFile):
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
