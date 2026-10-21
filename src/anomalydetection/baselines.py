"""Baseline detectors for the fleet benchmark (ROADMAP E3).

Every method has the signature ``fn(train, test, **params) -> (alarms, scores)``:

- ``train`` and ``test`` are fleet frames, index = time, columns = MultiIndex (feature, unit);
- ``alarms`` (bool) and ``scores`` (float, higher = more anomalous) are time × unit frames on the test
  index with unique unit columns in the order the units first appear in ``test``.

``METHODS`` maps a benchmark name to its function. Detector-based methods (``fleet``, ``fixed``, ``oracle``,
``pythresh_*``, ``v2021``) share the same base detector (``classifier``, default KNN). Cross-unit rules
(``hampel``, ``three_sigma``, ``zhao2019``) need no training and only look at ``test``.
"""

import functools
import importlib.util
import shutil
import subprocess  # nosec B404
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal, get_args

import numpy as np
import pandas as pd
from pydantic import Field, PositiveFloat, PositiveInt
from pythresh.thresholds.filter import FILTER
from pythresh.thresholds.hist import HIST
from pythresh.thresholds.iqr import IQR
from pythresh.thresholds.karch import KARCH
from pythresh.thresholds.mad import MAD
from pythresh.thresholds.zscore import ZSCORE
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from anomalydetection._validation import validated
from anomalydetection.core.model import evaluate_model, fit_model, train_model

_Contamination = Annotated[float, Field(gt=0, le=0.5)]
"""PyOD accepts a contamination in (0, 0.5]."""

_C_FLOOR = 1e-5
"""Oracle floor for units with c_i = 0: PyOD needs c > 0, and 1e-5 puts the cut at the training maximum for
any series shorter than 1e5 samples."""

_THRESHOLDERS: dict[str, Callable[[], Any]] = {
    "mad": MAD,
    "iqr": IQR,
    "otsu": functools.partial(HIST, method="otsu"),
    "zscore": ZSCORE,
    "karch": KARCH,
    "filter": FILTER,
}
"""PyThresh 1.1.1 thresholders used as baselines. Otsu lives in HIST(method="otsu"). Left out: CLUST, CPD,
META, VAE (need pyclustering / ruptures / scikit-lego / torch), MLES (no ``eval``), GAMGMM (~35 s per unit)."""

ThresholderName = Literal["mad", "iqr", "otsu", "zscore", "karch", "filter"]

_TAG = "method-2021"


def _units(df: pd.DataFrame) -> pd.Index:
    return df.columns.get_level_values(-1).unique()


def _pyod_layout(df: pd.DataFrame) -> pd.DataFrame:
    """Copy with the index / column names core.model expects (``_time``, unnamed levels)."""
    out = df.copy()
    out.index = out.index.rename("_time")
    out.columns = out.columns.set_names([None] * out.columns.nlevels)
    return out


def _unique_units(df: pd.DataFrame, units: pd.Index, index: pd.Index, dtype: type) -> pd.DataFrame:
    """Keep the first column per unit (the 2021 evaluate_model repeats each unit per feature)."""
    df = df.loc[:, ~df.columns.duplicated()]
    out = df[list(units)].astype(dtype)
    out.index = index
    out.columns = units
    return out


def _feature(df: pd.DataFrame, feature: str | None) -> pd.DataFrame:
    """Time × unit frame of one feature (default: the first feature level)."""
    name = df.columns.get_level_values(0)[0] if feature is None else feature
    return df.xs(name, level=0, axis=1).astype(float)


def _per_unit(
    train: pd.DataFrame,
    test: pd.DataFrame,
    contamination: dict[Any, float],
    classifier: str,
    random_state: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit one detector per unit with its own contamination; PyOD's own threshold gives the alarms."""
    alarms, scores = {}, {}
    for unit in _units(test):
        clf = fit_model(train.xs(unit, level=-1, axis=1), classifier, contamination[unit], random_state)
        x = test.xs(unit, level=-1, axis=1)
        alarms[unit] = clf.predict(x).astype(bool)
        scores[unit] = clf.decision_function(x).astype(float)
    return pd.DataFrame(alarms, index=test.index), pd.DataFrame(scores, index=test.index)


def _cross_unit(x: pd.DataFrame, centre: pd.Series, spread: pd.Series, k: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score = |x - centre_t| / spread_t per time step, alarm = score > k."""
    spread = spread.clip(lower=np.finfo(float).eps)
    scores = x.sub(centre, axis=0).abs().div(spread, axis=0)
    return scores > k, scores


@validated
def fleet(
    train: pd.DataFrame,
    test: pd.DataFrame,
    classifier: str = "K Nearest Neighbors",
    c0: _Contamination = 0.0046,
    random_state: int | None = 42,
    **estimator_kwargs: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Our method: pooled detector -> per-unit ĉ_i -> per-unit detector (core.model).

    Parameters
        ----------
        train, test:
            fleet frames (time × (feature, unit)).
        classifier:
            base detector name understood by ``pick_model``.
        c0:
            rough default contamination of the pooled detector.
        random_state:
            seed passed to the detectors.
        estimator_kwargs:
            forwarded to the contamination estimator (e.g. ``k``, ``dispersion``).

    Returns
        -------
        alarms, scores:
            time × unit frames on the test index.
    """
    models = train_model(
        _pyod_layout(train), classifier=classifier, outliers_rate=c0, random_state_num=random_state, **estimator_kwargs
    )
    alarms, scores = evaluate_model(models, _pyod_layout(test))
    units = _units(test)
    return _unique_units(alarms, units, test.index, bool), _unique_units(scores, units, test.index, float)


@validated
def fixed(
    train: pd.DataFrame,
    test: pd.DataFrame,
    classifier: str = "K Nearest Neighbors",
    c0: _Contamination = 0.0046,
    random_state: int | None = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-unit detectors that all share one operator-set contamination ``c0``.

    Parameters
        ----------
        train, test:
            fleet frames (time × (feature, unit)).
        classifier:
            base detector name understood by ``pick_model``.
        c0:
            contamination used for every unit.
        random_state:
            seed passed to the detectors.

    Returns
        -------
        alarms, scores:
            time × unit frames on the test index.
    """
    return _per_unit(train, test, dict.fromkeys(_units(test), c0), classifier, random_state)


@validated
def oracle(
    train: pd.DataFrame,
    test: pd.DataFrame,
    c: pd.Series,
    classifier: str = "K Nearest Neighbors",
    random_state: int | None = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-unit detectors with the true contamination c_i (upper reference on labelled data).

    Parameters
        ----------
        train, test:
            fleet frames (time × (feature, unit)).
        c:
            true contamination per unit (index = unit), usually ``y.mean()`` of the train split. Clipped to
            [1e-5, 0.5] because PyOD needs a contamination in (0, 0.5].
        classifier:
            base detector name understood by ``pick_model``.
        random_state:
            seed passed to the detectors.

    Returns
        -------
        alarms, scores:
            time × unit frames on the test index.
    """
    units = _units(test)
    missing = units.difference(c.index)
    if len(missing):
        raise ValueError(f"oracle needs c for every unit; missing: {list(missing)[:5]}")
    contamination = c.reindex(units).astype(float).clip(_C_FLOOR, 0.5).to_dict()
    return _per_unit(train, test, contamination, classifier, random_state)


@validated
def pythresh(
    train: pd.DataFrame,
    test: pd.DataFrame,
    thresholder: ThresholderName = "mad",
    classifier: str = "K Nearest Neighbors",
    random_state: int | None = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-unit detector + PyThresh thresholder fitted on the unit's training scores (kulik2022pythresh).

    The thresholder labels the training decision scores (``decision_scores_``); the numeric cut is the
    smallest flagged training score, and a test sample alarms when its score is >= that cut (no flagged
    training score: no alarms). ``thresh_`` is not used because PyThresh sets it on min-max normalised scores
    (and leaves it None for CLF / COMB / OCSVM); the smallest flagged score is the same cut in raw units.

    Parameters
        ----------
        train, test:
            fleet frames (time × (feature, unit)).
        thresholder:
            PyThresh thresholder name (``otsu`` = ``HIST(method="otsu")``).
        classifier:
            base detector name understood by ``pick_model``; its contamination is unused.
        random_state:
            seed passed to the detectors.

    Returns
        -------
        alarms, scores:
            time × unit frames on the test index.
    """
    alarms, scores = {}, {}
    for unit in _units(test):
        clf = fit_model(train.xs(unit, level=-1, axis=1), classifier, random_state_num=random_state)
        train_scores = np.asarray(clf.decision_scores_, dtype=float)
        flagged = np.asarray(_THRESHOLDERS[thresholder]().eval(train_scores), dtype=bool)
        cut = train_scores[flagged].min() if flagged.any() else np.inf
        scores[unit] = clf.decision_function(test.xs(unit, level=-1, axis=1)).astype(float)
        alarms[unit] = scores[unit] >= cut
    return pd.DataFrame(alarms, index=test.index), pd.DataFrame(scores, index=test.index)


@validated
def hampel(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature: str | None = None,
    k: PositiveFloat = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hampel identifier across units at each time step (zhao2013outlier): median ± k·MAD/0.6745.

    Parameters
        ----------
        train, test:
            fleet frames; ``train`` is unused (the rule needs no training).
        feature:
            feature level to compare across units (default: the first one).
        k:
            multiplier of the robust spread.

    Returns
        -------
        alarms, scores:
            time × unit frames, score = |x - median_t| / (1.4826·MAD_t).
    """
    x = _feature(test, feature)
    centre = x.median(axis=1)
    mad = x.sub(centre, axis=0).abs().median(axis=1)
    return _cross_unit(x, centre, 1.4826 * mad, k)


@validated
def three_sigma(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature: str | None = None,
    k: PositiveFloat = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """3σ rule across units at each time step (zhao2013outlier): mean ± k·std.

    Parameters
        ----------
        train, test:
            fleet frames; ``train`` is unused (the rule needs no training).
        feature:
            feature level to compare across units (default: the first one).
        k:
            multiplier of the standard deviation.

    Returns
        -------
        alarms, scores:
            time × unit frames, score = |x - mean_t| / std_t.
    """
    x = _feature(test, feature)
    return _cross_unit(x, x.mean(axis=1), x.std(axis=1), k)


@validated
def peer_z(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature: str | None = None,
    threshold: PositiveFloat = 3.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Peer-referenced robust z-score with a fixed threshold (generic variant).

    Residual r_t,i = x_t,i - median_j x_t,j (peer reference). Each unit's residuals are standardised with
    their own median and 1.4826·MAD on ``train``; a test sample alarms when |z| > ``threshold`` (default 3.5,
    the usual modified z-score cut). Unlike ``hampel`` the scale is per unit and learned on train.

    Parameters
        ----------
        train, test:
            fleet frames (time × (feature, unit)).
        feature:
            feature level to compare across units (default: the first one).
        threshold:
            fixed alarm threshold on |z|.

    Returns
        -------
        alarms, scores:
            time × unit frames, score = |z|.
    """
    units = _units(test)
    r_train = _feature(train, feature)[units]
    r_train = r_train.sub(r_train.median(axis=1), axis=0)
    r_test = _feature(test, feature)[units]
    r_test = r_test.sub(r_test.median(axis=1), axis=0)
    centre = r_train.median()
    spread = (1.4826 * r_train.sub(centre).abs().median()).clip(lower=np.finfo(float).eps)
    scores = r_test.sub(centre).abs().div(spread)
    return scores > threshold, scores


def _knee_flags(lai: np.ndarray, n_clusters: int, random_state: int | None) -> np.ndarray:
    """Units whose K-means cluster of LAI lies above the knee of the sorted centroids."""
    k = min(n_clusters, len(np.unique(lai)))
    if k < 3:
        return np.zeros(len(lai), dtype=bool)
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(lai.reshape(-1, 1))
    centroids = np.sort(km.cluster_centers_.ravel())[::-1]  # descending
    d2 = centroids[2:] - 2 * centroids[1:-1] + centroids[:-2]  # d2[j-1] belongs to centroid j
    padded = np.r_[-np.inf, d2, -np.inf]
    peaks = [j for j in range(1, len(padded) - 1) if padded[j] > 0 and padded[j - 1] <= padded[j] >= padded[j + 1]]
    if not peaks:
        return np.zeros(len(lai), dtype=bool)
    knee = centroids[peaks[0]]
    return km.cluster_centers_.ravel()[km.labels_] > knee


@validated
def zhao2019(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature: str | None = None,
    max_components: PositiveInt = 3,
    n_clusters: PositiveInt = 20,
    normal: Literal["highest", "largest"] = "highest",
    random_state: int | None = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hierarchical peer clustering with a knee threshold; our reading of ZhaoYY2019HierarchicalPV.

    Local stage: at each test time step a 1-D GMM over the units' ``feature`` values, components
    1..``max_components`` chosen by BIC; the "normal" component has the highest mean (paper: string currents,
    faults lower them) or, with ``normal="largest"``, the largest weight (faults in either direction). The
    Local Anomaly Index LAI_i is the share of time steps unit i falls outside the normal component.
    Global stage: K-means (K = ``n_clusters`` = 20, as in the paper; fewer if LAI has fewer distinct values)
    over the LAIs; centroids sorted in descending order; the knee is the first positive local maximum of their
    second-order difference, and units in clusters with centroid above the knee centroid are anomalous.

    Our choices where the paper does not fit the benchmark: the whole fleet is one peer group (no combiner
    boxes); the method is training-free, so LAI is computed on the test window and ``train`` is unused;
    per-sample alarms = outside the normal component AND unit flagged by the knee rule; score = 1 - posterior
    of the normal component. The paper's anomaly-type classifier is not part of detection and is omitted.

    Parameters
        ----------
        train, test:
            fleet frames; ``train`` is unused.
        feature:
            feature level clustered across units (default: the first one).
        max_components:
            largest GMM order tried per time step.
        n_clusters:
            K of the K-means over the LAIs.
        normal:
            which GMM component is normal: highest mean (paper) or largest weight.
        random_state:
            seed of the GMMs and K-means.

    Returns
        -------
        alarms, scores:
            time × unit frames on the test index.
    """
    x = _feature(test, feature)
    values = x.to_numpy()
    outside = np.zeros(values.shape, dtype=bool)
    scores = np.zeros(values.shape)
    for t, row in enumerate(values):
        v = row.reshape(-1, 1)
        orders = range(1, min(max_components, len(np.unique(row))) + 1)
        gmms = [GaussianMixture(n, random_state=random_state).fit(v) for n in orders]
        gmm = min(gmms, key=lambda g: g.bic(v))
        ref = int(np.argmax(gmm.means_.ravel() if normal == "highest" else gmm.weights_))
        proba = gmm.predict_proba(v)
        outside[t] = proba.argmax(axis=1) != ref
        scores[t] = 1.0 - proba[:, ref]
    flagged = _knee_flags(outside.mean(axis=0), n_clusters, random_state)
    alarms = pd.DataFrame(outside & flagged, index=x.index, columns=x.columns)
    return alarms, pd.DataFrame(scores, index=x.index, columns=x.columns)


@functools.cache
def _load_v2021() -> ModuleType:
    """core/model.py exactly as in tag ``method-2021``, loaded as a throwaway module.

    Bandit exemptions: subprocess runs a fixed git argv without a shell; exec runs source from a repo tag.
    """
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("v2021 needs git to read tag method-2021")
    source = subprocess.run(  # nosec B603
        [git, "show", f"{_TAG}:src/anomalydetection/core/model.py"],
        cwd=Path(__file__).parent,
        capture_output=True,
        check=True,
    ).stdout
    spec = importlib.util.spec_from_loader("anomalydetection._model_2021", loader=None)
    if spec is None:  # pragma: no cover
        raise RuntimeError("could not create a module spec")
    module = importlib.util.module_from_spec(spec)
    exec(compile(source, f"{_TAG}:core/model.py", "exec"), module.__dict__)  # nosec B102
    return module


@validated
def v2021(
    train: pd.DataFrame,
    test: pd.DataFrame,
    classifier: str = "K Nearest Neighbors",
    c0: _Contamination = 0.0046,
    random_state: int | None = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 2021 estimator (tag ``method-2021``) as the ablation of ``fleet``.

    Parameters
        ----------
        train, test:
            fleet frames (time × (feature, unit)).
        classifier:
            base detector name understood by the tag's ``pick_model``.
        c0:
            rough default contamination of the pooled detector.
        random_state:
            seed passed to the tag's code.

    Returns
        -------
        alarms, scores:
            time × unit frames on the test index (duplicate unit columns of the 2021 code dropped).
    """
    model = _load_v2021()
    models = model.train_model(_pyod_layout(train), classifier, c0, random_state)
    alarms, scores = model.evaluate_model(models, _pyod_layout(test))
    units = _units(test)
    return _unique_units(alarms, units, test.index, bool), _unique_units(scores, units, test.index, float)


METHODS: dict[str, Callable[..., tuple[pd.DataFrame, pd.DataFrame]]] = {
    "fleet": fleet,
    "fixed": fixed,
    "oracle": oracle,
    **{f"pythresh_{name}": functools.partial(pythresh, thresholder=name) for name in get_args(ThresholderName)},
    "zhao2019": zhao2019,
    "hampel": hampel,
    "three_sigma": three_sigma,
    "peer_z": peer_z,
    "v2021": v2021,
}
"""Benchmark name -> method; all share ``fn(train, test, **params) -> (alarms, scores)``."""
