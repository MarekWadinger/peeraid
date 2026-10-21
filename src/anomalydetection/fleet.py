"""Fleets with exact per-unit fault labels: synthetic fleets, faults injected into the real PV fleet, splits.

All fleets use the shared layout: ``X`` is time x (feature, unit), ``y`` is time x unit (bool, True = faulty
sample), and the true contamination of unit i is ``c_i = y[i].mean()`` on the split at hand.
"""

from typing import Annotated, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

from anomalydetection._validation import Fraction, NonNegative, OpenFraction, validated

Rate = Annotated[float, Field(ge=0, le=0.5)]
"""Contamination in [0, 0.5]; PyOD and the estimator assume a majority of normal samples."""

SyntheticFault = Literal["spike", "step", "drift", "intermittent"]
PVFault = Literal["step", "soiling", "shading"]

FAULT_FREE_SHARE = 0.2
"""Share of healthy synthetic units with no fault at all when ``c_range[0] == 0``."""
NOISE = 0.1
"""Noise std of healthy synthetic units; the common signal has amplitude 1."""
HEAVY_NOISE_FACTOR = 3.0
"""Heavily faulty synthetic units are this many times noisier."""


class Fleet(BaseModel):
    """Fleet data ``X`` (time x (feature, unit)) with exact sample labels ``y`` (time x unit, bool)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    X: pd.DataFrame
    y: pd.DataFrame

    @model_validator(mode="after")
    def _check_layout(self) -> "Fleet":
        if not isinstance(self.X.index, pd.DatetimeIndex) or not self.X.index.is_monotonic_increasing:
            raise ValueError("X.index must be a sorted DatetimeIndex")
        if not isinstance(self.X.columns, pd.MultiIndex) or self.X.columns.nlevels != 2:
            raise ValueError("X.columns must be a (feature, unit) MultiIndex")
        if not self.X.index.equals(self.y.index):
            raise ValueError("X and y must share the time index")
        units = self.X.columns.get_level_values(-1).unique()
        if not units.equals(self.y.columns):
            raise ValueError("y.columns must be the units of X, in the same order")
        if not all(pd.api.types.is_bool_dtype(dtype) for dtype in self.y.dtypes):
            raise ValueError("y must be boolean")
        return self

    @property
    def c(self) -> pd.Series:
        """True per-unit contamination: share of faulty samples of each unit."""
        return self.y.mean()


def _segments(rng: np.random.Generator, n_fault: int, kinds: tuple[str, ...]) -> list[tuple[str, int]]:
    """Fault segments ``(kind, length)`` whose lengths add up to exactly ``n_fault``."""
    lengths = {"spike": (1, 1), "step": (10, 50), "drift": (20, 100), "intermittent": (1, 3)}
    segments: list[tuple[str, int]] = []
    left = n_fault
    while left > 0:
        kind = str(rng.choice(kinds))
        lo, hi = lengths[kind]
        # an intermittent fault is 3-6 short dropouts, placed independently like any other segment
        for _ in range(int(rng.integers(3, 7)) if kind == "intermittent" else 1):
            length = min(int(rng.integers(lo, hi + 1)), left)
            if length:
                segments.append((kind, length))
                left -= length
    return segments


def _place(rng: np.random.Generator, n_steps: int, lengths: list[int]) -> list[int]:
    """Random onsets of non-overlapping, non-adjacent segments (in the given order) within ``n_steps``."""
    n_seg = len(lengths)
    slack = n_steps - sum(lengths) - max(n_seg - 1, 0)
    # slack split into n_seg + 1 gaps: stars and bars over sorted uniform cut points
    cuts = np.sort(rng.integers(0, slack + 1, size=n_seg))
    gaps = np.diff(np.concatenate([[0], cuts]))
    onsets, t = [], 0
    for i, (gap, length) in enumerate(zip(gaps, lengths, strict=True)):
        t += int(gap) + (1 if i else 0)
        onsets.append(t)
        t += length
    return onsets


@validated
def make_synthetic_fleet(
    n_units: Annotated[int, Field(ge=2)] = 50,
    n_steps: Annotated[int, Field(ge=10)] = 2000,
    n_features: PositiveInt = 2,
    faulty_unit_share: Fraction = 0.1,
    c_range: tuple[Rate, Rate] = (0.005, 0.15),
    heavy_c_range: tuple[Rate, Rate] = (0.2, 0.4),
    fault_kinds: Annotated[tuple[SyntheticFault, ...], Field(min_length=1)] = (
        "spike",
        "step",
        "drift",
        "intermittent",
    ),
    common_events: Annotated[int, Field(ge=0)] = 0,
    heterogeneity: NonNegative = 0.0,
    seed: Annotated[int, Field(ge=0)] = 0,
    clean_share: Fraction | None = None,
) -> Fleet:
    """Return a synthetic homogeneous fleet with exact per-unit contamination.

    Unit i, feature f, time t (hourly): ``x = g_if * s_f(t) + o_if + sigma_i * e`` plus faults, where the common
    signal ``s_f`` = daily sine (phase per feature) + weekly sine (amplitude 0.3) + a shared AR(1) "weather" term
    (phi 0.9, std 0.05). The gain is ``g = exp(h * z)`` and the offset ``o = h * z'`` with ``z, z' ~ N(0, 1)`` and
    ``h = heterogeneity``, so 0 gives identical units. Healthy units have noise std ``NOISE`` = 0.1.

    Contamination. Healthy units draw ``c_i ~ U(c_range)``; a share ``clean_share`` of them gets exactly 0
    (default: ``FAULT_FREE_SHARE`` if ``c_range[0] == 0``, else none). A share ``faulty_unit_share`` of units
    (rounded) is heavily faulty: ``c_i ~ U(heavy_c_range)`` and noise ``HEAVY_NOISE_FACTOR`` times larger,
    which inflates a mean-of-stds dispersion (E2). Each unit gets
    ``round(c_i * n_steps)`` faulty samples, so ``Fleet.c`` is the realised ``c_i`` exactly.

    Faults are non-overlapping segments of kinds drawn from ``fault_kinds``, shifting all features of the unit
    (sign random per segment; magnitudes in multiples of the signal amplitude):

    - ``spike``: one sample, +-U(0.5, 1.0);
    - ``step``: level shift +-U(0.3, 0.8) for 10-50 samples;
    - ``drift``: ramp from 25 % to 100 % of +-U(0.5, 1.0) over 20-100 samples (early samples are mild but labelled);
    - ``intermittent``: 3-6 dropouts of 1-3 samples each at independent random times, -U(0.4, 0.8).

    Every faulty sample is labelled; no other sample is. ``common_events`` fleet-wide events (snow, outage) of 12-48
    samples shift **all** units by the same -U(0.5, 1.0). They are deliberately **not** labelled: they are not unit
    faults, and a fleet method should not count them (they test common-mode removal).

    Parameters
        ----------
        n_units, n_steps, n_features:
            fleet size, number of hourly samples, number of features ("x0", "x1", ...).
        faulty_unit_share:
            share of heavily faulty units.
        c_range, heavy_c_range:
            contamination ranges of healthy and heavily faulty units (each in [0, 0.5], low <= high).
        fault_kinds:
            fault kinds to draw from.
        common_events:
            number of unlabelled fleet-wide events.
        heterogeneity:
            spread of the unit gains (log scale) and offsets.
        seed:
            seed; equal arguments give an identical fleet.
        clean_share:
            share of healthy units with no fault (e.g. 0.8 for a majority-clean fleet).

    Returns
        -------
        Fleet with unit names "u000", "u001", ...
    """
    for lo, hi in (c_range, heavy_c_range):
        if lo > hi:
            raise ValueError(f"range low > high: {(lo, hi)}")
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)

    weather = np.zeros(n_steps)
    shocks = rng.normal(0, 0.05 * np.sqrt(1 - 0.9**2), n_steps)
    for i in range(1, n_steps):
        weather[i] = 0.9 * weather[i - 1] + shocks[i]
    phases = rng.uniform(0, 2 * np.pi, n_features)
    common = (
        np.sin(2 * np.pi * t[:, None] / 24 + phases) + 0.3 * np.sin(2 * np.pi * t[:, None] / 168) + weather[:, None]
    )

    heavy = np.zeros(n_units, dtype=bool)
    heavy[rng.choice(n_units, size=round(faulty_unit_share * n_units), replace=False)] = True
    c = np.where(heavy, rng.uniform(*heavy_c_range, n_units), rng.uniform(*c_range, n_units))
    if clean_share is None:
        clean_share = FAULT_FREE_SHARE if c_range[0] == 0 else 0.0
    if clean_share:
        c[~heavy & (rng.random(n_units) < clean_share)] = 0.0

    gain = np.exp(heterogeneity * rng.normal(size=(n_units, n_features)))
    offset = heterogeneity * rng.normal(size=(n_units, n_features))
    noise = NOISE * np.where(heavy, HEAVY_NOISE_FACTOR, 1.0)
    data = gain * common[:, None, :] + offset + noise[None, :, None] * rng.normal(size=(n_steps, n_units, n_features))

    labels = np.zeros((n_steps, n_units), dtype=bool)
    for i in range(n_units):
        segments = _segments(rng, round(c[i] * n_steps), fault_kinds)
        order = rng.permutation(len(segments))
        segments = [segments[j] for j in order]
        for (kind, length), onset in zip(segments, _place(rng, n_steps, [n for _, n in segments]), strict=True):
            sign = rng.choice([-1.0, 1.0])
            if kind == "spike":
                shift = sign * rng.uniform(0.5, 1.0) * np.ones(length)
            elif kind == "step":
                shift = sign * rng.uniform(0.3, 0.8) * np.ones(length)
            elif kind == "drift":
                shift = sign * rng.uniform(0.5, 1.0) * np.linspace(0.25, 1.0, length)
            else:
                shift = -rng.uniform(0.4, 0.8) * np.ones(length)
            data[onset : onset + length, i, :] += shift[:, None]
            labels[onset : onset + length, i] = True

    for _ in range(common_events):
        length = int(rng.integers(12, 49))
        onset = int(rng.integers(0, max(n_steps - length, 0) + 1))
        data[onset : onset + length] -= rng.uniform(0.5, 1.0)

    index = pd.date_range("2021-01-01", periods=n_steps, freq="h", name="_time")
    units = [f"u{i:03d}" for i in range(n_units)]
    columns = pd.MultiIndex.from_product([[f"x{f}" for f in range(n_features)], units])
    X = pd.DataFrame(data.transpose(0, 2, 1).reshape(n_steps, n_features * n_units), index=index, columns=columns)
    return Fleet(X=X, y=pd.DataFrame(labels, index=index, columns=pd.Index(units)))


def _pv_yields(energy: pd.DataFrame, weight_yields: float) -> pd.DataFrame:
    """Module share of its string x weight x modules per string; the formula of ``get_yield``."""
    strings = pd.Series(energy.columns.str.rsplit(".", n=1).str[0], index=energy.columns)
    string_sum = energy.T.groupby(strings).transform("sum").T
    return (energy / string_sum * weight_yields * strings.map(strings.value_counts())).fillna(0)


@validated
def inject_pv_faults(
    X: pd.DataFrame,
    unit_share: Fraction = 0.2,
    kinds: Annotated[tuple[PVFault, ...], Field(min_length=1)] = ("step", "soiling", "shading"),
    severity: tuple[OpenFraction, OpenFraction] = (0.05, 0.3),
    label_threshold: OpenFraction = 0.03,
    weight_yields: PositiveFloat = 10,
    seed: Annotated[int, Field(ge=0)] = 0,
) -> Fleet:
    """Inject per-unit energy losses into the real PV fleet and label them.

    ``X`` is the ``json_to_df`` layout: features "Values" (daily module energy) and optionally "Yields" (module share
    of its string energy x ``weight_yields`` x modules in the string). A share ``unit_share`` (rounded) of modules
    gets one fault of a kind drawn from ``kinds``, with maximum relative loss ``delta ~ U(severity)``:

    - ``step``: loss ``delta`` from a random onset (50-90 % of the period) to the end (e.g. a bypass diode or crack),
      late enough that ``c_i <= 0.5``, the majority-normal assumption of the estimator;
    - ``soiling``: loss grows linearly from 0 to ``delta`` over 30-90 days from a random onset, then resets to 0
      (cleaning or rain);
    - ``shading``: each day independently shaded with probability U(0.05, 0.25), loss ``delta * U(0.5, 1)``.

    The loss scales the module's energy, ``E' = E (1 - loss)``, and "Yields" is recomputed for all modules from the
    modified energies with the ``get_yield`` formula (strings = unit name without its last ".n"). Yields of the
    faulty module's string siblings therefore rise slightly; that is a consequence of the feature, not a fault, and is
    not labelled. A sample is labelled faulty when its injected loss is at least ``label_threshold`` (default 3 %,
    about twice the median absolute day-to-day deviation of a module's yield from its own median, 1.6 %).

    The real data is unlabelled and may contain real anomalies (e.g. module 1.6.7); they stay unlabelled, so they
    count as false alarms. Only the injected ``c_i`` is exact.

    Parameters
        ----------
        X:
            real PV fleet, time x (feature, unit), with a "Values" feature.
        unit_share:
            share of modules that get a fault.
        kinds:
            fault kinds to draw from.
        severity:
            range of the maximum relative loss ``delta`` (low <= high).
        label_threshold:
            minimum injected relative loss of a faulty sample.
        weight_yields:
            weight of the "Yields" feature (as in ``json_to_df``).
        seed:
            seed; equal arguments give identical faults.

    Returns
        -------
        Fleet with the modified X and the labels of the injected faults.
    """
    if severity[0] > severity[1]:
        raise ValueError(f"severity low > high: {severity}")
    if "Values" not in X.columns.get_level_values(0):
        raise ValueError('X needs a "Values" feature (json_to_df layout)')
    rng = np.random.default_rng(seed)
    energy = X["Values"]
    n_steps, units = len(X), energy.columns
    loss = np.zeros((n_steps, len(units)))
    for i in rng.choice(len(units), size=round(unit_share * len(units)), replace=False):
        kind = rng.choice(kinds)
        delta = rng.uniform(*severity)
        if kind == "step":
            loss[int(rng.uniform(0.5, 0.9) * n_steps) :, i] = delta
        elif kind == "soiling":
            onset, length = int(rng.integers(0, n_steps)), int(rng.integers(30, 91))
            ramp = np.linspace(delta / length, delta, length)[: n_steps - onset]
            loss[onset : onset + len(ramp), i] = ramp
        else:
            shaded = rng.random(n_steps) < rng.uniform(0.05, 0.25)
            loss[shaded, i] = np.maximum(label_threshold, delta * rng.uniform(0.5, 1.0, shaded.sum()))

    modified = energy * (1 - loss)
    parts = {"Values": modified}
    if "Yields" in X.columns.get_level_values(0):
        parts["Yields"] = _pv_yields(modified, weight_yields)
    X_new = pd.concat(parts, axis=1)[X.columns]
    return Fleet(X=X_new, y=pd.DataFrame(loss >= label_threshold, index=X.index, columns=units))


@validated
def split_time(fleet: Fleet, train_frac: OpenFraction = 0.6) -> tuple[Fleet, Fleet]:
    """Split a fleet chronologically: the first ``train_frac`` of samples (rounded down) train, the rest test.

    Parameters
        ----------
        fleet:
            Fleet to split.
        train_frac:
            share of samples in the training part.

    Returns
        -------
        (train, test) Fleets; ``Fleet.c`` of each is the true contamination on that part.
    """
    n_train = int(train_frac * len(fleet.X))
    if not 0 < n_train < len(fleet.X):
        raise ValueError(f"train_frac={train_frac} leaves an empty split of {len(fleet.X)} samples")
    return (
        Fleet(X=fleet.X.iloc[:n_train], y=fleet.y.iloc[:n_train]),
        Fleet(X=fleet.X.iloc[n_train:], y=fleet.y.iloc[n_train:]),
    )
