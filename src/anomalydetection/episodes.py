"""Persistent underperformance episodes with lost energy, and ticket-level metrics at the operator's level.

A fleet with episodes (``EpisodeFleet``) carries the faulty fleet ``X``, its uninjected copy ``X_clean`` (the same
fleet without unit episodes; matched calibration sets thresholds on it), daily ``lost_energy`` per unit
(``clean - faulty``, >= 0), daily labels ``y`` and the ``episodes`` table with columns ``EPISODE_COLUMNS``
(unit, cls, depth, onset, end). Detectors emit daily alarms (time x unit, bool); ``tickets_from_alarms`` turns them
into tickets (unit, open, close) and ``ticket_metrics`` scores the tickets against the episodes.

Time in the metrics is in calendar days: a timestamp counts by its date (``Timestamp.normalize``), so the PV
data's varying upload times and missing days do not shift lags. Exposure (unit-months) counts observed days.
"""

from typing import Annotated, Literal, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator
from scipy.stats import chi2

from anomalydetection._validation import NonNegative, OpenFraction, validated
from anomalydetection.fleet import Fleet, Rate, _pv_yields

PVEpisodeClass = Literal["bypass", "outage", "partial", "soiling_unit", "shading"]

EPISODE_COLUMNS = ["unit", "cls", "depth", "onset", "end"]
"""Columns of the episodes table; ``onset`` and ``end`` are the first and last labelled samples (inclusive)."""
TICKET_COLUMNS = ["unit", "open", "close"]
"""Columns of the tickets table; ``open`` and ``close`` are the first and last alarm samples (inclusive)."""
DEPTH_BINS = ("le10", "10-33", "ge33")
"""Depth bins of ``ticket_metrics`` (relative loss): <= 10 %, (10 %, 33 %), >= 33 % (bypass 1/3 and up)."""
DEPTH_EDGES = (0.10, 0.33)
DAYS_PER_MONTH = 365.25 / 12

SOILING_RAMP_DAYS = (20, 60)
"""Ramp length of ``soiling_unit`` episodes (days), which replaces ``duration`` for that class."""
FLEET_SOILING_DEPTH = (0.02, 0.06)
"""Peak loss of a fleet-wide soiling ramp; each module scales it by ``FLEET_SOILING_SPREAD``."""
FLEET_SOILING_SPREAD = (0.75, 1.25)
"""Per-module factor on the fleet soiling ramp: soiling is mostly common but heterogeneous within a site."""


class EpisodeFleet(BaseModel):
    """Fleet with injected episodes: faulty ``X``, uninjected ``X_clean``, ``lost_energy``, labels and episodes."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid", frozen=True)

    X: pd.DataFrame
    X_clean: pd.DataFrame
    lost_energy: pd.DataFrame
    y: pd.DataFrame
    episodes: pd.DataFrame

    @model_validator(mode="after")
    def _check_layout(self) -> "EpisodeFleet":
        Fleet(X=self.X, y=self.y)  # shared layout checks
        if not self.X_clean.columns.equals(self.X.columns) or not self.X_clean.index.equals(self.X.index):
            raise ValueError("X_clean must have the layout of X")
        if not self.lost_energy.index.equals(self.y.index) or not self.lost_energy.columns.equals(self.y.columns):
            raise ValueError("lost_energy must be time x unit like y")
        if (self.lost_energy.to_numpy() < 0).any():
            raise ValueError("lost_energy must be >= 0")
        if list(self.episodes.columns) != EPISODE_COLUMNS:
            raise ValueError(f"episodes must have the columns {EPISODE_COLUMNS}")
        return self

    @property
    def clean_energy(self) -> pd.DataFrame:
        """Daily energy per unit without unit episodes (fleet soiling included): ``X_clean["Values"]``."""
        return self.X_clean["Values"]

    @property
    def fleet(self) -> Fleet:
        """The faulty fleet as a ``Fleet`` (X, y) for the sample-level benchmark code."""
        return Fleet(X=self.X, y=self.y)


PVEpisodes = EpisodeFleet
"""``inject_pv_episodes`` returns this model; the synthetic fleet uses the same one."""


def _days(times: pd.Series | pd.Index, ref: pd.Timestamp) -> np.ndarray:
    """Calendar days of ``times`` since the date of ``ref``."""
    return (pd.to_datetime(pd.Series(times)).dt.normalize() - ref.normalize()).dt.days.to_numpy(dtype=int)


def _episode_table(rows: list[dict], index: pd.Index) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=EPISODE_COLUMNS)
    return table.astype({"depth": float, "onset": index.dtype, "end": index.dtype})


def _fleet_soiling(rng: np.random.Generator, day: np.ndarray, n_units: int) -> np.ndarray:
    """Relative loss (time x unit) of 1-2 fleet-wide soiling ramps, each reset by rain, in disjoint halves."""
    loss = np.zeros((len(day), n_units))
    n_ramps = int(rng.integers(1, 3))
    span = int(day[-1]) + 1
    for k in range(n_ramps):
        lo, hi = k * span // n_ramps, (k + 1) * span // n_ramps
        length = int(rng.integers(*SOILING_RAMP_DAYS, endpoint=True))
        start = int(rng.integers(lo, max(hi - length, lo) + 1))
        depth = rng.uniform(*FLEET_SOILING_DEPTH) * rng.uniform(*FLEET_SOILING_SPREAD, n_units)
        on = (day >= start) & (day < min(start + length, hi))
        loss[on] = np.outer((day[on] - start + 1) / length, depth)
    return loss


def _pv_episode_loss(
    rng: np.random.Generator, cls: str, day: np.ndarray, duration: tuple[int, int]
) -> tuple[np.ndarray, float]:
    """Relative loss over time of one episode of class ``cls`` with a uniform onset, and its depth."""
    loss = np.zeros(len(day))
    onset = int(day[rng.integers(len(day))])
    length = int(rng.integers(*(SOILING_RAMP_DAYS if cls == "soiling_unit" else duration), endpoint=True))
    on = (day >= onset) & (day < onset + length)  # repaired after ``length`` days, or cut by the end of data
    if cls == "bypass":
        depth = float(rng.choice([1 / 3, 2 / 3]))
        loss[on] = depth
    elif cls == "outage":
        depth = 1.0
        loss[on] = depth
    elif cls == "partial":
        depth = rng.uniform(0.05, 0.30)
        loss[on] = depth
    elif cls == "soiling_unit":
        depth = rng.uniform(0.05, 0.2)
        loss[on] = depth * (day[on] - onset + 1) / length  # ramp, then reset by cleaning
    else:  # shading: intermittent shaded days, the first one at the onset
        shaded = on & (rng.random(len(day)) < rng.uniform(0.3, 0.6))
        shaded[np.argmax(on)] = True
        loss[shaded] = rng.uniform(0.1, 0.4, shaded.sum())
        depth = float(loss[shaded].mean())
    return loss, float(depth)


@validated
def inject_pv_episodes(
    X: pd.DataFrame,
    faulty_share: Rate = 0.04,
    classes: Annotated[tuple[PVEpisodeClass, ...], Field(min_length=1)] = (
        "bypass",
        "outage",
        "partial",
        "soiling_unit",
        "shading",
    ),
    duration: tuple[PositiveInt, PositiveInt] = (7, 60),
    fleet_soiling: bool = True,
    label_threshold: OpenFraction = 0.01,
    weight_yields: PositiveFloat = 10,
    seed: Annotated[int, Field(ge=0)] = 0,
) -> EpisodeFleet:
    """Inject persistent underperformance episodes with known lost energy into the real PV fleet.

    ``X`` is the ``json_to_df`` layout ("Values" = daily module energy, optionally "Yields"). A share
    ``faulty_share`` of modules (rounded; default 4 %, 6 of 152) gets one episode each. Classes cycle through a
    random permutation of ``classes``, so every class occurs once before any repeats. The onset is a uniformly drawn
    day of the data (it may fall in a burn-in period); the episode lasts ``duration`` ~ U(7, 60) calendar days
    (repair), or until the end of data. Relative loss per class (shape from the industry loss survey, 08c):

    - ``bypass``: 1/3 or 2/3 (one or two of three bypass-diode substrings lost), constant;
    - ``outage``: 1.0, constant (offline module, optimiser or string);
    - ``partial``: U(0.05, 0.30), constant (derate, partial string loss, cracks);
    - ``soiling_unit``: ramp to U(0.05, 0.2) over U(20, 60) days (not ``duration``), then reset by cleaning;
    - ``shading``: within the episode, each day shaded with probability U(0.3, 0.6) (the first day always), loss
      U(0.1, 0.4) on shaded days only; ``depth`` is the mean loss over shaded days.

    ``depth`` is the class severity above (relative loss). With ``fleet_soiling`` every module also gets 1-2
    fleet-wide soiling ramps (in disjoint halves of the period; U(20, 60) days to a peak of U(2, 6) %, scaled per
    module by U(0.75, 1.25), then reset by rain). Fleet soiling is common-mode and not a unit fault: it is part of
    ``X_clean`` and neither labelled nor counted as lost energy. Episodes and fleet soiling draw from independent
    child generators of ``seed``, so the episodes do not depend on ``fleet_soiling``.

    Energy is ``E_clean = E (1 - fleet loss)`` and ``E_faulty = E_clean (1 - episode loss)``; ``lost_energy`` =
    ``E_clean - E_faulty`` (kWh). "Yields" is recomputed from the modified energies as ``inject_pv_faults`` does. A
    day is labelled faulty when its episode loss is at least ``label_threshold`` (default 1 %, below the 1.6 %
    median day-to-day deviation of a module's yield; it trims only the first days of a soiling ramp and the
    unshaded days of a shading episode). ``onset`` and ``end`` are the first and last labelled days, so an episode
    whose loss never reaches the threshold is redrawn. Real anomalies in the data stay unlabelled.

    Parameters
        ----------
        X:
            real PV fleet, time x (feature, unit), with a "Values" feature.
        faulty_share:
            share of modules with an episode, in [0, 0.5].
        classes:
            episode classes to cycle through.
        duration:
            range of the episode length in days (low <= high); ``soiling_unit`` uses ``SOILING_RAMP_DAYS``.
        fleet_soiling:
            add unlabelled fleet-wide soiling ramps to every module.
        label_threshold:
            minimum episode loss of a labelled day.
        weight_yields:
            weight of the "Yields" feature (as in ``json_to_df``).
        seed:
            seed; equal arguments give identical episodes.

    Returns
        -------
        EpisodeFleet; ``faulty_share=0`` without fleet soiling returns ``X`` unchanged.
    """
    if duration[0] > duration[1]:
        raise ValueError(f"duration low > high: {duration}")
    if "Values" not in X.columns.get_level_values(0):
        raise ValueError('X needs a "Values" feature (json_to_df layout)')
    rng_episodes, rng_soiling = np.random.default_rng(seed).spawn(2)
    energy = X["Values"]
    units = energy.columns
    day = _days(X.index, X.index[0])

    loss = np.zeros(energy.shape)
    rows = []
    faulty = rng_episodes.choice(len(units), size=round(faulty_share * len(units)), replace=False)
    order = rng_episodes.permutation(len(classes))
    for k, i in enumerate(faulty):
        cls = classes[order[k % len(classes)]]
        labelled = np.zeros(len(day), dtype=bool)
        while not labelled.any():
            unit_loss, depth = _pv_episode_loss(rng_episodes, cls, day, duration)
            labelled = unit_loss >= label_threshold
        loss[:, i] = unit_loss
        first, last = np.flatnonzero(labelled)[[0, -1]]
        rows.append({"unit": units[i], "cls": cls, "depth": depth, "onset": X.index[first], "end": X.index[last]})

    soiling = _fleet_soiling(rng_soiling, day, len(units)) if fleet_soiling else np.zeros(energy.shape)
    clean = energy * (1 - soiling)
    faulty_energy = clean * (1 - loss)

    def layout(values: pd.DataFrame) -> pd.DataFrame:
        parts = {"Values": values}
        if "Yields" in X.columns.get_level_values(0):
            parts["Yields"] = _pv_yields(values, weight_yields)
        return pd.concat(parts, axis=1)[X.columns]

    return EpisodeFleet(
        X=layout(faulty_energy),
        X_clean=layout(clean),
        lost_energy=clean - faulty_energy,
        y=pd.DataFrame(loss >= label_threshold, index=X.index, columns=units),
        episodes=_episode_table(rows, X.index).sort_values(["onset", "unit"], ignore_index=True),
    )


@validated
def inject_stress_episodes(
    X: pd.DataFrame,
    n_ramp: Annotated[int, Field(ge=0)] = 4,
    ramp_days: tuple[PositiveInt, PositiveInt] = (90, 365),
    ramp_depth: tuple[Rate, Rate] = (0.05, 0.2),
    n_long: Annotated[int, Field(ge=0)] = 4,
    long_days: tuple[PositiveInt, PositiveInt] = (60, 180),
    long_depth: tuple[Rate, Rate] = (0.05, 0.3),
    n_seasonal: Annotated[int, Field(ge=0)] = 6,
    seasonal_depth: tuple[Rate, Rate] = (0.05, 0.2),
    seasonal_months: tuple[Annotated[int, Field(ge=1, le=12)], ...] = (11, 12, 1, 2),
    label_threshold: OpenFraction = 0.01,
    weight_yields: PositiveFloat = 10,
    seed: Annotated[int, Field(ge=0)] = 0,
) -> EpisodeFleet:
    """Inject the slow faults that adaptive (forgetting) detectors mask, plus a recurring non-fault pattern.

    Disjoint random units get one of:

    - ``ramp`` (``n_ramp`` units): loss grows linearly from 0 to U(``ramp_depth``) over U(``ramp_days``) days from
      a uniform onset, then persists to the end of data (degradation / PID / slow soiling without cleaning);
    - ``long`` (``n_long`` units): constant loss U(``long_depth``) for U(``long_days``) days (multi-month partial loss);
    - seasonal pattern (``n_seasonal`` units): loss U(``seasonal_depth``) on every day whose calendar month is in
      ``seasonal_months``, every year (e.g. winter inter-row shading). It is NOT a fault: it is part of ``X_clean``,
      unlabelled and not counted as lost energy, so a detector that alarms on it raises false tickets.

    Ramps and long steps are labelled on days with loss >= ``label_threshold``; ``depth`` is the final (ramp) or
    constant (long) loss. Same layout and conventions as ``inject_pv_episodes`` (no fleet soiling here).

    Parameters
        ----------
        X:
            real PV fleet, time x (feature, unit), with a "Values" feature.
        n_ramp, ramp_days, ramp_depth:
            number of ramp units, ramp length (days) and final loss ranges.
        n_long, long_days, long_depth:
            number of long-step units, duration (days) and loss ranges.
        n_seasonal, seasonal_depth, seasonal_months:
            number of units with the recurring pattern, its loss range and the months it is active.
        label_threshold:
            minimum loss of a labelled day.
        weight_yields:
            weight of the "Yields" feature (as in ``json_to_df``).
        seed:
            seed; equal arguments give identical episodes.

    Returns
        -------
        EpisodeFleet with episode classes "ramp" and "long".
    """
    if "Values" not in X.columns.get_level_values(0):
        raise ValueError('X needs a "Values" feature (json_to_df layout)')
    energy = X["Values"]
    units = energy.columns
    if n_ramp + n_long + n_seasonal > len(units):
        raise ValueError("more stressed units than units in the fleet")
    rng = np.random.default_rng(seed)
    day = _days(X.index, X.index[0])
    picked = rng.permutation(len(units))
    ramp_units = picked[:n_ramp]
    long_units = picked[n_ramp : n_ramp + n_long]
    seasonal_units = picked[n_ramp + n_long : n_ramp + n_long + n_seasonal]

    seasonal = np.zeros(energy.shape)
    in_season = np.isin(np.asarray(pd.DatetimeIndex(X.index).strftime("%m").astype(int)), seasonal_months)
    for i in seasonal_units:
        seasonal[in_season, i] = rng.uniform(*seasonal_depth)

    loss = np.zeros(energy.shape)
    rows = []
    for cls, chosen in (("ramp", ramp_units), ("long", long_units)):
        for i in chosen:
            onset = rng.uniform(0, max(day[-1] - 30, 1))
            if cls == "ramp":
                depth, length = rng.uniform(*ramp_depth), rng.uniform(*ramp_days)
                unit_loss = np.clip((day - onset) / length, 0, 1) * depth
            else:
                depth, length = rng.uniform(*long_depth), rng.uniform(*long_days)
                unit_loss = np.where((day >= onset) & (day < onset + length), depth, 0.0)
            labelled = unit_loss >= label_threshold
            if not labelled.any():
                continue
            loss[:, i] = unit_loss
            first, last = np.flatnonzero(labelled)[[0, -1]]
            rows.append({"unit": units[i], "cls": cls, "depth": depth, "onset": X.index[first], "end": X.index[last]})

    clean = energy * (1 - seasonal)
    faulty_energy = clean * (1 - loss)

    def layout(values: pd.DataFrame) -> pd.DataFrame:
        parts = {"Values": values}
        if "Yields" in X.columns.get_level_values(0):
            parts["Yields"] = _pv_yields(values, weight_yields)
        return pd.concat(parts, axis=1)[X.columns]

    return EpisodeFleet(
        X=layout(faulty_energy),
        X_clean=layout(clean),
        lost_energy=clean - faulty_energy,
        y=pd.DataFrame(loss >= label_threshold, index=X.index, columns=units),
        episodes=_episode_table(rows, X.index).sort_values(["onset", "unit"], ignore_index=True),
    )


def _ar_t_noise(rng: np.random.Generator, shape: tuple[int, int], rho: float, df: float | None) -> np.ndarray:
    """Unit-variance AR(1) noise along axis 0 with Student-t (``df``) or Gaussian (``None``) innovations."""
    innov = rng.normal(size=shape) if df is None else rng.standard_t(df, size=shape) / np.sqrt(df / (df - 2))
    noise = np.empty(shape)
    noise[0] = innov[0]  # stationary start
    for t in range(1, shape[0]):
        noise[t] = rho * noise[t - 1] + np.sqrt(1 - rho**2) * innov[t]
    return noise


@validated
def make_synthetic_episodes(
    n_units: Annotated[int, Field(ge=2)] = 100,
    n_steps: Annotated[int, Field(ge=10)] = 365,
    faulty_share: Rate = 0.04,
    depths: Annotated[tuple[PositiveFloat, ...], Field(min_length=1)] = (1, 2, 3, 5),
    duration: tuple[PositiveInt, PositiveInt] = (7, 60),
    heterogeneity: NonNegative = 0.0,
    noise: Annotated[float, Field(gt=0, le=0.5)] = 0.05,
    rho: Annotated[float, Field(ge=0, lt=1)] = 0.5,
    df: Annotated[float, Field(gt=2)] | None = 4.0,
    seed: Annotated[int, Field(ge=0)] = 0,
) -> EpisodeFleet:
    """Return a synthetic daily-yield fleet with level-deficit episodes of known depth and lost "energy".

    Unit i, day t: ``x = s_t * w_t * g_i * (1 + noise * e_ti)``, with the season ``s_t = 1 + 0.5 cos(2 pi (t - 171) /
    365)`` (peak at the June solstice; day 0 is 1 January), a common clear-sky index ``w_t = 1 - 0.7 Beta(0.6, 1.2)``
    (weather), the gain ``g_i = exp(h z_i)`` with ``z_i ~ N(0, 1)`` and ``h = heterogeneity`` (0 = identical units);
    values are clipped at 0. The residual ``e`` of each unit is unit-variance AR(1) with coefficient ``rho`` (default
    0.5) and Student-t innovations with ``df`` degrees of freedom (default 4; ``None`` = Gaussian), so a unit's bad
    days cluster and its tails are heavy: with ``rho=0, df=None`` the calibration problem is trivial. The noise is
    relative, so the ratio of a unit to its peers has a standard deviation of about ``noise`` on every day.

    A share ``faulty_share`` of units (rounded) gets one episode: a constant relative deficit ``delta * noise``
    (``delta`` cycling through a random permutation of ``depths``, in multiples of the noise) from a uniform onset
    day for ``duration`` ~ U(7, 60) days, or to the end. The episodes table stores the relative deficit
    ``depth = delta * noise`` (as for PV) and ``cls = "level"``; every episode day is labelled, whatever its size.
    ``lost_energy = clean - faulty``. The seed fixes noise and episodes together.

    Parameters
        ----------
        n_units, n_steps:
            fleet size and number of days.
        faulty_share:
            share of units with an episode, in [0, 0.5].
        depths:
            episode depths ``delta`` in multiples of ``noise`` (the relative deficit must stay below 1).
        duration:
            range of the episode length in days (low <= high).
        heterogeneity:
            spread of the unit gains (log scale).
        noise:
            relative noise std of every unit.
        rho:
            AR(1) coefficient of the residual noise, in [0, 1).
        df:
            degrees of freedom (> 2) of the t innovations; ``None`` for Gaussian.
        seed:
            seed; equal arguments give an identical fleet.

    Returns
        -------
        EpisodeFleet with the single feature "Values" and units "u000", "u001", ...
    """
    if duration[0] > duration[1]:
        raise ValueError(f"duration low > high: {duration}")
    if max(depths) * noise >= 1:
        raise ValueError(f"depth * noise must be < 1, got {max(depths)} * {noise}")
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)
    season = 1 + 0.5 * np.cos(2 * np.pi * (t - 171) / 365)
    weather = 1 - 0.7 * rng.beta(0.6, 1.2, n_steps)
    gain = np.exp(heterogeneity * rng.normal(size=n_units))
    residual = _ar_t_noise(rng, (n_steps, n_units), rho, df)
    clean = np.clip(np.outer(season * weather, gain) * (1 + noise * residual), 0, None)

    index = pd.date_range("2021-01-01", periods=n_steps, freq="D", name="_time")
    units = pd.Index([f"u{i:03d}" for i in range(n_units)])
    loss = np.zeros((n_steps, n_units))
    rows = []
    faulty = rng.choice(n_units, size=round(faulty_share * n_units), replace=False)
    order = rng.permutation(len(depths))
    for k, i in enumerate(faulty):
        depth = depths[order[k % len(depths)]] * noise
        onset = int(rng.integers(n_steps))
        end = min(onset + int(rng.integers(*duration, endpoint=True)), n_steps) - 1
        loss[onset : end + 1, i] = depth
        rows.append({"unit": units[i], "cls": "level", "depth": depth, "onset": index[onset], "end": index[end]})

    faulty_values = clean * (1 - loss)
    columns = pd.MultiIndex.from_product([["Values"], units])
    return EpisodeFleet(
        X=pd.DataFrame(faulty_values, index=index, columns=columns),
        X_clean=pd.DataFrame(clean, index=index, columns=columns),
        lost_energy=pd.DataFrame(clean - faulty_values, index=index, columns=units),
        y=pd.DataFrame(loss > 0, index=index, columns=units),
        episodes=_episode_table(rows, index).sort_values(["onset", "unit"], ignore_index=True),
    )


@validated
def tickets_from_alarms(alarms: pd.DataFrame, max_days: PositiveInt | None = None) -> pd.DataFrame:
    """Turn daily alarms into tickets: one per maximal run of consecutive alarm samples of a unit.

    Parameters
        ----------
        alarms:
            boolean alarms, time x unit (sorted DatetimeIndex). Runs follow consecutive samples, so a gap in the
            index does not split a run.
        max_days:
            optional cap on the ticket length in samples: a longer run is split into consecutive tickets of at most
            ``max_days`` samples (the ticket auto-closes and re-opens while the alarm persists), so a detector that
            never resets cannot hide its load in one ticket.

    Returns
        -------
        DataFrame with ``TICKET_COLUMNS``: unit, open (first alarm sample), close (last alarm sample); ordered by unit
        (as in ``alarms``) and open.
    """
    if not isinstance(alarms.index, pd.DatetimeIndex) or not alarms.index.is_monotonic_increasing:
        raise ValueError("alarms.index must be a sorted DatetimeIndex")
    if not all(pd.api.types.is_bool_dtype(dtype) for dtype in alarms.dtypes):
        raise ValueError("alarms must be boolean")
    padded = np.pad(alarms.to_numpy().T.astype(np.int8), ((0, 0), (1, 1)))
    step = np.diff(padded, axis=1)
    unit, start = np.nonzero(step == 1)
    _, stop = np.nonzero(step == -1)  # row-major order pairs every start with its stop (exclusive)
    if max_days is not None:
        n_parts = -(-(stop - start) // max_days)
        unit, first = np.repeat(unit, n_parts), np.repeat(start, n_parts)
        offset = np.arange(n_parts.sum()) - np.repeat(np.cumsum(n_parts) - n_parts, n_parts)
        start = first + offset * max_days
        stop = np.minimum(start + max_days, np.repeat(stop, n_parts))
    return pd.DataFrame(
        {"unit": alarms.columns[unit], "open": alarms.index[start], "close": alarms.index[stop - 1]},
        columns=TICKET_COLUMNS,
    )


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def _poisson_ci(count: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) interval for a Poisson mean from one count."""
    alpha = 1 - level
    lo = chi2.ppf(alpha / 2, 2 * count) / 2 if count else 0.0
    return float(lo), float(chi2.ppf(1 - alpha / 2, 2 * count + 2) / 2)


def _detection(ep: pd.DataFrame, tk: pd.DataFrame, grace: int) -> np.ndarray:
    """Open day of the first ticket of the episode's unit opening in [onset, end + grace] (NaN if none)."""
    day = np.full(len(ep), np.nan)
    for k, (unit, onset, end) in enumerate(zip(ep["unit"], ep["onset"], ep["end"], strict=True)):
        opens = tk.loc[tk["unit"] == unit, "open"].to_numpy()
        hit = opens[(opens >= onset) & (opens <= end + grace)]
        if len(hit):
            day[k] = hit.min()
    return day


def _covered(ep: pd.DataFrame, tk: pd.DataFrame, grace: int) -> np.ndarray:
    """First day in [onset, end + grace] on which any ticket of the episode's unit is open (NaN if none)."""
    day = np.full(len(ep), np.nan)
    for k, (unit, onset, end) in enumerate(zip(ep["unit"], ep["onset"], ep["end"], strict=True)):
        mine = tk[tk["unit"] == unit]
        opens, closes = mine["open"].to_numpy(), mine["close"].to_numpy()
        hit = (opens <= end + grace) & (closes >= onset)
        if hit.any():
            day[k] = max(onset, opens[hit].min())
    return day


def _summary(group: pd.DataFrame) -> dict[str, float]:
    ttd = group["ttd"].dropna()
    return {
        "ewr": _ratio(group["recovered"].sum(), group["lost"].sum()),
        "recall": _ratio(group["ttd"].notna().sum(), len(group)),
        "ewr_covered": _ratio(group["recovered_covered"].sum(), group["lost"].sum()),
        "recall_covered": _ratio(group["covered"].sum(), len(group)),
        "ttd_median": float(ttd.median()) if len(ttd) else float("nan"),
        "ttd_p90": float(np.percentile(ttd, 90)) if len(ttd) else float("nan"),
        "share_ttd_le_7": _ratio((ttd <= 7).sum(), len(group)),
        "share_ttd_le_30": _ratio((ttd <= 30).sum(), len(group)),
        "n_episodes": len(group),
        "n_detected": len(ttd),
    }


@validated
def ticket_metrics(
    tickets: pd.DataFrame,
    episodes: pd.DataFrame,
    lost_energy: pd.DataFrame,
    n_unit_months: PositiveFloat | None = None,
    lag: Annotated[int, Field(ge=0)] = 2,
    grace: Annotated[int, Field(ge=0)] = 2,
    monitor_start: pd.Timestamp | None = None,
    budget: PositiveFloat | None = None,
) -> dict[str, float]:
    """Score tickets against episodes: energy-weighted recall, time to detect, episode recall, false tickets.

    The monitoring window runs from ``monitor_start`` (default: first sample of ``lost_energy``) to its last sample.
    Only tickets that open in the window count. Episodes with onset before ``monitor_start`` (burn-in) are excluded
    from recall, TTD and EWR and only counted (``n_burn_in``); a ticket on them can still be true. Days are calendar
    days (dates). Episodes of one unit are assumed disjoint.

    - A ticket is **true** if it **opens** within ``[onset, end + grace]`` of an episode of its unit; otherwise it is
      **false**, including a latched ticket that opened before the onset and is still open during the episode.
    - An episode is **detected** by the first true ticket that opens in its ``[onset, end + grace]``; time to detect
      (TTD) = its open day - onset (days).
    - **EWR** = sum over detected episodes of the lost energy from detection day + ``lag`` to the end / lost energy
      of all scored episodes (``lag`` = 2 d, the 36 h response guarantee). Undetected episodes add 0.
    - **Covered** (lenient, for escalating multi-channel monitors): an episode is covered if any ticket of its unit is
      open on some day of ``[onset, end + grace]`` (also one that opened before the onset); its cover day is the
      first such day. ``recall_covered`` and ``ewr_covered`` (energy from cover day + ``lag``) are >= the strict
      ``recall`` and ``ewr``, which stay the headline metrics.
    - ``recall``, ``ewr``, ``ttd_median``, ``ttd_p90`` (over detected episodes), ``share_ttd_le_7`` and
      ``share_ttd_le_30`` (shares of **all** scored episodes detected within 7 and 30 days), ``n_episodes``,
      ``n_detected``: pooled over classes, and per ``DEPTH_BINS`` bin as ``<metric>_depth_<bin>`` (le10, 10-33,
      ge33; a bin without episodes is omitted).
    - ``false_tickets_per_100_unit_months`` with an exact Poisson 95 % interval (``_lo``, ``_hi``); ``precision`` =
      true / all tickets. With a target ``budget`` (false tickets per 100 unit-months), ``adherence`` =
      realised / target, with the interval ``adherence_lo``, ``adherence_hi`` (ideal 1).
    - ``false_ticket_days_per_100_unit_months``: alarm days (observed samples inside a ticket) on which the unit has
      no episode within ``[onset - grace, end + grace]``, so a ticket that never closes is charged for every day.

    Unit-months default to units x observed days in the window / ``DAYS_PER_MONTH``. Undefined values (no episodes,
    no tickets, nothing detected) are NaN.

    Parameters
        ----------
        tickets:
            tickets with ``TICKET_COLUMNS`` (from ``tickets_from_alarms``).
        episodes:
            episodes with ``EPISODE_COLUMNS``; ``depth`` is the relative loss.
        lost_energy:
            daily lost energy, time x unit, >= 0.
        n_unit_months:
            exposure for the false-ticket rates (default from ``lost_energy``).
        lag:
            response time in days before detected energy counts as recovered.
        grace:
            days after an episode's end within which a ticket still opens as true.
        monitor_start:
            first monitored sample time (default: first sample of ``lost_energy``).
        budget:
            target false tickets per 100 unit-months, for ``adherence``.

    Returns
        -------
        Flat dict of floats, counts (``n_tickets``, ``n_false``, ``n_burn_in``, ``unit_months``) included.
    """
    if list(tickets.columns) != TICKET_COLUMNS:
        raise ValueError(f"tickets must have the columns {TICKET_COLUMNS}")
    if list(episodes.columns) != EPISODE_COLUMNS:
        raise ValueError(f"episodes must have the columns {EPISODE_COLUMNS}")
    ref = lost_energy.index[0] if monitor_start is None else monitor_start
    window = lost_energy.loc[lost_energy.index >= ref]
    t_day = _days(window.index, ref)
    if n_unit_months is None:
        n_unit_months = window.shape[1] * len(window) / DAYS_PER_MONTH
    scale = 100 / n_unit_months

    tk = tickets.assign(open=_days(tickets["open"], ref), close=_days(tickets["close"], ref))
    tk = tk[tk["open"] >= 0]
    ep_all = episodes.assign(onset=_days(episodes["onset"], ref), end=_days(episodes["end"], ref))
    true_ticket = np.zeros(len(tk), dtype=bool)
    false_days = 0
    for unit, group in tk.groupby("unit", sort=False):
        mine = ep_all[ep_all["unit"] == unit]
        onsets, ends = mine["onset"].to_numpy(), mine["end"].to_numpy()
        opens = group["open"].to_numpy()
        true_ticket[(tk["unit"] == unit).to_numpy()] = (
            (opens[:, None] >= onsets) & (opens[:, None] <= ends + grace)
        ).any(axis=1)
        alarm_days = t_day[((t_day[:, None] >= opens) & (t_day[:, None] <= group["close"].to_numpy())).any(axis=1)]
        active = ((alarm_days[:, None] >= onsets - grace) & (alarm_days[:, None] <= ends + grace)).any(axis=1)
        false_days += int((~active).sum())

    burn_in = ep_all["onset"] < 0
    ep = ep_all[~burn_in]
    detect = _detection(ep, tk, grace)
    cover = _covered(ep, tk, grace)

    def gained(energy: np.ndarray, day: float, end: int) -> float:
        return 0.0 if np.isnan(day) else float(energy[(t_day >= day + lag) & (t_day <= end)].sum())

    lost, recovered, recovered_covered = [], [], []
    rows = zip(ep[["unit", "onset", "end"]].itertuples(index=False), detect, cover, strict=True)
    for (unit, onset, end), day, day_covered in rows:
        energy = window[unit].to_numpy()
        lost.append(energy[(t_day >= onset) & (t_day <= end)].sum())
        recovered.append(gained(energy, day, end))
        recovered_covered.append(gained(energy, day_covered, end))
    ep = ep.assign(
        ttd=detect - ep["onset"].to_numpy(),
        lost=lost,
        recovered=recovered,
        covered=~np.isnan(cover),
        recovered_covered=recovered_covered,
    )

    n_false = int((~true_ticket).sum())
    lo, hi = _poisson_ci(n_false)
    out: dict[str, float] = _summary(ep) | {
        "false_tickets_per_100_unit_months": n_false * scale,
        "false_tickets_per_100_unit_months_lo": lo * scale,
        "false_tickets_per_100_unit_months_hi": hi * scale,
        "false_ticket_days_per_100_unit_months": false_days * scale,
        "precision": _ratio(len(tk) - n_false, len(tk)),
        "n_tickets": len(tk),
        "n_false": n_false,
        "n_burn_in": int(burn_in.sum()),
        "unit_months": float(n_unit_months),
    }
    if budget is not None:
        out |= {
            "adherence": n_false * scale / budget,
            "adherence_lo": lo * scale / budget,
            "adherence_hi": hi * scale / budget,
        }
    depth = ep["depth"].to_numpy()
    bins = np.where(depth <= DEPTH_EDGES[0], "le10", np.where(depth < DEPTH_EDGES[1], "10-33", "ge33"))
    for name in DEPTH_BINS:
        if (bins == name).any():
            out |= {f"{key}_depth_{name}": value for key, value in _summary(ep[bins == name]).items()}
    return out


@validated
def alarm_metrics(
    alarms: pd.DataFrame,
    episodes: pd.DataFrame,
    grace: Annotated[int, Field(ge=0)] = 2,
    monitor_start: pd.Timestamp | None = None,
    observed: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Return the alarm-design metrics of xu2012performance (FAR, MAR, AAD) on daily alarm states.

    Xu et al. (2012) define, for one alarm variable with on/off delays, FAR = P(alarm | normal), MAR = P(no alarm |
    abnormal) and AAD = the expected delay from the onset of the abnormal condition to the alarm; they compute them
    analytically from the normal and abnormal PDFs (Markov chains for the delay timers). Here they are the
    empirical frequencies over unit-days (the quantities those expressions predict), pooled over units:

    - abnormal unit-days: [onset, end] of an episode of the unit; normal: observed unit-days outside every
      [onset, end + grace] of the unit (the ``grace`` days after an end are neither, as in ``ticket_metrics``);
    - ``far`` = alarmed normal unit-days / normal unit-days; ``mar`` = unalarmed abnormal / abnormal unit-days;
    - ``aad`` = mean over episodes alarmed on some day of [onset, end + grace] of (first such day - onset) in
      calendar days (an alarm latched before the onset gives 0); ``n_delayed`` such episodes.

    Episodes with onset before ``monitor_start`` are dropped; days before it are not counted.

    Parameters
        ----------
        alarms:
            bool alarm state, time x unit (sorted DatetimeIndex).
        episodes:
            ``EPISODE_COLUMNS``.
        grace:
            days after an episode's end that are neither normal nor abnormal.
        monitor_start:
            first counted sample time (default: the first row of ``alarms``).
        observed:
            optional bool frame like ``alarms``: unit-days that count (default all).

    Returns
        -------
        dict with far, mar, aad, n_normal, n_abnormal, n_episodes, n_delayed (NaN where undefined).
    """
    if list(episodes.columns) != EPISODE_COLUMNS:
        raise ValueError(f"episodes must have the columns {EPISODE_COLUMNS}")
    ref = alarms.index[0] if monitor_start is None else monitor_start
    keep = alarms.index >= ref
    a = alarms.loc[keep].to_numpy(dtype=bool)
    obs = np.ones(a.shape, dtype=bool) if observed is None else observed.loc[keep].to_numpy(dtype=bool)
    day = _days(alarms.index[keep], ref)
    ep = episodes.assign(onset=_days(episodes["onset"], ref), end=_days(episodes["end"], ref))
    ep = ep[ep["onset"] >= 0]
    units = list(alarms.columns)
    abnormal = np.zeros(a.shape, dtype=bool)
    excluded = np.zeros(a.shape, dtype=bool)
    delays = []
    for unit, onset, end in zip(ep["unit"], ep["onset"], ep["end"], strict=True):
        col = units.index(unit)
        abnormal[:, col] |= (day >= onset) & (day <= end)
        window = (day >= onset) & (day <= end + grace)
        excluded[:, col] |= window
        hit = window & a[:, col]
        if hit.any():
            delays.append(int(day[hit].min()) - int(onset))
    normal = obs & ~excluded
    abnormal &= obs
    return {
        "far": _ratio((a & normal).sum(), normal.sum()),
        "mar": _ratio((~a & abnormal).sum(), abnormal.sum()),
        "aad": float(np.mean(delays)) if delays else float("nan"),
        "n_normal": float(normal.sum()),
        "n_abnormal": float(abnormal.sum()),
        "n_episodes": float(len(ep)),
        "n_delayed": float(len(delays)),
    }


@validated
def episode_prf(
    tickets: pd.DataFrame,
    episodes: pd.DataFrame,
    grace: Annotated[int, Field(ge=0)] = 2,
    monitor_start: pd.Timestamp | None = None,
) -> dict[str, float]:
    """Return episode-level precision, recall and F1 with ``ticket_metrics``' strict definitions.

    A ticket (opening on or after ``monitor_start``) is true if it opens within [onset, end + grace] of an episode
    of its unit; an episode (onset on or after ``monitor_start``) is detected if such a ticket exists.
    precision = true tickets / tickets, recall = detected / episodes, F1 = 2 P R / (P + R).

    Parameters
        ----------
        tickets:
            ``TICKET_COLUMNS``.
        episodes:
            ``EPISODE_COLUMNS``.
        grace:
            days after an episode's end within which a ticket still opens as true.
        monitor_start:
            first counted time (default: the earliest ticket open or episode onset).

    Returns
        -------
        dict with precision, recall, f1, n_tickets, n_true, n_episodes, n_detected (NaN where undefined).
    """
    if list(tickets.columns) != TICKET_COLUMNS:
        raise ValueError(f"tickets must have the columns {TICKET_COLUMNS}")
    if list(episodes.columns) != EPISODE_COLUMNS:
        raise ValueError(f"episodes must have the columns {EPISODE_COLUMNS}")
    ref = monitor_start
    if ref is None:
        first = pd.to_datetime(pd.concat([tickets["open"], episodes["onset"]], ignore_index=True)).min()
        ref = cast(pd.Timestamp, first if isinstance(first, pd.Timestamp) else pd.Timestamp("1970-01-01"))
    tk = tickets.assign(open=_days(tickets["open"], ref), close=_days(tickets["close"], ref))
    tk = tk[tk["open"] >= 0]
    ep = episodes.assign(onset=_days(episodes["onset"], ref), end=_days(episodes["end"], ref))
    ep = ep[ep["onset"] >= 0]
    true = np.zeros(len(tk), dtype=bool)
    for k, (unit, opened) in enumerate(zip(tk["unit"], tk["open"], strict=True)):
        mine = ep[ep["unit"] == unit]
        true[k] = bool(((opened >= mine["onset"]) & (opened <= mine["end"] + grace)).any())
    detected = int((~np.isnan(_detection(ep, tk, grace))).sum())
    precision, recall = _ratio(true.sum(), len(tk)), _ratio(detected, len(ep))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else float("nan")
    return {
        "precision": precision,
        "recall": recall,
        "f1": float(f1),
        "n_tickets": float(len(tk)),
        "n_true": float(true.sum()),
        "n_episodes": float(len(ep)),
        "n_detected": float(detected),
    }
