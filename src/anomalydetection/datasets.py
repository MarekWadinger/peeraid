"""Loaders for public multi-unit benchmarks in the shared fleet layout.

Every loader returns plain DataFrames: ``X`` with a sorted DatetimeIndex and (feature, unit) MultiIndex
columns, ``y`` (bool, True = anomalous sample) with the unit as columns. Files come from
``scripts/fetch_<name>.py`` and live in ``data/external/<name>/`` of the main checkout (gitignored),
so all worktrees share one copy; pass ``root`` to read them elsewhere. A loader whose files are missing runs the
fetch script once and keeps the download for later runs. ``care_peer_fleet`` instead returns a daily
fleet and an episodes table for the peer-residual detectors (``peer``, ``episodes``).
"""

import json
import subprocess  # nosec B404 - the repo's own fetch scripts only
import sys
import zipfile
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

import numpy as np
import pandas as pd
from pydantic import DirectoryPath, Field, PositiveInt

from anomalydetection._validation import Fraction, NonNegative, validated
from anomalydetection.episodes import EPISODE_COLUMNS


def _main_checkout(repo: Path) -> Path:
    # a linked worktree has a .git *file* "gitdir: <main>/.git/worktrees/<name>"; share the main checkout's data
    git = repo / ".git"
    if git.is_file():
        return Path(git.read_text().split(":", 1)[1].strip()).parents[2]
    return repo


EXTERNAL_DIR = _main_checkout(Path(__file__).resolve().parents[2]) / "data" / "external"
"""Downloaded public datasets (gitignored), shared by all worktrees of the repo."""

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _run_fetch(script: str, root: Path, *args: str, exact: bool = False) -> None:
    """Run a fetch script into ``root``; ``exact``: ``args`` name the data in full (any root under EXTERNAL_DIR)."""
    hint = f"uv run python scripts/{script} --root {root} {' '.join(args)}".rstrip()
    resolved, main = Path(root).resolve(), EXTERNAL_DIR.resolve()
    # default arguments fetch what the main data directory holds; its held-out sub-roots need explicit arguments
    if resolved != main and not (exact and main in resolved.parents):
        raise FileNotFoundError(f"data missing under {root}; fetch it with: {hint}")
    if not (_SCRIPTS / script).is_file():  # an install without the repo's scripts/
        raise FileNotFoundError(f"data missing under {root} and scripts/{script} not found; clone the repository")
    print(f"data missing under {root}: running {hint}", file=sys.stderr, flush=True)
    try:
        command = [sys.executable, str(_SCRIPTS / script), "--root", str(root), *args]
        subprocess.run(command, check=True)  # noqa: S603  # nosec B603
    except subprocess.CalledProcessError as error:
        raise FileNotFoundError(f"scripts/{script} failed (exit {error.returncode}); rerun: {hint}") from error


def _fetch(path: Path, root: Path, script: str, *args: str) -> Path:
    """Return ``path``; when it is missing, first run ``scripts/<script> --root <root> <args>`` (fetch on first use).

    ``path`` is written only once the data is complete, so a download cut off halfway is fetched again (the scripts
    resume).
    """
    # ponytail: shells out to the repo's fetch scripts; move them into the package if it ships without the repo
    if not path.exists():
        _run_fetch(script, root, *args)
    if not path.exists():
        raise FileNotFoundError(f"scripts/{script} ran but {path} is still missing")
    return path


SMD_MACHINES = tuple(f"machine-{g}-{i}" for g, n in ((1, 8), (2, 9), (3, 11)) for i in range(1, n + 1))
"""The 28 SMD servers; the middle number is the group (1: 8, 2: 9, 3: 11 machines)."""

_SMD_START = pd.Timestamp("1970-01-01")  # SMD has no timestamps; synthetic 1-min clock


def _read_smd(root: Path, split: str, machines: list[str]) -> dict[str, pd.DataFrame]:
    return {
        m: pd.read_csv(_fetch(root / "smd" / split / f"{m}.txt", root, "fetch_smd.py"), header=None, dtype=float)
        for m in machines
    }


def _stack(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    # {unit: time x feature} -> time x (feature, unit), features in file order, units in dict order
    features = next(iter(frames.values())).columns
    out = pd.concat(frames, axis=1).swaplevel(axis=1)
    return out.reindex(columns=pd.MultiIndex.from_product([features, list(frames)])).sort_index()


@validated
def load_smd(
    group: Literal[1, 2, 3] | None = None, root: Path = EXTERNAL_DIR
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load SMD (Su et al. 2019, OmniAnomaly) as one fleet of sibling servers.

    Parameters
    ----------
    group : {1, 2, 3} or None
        Server group (8, 9 or 11 machines); None loads all 28.
    root : directory
        ``data/external`` holding ``smd/{train,test,test_label}/<machine>.txt``.

    Returns
    -------
    X_train, X_test, y_test
        ``X_*``: time x (feature "m0".."m37", unit "machine-g-i"); ``y_test``: time x unit, bool.
        Machines differ in length, so each split is cut to the shortest machine in the selection:
        train keeps its common *suffix* and test its common *prefix*, so both stay adjacent at the
        train/test boundary. Twenty machines have ~23.7k steps per split and eight have ~28.7k, so the
        cut drops ~5k test steps from those eight and shifts their c_i (machine-3-11: 0.69 % in the full
        labels, 0.28 % after the cut); always take ``c = y_test.mean()`` from the returned split.
        Timestamps are a synthetic 1-min clock from 1970-01-01 (train), with test starting right after
        train. Train is unlabelled (assumed mostly normal, but it does contain anomalies); only test has
        labels, so the contamination estimator is evaluated on ``X_test`` as its own fleet (fit, score
        and estimate on it), with ``X_train`` available as the clean-ish split for train/test protocols.
    """
    machines = [m for m in SMD_MACHINES if group is None or m.split("-")[1] == str(group)]
    train, test = _read_smd(root, "train", machines), _read_smd(root, "test", machines)
    labels = _read_smd(root, "test_label", machines)
    n_train = min(len(f) for f in train.values())
    n_test = min(len(f) for f in test.values())
    train = {m: f.iloc[-n_train:] for m, f in train.items()}
    test = {m: f.iloc[:n_test] for m, f in test.items()}
    clock = pd.date_range(_SMD_START, periods=n_train + n_test, freq="min")
    x_train = _stack({m: f.set_axis(clock[:n_train]).add_prefix("m") for m, f in train.items()})
    x_test = _stack({m: f.set_axis(clock[n_train:]).add_prefix("m") for m, f in test.items()})
    y_test = pd.DataFrame({m: labels[m].iloc[:n_test, 0].to_numpy() > 0 for m in machines}, index=clock[n_train:])
    return x_train, x_test, y_test


CARE_ZIP = "care/CARE_To_Compare.zip"
"""CARE to Compare archive under ``root`` (Zenodo latest version; see scripts/fetch_care.py)."""

_CARE_META = ("time_stamp", "asset_id", "id", "train_test", "status_type_id")
_CARE_NORMAL_STATUS = (0, 2)  # 0 normal operation, 2 idling (README); 1 derated, 3 service, 4 downtime, 5 other

# The anonymised time stamps are not on one clock: some windows are shifted by a day, an hour or whole years.
# Measured on record 15846963 by cross-correlating each window's first wind_speed_*_avg with a growing farm
# composite (peak Pearson r 0.95-1.00 at the shift below, 0.05-0.55 at no shift); within a turbine the
# shifted windows then also match the others value for value. Shifts move a window and its event onto the
# clock of the farm's majority of windows. Farm C windows in _CARE_OFF_CLOCK correlate with no part of
# the composite (r <= 0.26 at no shift, no convincing peak), so they cannot be placed and are dropped.
_CARE_SHIFT: dict[str, dict[int, str]] = {
    "A": {40: "-1D", 71: "-1D"},
    "B": {83: "-365D", 19: "365D", 74: "365D", 77: "365D", 86: "365D"},
    "C": {12: "-1h", 36: "-1h", 58: "-365D"},
}
_CARE_OFF_CLOCK: dict[str, set[int]] = {
    "A": set(),
    "B": set(),
    "C": {1, 5, 6, 15, 16, 18, 20, 29, 30, 31, 35, 37, 41, 47, 48, 49, 50, 56, 57, 59, 60, 62, 64, 65, 66, 67}
    | {76, 81, 85, 89, 94},
}


def _care_zip(root: Path) -> Path:
    path = root / CARE_ZIP
    if path.with_suffix(".chunks").exists():  # fetch_care.py's log of an unfinished download: let it resume
        _run_fetch("fetch_care.py", root)
    return _fetch(path, root, "fetch_care.py")


def _care_keep(features: Literal["avg", "all"] | list[str]):
    if features == "all":
        return lambda c: True
    if features == "avg":  # README "known issues": Min/Max/Std are implausible in places, Avg is plausible
        return lambda c: not c.endswith(("_min", "_max", "_std"))
    return set(features).__contains__


@validated
def load_care(
    farm: Literal["A", "B", "C"],
    label: Literal["event", "status"] = "event",
    features: Literal["avg", "all"] | list[str] = "avg",
    root: Path = EXTERNAL_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one CARE to Compare wind farm (Gück et al. 2024) as a fleet of turbines on one clock.

    Each dataset csv is an event-centred window (about a year of training data plus one event) of one
    turbine. Windows are first moved onto the farm's common clock (``_CARE_SHIFT``; farm C windows that
    fit no common clock are dropped, ``_CARE_OFF_CLOCK``), then the windows of each turbine, which overlap
    with identical sensor values, are linked into one series (union of time stamps). Turbines share one
    10-min time axis (outer join); steps where a turbine has no data are NaN in ``X`` and False in ``y``.

    Parameters
    ----------
    farm : {"A", "B", "C"}
        Wind farm: A (5 turbines, 86 features), B (9, 257), C (13 of 22 turbines kept, 957 features).
    label : {"event", "status"}
        ``"event"``: True inside ``[event_start, event_end]`` of the farm's *anomaly* events (the period
        leading up to a reported fault). ``"status"``: True where ``status_type_id`` is not 0 (normal) or
        2 (idling) in any window covering that step (overlapping windows of farm B disagree on a few
        thousand steps). In farm A the status comes from the operator's failure logbook and the dataset
        docs say to use it only for filtering training data.
    features : {"avg", "all"} or list of str
        Sensor columns to keep: ``"avg"`` drops ``*_min``/``*_max``/``*_std`` (documented as unreliable),
        ``"all"`` keeps everything, a list keeps exactly those columns.
    root : directory
        ``data/external`` holding ``care/CARE_To_Compare.zip`` (read in place, not extracted).

    Returns
    -------
    X, y
        ``X``: time x (sensor, unit "turbine-<asset_id>"), float32; ``y``: time x unit, bool.
        Turbines cover different spans: rows with every turbine present are 69.4k of 98.9k in farm A,
        none in B (39.1k rows have 7-8 of 9) and 2.6k of 112.8k in C. ``y.mean()`` counts absent rows as
        normal, so take c_i over the rows where the turbine has data, or over a common window such as
        ``X.dropna()``. Farm C takes ~1 min and ~3 GB RAM with ``features="avg"``.
    """
    prefix = f"CARE_To_Compare/Wind Farm {farm}/"
    keep = _care_keep(features)
    shift = {e: pd.Timedelta(d) for e, d in _CARE_SHIFT[farm].items()}
    with zipfile.ZipFile(_care_zip(root)) as archive:
        events = pd.read_csv(archive.open(prefix + "event_info.csv"), sep=";", parse_dates=["event_start", "event_end"])
        events = events.rename(columns={"asset": "asset_id"})  # farm A names the column "asset"
        events = events[~events["event_id"].isin(_CARE_OFF_CLOCK[farm])].copy()
        offset = events["event_id"].map(shift).fillna(pd.Timedelta(0))
        events["event_start"] += offset
        events["event_end"] += offset
        series: dict[str, pd.DataFrame] = {}
        abnormal: dict[str, pd.Series] = {}
        for asset, group in events.sort_values("asset_id").groupby("asset_id"):
            windows = []
            for event_id in sorted(group["event_id"]):
                window = pd.read_csv(
                    archive.open(f"{prefix}datasets/{event_id}.csv"),
                    sep=";",
                    usecols=lambda c: c in _CARE_META or keep(c),
                    index_col="time_stamp",
                    parse_dates=["time_stamp"],
                )
                windows.append(window.set_axis(window.index + shift.get(event_id, pd.Timedelta(0))))
            linked = pd.concat(windows)
            unit = f"turbine-{asset}"
            series[unit] = linked[~linked.index.duplicated()].sort_index()
            abnormal[unit] = (~linked["status_type_id"].isin(_CARE_NORMAL_STATUS)).groupby(level=0).max()

    sensors = [c for c in next(iter(series.values())).columns if c not in _CARE_META]
    x = _stack({unit: frame[sensors].astype("float32") for unit, frame in series.items()})
    if label == "status":
        y = pd.DataFrame({u: a.reindex(x.index, fill_value=False) for u, a in abnormal.items()})
    else:
        y = pd.DataFrame(False, index=x.index, columns=list(series))
        for event in events[events["event_label"] == "anomaly"].itertuples():
            y.loc[event.event_start : event.event_end, f"turbine-{event.asset_id}"] = True
        y &= pd.DataFrame({u: x.index.isin(f.index) for u, f in series.items()}, index=x.index)  # only where present
    return x, y.astype(bool)


CARE_PEER_SENSORS: dict[str, tuple[str, str]] = {
    "A": ("power_30_avg", "wind_speed_3_avg"),  # grid power; nacelle wind speed
    "B": ("power_62_avg", "wind_speed_61_avg"),  # active power; wind speed
    "C": ("power_6_avg", "wind_speed_236_avg"),  # active power HV grid; wind speed 1+2
}
"""(active power, wind speed) columns that ``care_peer_fleet`` reads per farm; power is normalised to rated (~0-1)."""

_CARE_STEPS_PER_DAY = 144  # 10-min clock
_CARE_MIN_PEERS = 3  # depth: a median over < 3 turbines (the unit included) shrinks or zeroes the residual


@validated
def care_peer_fleet(
    farm: Literal["A", "B", "C"],
    wind: tuple[NonNegative, NonNegative] = (4.0, 12.0),
    min_valid: Fraction = 0.5,
    min_steps: PositiveInt = 6,
    root: Path = EXTERNAL_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily per-turbine production proxy of one CARE farm and its anomaly events as an episodes table.

    Turns CARE to Compare into a real-label benchmark for the peer-residual detectors in ``peer`` (persistent
    per-unit underperformance). Reads only the farm's power and wind-speed columns (``CARE_PEER_SENSORS``) through
    ``load_care`` (same clock correction, window linking and dropped farm-C windows), so farm C needs ~0.6 GB RAM.

    Production proxy. A 10-min step is *gated in* when the fleet-median wind speed (median over the turbines with
    data at that step) lies in ``wind`` (default 4-12 m/s: cut-in to about rated; the pooled power curve reaches
    rated at ~11 m/s in B and C and ~13 m/s in A). The common, fleet-median gate selects the same steps for every
    turbine, so a stopped turbine or a biased anemometer does not move its own gate. ``X[("Values", unit)]`` on a
    day is the turbine's mean active power (fraction of rated) over the gated steps where it has data; it is NaN when
    the turbine has data on fewer than ``min_valid`` of the day's 144 steps, or on fewer than ``min_steps`` gated
    steps (a calm day has no proxy). Downtime and derating are *not* filtered out (no status gate): a stopped turbine
    in partial-load wind keeps its ~0 power, which is the underperformance to detect. Unlabelled downtime (service,
    curtailment) therefore also shows as a deficit.

    Episodes. One row per *anomaly* event of a turbine in ``X``: ``cls`` = the event description, ``onset`` / ``end``
    = the dates of ``event_start`` / ``event_end`` (inclusive, on the farm clock), ``depth`` = the mean relative
    deficit against the fleet median over the event's days with a residual, -mean(y / median_j y_j - 1) (the peer
    residual of ``peer.peer_residuals`` with one group per farm and no gate, taken only on days with >= 3 turbines
    with data; > 0 = underperforming, NaN when no event day has a residual). CARE events mark the period *before*
    a reported fault, so a small or negative depth is expected for faults without a production signature.

    Parameters
    ----------
    farm : {"A", "B", "C"}
        Wind farm: A (5 turbines), B (9), C (13 of 22 kept; see ``load_care``).
    wind : (low, high)
        Fleet-median wind-speed band in m/s (inclusive) whose steps enter the daily mean.
    min_valid : fraction
        Minimum share of the day's 144 10-min steps with data for the turbine-day to count.
    min_steps : int
        Minimum number of gated steps with data for the turbine-day to count (6 = 1 h).
    root : directory
        ``data/external`` holding ``care/CARE_To_Compare.zip`` (read in place).

    Returns
    -------
    X, episodes
        ``X``: day x ("Values", unit "care<farm>.T<asset_id>"), float, one row per calendar day from the first to
        the last day with data (gaps are NaN). The unit names give one peer group per farm under the ``"string"``
        grouping of ``peer``. ``episodes``: ``episodes.EPISODE_COLUMNS`` (unit, cls, depth, onset, end), sorted by
        onset and unit.
    """
    power, speed = CARE_PEER_SENSORS[farm]
    x, _ = load_care(farm, features=[power, speed], root=root)
    units = {u: f"care{farm}.T{u.removeprefix('turbine-')}" for u in x.columns.get_level_values(1).unique()}
    p = x[power].astype(float)
    day = p.index.normalize()
    gated = p.where(x[speed].median(axis=1).between(*wind), axis=0)
    enough = (p.notna().groupby(day).sum() >= min_valid * _CARE_STEPS_PER_DAY) & (
        gated.notna().groupby(day).sum() >= min_steps
    )
    y = gated.groupby(day).mean().where(enough).rename(columns=units)
    y = y.reindex(pd.date_range(y.index.min(), y.index.max(), freq="D"))

    shift = {e: pd.Timedelta(d) for e, d in _CARE_SHIFT[farm].items()}
    with zipfile.ZipFile(_care_zip(root)) as archive:
        events = pd.read_csv(
            archive.open(f"CARE_To_Compare/Wind Farm {farm}/event_info.csv"),
            sep=";",
            parse_dates=["event_start", "event_end"],
        )
    events = events.rename(columns={"asset": "asset_id"})
    events = events[(events["event_label"] == "anomaly") & ~events["event_id"].isin(_CARE_OFF_CLOCK[farm])]
    offset = events["event_id"].map(shift).fillna(pd.Timedelta(0))
    peer = y.median(axis=1).where(y.notna().sum(axis=1) >= _CARE_MIN_PEERS)
    residual = y.div(peer.where(peer > 0), axis=0) - 1
    rows = []
    for event, delta in zip(events.itertuples(), offset, strict=True):
        unit = units.get(f"turbine-{event.asset_id}")
        if unit is None:
            continue
        onset, end = (event.event_start + delta).normalize(), (event.event_end + delta).normalize()
        deficit = -residual.loc[onset:end, unit].mean()  # NaN when no event day has a residual
        rows.append(
            {"unit": unit, "cls": str(event.event_description).strip(), "depth": deficit, "onset": onset, "end": end}
        )
    episodes = pd.DataFrame(rows, columns=EPISODE_COLUMNS).astype(
        {"depth": float, "onset": y.index.dtype, "end": y.index.dtype}
    )
    return pd.concat({"Values": y}, axis=1), episodes.sort_values(["onset", "unit"], ignore_index=True)


PVDAQ_DIR = "pvdaq"
"""PVDAQ (NREL, Deline et al. 2021; OEDI, CC BY 4.0) under ``root``; see scripts/fetch_pvdaq.py."""

PVDAQ_2107_RAW = ("2107_electrical_data_v1.csv", "2107_electrical_data_2024.csv", "2107_electrical_data_2025.csv")
"""Raw 2107 electrical files, oldest first (``_v1`` = the 2017-2023 file with the ``iinv`` header typo fixed)."""

PVDAQ_DAILY = "daily_energy.csv"
"""Daily file per system written by scripts/fetch_pvdaq.py: ``pvdaq/2107/<this>`` and ``pvdaq/9069/<this>``."""


LIT_SHARE = 0.01
"""A ``daily_energy`` slot is lit when some unit exceeds this share of the day's peak slot (fleet maximum)."""


@validated
def daily_energy(
    samples: pd.DataFrame,
    freq: str = "15min",
    min_valid: Fraction = 0.8,
    stuck_samples: PositiveInt | None = None,
) -> pd.DataFrame:
    """Integrate sampled power (or current) of a fleet to a daily total per unit, with gap and stuck-value QA.

    Samples are averaged into ``freq`` slots and each slot with data counts ``freq`` hours. Validity is judged
    over the day's *lit window*: from the first to the last slot in which any unit exceeds ``LIT_SHARE`` of the
    day's peak slot. Night slots therefore never count (some PVDAQ files log daylight rows only), while a
    logger gap at noon does. Pass the whole fleet (or one peer group) so that a unit producing nothing has its
    window set by its peers.

    Parameters
    ----------
    samples : DataFrame
        time x unit, naive local timestamps (the calendar day is the local day), interval averages or samples
        of a rate (kW, A). Negative values (night self-consumption, offsets) count as 0.
    freq : str
        Slot grid. Use the coarsest cadence in the data, so mixed 5/15-min logging integrates correctly.
    min_valid : float
        Days on which a unit has data in fewer than this share of the lit-window slots are NaN for that unit.
        Missing slots of a valid day add 0, so a unit can lose up to ``1 - min_valid`` of its window silently;
        logger gaps shared by the fleet cancel in peer ratios, unit-specific ones do not. Days without any lit
        slot (no data, or the whole fleet at zero) are NaN.
    stuck_samples : int or None
        If set, runs of at least this many identical *nonzero* consecutive samples are invalid (a frozen
        reading, e.g. PVDAQ 9069 strings repeating 10.27 A after sunset), before the lit window is found.
        Zeros are never stuck: a unit that produces nothing while its peers do is an outage, the signal.

    Returns
    -------
    DataFrame
        date x unit (index "date", midnight timestamps), the daily sum of ``rate x hours`` (kWh from kW,
        Ah from A).
    """
    x = samples.sort_index().astype(float).clip(lower=0)
    if stuck_samples is not None:
        run = x.ne(x.shift()).cumsum()
        size = pd.DataFrame({c: x[c].groupby(run[c]).transform("size") for c in x.columns}, index=x.index)
        x = x.mask((size >= stuck_samples) & (x > 0))
    slots = x.resample(freq).mean()
    day, window = _lit_window(slots)
    expected = window.groupby(day).sum()
    valid = slots.notna().where(window, False).groupby(day).sum().div(expected.where(expected > 0), axis=0)
    energy = slots.groupby(day).sum() * (pd.Timedelta(freq).total_seconds() / 3600)
    return energy.where(valid >= min_valid).rename_axis("date")


def _lit_window(slots: pd.DataFrame) -> tuple[pd.DatetimeIndex, pd.Series]:
    """(calendar day of each slot, slot inside the day's lit window) for ``daily_energy`` / ``daily_lit_peak``."""
    day = pd.DatetimeIndex(slots.index.to_numpy().astype("datetime64[D]"))
    level = slots.max(axis=1)
    lit = level > LIT_SHARE * level.groupby(day).transform("max")
    order = pd.Series(range(len(slots)), index=slots.index, dtype=float)
    lit_order = order.where(lit)
    window = (order >= lit_order.groupby(day).transform("min")) & (order <= lit_order.groupby(day).transform("max"))
    return day, window


@validated
def daily_lit_peak(samples: pd.DataFrame, freq: str = "15min") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per unit-day peak slot value and number of slots with data inside the fleet's lit window.

    Same slot grid and lit window as ``daily_energy`` (pass the same ``samples`` and ``freq``). It keeps the evidence
    that ``daily_energy`` discards on days below ``min_valid``: a stopped inverter that logs only a few zero readings
    has a NaN daily energy but a peak of 0 over a handful of slots.

    Returns
    -------
    peak, slots
        date x unit: the largest slot mean in the lit window (NaN without data) and the count of lit slots with data.
    """
    x = samples.sort_index().astype(float).clip(lower=0).resample(freq).mean()
    day, window = _lit_window(x)
    days = day.unique()
    lit, lit_day = x[window.to_numpy()], day[window.to_numpy()]
    peak = lit.groupby(lit_day).max().reindex(days).rename_axis("date")
    return peak, lit.notna().groupby(lit_day).sum().reindex(days, fill_value=0).rename_axis("date")


@validated
def pvdaq_2107_daily(
    raw_dir: DirectoryPath,
    files: Annotated[tuple[str, ...], Field(min_length=1)] = PVDAQ_2107_RAW,
    min_valid: Fraction = 0.8,
) -> pd.DataFrame:
    """Daily AC energy (kWh) of the 24 inverters of PVDAQ 2107 from the raw electrical files.

    Reads the ``inv_NN_ac_power`` channels (kW, interval averages, PST8PDT local time with DST) of ``files``
    (oldest first, default ``PVDAQ_2107_RAW``) in ``raw_dir``; timestamps present in several files keep the
    newest file's value (the 2024 and 2025 files overlap on 2024-02..11 with identical values). Then
    ``daily_energy(freq="15min", min_valid=min_valid)`` (2107 logs at 5 min, the slot grid makes partial
    15-min logging safe). No stuck-value rule: inverters clip at their 27.6 kW limit, which repeats values.

    Returns
    -------
    DataFrame
        date x unit "2107.invNN" (NN = 01..24), kWh.
    """
    parts = []
    for name in files:
        frame = pd.read_csv(
            raw_dir / name, index_col="measured_on", parse_dates=["measured_on"], usecols=_pvdaq_2107_power_cols
        )
        parts.append(frame.set_axis([f"2107.inv{c[4:6]}" for c in frame.columns], axis=1))
    power = pd.concat(parts)
    power = power[~power.index.duplicated(keep="last")]
    return daily_energy(power[sorted(power.columns)], freq="15min", min_valid=min_valid)


def _pvdaq_2107_power_cols(name: str) -> bool:
    return name == "measured_on" or (name.startswith("inv_") and "_ac_power_" in name)


@validated
def load_pvdaq_2107(root: Path = EXTERNAL_DIR) -> pd.DataFrame:
    """Load PVDAQ system 2107 ("Farm Solar Array", Arbuckle CA) as a fleet of 24 identical inverters.

    24 ABB TRIO-27.6-TL-OUTD-S1B string inverters on one fixed array (tilt 25 deg, azimuth 180 deg, Hyundai
    HiS-M310TI). The raw files cover 2017-11..2023-11 (``_v1``) and 2024-01..2025-12; which of them went into
    the daily table is recorded in ``pvdaq/SOURCE.json``. The metadata lists module groups of unequal size
    (19 x 120, 160, 200, 3 x 80 modules) without mapping them to inverters, but the inverters' median daily
    energies agree within -2 %..+1.3 % of the fleet median (2024-2025), so they behave as equally sized.

    The data are not clean: there are real, unlabelled outages (inv14 produced nothing from 2024-06-08 for
    111 days) and long partial losses near 1/3 and 2/3 (e.g. inv21 at ~33 % of its peers from 2025-08-22).
    Treat them as real anomalies when injecting episodes (exclude or mask them), see the fetch report.

    Parameters
    ----------
    root : directory
        ``data/external`` holding ``pvdaq/2107/daily_energy.csv`` (scripts/fetch_pvdaq.py).

    Returns
    -------
    DataFrame
        date x ("Values", unit "2107.invNN"), daily AC energy in kWh; NaN = data in fewer than 80 % of the
        fleet's lit 15-min slots that day (``daily_energy``). One peer group ("2107") for ``groups="string"``.
    """
    path = root / PVDAQ_DIR / "2107" / PVDAQ_DAILY
    return _read_pvdaq_daily(_fetch(path, root, "fetch_pvdaq.py", "--system", "2107"))


@validated
def load_pvdaq_9069(root: Path = EXTERNAL_DIR) -> pd.DataFrame:
    """Load the fetched subset of PVDAQ system 9069 (Simon Solar Farm, GA) as string channels in combiner groups.

    9069 has 2,522 string-current channels in 207 combiner boxes (9-13 channels each; fixed tilt 20 deg,
    azimuth 180 deg, 19 multi-Si modules per string, 295 W or 300 W modules), logged every 15 min from
    2016-02 to 2022-07. scripts/fetch_pvdaq.py fetches a subset of combiners (see ``SOURCE.json``) and
    integrates each channel with ``daily_energy(freq="15min", stuck_samples=4)``: a nonzero current frozen
    for 1 h or more is invalid, then days below 80 % valid slots are NaN.

    Parameters
    ----------
    root : directory
        ``data/external`` holding ``pvdaq/9069/daily_energy.csv``.

    Returns
    -------
    DataFrame
        date x ("Values", unit "<inverter>.<combiner>.<input>", e.g. "01.02.07"), daily charge in **Ah**
        (sum of current x hours), not kWh: all channels of a combiner share its bus voltage, so within-combiner
        peer ratios of Ah equal ratios of energy. ``groups="string"`` groups by combiner ("01.02").
    """
    path = root / PVDAQ_DIR / "9069" / PVDAQ_DAILY
    return _read_pvdaq_daily(_fetch(path, root, "fetch_pvdaq.py", "--system", "9069"))


def _read_pvdaq_daily(path: Path) -> pd.DataFrame:
    daily = pd.read_csv(path, index_col="date", parse_dates=["date"])
    daily.columns = daily.columns.astype(str)
    return pd.concat({"Values": daily.astype(float)}, axis=1).sort_index()


HOT_DIR = "hill_of_towie"
"""Hill of Towie subset under ``root`` (Zenodo record 22662930, CC BY 4.0; see scripts/fetch_hill_of_towie.py)."""

HOT_TURBINES = tuple(f"T{i:02d}" for i in range(1, 22))
"""The 21 Siemens SWT-2.3-VS-82 turbines; SCADA ``StationId`` = 2304509 + turbine number."""

HOT_RATED_KW = 2300.0
_HOT_STATION0 = 2304509
_HOT_PERIOD = pd.Timedelta("10min")
_HOT_PER_DAY = 144
_HOT_MIN_COVERAGE = 0.5  # share of a day's 144 periods that must be valid for a "Values" entry
_HOT_MIN_MATCHED_KWH = HOT_RATED_KW  # fleet-median energy over those periods, below = calm day, ratio too noisy
_HOT_LIMIT_SLACK = 0.1  # a power limit counts as not binding when it is >= 10 % of rated above the peer median
_HOT_DOWN_READY_S = 300  # a period is "down" when the turbine was ready to operate for less than half of it
_HOT_DOWN_MERGE = 6  # down runs separated by <= 1 h of readiness are one episode (published default)
_HOT_STOP_CAUSE = {  # SCADA stop-cause timers (s per period) -> episode class, in tie-break order
    "wtc_ScTurSto_timeon": "fault",
    "wtc_ScGrdSto_timeon": "grid",
    "wtc_ScEnvSto_timeon": "environment",
    "wtc_ScComSto_timeon": "commanded",
}
# TuneUp (pitch) validation campaign, Zenodo record description: 8 test turbines from 2024-03-14, T21 from
# 2024-05-02, ending at the end of August 2024. Not in any data file, hence spelled out here.
_HOT_TUNEUP = {t: "2024-03-14" for t in ("T02", "T03", "T06", "T08", "T09", "T13", "T16", "T20")} | {
    "T21": "2024-05-02"
}
_HOT_TUNEUP_END = pd.Timestamp("2024-08-31")

HotYear = Annotated[int, Field(ge=2016, le=2026)]


def _hot_unit(station: pd.Series) -> pd.Series:
    return "hot.T" + (station - _HOT_STATION0).astype(int).map("{:02d}".format)


HOT_HELDOUT = "heldout_hot_2016"
"""Directory under ``EXTERNAL_DIR`` holding the held-out Hill of Towie years 2016-2019 (``<this>/hill_of_towie``)."""

HOT_WITHHELD = "heldout_hot_2025"
"""Directory under ``EXTERNAL_DIR`` holding the withheld validation year 2025 (``<this>/hill_of_towie``)."""

_HOT_ROOT_YEARS = {".": set(range(2020, 2025)), HOT_HELDOUT: set(range(2016, 2020)), HOT_WITHHELD: {2025}}
"""Hill of Towie years each root under ``EXTERNAL_DIR`` holds; no root is ever fetched a year it does not hold."""


def _hot_known(root: Path) -> set[int] | None:
    try:
        return _HOT_ROOT_YEARS.get(str(Path(root).resolve().relative_to(EXTERNAL_DIR.resolve())))
    except ValueError:  # a root outside EXTERNAL_DIR
        return None


def _hot_found(root: Path) -> set[int]:
    return {int(p.name[6:10]) for p in (root / HOT_DIR).glob("scada_*.csv.gz")}


def _hot_years(root: Path, years: list[int] | None) -> list[int]:
    known = _hot_known(root)
    wanted = (known or set()) if years is None else set(years)
    if known is not None:  # the withheld year never lands among the development years, nor the reverse
        wanted &= known
    if missing := sorted(wanted - _hot_found(root)):
        _run_fetch("fetch_hill_of_towie.py", root, "--years", *map(str, missing), exact=True)
    found = sorted(_hot_found(root))
    if years is None:  # a known root must hold all its years; any other root, whatever is there
        years = found if known is None else sorted(known)
    years = sorted(years)
    if not years or set(years) - set(found):
        raise FileNotFoundError(
            f"Hill of Towie years {sorted(set(years) - set(found)) or years} not in {root / HOT_DIR}"
        )
    return years


def _hot_scada(root: Path, years: list[int]) -> dict[str, pd.DataFrame]:
    """field -> period start x unit on a complete 10-min grid (missing rows NaN)."""
    raw = pd.concat(pd.read_csv(root / HOT_DIR / f"scada_{y}.csv.gz") for y in years)
    raw["TimeStamp"] = pd.to_datetime(raw["TimeStamp"], format="ISO8601")  # 2024-08 has date-only midnights
    raw = raw.drop_duplicates(["TimeStamp", "StationId"], keep="last")  # month and year files share their edge
    raw["start"] = raw.pop("TimeStamp") - _HOT_PERIOD  # SCADA stamps the period end
    raw["unit"] = _hot_unit(raw.pop("StationId"))
    grid = pd.date_range(raw["start"].min(), raw["start"].max(), freq=_HOT_PERIOD)
    units = sorted(raw["unit"].unique())
    wide = raw.pivot(index="start", columns="unit")
    return {
        f: wide[f].reindex(index=grid, columns=units).astype(float) for f in wide.columns.get_level_values(0).unique()
    }


def _hot_daily(scada: dict[str, pd.DataFrame]) -> pd.DataFrame:
    power, ready = scada["wtc_ActPower_mean"], scada["wtc_ScReToOp_timeon"] >= 600
    ref = scada["wtc_PowerRef_endvalue"]
    limit = ref.where(~(ref.shift(1) < ref), ref.shift(1))  # lower setpoint of the period's start and end
    quorum = (power.shape[1] + 1) // 2
    free = ready & (limit >= HOT_RATED_KW) & power.notna()
    typical = power.where(free).median(axis=1).where(free.sum(axis=1) >= quorum)
    # a limited period counts when its setpoint is well above what an unlimited peer produced (limit not binding)
    slack = limit.sub(typical, axis=0) >= _HOT_LIMIT_SLACK * HOT_RATED_KW
    valid = ready & power.notna() & ((limit >= HOT_RATED_KW) | slack)
    median = power.where(valid).median(axis=1).where(valid.sum(axis=1) >= quorum)
    matched = valid & median.notna().to_numpy()[:, None]
    day = pd.Series(power.index).dt.normalize().to_numpy()
    own = power.where(matched).groupby(day).sum()
    fleet = matched.mul(median, axis=0).groupby(day).sum()
    coverage = matched.groupby(day).sum() / _HOT_PER_DAY
    ok = (coverage >= _HOT_MIN_COVERAGE) & (fleet / 6 >= _HOT_MIN_MATCHED_KWH)
    features = {
        "Values": (own / fleet).where(ok),
        "Energy": (power / 6).groupby(day).sum(min_count=1),
        "Coverage": coverage,
        "WindSpeed": scada["wtc_AcWindSp_mean"].groupby(day).mean(),
    }
    return pd.concat(features, axis=1).rename_axis(index=None, columns=[None, None]).astype("float64")


def _hot_downtime(
    scada: dict[str, pd.DataFrame],
    min_hours: float = 24.0,
    merge_hours: float = 1.0,
    dominance: Literal["plurality", "majority"] = "plurality",
) -> list[dict]:
    merge = round(merge_hours * _HOT_DOWN_MERGE)  # periods; 1 h = 6 (published)
    ready = scada["wtc_ScReToOp_timeon"]
    rows = []
    for unit in ready.columns:
        # down periods; runs separated by <= _HOT_DOWN_MERGE ready (or absent) periods are one episode
        idx = np.flatnonzero((ready[unit] < _HOT_DOWN_READY_S).to_numpy())
        if not len(idx):
            continue
        gaps = np.flatnonzero(np.diff(idx) > merge + 1)
        starts, stops = idx[np.r_[0, gaps + 1]], idx[np.r_[gaps, len(idx) - 1]]
        for a, b in zip(starts, stops, strict=True):
            if (b - a + 1) * _HOT_PERIOD <= pd.Timedelta(hours=min_hours):
                continue
            span = slice(a, b + 1)
            cause = pd.Series({c: np.nansum(scada[f][unit].to_numpy()[span]) for f, c in _HOT_STOP_CAUSE.items()})
            cls = str(cause.idxmax()) if cause.max() > 0 else "unavailable"  # ties: first in _HOT_STOP_CAUSE
            if dominance == "majority" and cls == "fault" and cause["fault"] < 0.5 * cause.sum():
                cls = "mixed"  # fault plurality without majority: neither a fault nor commanded; exempt downstream
            depth = 1 - np.nanmean(ready[unit].to_numpy()[span]) / 600
            onset, end = ready.index[a].normalize(), ready.index[b].normalize()
            rows.append({"unit": unit, "cls": cls, "depth": depth, "onset": onset, "end": end})
    return rows


def _hot_upgrades(root: Path, last: pd.Timestamp) -> list[dict]:
    aero = pd.read_csv(root / HOT_DIR / "Hill_of_Towie_AeroUp_install_dates.csv", parse_dates=[1, 2])
    rows = [
        {"unit": f"hot.{t}", "cls": "upgrade", "depth": np.nan, "onset": onset, "end": last}
        for t, onset in zip(aero.iloc[:, 0], aero.iloc[:, 1], strict=True)
    ]
    rows += [
        {
            "unit": f"hot.{t}",
            "cls": "tuneup",
            "depth": np.nan,
            "onset": pd.Timestamp(d),
            "end": min(_HOT_TUNEUP_END, last),
        }
        for t, d in _HOT_TUNEUP.items()
    ]
    return rows


@validated
def load_hill_of_towie(
    years: list[HotYear] | None = None,
    root: Path = EXTERNAL_DIR,
    merge_hours: Annotated[float, Field(ge=1 / 6)] = 1.0,
    dominance: Literal["plurality", "majority"] = "plurality",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Hill of Towie (Clerc and Lingkan 2025; 21 Siemens SWT-2.3 turbines) as a daily fleet with real events.

    The real labels are dated, unit-specific *step changes*: the AeroUp retrofit raised one turbine's power
    curve (T13 alone in Sep 2021, the other 20 staggered from Jul 2022 to May 2023) and the TuneUp pitch
    campaign (9 turbines, Mar-Aug 2024). Both are **gains** relative to the not-yet-upgraded peers, so they need
    a two-sided or upper detector; their size is not given in the dataset (``depth`` NaN).

    Parameters
    ----------
    years : list of int or None
        SCADA years to load (files ``scada_<year>.csv.gz``); None loads every year present.
    root : directory
        ``data/external`` holding ``hill_of_towie/`` from scripts/fetch_hill_of_towie.py.
    merge_hours : float
        Downtime runs separated by at most this many hours of readiness are one run (default 1, published).
    dominance : {"plurality", "majority"}
        "plurality" (published): the class is the stop-cause timer with the most seconds. "majority": a run whose
        fault timer leads but holds under 50 % of the summed stop-cause seconds gets ``cls="mixed"`` (exempt).

    Returns
    -------
    X, events
        ``X``: day x (feature, unit "hot.T01".."hot.T21"), float, one peer group ("hot"); days are UTC dates of
        the 10-min period *starts* (SCADA stamps the period end). Features:

        - ``"Values"``: matched-availability production ratio, sum_t P_i,t / sum_t M_t over the day's periods t
          in which turbine i was ready to operate the whole period and had no power limit (setpoint
          ``wtc_PowerRef`` = 2300 kW at the start and end of the period), and M_t, the median power of the
          turbines valid at t, is taken over at least half the fleet. It is a power-curve-free peer ratio
          (~1): weather and fleet-wide curtailment cancel, downtime and limited periods do not count against
          the unit. NaN when fewer than 50 % of the day's periods are valid or the matched fleet-median
          energy is below 2.3 MWh (calm days). ``peer_residuals(X, groups="fleet")`` turns it into r - 1;
          gate on ``"Energy"``, not on ``"Values"``, since its fleet median is ~1 every day.
        - ``"Energy"``: daily energy (kWh, sum of 10-min mean power / 6), downtime and curtailment included.
        - ``"Coverage"``: share of the day's periods counted in ``"Values"``.
        - ``"WindSpeed"``: daily mean nacelle wind speed (m/s, active sensor). AeroUp changes the rotor flow,
          so the nacelle transfer function may shift with the upgrade; prefer ``"Values"``.

        ``events``: ``episodes.EPISODE_COLUMNS`` (unit, cls, depth, onset, end), onset/end inclusive dates:

        - ``cls="upgrade"``: AeroUp, onset = first date of the AeroUp works
          (``Hill_of_Towie_AeroUp_install_dates.csv``), end = last loaded day (persistent). The works span
          6 days to 9 months per turbine (T06, T07, T10, T11, T12, T15, T16, T20 finished in Apr-May 2023), so
          the gain may build up until the last works date in that file.
        - ``cls="tuneup"``: TuneUp, onset 2024-03-14 (T21: 2024-05-02), end 2024-08-31.
        - downtime: maximal runs of 10-min periods in which the turbine was ready for < 50 % of the period
          (runs merged across <= 1 h of readiness) lasting more than one day; cls = the SCADA stop-cause timer
          with the most seconds over the run (``wtc_ScTurSto`` "fault", ``ScGrdSto`` "grid", ``ScEnvSto``
          "environment", ``ScComSto`` "commanded"; none set: "unavailable"); depth = mean not-ready share.
          Commanded stops include the upgrade works themselves.

        Events whose onset lies outside the loaded days are dropped (e.g. all AeroUp rows when loading 2024
        only). Absent 10-min rows are NaN, never "down". The alarm log is in ``load_hill_of_towie_alarms``.
    """
    root = Path(root)
    years = _hot_years(root, years)
    scada = _hot_scada(root, years)
    x = _hot_daily(scada).loc[f"{years[0]}-01-01" : f"{years[-1]}-12-31"]  # the edge period of the year before
    first, last = x.index[0], x.index[-1]
    rows = [
        r
        for r in _hot_upgrades(root, last) + _hot_downtime(scada, 24.0, merge_hours, dominance)
        if first <= r["onset"] <= last
    ]
    events = pd.DataFrame(rows, columns=EPISODE_COLUMNS).astype({"depth": float})
    events["onset"], events["end"] = pd.to_datetime(events["onset"]), pd.to_datetime(events["end"])
    return x, events.sort_values(["onset", "unit", "cls"], ignore_index=True)


@validated
def load_hill_of_towie_alarms(years: list[HotYear] | None = None, root: Path = EXTERNAL_DIR) -> pd.DataFrame:
    """Return the Hill of Towie alarm log (``tblAlarmLog``) of the loaded years.

    Columns: unit ("hot.T01".."hot.T21"), code, on, off (NaT = no end logged, ~75 % of rows: momentary events),
    and description / stopping from ``Hill_of_Towie_alarms_description.csv``, which documents only 12 codes
    (NaN for the rest). Rows of other stations (substation, grid meters) are dropped.
    """
    root = Path(root)
    log = pd.concat(pd.read_csv(root / HOT_DIR / f"alarms_{y}.csv.gz") for y in _hot_years(root, years))
    for col in ("TimeOn", "TimeOff"):
        log[col] = pd.to_datetime(log[col], format="ISO8601")
    log = log[log["StationNr"].between(_HOT_STATION0 + 1, _HOT_STATION0 + len(HOT_TURBINES))].drop_duplicates()
    lookup = pd.read_csv(root / HOT_DIR / "Hill_of_Towie_alarms_description.csv")
    lookup.columns = ["code", "description", "stopping"]
    lookup["description"] = lookup["description"].str.strip(" :")
    out = pd.DataFrame(
        {"unit": _hot_unit(log["StationNr"]), "code": log["Alarmcode"], "on": log["TimeOn"], "off": log["TimeOff"]}
    )
    out = out.merge(lookup.astype({"stopping": "boolean"}), on="code", how="left")
    return out.sort_values(["on", "unit"], ignore_index=True)


# ─── Real-label benchmark set ────────────────────────────────────────────────────────────────────────────────────


class RealLabels(NamedTuple):
    """A real-label benchmark: fleet, objective episodes and a lost-energy proxy (see each loader for the rules).

    ``X``: time x ("Values", unit), unit names "<group>.<member>" so ``peer_residuals(groups="string")`` makes one
    peer group per site / farm. ``episodes``: ``episodes.EPISODE_COLUMNS``, disjoint per unit, onset / end inclusive.
    ``lost_energy``: time x unit, >= 0, no NaN, nonzero only on labelled days (all zero where it is undefined).
    """

    X: pd.DataFrame
    episodes: pd.DataFrame
    lost_energy: pd.DataFrame


def _runs(flag: np.ndarray, valid: np.ndarray | None = None) -> list[tuple[int, int]]:
    """(first, last) positions of maximal runs of ``flag``; rows with ``valid`` False neither flag nor break a run."""
    pos = np.arange(len(flag)) if valid is None else np.flatnonzero(valid)
    f = np.asarray(flag, dtype=bool)[pos].astype(int)
    edges = np.diff(np.concatenate([[0], f, [0]]))
    return [
        (int(pos[a]), int(pos[b - 1]))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
    ]


def _episode_frame(rows: list[dict], index: pd.Index) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=EPISODE_COLUMNS).astype({"depth": float})
    for col in ("onset", "end"):
        table[col] = pd.to_datetime(table[col]).astype(index.dtype)
    return table.sort_values(["onset", "unit", "cls"], ignore_index=True)


def _merge_shared_days(rows: list[dict]) -> list[dict]:
    """Merge episodes of one unit whose (inclusive) date spans share a day; depth = day-weighted mean."""
    out: list[dict] = []
    for r in sorted(rows, key=lambda r: (r["unit"], r["onset"])):
        prev = out[-1] if out else None
        if prev is not None and prev["unit"] == r["unit"] and r["onset"] <= prev["end"]:
            n0, n1 = (prev["end"] - prev["onset"]).days + 1, (r["end"] - r["onset"]).days + 1
            prev["depth"] = (prev["depth"] * n0 + r["depth"] * n1) / (n0 + n1)
            prev["end"] = max(prev["end"], r["end"])
        else:
            out.append(dict(r))
    return out


def _lost_on(episodes: pd.DataFrame, deficit: pd.DataFrame) -> pd.DataFrame:
    """``deficit`` (clipped >= 0, NaN -> 0) on the days inside an episode of the unit, 0 elsewhere."""
    lost = pd.DataFrame(0.0, index=deficit.index, columns=deficit.columns)
    d = deficit.clip(lower=0).fillna(0.0)
    for unit, onset, end in zip(episodes["unit"], episodes["onset"], episodes["end"], strict=True):
        lost.loc[onset:end, unit] = d.loc[onset:end, unit]
    return lost


def _production_days(m: pd.Series, daylight_share: float, daylight_window: int) -> np.ndarray:
    """Days on which the fleet median ``m`` exceeds ``daylight_share`` x its centred rolling max (not fleet-dark)."""
    return (m > daylight_share * m.rolling(daylight_window, center=True, min_periods=1).max()).to_numpy()


def _outage_rows(v: pd.DataFrame, zero_share: float, day: np.ndarray, m: pd.Series | None = None) -> list[dict]:
    """``cls="outage"`` rows: maximal runs of production days ``day`` with v < ``zero_share`` x the fleet median.

    ``m`` = the fleet median (default: of ``v``). NaN unit-days and non-production days neither flag nor break a run;
    depth = 1 - mean(v / median) over the flagged days of the run (~1).
    """
    m = v.median(axis=1) if m is None else m
    ratio = v.div(m.where(m > 0), axis=0)
    rows = []
    for unit in v.columns:
        valid = v[unit].notna().to_numpy() & day
        zero = (v[unit] < zero_share * m).to_numpy()
        for a, b in _runs(zero, valid):
            hit = valid[a : b + 1] & zero[a : b + 1]
            depth = 1 - float(np.mean(ratio[unit].to_numpy()[a : b + 1][hit]))
            rows.append({"unit": unit, "cls": "outage", "depth": depth, "onset": v.index[a], "end": v.index[b]})
    return rows


PVDAQ_ZERO_SHARE = 0.01
"""``pvdaq_2107_labels``: a unit-day is a zero-output day below this share of the fleet median (~1.8 kWh of ~180)."""


@validated
def pvdaq_2107_labels(
    zero_share: Fraction = PVDAQ_ZERO_SHARE,
    daylight_share: Fraction = 0.1,
    daylight_window: PositiveInt = 31,
    partial_ratio: Fraction = 0.8,
    partial_days: PositiveInt = 14,
    root: Path = EXTERNAL_DIR,
) -> RealLabels:
    """PVDAQ 2107 (24 inverters, 2017-11..2025-12) with objective outage labels and SILVER partial-loss labels.

    Let m_t be the fleet median daily energy (over inverters with data). A day is a *production day* when
    m_t > ``daylight_share`` x the centred ``daylight_window``-day rolling max of m (so fleet-wide dark days,
    snow, grid or logger outages never label a unit). Rows that are NaN for the unit or not production days
    neither flag nor break a run.

    - ``cls="outage"`` (objective, headline): maximal runs of production days with E_i,t < ``zero_share`` x m_t
      (zero output while the fleet produces), any length >= 1 day. depth = 1 - mean(E_i / m) over the run (~1).
    - ``cls="silver_partial"`` (NOT objective; for sensitivity only): maximal runs of >= ``partial_days``
      non-outage production days with E_i / m < ``partial_ratio`` x the unit's whole-period median of E_i / m
      (the E12 cleaning rule; zero-output days break the run). It is a peer-ratio rule, so it is circular for a
      peer-residual detector and uses the whole period (not causal). depth = 1 - mean(ratio / base).

    ``lost_energy`` = max(m_t - E_i,t, 0) kWh on the labelled days of both classes (filter by ``cls`` first).
    """
    X = load_pvdaq_2107(root=root)
    v = X["Values"]
    m = v.median(axis=1)
    day = _production_days(m, daylight_share, daylight_window)
    ratio = v.div(m.where(m > 0), axis=0)
    base = ratio.median()
    rows = _outage_rows(v, zero_share, day)
    for unit in v.columns:
        valid = v[unit].notna().to_numpy() & day
        zero = (v[unit] < zero_share * m).to_numpy()
        low = (ratio[unit] < partial_ratio * base[unit]).to_numpy() & ~zero
        for a, b in _runs(low, valid):  # zero-output days are valid and unflagged: they break
            hit = valid[a : b + 1] & low[a : b + 1]
            if hit.sum() >= partial_days:
                depth = 1 - float(np.mean(ratio[unit].to_numpy()[a : b + 1][hit])) / base[unit]
                rows.append(
                    {"unit": unit, "cls": "silver_partial", "depth": depth, "onset": v.index[a], "end": v.index[b]}
                )
    episodes = _episode_frame(rows, v.index)
    return RealLabels(X, episodes, _lost_on(episodes, -v.sub(m, axis=0)))


def _hot_pick(root: Path, years: list[int] | None) -> list[int]:
    """Years of ``years`` (None: all) that ``root`` holds, fetching only those."""
    known = _hot_known(root)
    if years is None:
        return _hot_years(root, None)
    if known is None:
        return [y for y in sorted(_hot_found(root)) if y in years]
    wanted = sorted(set(years) & known)
    return _hot_years(root, wanted) if wanted else []


def _hot_scada_roots(roots: list[Path], years: list[int] | None) -> dict[str, pd.DataFrame]:
    picks = [(r, _hot_pick(r, years)) for r in roots]
    parts = [_hot_scada(r, ys) for r, ys in picks if ys]
    if not parts or (years is not None and set(years) - {y for _, ys in picks for y in ys}):
        raise FileNotFoundError(f"Hill of Towie years {years} not all found in {roots}")
    out = {}
    for field in parts[0]:
        frame = pd.concat([p[field] for p in parts]).sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]  # the edge period shared by adjacent roots
        out[field] = frame.reindex(pd.date_range(frame.index[0], frame.index[-1], freq=_HOT_PERIOD))
    return out


@validated
def hill_of_towie_fault_labels(
    years: list[HotYear] | None = None,
    roots: Annotated[list[Path], Field(min_length=1)] | None = None,
    min_valid: Fraction = 0.8,
    min_hours: Annotated[float, Field(gt=0)] = 24.0,
    merge_hours: Annotated[float, Field(ge=1 / 6)] = 1.0,
    dominance: Literal["plurality", "majority"] = "plurality",
) -> RealLabels:
    """Hill of Towie daily energy with **fault-class** SCADA downtime episodes (objective; not peer-derived).

    Episodes are the downtime runs of ``load_hill_of_towie`` (turbine ready < 50 % of each 10-min period, runs
    merged across <= 1 h, longer than one day), kept only when the turbine stop-cause timer ``wtc_ScTurSto``
    ("fault") has the most seconds over the run. Commanded (incl. upgrade works), grid, environment and
    unavailable (no timer) runs are dropped. depth = mean not-ready share over the run (~1: a full stop). Two fault
    runs of a turbine on the same date (split by > 1 h of readiness) are one episode, so episodes stay disjoint.

    Parameters
    ----------
    years : list of int or None
        Years to load from each root (None: every ``scada_<year>.csv.gz`` present). Runs crossing a year or root
        boundary stay one run because all years are joined on one 10-min grid first.
    roots : list of directories or None
        ``data/external``-like directories each holding ``hill_of_towie/``. None: ``EXTERNAL_DIR`` (2020-2024)
        plus ``EXTERNAL_DIR / HOT_HELDOUT`` (2016-2019), each fetched on first use.
    min_valid : fraction
        A turbine-day is NaN when fewer than this share of its 144 periods are present in the SCADA file.
    min_hours : float
        A downtime run must last longer than this many hours to be an episode (default 24: "longer than one day").
    merge_hours : float
        Downtime runs separated by at most this many hours of readiness are one run (default 1, published).
    dominance : {"plurality", "majority"}
        "plurality" (published): fault when the fault timer has the most seconds. "majority": also at least 50 % of
        the run's summed stop-cause seconds; otherwise the run is not a fault episode.

    Returns
    -------
    RealLabels
        ``X``: day x ("Values", unit "hot.Tnn"), daily energy in kWh (sum of 10-min mean power / 6; downtime and
        curtailment included, so a stop is a deficit), UTC dates of period starts. One peer group ("hot").
        ``lost_energy`` = max(fleet median - own, 0) kWh on fault-episode days.
    """
    if roots is None:
        roots = [EXTERNAL_DIR, EXTERNAL_DIR / HOT_HELDOUT]
    scada = _hot_scada_roots([Path(r) for r in roots], years)
    power = scada["wtc_ActPower_mean"]
    day = pd.Series(power.index).dt.normalize().to_numpy()
    energy = (power / 6).groupby(day).sum(min_count=1)
    present = power.notna().groupby(day).sum() >= min_valid * _HOT_PER_DAY
    first, last = energy.index[0], energy.index[-1]
    if power.index[0] != first:  # the edge period of the year before (SCADA stamps the period end)
        first += pd.Timedelta("1D")
    v = energy.where(present).loc[first:last]
    rows = [
        r
        for r in _hot_downtime(scada, min_hours, merge_hours, dominance)
        if r["cls"] == "fault" and first <= r["onset"] <= last
    ]
    episodes = _episode_frame(_merge_shared_days(rows), v.index)
    episodes["end"] = episodes["end"].clip(upper=last)
    lost = _lost_on(episodes, -v.sub(v.median(axis=1), axis=0))
    return RealLabels(pd.concat({"Values": v}, axis=1).rename_axis(index=None), episodes, lost)


_CARE_STATUS_NAME = {1: "derated", 3: "service", 4: "downtime", 5: "other"}  # README status_type_id


def _care_status_steps(farm: str, root: Path) -> dict[str, pd.Series]:
    """unit "care<farm>.T<id>" -> 10-min step -> abnormal status code (max over covering windows), -1 = normal."""
    prefix = f"CARE_To_Compare/Wind Farm {farm}/"
    shift = {e: pd.Timedelta(d) for e, d in _CARE_SHIFT[farm].items()}
    with zipfile.ZipFile(_care_zip(root)) as archive:
        events = pd.read_csv(archive.open(prefix + "event_info.csv"), sep=";").rename(columns={"asset": "asset_id"})
        events = events[~events["event_id"].isin(_CARE_OFF_CLOCK[farm])]
        out = {}
        for asset, group in events.sort_values("asset_id").groupby("asset_id"):
            codes = []
            for event_id in sorted(group["event_id"]):
                w = pd.read_csv(
                    archive.open(f"{prefix}datasets/{event_id}.csv"),
                    sep=";",
                    usecols=["time_stamp", "status_type_id"],
                    index_col="time_stamp",
                    parse_dates=["time_stamp"],
                )["status_type_id"]
                codes.append(w.set_axis(w.index + shift.get(event_id, pd.Timedelta(0))))
            s = pd.concat(codes)
            out[f"care{farm}.T{asset}"] = s.where(~s.isin(_CARE_NORMAL_STATUS), -1).groupby(level=0).max()
    return out


@validated
def care_status_labels(
    farm: Literal["A", "B", "C"],
    down_share: Fraction = 0.5,
    min_days: PositiveInt = 1,
    root: Path = EXTERNAL_DIR,
) -> RealLabels:
    """CARE farm daily production proxy (``care_peer_fleet``) with objective SCADA status-downtime episodes.

    A turbine-day is *down* when at least ``down_share`` of the day's 144 10-min steps carry an abnormal
    ``status_type_id`` (not 0 normal / 2 idling, in any window covering the step; the ``load_care(label="status")``
    mask, steps without data count as normal). Episodes are maximal runs of consecutive down calendar days lasting
    at least ``min_days`` (1: the E12/E17 set; 2: the multi-day variant). cls = "status_<name>" of the abnormal code
    with the most steps over the run (derated / service / downtime / other). depth = mean of -(y / median_j y_j - 1)
    over the run's days with >= 3 turbines with a proxy (NaN when none). Farm A's status comes from the operator
    logbook (the dataset says: only for filtering training data).

    Returns
    -------
    RealLabels
        ``X`` exactly as ``care_peer_fleet(farm)`` (day x ("Values", "care<farm>.T<id>"), mean power as a fraction
        of rated over the wind-gated steps; one peer group per farm). ``lost_energy`` = max(fleet median - own, 0)
        on episode days, in rated-power fractions of the gated mean (a proxy, not kWh).
    """
    X, _ = care_peer_fleet(farm, root=root)
    v = X["Values"]
    peer = v.median(axis=1).where(v.notna().sum(axis=1) >= _CARE_MIN_PEERS)
    deficit = -(v.div(peer.where(peer > 0), axis=0) - 1)
    rows = []
    for unit, code in _care_status_steps(farm, Path(root)).items():  # the same turbines as X
        counts = pd.get_dummies(code[code >= 0]).groupby(code[code >= 0].index.normalize()).sum()
        counts = counts.reindex(v.index, fill_value=0)
        down = (counts.sum(axis=1) >= down_share * _CARE_STEPS_PER_DAY).to_numpy()
        for a, b in _runs(down):
            if b - a + 1 < min_days:
                continue
            onset, end = v.index[a], v.index[b]
            name = _CARE_STATUS_NAME.get(int(counts.iloc[a : b + 1].sum().idxmax()), "other")
            depth = deficit.loc[onset:end, unit].mean()
            rows.append({"unit": unit, "cls": f"status_{name}", "depth": depth, "onset": onset, "end": end})
    episodes = _episode_frame(rows, v.index)
    return RealLabels(X, episodes, _lost_on(episodes, -v.sub(peer, axis=0)))


LEAD_DIR = "lead"
"""LEAD1.0 under ``root`` (labels unlicensed: evaluate and cite only, never redistribute); scripts/fetch_lead.py."""

LEAD_ZIP = "lead1.0-small.zip"
"""The authors' LEAD1.0 subset (200 buildings, 2016, hourly) in ``root / LEAD_DIR``, read in place."""

LEAD_METADATA = "bdg2_metadata.csv"
"""Building Data Genome 2 metadata (CC BY-SA 4.0) in ``root / LEAD_DIR``: GEPIII building -> site, floor area."""


@validated
def load_lead(
    freq: Literal["h", "D"] = "D",
    scale: Literal["raw", "area"] = "area",
    min_valid: Fraction = 0.8,
    min_hours: PositiveInt = 1,
    root: Path = EXTERNAL_DIR,
) -> RealLabels:
    """LEAD1.0 (Gulati and Arjunan 2022): 200 building electricity meters, 2016, with the human per-hour labels.

    Buildings are grouped by GEPIII site (unit "lead<site:02d>.b<building_id:04d>", 14 sites of 1-52 buildings);
    they are *not* identical units (offices, schools, dorms, ... of very different size), so peer ratios are much
    noisier than in a PV or wind fleet. Missing readings (107,653 hours, never labelled anomalous) are NaN.

    Parameters
    ----------
    freq : {"h", "D"}
        "h": the hourly readings (kWh). "D": daily sums (local site time), NaN on days with fewer than
        ``min_valid`` x 24 readings.
    scale : {"raw", "area"}
        "area" divides by the BDG2 floor area (kWh / m2); "raw" keeps kWh (GEPIII site 0 meters are in kBTU).
    min_valid : fraction
        Daily mode: minimum share of the day's 24 hours with a reading.
    min_hours : int
        Daily mode: a day is labelled when at least this many of its hours are labelled anomalous.

    Returns
    -------
    RealLabels
        ``episodes``: maximal runs of labelled hours (``freq="h"``) or labelled days (``"D"``); cls = "dip" when
        the mean labelled reading is below the building's median unlabelled reading, else "spike"; depth =
        1 - mean labelled reading / that median (> 0 = lower consumption). Labels are mostly short (median run 2 h,
        90 % <= 21 h): point anomalies, not persistent deficits. ``lost_energy`` is undefined for consumption
        meters and is all zero (energy-weighted recall is then NaN).
    """
    lead = Path(root) / LEAD_DIR
    with zipfile.ZipFile(_fetch(lead / LEAD_ZIP, Path(root), "fetch_lead.py")) as archive:
        raw = pd.read_csv(archive.open("lead1.0-small.csv"), parse_dates=["timestamp"])
    meta_path = _fetch(lead / LEAD_METADATA, Path(root), "fetch_lead.py")
    meta = pd.read_csv(meta_path, usecols=["building_id_kaggle", "site_id_kaggle", "sqm"])
    meta = meta.dropna(subset=["building_id_kaggle"]).set_index(meta["building_id_kaggle"].dropna().astype(int))
    ids = sorted(raw["building_id"].unique())
    names = {b: f"lead{int(meta.loc[b, 'site_id_kaggle']):02d}.b{b:04d}" for b in ids}
    hours = pd.date_range(raw["timestamp"].min().normalize(), raw["timestamp"].max(), freq="h")
    reading = raw.pivot(index="timestamp", columns="building_id", values="meter_reading").reindex(hours)
    label = raw.pivot(index="timestamp", columns="building_id", values="anomaly").reindex(hours).fillna(0) > 0
    if scale == "area":
        reading = reading / meta.loc[ids, "sqm"].to_numpy()
    typical = reading.where(~label).median()
    if freq == "D":
        day = pd.Series(hours).dt.normalize().to_numpy()
        flag = label.groupby(day).sum() >= min_hours
        values = reading.groupby(day).sum(min_count=1).where(reading.notna().groupby(day).sum() >= min_valid * 24)
        level = reading.where(label).groupby(day).mean()
    else:
        flag, values, level = label, reading, reading.where(label)
    rows = []
    for b in ids:
        for a, z in _runs(flag[b].to_numpy()):
            rel = float(np.nanmean(level[b].to_numpy()[a : z + 1])) / typical[b]
            rows.append(
                {"unit": names[b], "cls": "dip" if rel < 1 else "spike", "depth": 1 - rel, "onset": flag.index[a],
                 "end": flag.index[z]}
            )  # fmt: skip
    values = values.rename(columns=names)[[names[b] for b in ids]].rename_axis(index=None, columns=None)
    episodes = _episode_frame(rows, values.index)
    lost = pd.DataFrame(0.0, index=values.index, columns=values.columns)
    return RealLabels(pd.concat({"Values": values}, axis=1), episodes, lost)


# ─── Fresh held-out fleets (Phase 10) ────────────────────────────────────────────────────────────────────────────

PVDAQ_FRESH = {"7333": "pvdaq_7333", "9068": "pvdaq_9068"}
"""Fresh PVDAQ fleets -> directory under ``root`` holding ``daily_energy.csv`` (scripts/fetch_pvdaq_fleets.py)."""

PVDAQ_PEAK, PVDAQ_SLOTS = "daily_peak.csv", "daily_slots.csv"
"""``daily_lit_peak`` tables next to ``daily_energy.csv`` of a fresh fleet: peak slot value, lit slots with data."""


@validated
def load_pvdaq_fleet(system: Literal["7333", "9068"], root: Path = EXTERNAL_DIR) -> pd.DataFrame:
    """Load a fresh PVDAQ fleet (Deline et al. 2021, CC BY 4.0) as daily totals per unit.

    - ``"7333"`` Shine On Solar Facility (CA, 257.6 MW DC, multi-Si on single-axis trackers): 112 identical
      string-inverter blocks, unit "7333.b<block>i<inverter>" (e.g. "7333.b01i043"), daily AC energy in **kWh** from
      the 5-min AC power roll-up, 2016-11..2023-10; days are local standard time (UTC-8).
    - ``"9068"`` SR_CO (Kersey CO, 4.7 MW DC CdTe on single-axis trackers): 24 DC combiners on 2 central inverters,
      unit "9068.c<inverter>_<nn>", daily charge in **Ah** (combiners of one inverter share its DC bus voltage),
      2017-08..2025-04 with a gap 2023-11-17..2023-12-31; local time. Combiners differ in size (median daily Ah
      708-1094, i.e. unequal string counts), so compare ratios to the unit's own baseline, not raw levels.

    Both are integrated with ``daily_energy(freq="15min")`` over the whole fleet (NaN = data in fewer than 80 % of
    the fleet's lit 15-min slots). One peer group per system for ``groups="string"``.
    """
    path = Path(root) / PVDAQ_FRESH[system] / PVDAQ_DAILY
    _fetch(path.with_name(PVDAQ_SLOTS), Path(root), "fetch_pvdaq_fleets.py", "--system", system)  # written last
    return _read_pvdaq_daily(path)


@validated
def pvdaq_fleet_outage_labels(
    system: Literal["7333", "9068"],
    zero_share: Fraction = PVDAQ_ZERO_SHARE,
    daylight_share: Fraction = 0.1,
    daylight_window: PositiveInt = 31,
    min_slots: PositiveInt = 4,
    root: Path = EXTERNAL_DIR,
) -> RealLabels:
    """A fresh PVDAQ fleet (``load_pvdaq_fleet``) with objective zero-output outage labels.

    The ``pvdaq_2107_labels`` outage rule with the same defaults, plus one evidence source for days that daily energy
    cannot judge. A production day has fleet median m_t > ``daylight_share`` x its centred ``daylight_window``-day
    rolling max. A unit-day is *zero output* when

    - E_i,t < ``zero_share`` x m_t (the 2107 rule), or
    - E_i,t is NaN (data in < 80 % of the lit slots) but the unit has data in >= ``min_slots`` lit 15-min slots and its
      peak slot value is < ``zero_share`` x the fleet-median peak (``daily_peak.csv``): every reading it logged that
      day was ~0 while the fleet produced. Stopped 7333 inverters log like this (a few zero readings a day); without
      this clause 7333 has 2 outage days in 7 years.

    ``cls="outage"`` = maximal runs of zero-output production days; unit-days without that evidence (NaN energy and
    too few readings, e.g. a logger outage) and dark days neither flag nor break a run. No silver class. depth =
    1 - mean(E_i / m) over the flagged days, E_i = 0 on peak-rule days. ``lost_energy`` = max(m_t - E_i,t, 0) on
    outage days, E_i = 0 on peak-rule days (kWh for 7333, Ah for 9068).
    """
    X = load_pvdaq_fleet(system, root=root)
    v = X["Values"]
    base = Path(root) / PVDAQ_FRESH[system]
    peak = pd.read_csv(base / PVDAQ_PEAK, index_col="date", parse_dates=["date"]).reindex(
        index=v.index, columns=v.columns
    )
    slots = pd.read_csv(base / PVDAQ_SLOTS, index_col="date", parse_dates=["date"]).reindex(
        index=v.index, columns=v.columns
    )
    silent = v.isna() & (slots >= min_slots) & peak.lt(zero_share * peak.median(axis=1), axis=0)
    e = v.mask(silent, 0.0)
    m = v.median(axis=1)
    episodes = _episode_frame(
        _outage_rows(e, zero_share, _production_days(m, daylight_share, daylight_window), m), v.index
    )
    return RealLabels(X, episodes, _lost_on(episodes, -e.sub(m, axis=0)))


CUBICO_FARMS = {"penmanshiel": "pen", "kelmarsh": "kel"}
"""Cubico wind farms (Plumley and Takeuchi, Zenodo, CC BY 4.0) -> unit prefix; data in ``root / <farm>``
(scripts/fetch_cubico.py). Penmanshiel: 14 Senvion MM82 (2.05 MW, no WT03); Kelmarsh: 6 Senvion MM92 (2.05 MW)."""

_CUBICO_PERIOD = pd.Timedelta("10min")
_CUBICO_PER_DAY = 144

CUBICO_COMMANDED = ("Remote stop (30)",)
"""Service contract categories dropped from the forced-outage stops by default: "Manual stop - remote" (code 21) is an
operator command even when the availability system books it as forced outage (e.g. all 14 Penmanshiel turbines on
2020-06-08..11), the analogue of the "commanded" stops dropped at Hill of Towie."""


def _cubico_parts(root: Path, farm: str, kind: str, years: list[int] | None) -> pd.DataFrame:
    source = root / farm / "SOURCE.json"  # "complete" is set by fetch_cubico.py after its last zip
    if not any((root / farm / "parts").glob("*.csv.gz")) or (
        source.is_file() and not json.loads(source.read_text()).get("complete")
    ):
        _run_fetch("fetch_cubico.py", root, "--farm", farm)
    paths = sorted((root / farm / "parts").glob(f"*.{kind}.csv.gz"))
    if years is not None:
        paths = [p for p in paths if int(p.name.split("_SCADA_")[1][:4]) in years]
    if not paths:
        raise FileNotFoundError(f"no {kind} parts for {farm} (years {years}) in {root / farm / 'parts'}")
    return pd.concat(pd.read_csv(p, dtype=str if kind == "status" else None, keep_default_na=kind != "status")
                     for p in paths)  # fmt: skip


def _cubico_energy(scada: pd.DataFrame, prefix: str, min_valid: float) -> pd.DataFrame:
    # the 2023-2024 exports pad each 10-min stamp with ~80 empty rows (one row carries the values): drop them
    scada = scada[scada.drop(columns=["time", "turbine"]).notna().any(axis=1)]
    scada = scada.assign(time=pd.to_datetime(scada["time"]), unit=prefix + "." + scada["turbine"])
    scada = scada.drop_duplicates(["time", "unit"], keep="last")
    energy = scada.pivot(index="time", columns="unit", values="Energy Export (kWh)").astype(float)
    energy = energy.reindex(pd.date_range(energy.index[0], energy.index[-1], freq=_CUBICO_PERIOD))
    day = energy.index.normalize()
    present = energy.notna().groupby(day).sum() >= min_valid * _CUBICO_PER_DAY
    return energy.groupby(day).sum(min_count=1).where(present).rename_axis(index=None, columns=None)


def _cubico_stops(status: pd.DataFrame, prefix: str, category: str, exclude: tuple[str, ...]) -> pd.DataFrame:
    """Stop rows of one IEC category, minus ``exclude`` service categories, with a logged end (UTC)."""
    keep = (status["Status"] == "Stop") & (status["IEC category"] == category)
    stops = status[keep & ~status["Service contract category"].isin(exclude)]
    out = pd.DataFrame(
        {
            "unit": prefix + "." + stops["turbine"],
            "start": pd.to_datetime(stops["Timestamp start"]),
            "end": pd.to_datetime(
                stops["Timestamp end"].where(stops["Timestamp end"].str.match(r"^\d{4}-")), errors="coerce"
            ),
        }
    )
    return out.dropna().loc[lambda d: d["end"] > d["start"]].drop_duplicates()


@validated
def cubico_fault_labels(
    farm: Literal["penmanshiel", "kelmarsh"],
    min_hours: Annotated[float, Field(gt=0)] = 24.0,
    merge_hours: NonNegative = 1.0,
    min_valid: Fraction = 0.8,
    exclude_service: tuple[str, ...] = CUBICO_COMMANDED,
    years: list[Annotated[int, Field(ge=2016, le=2024)]] | None = None,
    root: Path = EXTERNAL_DIR,
) -> RealLabels:
    """Penmanshiel or Kelmarsh daily energy with **forced-outage** stop episodes from the operator's status log.

    Source of the labels: the Greenbyte status / event log shipped with the data (one row per status change; Status
    "Stop" / "Warning" / "Informational" / "Communication", the turbine's own stop code and the IEC 61400-26 time
    category set by the operator's availability system). Rule: Stop rows with IEC category "Forced outage", a
    service contract category not in ``exclude_service`` (default: remote manual stops, ``CUBICO_COMMANDED``) and a
    logged end (rows without an end are dropped), merged per turbine across gaps <= ``merge_hours``; runs lasting at
    least ``min_hours`` are episodes (default 24 h, as the Hill of Towie "longer than one day" rule). Scheduled
    maintenance, requested shutdown, technical standby and out-of-environmental / -electrical-specification stops are
    not faults and are dropped. cls = "fault"; depth = share of the run's span covered by forced-outage stops (~1);
    onset / end = UTC dates of the run's first / last second; runs of a turbine sharing a date are merged.

    Parameters
    ----------
    farm : {"penmanshiel", "kelmarsh"}
        Kelmarsh has 6 turbines: the small-fleet case.
    min_hours, merge_hours : float
        Episode length threshold and merge gap (hours).
    min_valid : fraction
        A turbine-day is NaN when fewer than this share of its 144 10-min periods have an energy value.
    exclude_service : tuple of str
        Service contract categories (status-log column) whose forced-outage stops are not faults; () keeps all.
    years : list of int or None
        Source zips to read by their year (None: all).

    Returns
    -------
    RealLabels
        ``X``: day x ("Values", unit "pen.WT01" / "kel.WT01"), daily exported energy in kWh (sum of the 10-min
        ``Energy Export (kWh)``; downtime and curtailment included), UTC dates. One peer group per farm.
        ``lost_energy`` = max(fleet median - own, 0) kWh on episode days.
    """
    root, prefix = Path(root), CUBICO_FARMS[farm]
    v = _cubico_energy(_cubico_parts(root, farm, "scada", years), prefix, min_valid)
    stops = _cubico_stops(_cubico_parts(root, farm, "status", years), prefix, "Forced outage", exclude_service)
    first, last = v.index[0], v.index[-1]
    merge_ns, need_ns = int(merge_hours * 3600e9), int(min_hours * 3600e9)
    out = []
    for unit, group in stops.sort_values(["unit", "start"]).groupby("unit"):
        runs: list[list[int]] = []  # [start, end, covered] in ns
        starts = group["start"].to_numpy(dtype="datetime64[ns]").astype(np.int64).tolist()
        for s, e in zip(starts, group["end"].to_numpy(dtype="datetime64[ns]").astype(np.int64).tolist(), strict=True):
            if runs and s - runs[-1][1] <= merge_ns:
                runs[-1][2] += max(e - max(s, runs[-1][1]), 0)
                runs[-1][1] = max(runs[-1][1], e)
            else:
                runs.append([s, e, e - s])
        for s, e, c in runs:
            onset, end = pd.DatetimeIndex(np.array([s, e - 1], dtype="datetime64[ns]").astype("datetime64[D]"))
            if e - s >= need_ns and first <= onset <= last and unit in v.columns:
                out.append({"unit": unit, "cls": "fault", "depth": c / (e - s), "onset": onset, "end": end})
    episodes = _episode_frame(_merge_shared_days(out), v.index)
    episodes["end"] = episodes["end"].clip(upper=last)
    lost = _lost_on(episodes, -v.sub(v.median(axis=1), axis=0))
    return RealLabels(pd.concat({"Values": v}, axis=1), episodes, lost)
