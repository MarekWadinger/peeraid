# type: ignore
"""Data-problem alarm on the real PV outage labels (``research/ALARM_TYPES.md``): PVDAQ 7333 and 9068.

The labels are ``pvdaq_fleet_outage_labels`` (zero-output runs of production days, including days whose daily energy is
NaN but whose lit slots read ~0). Each monitored label episode (onset after the first year) is split by its energy
series: missing-data episode (every day NaN in ``Values``), zero-energy episode (no day NaN), or mixed. Per class: how
many the data alarm, the outage type and the persistent type catch (an opening in [onset, end + 2 days]) and the
median delay, the days with a usable peer residual and whether an outage alarm was already open at the onset. Also
the data alarms per unit-year and the share of them inside a labelled episode. History = the first year (the v6
convention). EXPLORATORY: both fleets were seen before; thresholds are ours.
"""

import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import data_alarms, unit_alarm_episodes
from anomalydetection.datasets import pvdaq_fleet_outage_labels
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.peer import peer_residuals


def _sibling(name: str):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tc = _sibling("types_core")


class Config(ExperimentConfig):
    fleets: list[str] = ["7333", "9068"]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Episode(_S):
    fleet: str
    unit: str
    onset: str
    end: str
    days: int
    nan_share: float
    kind: str
    data_delay: float | None
    outage_delay: float | None
    persistent_delay: float | None
    residual_days: int
    outage_open_before: bool


class Fleet(_S):
    fleet: str
    n_units: int
    unit_years: float
    n_labels_all: int
    n_data_alarms: int
    n_data_alarms_in_label: int


class Result(ExperimentResult):
    fleets: list[Fleet]
    episodes: list[Episode]


def run(config: Config) -> Result:
    fleets, rows = [], []
    for name in config.fleets:
        rl = pvdaq_fleet_outage_labels(name)
        X = rl.X
        v = X["Values"]
        hist_end = X.index[0] + pd.DateOffset(years=1)
        nh = v.loc[v.index < hist_end].notna().sum()
        units = [str(u) for u in nh.index[nh >= 30]]
        hist, mon = X.loc[X.index < hist_end], X.loc[X.index >= hist_end]
        ep = unit_alarm_episodes(hist, mon, groups="string")
        res = peer_residuals(X, "Values", "string", True)
        da = data_alarms(X, groups="string")
        da = da[(da["open"] >= hist_end) & da["unit"].isin(units)]
        eps = rl.episodes[rl.episodes["unit"].isin(units) & (rl.episodes["onset"] >= hist_end)]
        uy = float(v.loc[v.index >= hist_end, units].notna().to_numpy().sum() / 365.25)
        g = pd.Timedelta(days=tc.GRACE)
        inside = 0
        for u, o in zip(da["unit"], da["open"], strict=True):
            m = eps[eps["unit"] == u]
            inside += bool(((m["onset"] <= o) & (o <= m["end"] + g)).any())
        fleets.append(Fleet(fleet=name, n_units=len(units), unit_years=uy, n_labels_all=len(eps),
                            n_data_alarms=len(da), n_data_alarms_in_label=inside))  # fmt: skip
        oe = ep[ep["type"] == "outage"]
        for r in eps.itertuples(index=False):
            days = v.loc[r.onset : r.end, r.unit]
            share = float(days.isna().mean())
            kind = "missing" if share == 1 else ("zero" if share == 0 else "mixed")
            rows.append(Episode(
                fleet=name, unit=r.unit, onset=str(r.onset.date()), end=str(r.end.date()), days=len(days),
                nan_share=share, kind=kind, data_delay=tc.caught(da, r.unit, r.onset, r.end),
                outage_delay=tc.caught(ep[ep["type"] == "outage"], r.unit, r.onset, r.end),
                persistent_delay=tc.caught(ep[ep["type"] == "persistent"], r.unit, r.onset, r.end),
                residual_days=int(res.loc[r.onset : r.end, r.unit].notna().sum()),
                outage_open_before=bool(
                    ((oe["unit"] == r.unit) & (oe["open"] < r.onset) & ~(oe["close"] < r.onset)).any()
                ),
            ))  # fmt: skip
    return Result(fleets=fleets, episodes=rows)
