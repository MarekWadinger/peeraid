# type: ignore
# ruff: noqa: E501
"""Round-5 M4 (``research/results/review_round5.md``): stop-cause timers of the nine Hill of Towie 2025 faults starting 2025-10-03.

Descriptive only, POST HOC, no verdict is recomputed. Reads the already downloaded 2025 SCADA through the library loaders.
"""

import time

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.datasets import (
    _HOT_DOWN_MERGE,
    _HOT_DOWN_READY_S,
    _HOT_PER_DAY,
    _HOT_PERIOD,
    _HOT_STOP_CAUSE,
    EXTERNAL_DIR,
    _hot_scada_roots,
    hill_of_towie_fault_labels,
)
from anomalydetection.experiment import ExperimentConfig, ExperimentResult

CAUSES = list(_HOT_STOP_CAUSE.values())  # fault, grid, environment, commanded (tie-break order)
FIELDS = list(_HOT_STOP_CAUSE)


class Config(ExperimentConfig):
    root: str = "heldout_hot_2025"
    year: int = 2025
    onset: str = "2025-10-03"
    first_day: str = "2025-10-03"
    last_day: str = "2025-10-06"


class Row(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    unit: str
    start: str
    end: str
    n_periods: int
    label_class: str
    values: dict[str, float]


class Result(ExperimentResult):
    rows: list[Row]
    onset_units: list[str]
    seconds: float


def _shares(sec: np.ndarray) -> dict[str, float]:
    """sec: periods x 4 timer seconds. Period shares by dominant timer (none = all zero) and shares of summed seconds."""
    n = len(sec)
    sec = np.nan_to_num(sec)
    mx = sec.max(axis=1)
    dom = np.where(mx > 0, sec.argmax(axis=1), -1)
    out = {f"periods_{c}": float((dom == i).sum() / n) for i, c in enumerate(CAUSES)}
    out["periods_none"] = float((dom == -1).sum() / n)
    tot = sec.sum()
    out |= {f"seconds_{c}": float(sec[:, i].sum() / tot) if tot > 0 else 0.0 for i, c in enumerate(CAUSES)}
    out["seconds_total"] = float(tot)
    return out


def run(config: Config) -> Result:
    t0 = time.time()
    root = EXTERNAL_DIR / config.root
    scada = _hot_scada_roots([root], [config.year])
    rl = hill_of_towie_fault_labels(years=[config.year], roots=[root])
    ep = rl.episodes
    on = ep[ep["onset"] == pd.Timestamp(config.onset)]
    units = [str(u) for u in on["unit"]]
    ready = scada["wtc_ScReToOp_timeon"]
    idx = ready.index
    rows: list[Row] = []

    def runs_of(unit):
        i = np.flatnonzero((ready[unit] < _HOT_DOWN_READY_S).to_numpy())
        if not len(i):
            return []
        gaps = np.flatnonzero(np.diff(i) > _HOT_DOWN_MERGE + 1)
        out = []
        for a, b in zip(i[np.r_[0, gaps + 1]], i[np.r_[gaps, len(i) - 1]], strict=True):
            if (b - a + 1) * _HOT_PERIOD > pd.Timedelta("1D"):
                out.append((int(a), int(b)))
        return out

    def sec_of(unit, a, b):
        return np.column_stack([scada[f][unit].to_numpy()[a : b + 1] for f in FIELDS])

    def cls_of(sec):
        t = np.nansum(sec, axis=0)
        return CAUSES[int(np.argmax(t))] if t.max() > 0 else "unavailable"

    d0, d1 = pd.Timestamp(config.first_day), pd.Timestamp(config.last_day) + pd.Timedelta(days=1)
    for unit in sorted(scada["wtc_ScReToOp_timeon"].columns):
        is_on = unit in units
        for a, b in runs_of(unit):
            s, e = idx[a], idx[b]
            touches = s < d1 and e >= d0
            if not touches:
                continue
            sec = sec_of(unit, a, b)
            cl = cls_of(sec)
            if is_on and s.normalize() == pd.Timestamp(config.onset):
                rows.append(
                    Row(
                        kind="run",
                        unit=unit,
                        start=str(s),
                        end=str(e),
                        n_periods=b - a + 1,
                        label_class=cl,
                        values=_shares(sec),
                    )
                )
                day = idx[a : b + 1].normalize()
                wins = {c: 0 for c in CAUSES} | {"none": 0}
                for dd in sorted(set(day)):
                    m = np.asarray(day == dd)
                    sd = np.nansum(sec[m], axis=0)
                    wc = CAUSES[int(np.argmax(sd))] if sd.max() > 0 else "none"
                    wins[wc] += 1
                    rows.append(Row(kind="run_day", unit=unit, start=str(dd.date()), end=str(dd.date()), n_periods=int(m.sum()),
                                    label_class=wc, values={**_shares(sec[m]), "full_day": float(m.sum() == _HOT_PER_DAY)}))  # fmt: skip
                rows.append(Row(kind="run_days_won", unit=unit, start=str(s), end=str(e), n_periods=len(set(day)), label_class=cl,
                                values={f"days_{k}": float(v) for k, v in wins.items()}))  # fmt: skip
            elif not is_on:
                rows.append(
                    Row(
                        kind="other_run",
                        unit=unit,
                        start=str(s),
                        end=str(e),
                        n_periods=b - a + 1,
                        label_class=cl,
                        values=_shares(sec),
                    )
                )
    # other turbines: periods on the four days with a grid / environment timer > 0
    win = (idx >= d0) & (idx < d1)
    for unit in sorted(ready.columns):
        sec = np.column_stack([scada[f][unit].to_numpy()[win] for f in FIELDS])
        g = np.nan_to_num(sec)
        rows.append(Row(kind="unit_window", unit=unit, start=str(d0.date()), end=str((d1 - pd.Timedelta(days=1)).date()), n_periods=int(win.sum()),
                        label_class="onset_unit" if unit in units else "other",
                        values={"periods_down": float((ready[unit].to_numpy()[win] < _HOT_DOWN_READY_S).sum()),
                                "periods_grid_gt0": float((g[:, 1] > 0).sum()), "periods_env_gt0": float((g[:, 2] > 0).sum()),
                                "periods_fault_gt0": float((g[:, 0] > 0).sum()), "periods_commanded_gt0": float((g[:, 3] > 0).sum())}))  # fmt: skip
    # farm: down periods by dominant timer, per day and total
    day_all = idx[win].normalize()
    tot_secs = []
    for dd in sorted(set(day_all)):
        m = np.asarray(day_all == dd)
        secs = []
        for unit in ready.columns:
            down = (ready[unit].to_numpy()[win] < _HOT_DOWN_READY_S) & m
            secs.append(np.column_stack([scada[f][unit].to_numpy()[win] for f in FIELDS])[down])
        s_all = np.vstack(secs)
        tot_secs.append(s_all)
        rows.append(
            Row(
                kind="farm_day",
                unit="farm",
                start=str(dd.date()),
                end=str(dd.date()),
                n_periods=len(s_all),
                label_class="down_periods",
                values=_shares(s_all) if len(s_all) else {},
            )
        )
    s_tot = np.vstack(tot_secs)
    rows.append(
        Row(
            kind="farm_total",
            unit="farm",
            start=str(d0.date()),
            end=str((d1 - pd.Timedelta(days=1)).date()),
            n_periods=len(s_tot),
            label_class="down_periods",
            values=_shares(s_tot),
        )
    )
    return Result(rows=rows, onset_units=units, seconds=time.time() - t0)
