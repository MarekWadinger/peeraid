"""Decoupled alarm types on top of the simple fleet rule (EXPLORATORY; ``research/ALARM_TYPES.md``).

All thresholds are OUR pre-stated choices (not tuned, not industry figures). Every type starts from the peer deficit
d = unit / same-day peer median - 1 of ``simple_rule`` (low-energy gate on) and the protected baseline b of the
simple rule, x = d - b.

- ``unit_alarm_episodes``: outage (x < -d_big on a valid day) and persistent loss (n-day median of x < -d_small), each
  with its own state; the baseline is the simple rule's (frozen while the simple rule's own alarm is open).
- ``slow_loss_reports``: monthly report lines (30-day median of d minus the history-year median of d < -shift); not an
  alarm.
- ``fleet_wide_events``: >= ``share`` of a peer group's units open an outage or persistent alarm on the same day: one
  group event, those unit alarms are folded into it.
- ``data_alarms``: unit missing (NaN) on >= ``n_missing`` consecutive days while >= ``peer_share`` of its peers report.

Episode frames have the columns unit, open, close (first day with the alarm off; NaT while open at the end), type.
Days with no residual hold the state (as in ``simple_rule``). Causal: day t uses days <= t.
"""

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import PositiveFloat, PositiveInt

from anomalydetection._validation import Fraction, validated
from anomalydetection.peer import Groups, _peer_groups, peer_residuals
from anomalydetection.simple_rule import _prepare, _simulate

EPISODE_COLUMNS = ["unit", "open", "close", "type"]
SLOW_SHIFT = 0.03
"""Slow-loss report line: 30-day median of d minus the history-year median of d below minus this (ours)."""
SLOW_DAYS = 30
SLOW_MIN_VALID = 7
"""Valid days needed in the 30-day window (ours; the persistent rule's n)."""
FLEET_SHARE = 0.3
MISSING_DAYS = 2
PEER_REPORT_SHARE = 0.5


def _episodes(index: pd.Index, unit: str, kind: str, opens: list[int], closes: list[int | None]) -> list[tuple]:
    return [(unit, index[o], pd.NaT if c is None else index[c], kind) for o, c in zip(opens, closes, strict=True)]


def _machine(open_on: np.ndarray, close_on: np.ndarray, off_delay: int = 1) -> tuple[list[int], list[int | None]]:
    """Two-state machine over days: closed -> open where ``open_on``, open -> closed on the ``off_delay``-th
    consecutive day with ``close_on`` (1 = the first such day; a day without it resets the count)."""
    opens: list[int] = []
    closes: list[int | None] = []
    state = False
    clear = 0
    for t in range(len(open_on)):
        if not state and open_on[t]:
            state = True
            clear = 0
            opens.append(t)
            closes.append(None)
        elif state:
            clear = clear + 1 if close_on[t] else 0
            if clear >= off_delay:
                state = False
                closes[-1] = t
    return opens, closes


def _near_rated(
    X_history: pd.DataFrame, X_monitor: pd.DataFrame | None, feature: str, groups: Groups, q: float
) -> np.ndarray:
    """Day x unit bool: the unit's peer-median daily value is >= ``q`` times the largest peer median of the history."""
    full = X_history if X_monitor is None else pd.concat([X_history, X_monitor])
    y = full.xs(feature, level=0, axis=1).astype(float)
    peer = y.T.groupby(_peer_groups(y.columns, groups)).transform("median").T
    top = peer.iloc[: len(X_history)].max()
    with np.errstate(invalid="ignore"):
        return (peer >= q * top).to_numpy()


@validated
def unit_alarm_episodes(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame | None = None,
    window: PositiveInt = 90,
    d_big: PositiveFloat = 0.5,
    d_small: PositiveFloat = 0.05,
    n: PositiveInt = 7,
    groups: Groups = "string",
    feature: str = "Values",
    baseline: Literal["frozen", "rolling"] = "frozen",
    outage_baseline: Literal["frozen", "rolling"] | None = None,
    persistent_baseline: Literal["frozen", "rolling"] | None = None,
    clip_quantile: Fraction | None = None,
    off_delay: PositiveInt = 1,
) -> pd.DataFrame:
    """Outage and persistent-loss alarm episodes, each type with its own state (history episodes included).

    Option B (``experiments/option_b_prestatement.md``), outage type only, both off by default: ``clip_quantile`` q
    skips the outage rule on days when the unit's peer-median daily value is >= q times the history maximum of that
    median (peer ratio saturates near rated output; the state holds as on NaN days); ``off_delay`` m closes an outage
    alarm only on the m-th consecutive evaluated clear day (m = 1: the first).

    ``outage_baseline`` / ``persistent_baseline`` give each type its own baseline (variant D of
    ``experiments/split_baselines_prestatement.md``); None means ``baseline``. When they differ, the rule is simulated
    once per baseline kind and each type is read from its own run (each run's baseline is frozen by its own alarm).
    The paper's method is ``outage_baseline="rolling", persistent_baseline="frozen"`` (option A); pass both. The
    default (both frozen) is the earlier single-baseline variant, kept so that recorded runs that rely on it still
    reproduce.

    Outage opens on a valid day with x < -d_big and closes on the first valid day with x >= -d_big. Persistent loss
    opens when the median of x over the last n valid days is < -d_small and closes when it is >= -d_small / 2. No
    alarm opens in the warm-up (the first ``window`` valid days of the history), as in ``simple_rule``.

    Returns
        -------
        pd.DataFrame with columns unit, open, close, type ("outage" or "persistent").
    """
    r, n_hist = _prepare(X_history, X_monitor, d_big, d_small, groups, feature)
    arr = r.to_numpy(dtype=float)
    base = {"outage": outage_baseline or baseline, "persistent": persistent_baseline or baseline}
    xs = {
        kind: _simulate(arr, n_hist, window, d_big, d_small, n, freeze=b == "frozen")[2]
        for b in set(base.values())
        for kind in base
        if base[kind] == b
    }
    valid = ~np.isnan(arr)
    enabled = (np.cumsum(valid, axis=0) > window) | (np.arange(len(r))[:, None] >= n_hist)
    near = None if clip_quantile is None else _near_rated(X_history, X_monitor, feature, groups, clip_quantile)
    rows: list[tuple] = []
    for j, unit in enumerate(r.columns):
        found: dict[str, tuple[list[int], list[int | None], np.ndarray]] = {}
        for kind in ("outage", "persistent"):
            xj = xs[kind][:, j]
            pos = np.flatnonzero(~np.isnan(xj))
            if not len(pos):
                break
            if kind == "outage" and near is not None:
                pos = pos[~near[pos, j]]
            xv = xj[pos]
            en = enabled[pos, j]
            with np.errstate(invalid="ignore"):
                if kind == "outage":
                    opens, closes = _machine(en & (xv < -d_big), xv >= -d_big, off_delay)
                else:
                    med = pd.Series(xv).rolling(n, min_periods=n).median().to_numpy()
                    opens, closes = _machine(en & (med < -d_small), med >= -d_small / 2)
            found[kind] = (opens, closes, pos)
        for kind, (opens, closes, p) in found.items():
            rows += [
                (unit, r.index[p[o]], pd.NaT if c is None else r.index[p[c]], kind)
                for o, c in zip(opens, closes, strict=True)
            ]
    out = pd.DataFrame(rows, columns=EPISODE_COLUMNS)
    return out.sort_values(["unit", "open", "type"], ignore_index=True)


@validated
def slow_loss_reports(
    X_history: pd.DataFrame,
    X_monitor: pd.DataFrame,
    shift: PositiveFloat = SLOW_SHIFT,
    days: PositiveInt = SLOW_DAYS,
    min_valid: PositiveInt = SLOW_MIN_VALID,
    groups: Groups = "string",
    feature: str = "Values",
) -> pd.DataFrame:
    """Monthly slow-loss report: per unit and complete calendar month of the monitored days, the shift of the
    ``days``-day median of d (to the month's last day) from the unit's history-year median of d.

    A report line is raised when the shift is below -``shift``. A month is complete when its last calendar day is in
    the data; the window needs ``min_valid`` valid days. Reports are lines for the monthly review, not alarms.

    Returns
        -------
        pd.DataFrame with columns unit, month_end, shift (NaN where undefined), report (bool).
    """
    full = pd.concat([X_history, X_monitor])
    d = peer_residuals(full, feature, groups, True)
    n_hist = len(X_history)
    base = d.iloc[:n_hist].median()
    last = d.index[-1]
    ends = [e for e in pd.date_range(X_monitor.index[0], last, freq="ME") if e <= last]
    rows = []
    for e in ends:
        win = d.loc[e - pd.Timedelta(days=days - 1) : e]
        med = win.median().where(win.notna().sum() >= min_valid)
        for unit, v in (med - base).items():
            rows.append((unit, e, float(v), bool(v < -shift)))
    return pd.DataFrame(rows, columns=["unit", "month_end", "shift", "report"])


@validated
def fleet_wide_events(
    episodes: pd.DataFrame,
    units: list[str],
    groups: Groups = "string",
    share: Fraction = FLEET_SHARE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fold simultaneous unit alarms into group events.

    A group-day is an event day when the units that open an outage or persistent alarm on it are >= ``share`` of all
    the group's ``units``. Consecutive event days of a group are one event; the unit alarms opened on its days are
    folded into it.

    Parameters
        ----------
        episodes:
            ``unit_alarm_episodes`` frame (only the openings are used).
        units:
            all units of the fleet (group sizes).

    Returns
        -------
        (events, folded). events: group, open, close (first day after the last event day), n_days, n_unit_alarms
        (folded openings, a unit counted once per day). folded: the rows of ``episodes`` that were folded, with the
        column ``group``.
    """
    grp = _peer_groups(pd.Index(units), groups)
    size = grp.value_counts()
    ep = episodes.assign(group=episodes["unit"].map(grp))
    opened = ep.drop_duplicates(["unit", "open"]).groupby(["group", "open"]).size()
    hit = opened[opened.to_numpy() >= share * size.reindex(opened.index.get_level_values(0)).to_numpy()]
    rows = []
    folded_keys: set[tuple] = set()
    for g, days in hit.reset_index().groupby("group")["open"]:
        days = days.sort_values().to_list()
        start = prev = days[0]
        members = [days[0]]
        for t in days[1:] + [None]:
            if t is not None and (t - prev).days == 1:
                members.append(t)
                prev = t
                continue
            n_alarms = int(sum(opened[(g, m)] for m in members))
            rows.append((g, start, prev + pd.Timedelta(days=1), len(members), n_alarms))
            folded_keys |= {(g, m) for m in members}
            if t is not None:
                start = prev = t
                members = [t]
    events = pd.DataFrame(rows, columns=["group", "open", "close", "n_days", "n_unit_alarms"])
    mask = [(g, o) in folded_keys for g, o in zip(ep["group"], ep["open"], strict=True)]
    return events, ep[mask].reset_index(drop=True)


@validated
def data_alarms(
    X: pd.DataFrame,
    n_missing: PositiveInt = MISSING_DAYS,
    peer_share: Fraction = PEER_REPORT_SHARE,
    groups: Groups = "string",
    feature: str = "Values",
) -> pd.DataFrame:
    """Data-problem alarms: a unit missing (NaN) on >= ``n_missing`` consecutive days while >= ``peer_share`` of its
    peers report. The alarm opens on the ``n_missing``-th such day and closes on the first day the unit reports or
    its peers do not (no alarm without peers).

    Returns
        -------
        pd.DataFrame with columns unit, open, close, type ("data").
    """
    y = X.xs(feature, level=0, axis=1).astype(float)
    grp = _peer_groups(y.columns, groups)
    rep = y.notna()
    size = grp.map(grp.value_counts())
    rows: list[tuple] = []
    for _, cols in grp.groupby(grp):
        c = list(cols.index)
        peers_ok = (rep[c].sum(axis=1).to_numpy()[:, None] - rep[c].to_numpy()) >= peer_share * np.maximum(
            size[c].to_numpy() - 1, 1
        )
        for k, unit in enumerate(c):
            if size[unit] < 2:
                continue
            miss = (~rep[unit].to_numpy()) & peers_ok[:, k]
            run = np.zeros(len(miss), dtype=int)
            for t in range(len(miss)):
                run[t] = run[t - 1] + 1 if miss[t] and t else int(miss[t])
            opens, closes = _machine(run >= n_missing, ~miss)
            rows += _episodes(y.index, unit, "data", opens, closes)
    out = pd.DataFrame(rows, columns=EPISODE_COLUMNS)
    return out.sort_values(["unit", "open"], ignore_index=True)
