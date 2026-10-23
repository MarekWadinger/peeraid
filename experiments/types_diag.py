# type: ignore
"""Why the v6 combined simple rule detects 0.36 of the Hill of Towie faults and the outage type alone 0.80.

Same fleets, same labelled episodes, same harness (``simple_bench._metrics``). Variants: A = the v6 combined simple rule
(one alarm state per unit, detection = a NEW opening in [onset, end + 2 days]); B = the outage type (own state, closes
when x >= -0.5); C = the combined rule's own outage-rule openings only; plus, per labelled episode, whether a combined
alarm was already open at the onset (so no new opening is possible) and whether the combined alarm state is on at any
day of the catch window. EXPLORATORY.
"""

import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult
from anomalydetection.simple_rule import simple_rule_episodes


def _sibling(name: str):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tc = _sibling("types_core")
_sb = _sibling("simple_bench")
_w6 = _sibling("v6_wind")


class Config(ExperimentConfig):
    fleets: list[str] = ["hot", "penmanshiel", "kelmarsh"]


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fleet(_S):
    fleet: str
    n_episodes: int
    recall_combined: float
    recall_outage_rule_openings_only: float
    recall_outage_type: float
    openings_combined: int
    openings_combined_outage_rule: int
    openings_combined_persistent_rule: int
    openings_outage_type: int
    combined_new_opening_in_window: int
    combined_state_on_in_window: int
    combined_already_open_at_onset_no_new_opening: int
    outage_type_only_catches: int
    outage_type_only_catches_under_open_combined_alarm: int
    combined_state_share_of_unit_days: float


class Result(ExperimentResult):
    fleets: list[Fleet]


def run(config: Config) -> Result:
    sc = _sb._core()
    c = sc.bench_core()
    out = []
    for name in config.fleets:
        b = c.Bench("hot", fold=_w6.hot_fold(c)) if name == "hot" else c.Bench(name)
        units, idx, g = b.ctx.units, b.ctx.mon.index, pd.Timedelta(days=tc.GRACE)

        def recall(frame, b=b):
            return _sb._metrics(c, sc, b, c._alarm_out(c._units(b, frame)), None)[0]

        comb = sc.simple_alarms(b.ctx.hist, b.ctx.mon, "string")
        ep = simple_rule_episodes(b.ctx.hist, b.ctx.mon, groups="string", window=90, d_big=0.5, d_small=0.05, n=7)
        ep = ep[ep["unit"].isin(units)]
        te = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, groups="string")
        te = te[te["unit"].isin(units)]
        ma, mc_, mb = (
            recall(comb),
            recall(tc.alarm_frame(ep[ep["rule"] == "outage"], idx, units)),
            recall(tc.alarm_frame(te[te["type"] == "outage"], idx, units)),
        )
        mon = ep[ep["open"] >= b.fold.hist_end]
        opened = state_on = already = only = only_open = 0
        for r in b.ctx.scored.itertuples():
            e = ep[ep["unit"] == r.unit]
            hit = ((e["open"] >= r.onset) & (e["open"] <= r.end + g)).any()
            opened += hit
            state_on += bool(comb[r.unit].loc[r.onset : r.end + g].any()) if r.unit in comb else 0
            cover = ((e["open"] < r.onset) & (e["close"].isna() | (e["close"] > r.onset))).any()
            already += bool(not hit and cover)
            t = te[
                (te["type"] == "outage") & (te["unit"] == r.unit) & (te["open"] >= r.onset) & (te["open"] <= r.end + g)
            ]
            if len(t) and not hit:
                only += 1
                d = t["open"].min()
                only_open += bool(((e["open"] < d) & (e["close"].isna() | (e["close"] > d))).any())
        share = float(comb[units].to_numpy()[b.ctx.obs.to_numpy()].mean())
        out.append(Fleet(
            fleet=name, n_episodes=len(b.ctx.scored), recall_combined=ma["recall"],
            recall_outage_rule_openings_only=mc_["recall"], recall_outage_type=mb["recall"],
            openings_combined=len(mon), openings_combined_outage_rule=int((mon["rule"] == "outage").sum()),
            openings_combined_persistent_rule=int((mon["rule"] == "persistent").sum()),
            openings_outage_type=int(mb["n_open"]), combined_new_opening_in_window=int(opened),
            combined_state_on_in_window=int(state_on), combined_already_open_at_onset_no_new_opening=int(already),
            outage_type_only_catches=int(only), outage_type_only_catches_under_open_combined_alarm=int(only_open),
            combined_state_share_of_unit_days=share,
        ))  # fmt: skip
    return Result(fleets=out)
