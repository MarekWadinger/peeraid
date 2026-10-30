# type: ignore
# ruff: noqa: E501, B023, E731
"""A5 of ``review3_prestatement.md`` (POST HOC, withheld Hill of Towie 2025; no verdict changes P1-P4). Fold and harness of ``withheld_hot2025`` /
``decoupling_e4`` (option A frozen; history 2024, scored 2025).

(a) ``leloux_pub`` (published per-test peer rule, 1 d) at its published setting; our outage cut (unfolded) matched to its exempt false count.
(b) P2 comparison with fleet-wide folding ON (``fleet_wide_events`` share 0.3, first opening of each event kept, as ``decoupling_e4``) and RE-MATCHED:
    the cut is moved with folding applied at every cut so that the folded exempt false count matches ``rule_xy``'s. The unfolded matched row is
    kept as the pre-registered reference.
(c) Scoring where a group event names its member units: detection equals the unfolded score; the false count counts each group event once =
    unfolded false-exempt openings not folded into an event + one per event whose outage member openings are ALL exempt-false (an event with a
    true or exempt member is not a false event). Reported at the published cut and at the cut matched (unfolded) to ``rule_xy``.
"""

import importlib.util
import time
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, ConfigDict

from anomalydetection.alarm_types import fleet_wide_events, unit_alarm_episodes
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


wh = _load("withheld_hot2025")
rc = _load("review_core")
tc, _sb, Row = rc.tc, rc._sb, rc.Row
SHARE = 0.3


class Config(ExperimentConfig):
    history_year: int = 2024
    scored_year: int = 2025
    history_root: str = ""
    scored_root: str = "heldout_hot_2025"


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Once(_S):
    label: str
    cut: float
    n_false_exempt_unfolded: int
    n_false_exempt_folded_first_kept: int
    n_false_exempt_events_once: int
    n_events: int
    n_events_outage: int
    n_unit_openings_in_events: int


class Result(ExperimentResult):
    n_units: int
    units: list[str]
    months: list[str]
    n_episodes: int
    unit_years: float
    once: list[Once]
    rows: list[Row]
    seconds: float


def run(config: Config) -> Result:
    t0 = time.time()
    sc = _sb._core()
    c = sc.bench_core()
    b = c.Bench("hot", fold=wh.build_fold(c, wh.Config(history_year=config.history_year, scored_year=config.scored_year, history_root=config.history_root, scored_root=config.scored_root)))  # fmt: skip
    units, hist_end = b.ctx.units, b.fold.hist_end

    def all_eps(d_big):
        ep = unit_alarm_episodes(b.ctx.hist, b.ctx.mon, d_big=d_big, d_small=0.05, groups="string",
                                 outage_baseline="rolling", persistent_baseline="frozen")  # fmt: skip
        return ep[ep["unit"].isin(units)].reset_index(drop=True)

    def events_of(ep):
        mon = ep[ep["open"] >= hist_end]
        events, folded = fleet_wide_events(mon, list(units), groups="string", share=SHARE)
        members = []  # per event, the folded unit alarms inside it (ordered: first = kept)
        for _, e in events.iterrows():
            m = folded[(folded["group"] == e["group"]) & (folded["open"] >= e["open"]) & (folded["open"] < e["close"])]
            members.append(m.sort_values(["open", "unit", "type"]))
        return events, folded, members

    def out(d_big, fold):
        ep = all_eps(d_big)
        drop = pd.Series(False, index=ep.index)
        if fold:
            events, folded, members = events_of(ep)
            keep_first = {(m.iloc[0]["unit"], m.iloc[0]["open"], m.iloc[0]["type"]) for m in members if len(m)}
            fkeys = set(zip(folded["unit"], folded["open"], folded["type"], strict=True))
            drop = pd.Series([(u, o, t) in fkeys and (u, o, t) not in keep_first for u, o, t in zip(ep["unit"], ep["open"], ep["type"], strict=True)], index=ep.index)  # fmt: skip
        return rc.out_of(c, b, ep[(ep["type"] == "outage") & ~drop])

    def once(label, d_big):
        ep = all_eps(d_big)
        events, folded, members = events_of(ep)
        o_unf = rc.out_of(c, b, ep[ep["type"] == "outage"])
        tk = o_unf[1]
        tk = tk[tk["unit"].isin(units)]
        tk = tk[(tk["open"] >= hist_end) & (tk["open"] <= b.fold.X.index[-1])].reset_index(drop=True)
        fl = sc.ticket_flags(c, b, o_unf[1])
        assert len(fl) == len(tk)
        fx = fl["false_ex"].to_numpy()
        idx = {(u, o): i for i, (u, o) in enumerate(zip(tk["unit"], tk["open"], strict=True))}
        in_event = set()
        n_once = 0
        n_ev_out = 0
        for m in members:
            ids = [
                idx[(u, o)]
                for u, o, t in zip(m["unit"], m["open"], m["type"], strict=True)
                if t == "outage" and (u, o) in idx
            ]
            in_event |= set(ids)
            if ids:
                n_ev_out += 1
                n_once += int(all(fx[i] for i in ids))
        n_once += sum(1 for i in range(len(tk)) if i not in in_event and fx[i])
        met_f = rc.false_count(c, sc, b, out(d_big, True))
        return Once(label=label, cut=float(d_big), n_false_exempt_unfolded=int(fx.sum()), n_false_exempt_folded_first_kept=int(met_f),
                    n_false_exempt_events_once=int(n_once), n_events=len(events), n_events_outage=n_ev_out, n_unit_openings_in_events=len(folded))  # fmt: skip

    rows: list = []
    methods = {m.name: m for m in c.methods()}
    t_rxy = int(
        rc.add(rows, c, sc, b, "rule_xy", "published", methods["rule_xy"].nominal(b, c.PRIMARY_EPS), under=False)[
            "n_false_exempt"
        ]
    )
    t_lel = int(
        rc.add(rows, c, sc, b, "leloux_pub", "published", methods["leloux_pub"].nominal(b, c.PRIMARY_EPS), under=False)[
            "n_false_exempt"
        ]
    )
    rc.add(rows, c, sc, b, "ours_unfolded", "published", out(0.5, False), params={"d_big": 0.5}, under=False)
    rc.add(rows, c, sc, b, "ours_folded", "published", out(0.5, True), params={"d_big": 0.5}, under=False)

    def matched(name, mode, mk, target):
        x, n, ok, o = rc.match(c, sc, b, mk, target, rc.BRACKET)
        rc.add(rows, c, sc, b, name, mode, o, knob=float(x), ok=ok, under=False,
               params={"cut": float(x), "target_false_exempt": float(target), "realised_false_exempt": float(n)})  # fmt: skip
        return float(x)

    x_lel = matched("ours_unfolded", "matched:leloux_pub", lambda x: out(x, False), t_lel)  # A5a
    x_rxy = matched("ours_unfolded", "matched:rule_xy", lambda x: out(x, False), t_rxy)  # P2 as pre-registered
    matched("ours_folded", "matched:rule_xy", lambda x: out(x, True), t_rxy)  # A5b: re-matched with folding on
    rc.add(
        rows,
        c,
        sc,
        b,
        "ours_folded",
        "at_cut:unfolded_matched_rule_xy",
        out(x_rxy, True),
        knob=x_rxy,
        under=False,
        params={"cut": x_rxy},
    )
    onces = [
        once("published cut 0.5", 0.5),
        once("unfolded cut matched to rule_xy", x_rxy),
        once("unfolded cut matched to leloux_pub", x_lel),
    ]
    return Result(n_units=len(units), units=list(units), months=list(b.ctx.months), n_episodes=len(b.ctx.scored), unit_years=float(b.ctx.unit_years),
                  once=onces, rows=rows, seconds=time.time() - t0)  # fmt: skip
