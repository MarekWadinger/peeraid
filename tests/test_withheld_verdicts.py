"""The pre-registered PASS / FAIL rules of the withheld run (``experiments/withheld_hot2025_preregistration.md``)."""

import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[1] / "experiments" / "withheld_hot2025_summarise.py"
_spec = importlib.util.spec_from_file_location("withheld_hot2025_summarise", _path)
assert _spec is not None and _spec.loader is not None
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
verdicts = _mod.verdicts


def _comps(rule_xy=(True, 0.3, 0.1), leloux=(True, 0.0, -0.2), v2021=(True, 0.7, 0.5)):
    names = ("rule_xy", "peers_leloux", "v2021")
    return {n: {"ok": ok, "diff": d, "lo": lo} for n, (ok, d, lo) in zip(names, (rule_xy, leloux, v2021), strict=True)}


def test_p1_at_the_limit_passes_and_above_it_fails():
    assert verdicts(3.3, _comps(), 22)["P1"]["pass"]
    assert not verdicts(3.31, _comps(), 22)["P1"]["pass"]


def test_p2_needs_a_positive_difference_with_lower_bound_above_zero():
    assert verdicts(1.0, _comps(rule_xy=(True, 0.3, 0.01)), 22)["P2"]["pass"]
    assert not verdicts(1.0, _comps(rule_xy=(True, 0.3, 0.0)), 22)["P2"]["pass"]
    assert not verdicts(1.0, _comps(rule_xy=(True, -0.1, -0.3)), 22)["P2"]["pass"]


def test_p2_and_p4_fail_when_the_competitor_is_not_matchable():
    v = verdicts(1.0, _comps(rule_xy=(False, 0.5, 0.4), v2021=(False, 0.9, 0.8)), 22)
    assert not v["P2"]["pass"] and not v["P4"]["pass"]


@pytest.mark.parametrize(
    ("leloux", "expected"),
    [((True, -0.10, -0.3), True), ((True, -0.11, -0.3), False), ((True, 0.2, -0.1), True), ((False, -0.9, -1.0), True)],
)
def test_p3_allows_a_loss_of_at_most_ten_points_or_an_unmatchable_leloux(leloux, expected):
    assert verdicts(1.0, _comps(leloux=leloux), 22)["P3"]["pass"] is expected


def test_exploratory_flag_below_twenty_episodes():
    assert verdicts(1.0, _comps(), 19)["exploratory"]
    assert not verdicts(1.0, _comps(), 20)["exploratory"]
