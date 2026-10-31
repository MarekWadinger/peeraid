# type: ignore
# ruff: noqa: E501
"""Table of H4 of ``review12_prestatement.md`` into ``results/review12/H4_opening_budgets.csv`` from the latest clean run of ``review12``.
Bootstrap as ``review11_summarise`` (``review_summarise.compare``, 2000 draws). Run: ``uv run python experiments/review12_summarise.py``."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review12"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")


def main() -> None:
    res = rs.latest("review12")
    fl = {f["fleet"]: f for f in res["fleets"]}
    out = []
    for bud in (1.0, 2.0):
        mode = f"open:{bud}"
        for r in rs.compare(
            fl, ("ours_1d", mode), ("ours_3d", mode), {"openings_per_turbine_year": bud}, bins=("all",)
        ):
            f = r["scope"]
            if f in fl:
                a, b = rs.row_of(fl[f], "ours_1d", mode), rs.row_of(fl[f], "ours_3d", mode)
                uy = fl[f]["unit_years"]
                r |= {"cut_1d": a["knob"], "cut_3d": b["knob"], "target_open": a["params"]["target_open"], "realised_open_1d": a["params"]["realised_open"],
                      "realised_open_3d": b["params"]["realised_open"], "bracket_hi_1d": a["params"]["bracket_hi"], "bracket_hi_3d": b["params"]["bracket_hi"],
                      "ok_1d": a["ok"], "ok_3d": b["ok"], "exempt_fa_per_ty_1d": a["metrics"]["n_false_exempt"] / uy,
                      "exempt_fa_per_ty_3d": b["metrics"]["n_false_exempt"] / uy, "raw_fa_per_ty_1d": a["metrics"]["n_false"] / uy,
                      "raw_fa_per_ty_3d": b["metrics"]["n_false"] / uy}  # fmt: skip
            else:
                ua = sum(
                    rs.row_of(fl[g], "ours_1d", mode)["metrics"]["n_false_exempt"]
                    for g in fl
                    if g in r["fleets_used"].split(",")
                )
                ub = sum(
                    rs.row_of(fl[g], "ours_3d", mode)["metrics"]["n_false_exempt"]
                    for g in fl
                    if g in r["fleets_used"].split(",")
                )
                uyt = sum(fl[g]["unit_years"] for g in fl if g in r["fleets_used"].split(","))
                r |= {"exempt_fa_per_ty_1d": ua / uyt, "exempt_fa_per_ty_3d": ub / uyt}
            out.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).assign(run=res["_run"], commit=res["_commit"]).to_csv(OUT / "H4_opening_budgets.csv", index=False)


if __name__ == "__main__":
    main()
