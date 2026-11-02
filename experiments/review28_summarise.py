# type: ignore
# ruff: noqa: E501
"""Tables of ``review28_prestatement.md`` (N1) into ``results/review28/*.csv`` from the latest clean run of ``review28``.
Intervals: paired unit x month bootstrap, 2000 draws (``review_summarise.compare``).
Run: ``uv run python experiments/review28_summarise.py``. EXPLORATORY."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review28"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
METHODS = ("ours_1d", "papatheou_native", "papatheou_port", "rule_xy_native", "rule_xy", "leloux_native", "leloux_pub")
NATIVE = (("papatheou_native", "papatheou_port"), ("rule_xy_native", "rule_xy"), ("leloux_native", "leloux_pub"))
PAIRS = tuple(("ours_1d", n) for n, _ in NATIVE) + NATIVE

if __name__ == "__main__":
    res = rs.wind_run("review28")
    fl = {k: v for k, v in res.items() if not k.startswith("_")}
    modes = ["published"] + sorted(
        {r["mode"] for r in fl["hot"]["rows"] if r["mode"] != "published"},
        key=lambda s: (s[:4] != "fals", float(s[5:] if s.startswith("false") else s[4:])),
    )
    pooled, diffs = [], []
    for mode in modes:
        for m in METHODS:
            t = rs.compare(fl, (m, mode), None, {"mode": mode, "method": m}, bins=("all",))
            for x in t:
                if x["scope"] == "pooled":
                    x["false_exempt_per_uy"] = (
                        x.get("false_a", float("nan")) / x["unit_years"] if "unit_years" in x else None
                    )
                    pooled.append(x)
        if mode == "published":
            continue
        for a, b in PAIRS:
            t = rs.compare(fl, (a, mode), (b, mode), {"mode": mode, "a": a, "b": b}, bins=("all",))
            diffs += [x for x in t if x["scope"] in ("pooled", *fl)]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pooled).to_csv(OUT / "N1_pooled_recall.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT / "N1_differences.csv", index=False)
    print(res["_run"], res["_commit"], {f: v.get("curve_units") for f, v in fl.items()})
