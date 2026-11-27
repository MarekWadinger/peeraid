# type: ignore
# ruff: noqa: E501
"""Tables of ``review26_prestatement.md`` (R1, R2) into ``results/review26/*.csv`` from the latest clean runs of
``review26_r1`` and ``review26_r2``. Intervals: paired unit x month bootstrap, 2000 draws (``review_summarise.boot``).
Run: ``uv run python experiments/review26_summarise.py``. EXPLORATORY."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review26"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
METHODS = ("ours_1d", "ours_3d", "rule_xy", "leloux_pub")
PAIRS = (("ours_1d", "rule_xy"), ("ours_1d", "leloux_pub"), ("ours_3d", "rule_xy"), ("ours_1d", "ours_3d"))


def r1() -> None:
    res = rs.wind_run("review26_r1")
    fl = {k: v for k, v in res.items() if not k.startswith("_")}
    modes = sorted(
        {r["mode"] for r in fl["hot"]["rows"] if r["mode"] != "published"},
        key=lambda s: (s[:4] != "fals", float(s[5:] if s.startswith("false") else s[4:])),
    )
    cells, pooled, diffs = [], [], []
    for mode in modes:
        for m in METHODS:
            for f, v in fl.items():
                r = rs.row_of(v, m, mode)
                cells.append({"mode": mode, "method": m, "fleet": f, "knob": r["knob"], "target": r["params"]["target"],
                              "realised": r["params"]["realised"], "ok": r["ok"], "recall": r["metrics"]["recall"],
                              "n_detected": r["metrics"]["n_detected"], "n_open": r["metrics"]["n_open"],
                              "n_false_exempt": r["metrics"]["n_false_exempt"]})  # fmt: skip
            t = rs.compare(fl, (m, mode), None, {"mode": mode, "method": m}, bins=("all",))
            pooled += [x for x in t if x["scope"] == "pooled"]
        for a, b in PAIRS:
            t = rs.compare(fl, (a, mode), (b, mode), {"mode": mode, "a": a, "b": b}, bins=("all",))
            diffs += [x for x in t if x["scope"] in ("pooled", *fl)]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cells).to_csv(OUT / "R1_cells.csv", index=False)
    pd.DataFrame(pooled).to_csv(OUT / "R1_pooled_recall.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT / "R1_differences.csv", index=False)
    pub = []
    for m in METHODS:
        pub += [
            x
            for x in rs.compare(fl, (m, "published"), None, {"method": m, "mode": "published"}, bins=("all",))
            if x["scope"] == "pooled"
        ]
    pd.DataFrame(pub).to_csv(OUT / "R1_published.csv", index=False)
    print(res["_run"], res["_commit"])


def r2(exp: str = "review26_r2", matched: str = "matched:rule_xy", tag: str = "R2") -> None:
    res = rs.wind_run(exp)
    fl = {k: v for k, v in res.items() if not k.startswith("_")}
    rows = []
    for mode in ("cut0.5", matched):
        t = rs.compare(fl, ("fix", mode), ("stated", mode), {"mode": mode, "a": "fix", "b": "stated"}, bins=("all",))
        rows += t
        for v in ("fix", "stated"):
            for f, x in fl.items():
                r = rs.row_of(x, v, mode)
                rows.append({"mode": mode, "a": v, "scope": f"{f}:{v}", "bin": "single", "n_faults": r["metrics"]["n_episodes"], "recall_a": r["metrics"]["recall"],
                             "false_exempt_a": r["metrics"]["n_false_exempt"], "false_per_unit_year_a": r["metrics"]["false_rate_exempt"],
                             "false_raw_per_unit_year": r["metrics"]["false_rate_raw"], "knob": r["knob"]})  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / f"{tag}_recall_false.csv", index=False)
    pd.DataFrame([s for v in fl.values() for s in v["long_stops"]]).to_csv(OUT / f"{tag}_long_stops.csv", index=False)
    pd.DataFrame([s for v in fl.values() for s in v["after_long"]]).to_csv(OUT / f"{tag}_after_long.csv", index=False)
    risk = pd.DataFrame([s for v in fl.values() for s in v["risk"]])
    risk.to_csv(OUT / f"{tag}_risk.csv", index=False)
    pd.DataFrame([{"fleet": f, **v["checks"]} for f, v in fl.items()]).to_csv(OUT / f"{tag}_checks.csv", index=False)
    print(res["_run"], res["_commit"])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    r1()
    r2()
    r2("review26_r2_b22", "matched:2.2", "R2_b22")
