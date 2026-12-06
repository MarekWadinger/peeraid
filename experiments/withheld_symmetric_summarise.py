# type: ignore
# ruff: noqa: E501
"""Tables of ``withheld_symmetric`` (POST HOC, see its pre-statement) into ``results/withheld_symmetric/W1_*.csv``, in the
columns of ``results/review26/R1_*.csv``. Reads the latest clean run, or the run named by argv[1] (even if dirty; the
meta flag is printed). Intervals: paired unit x month bootstrap, 2000 draws (``review_summarise.boot``).
Run: ``uv run python experiments/withheld_symmetric_summarise.py [run_id]``."""

import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "withheld_symmetric"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
METHODS = ("ours_1d", "ours_3d", "rule_xy", "leloux_pub", "papatheou_port")
PAIRS = (("ours_1d", "ours_3d"), ("ours_1d", "rule_xy"), ("ours_1d", "leloux_pub"), ("ours_1d", "papatheou_port"),
         ("ours_3d", "rule_xy"))  # fmt: skip


def _run(run_id: str | None) -> tuple[dict, dict]:
    if run_id is None:
        res = rs.latest("withheld_symmetric")
        d = ROOT / "results" / "withheld_symmetric" / res["_run"].split("/")[1]
    else:
        d = OUT / run_id
        gz = d / "result.json.gz"
        res = json.loads(gzip.decompress(gz.read_bytes()) if gz.exists() else (d / "result.json").read_text())
    meta = json.loads((d / "meta.json").read_text())
    res["_run"], res["_commit"] = f"withheld_symmetric/{d.name}", meta["git_commit"][:7]
    return res, meta


def main() -> None:
    res, meta = _run(sys.argv[1] if len(sys.argv) > 1 else None)
    print("run", res["_run"], "commit", meta["git_commit"], "dirty", meta["git_dirty"])
    fl = {f["fleet"]: f for f in res["fleets"]}
    modes = sorted({r["mode"] for r in fl["hot2025"]["rows"] if r["mode"] != "published"},
                   key=lambda s: (s[:4] != "fals", float(s[5:] if s.startswith("false") else s[4:])))  # fmt: skip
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
            diffs += [x for x in t if x["scope"] == "pooled" or x["bin"] == "NOT_OK"]
    pub = []
    for m in METHODS:
        pub += [
            x
            for x in rs.compare(fl, (m, "published"), None, {"method": m, "mode": "published"}, bins=("all",))
            if x["scope"] == "pooled"
        ]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cells).to_csv(OUT / "W1_cells.csv", index=False)
    pd.DataFrame(pooled).to_csv(OUT / "W1_pooled_recall.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT / "W1_differences.csv", index=False)
    pd.DataFrame(pub).to_csv(OUT / "W1_published.csv", index=False)
    (OUT / "W1_source.json").write_text(json.dumps({"run": res["_run"], **meta}, indent=2, default=str) + "\n")
    c = pd.DataFrame(cells)
    print("cells", len(c), "all ok:", bool(c["ok"].all()))
    print(c[~c["ok"]] if not c["ok"].all() else "")


if __name__ == "__main__":
    main()
