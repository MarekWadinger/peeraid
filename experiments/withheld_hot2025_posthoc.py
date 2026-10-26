# ruff: noqa: E501
"""POST-HOC description of the withheld run (not part of P1-P4; written after the verdict, labelled as such).

Reads the stored run of ``withheld_hot2025`` (the one pre-registered run, never re-run) and looks at: the labelled
episodes that share an onset day on many turbines (a common-cause cluster), the recall with that cluster removed, the
false outage alarms by turbine and by month, and the missed episodes. Nothing here changes a verdict; every number is
exploratory. Writes ``results/withheld_hot2025_posthoc/*.csv``. Run: ``uv run python experiments/withheld_hot2025_posthoc.py``.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "withheld_hot2025_posthoc"
CLUSTER_MIN_UNITS = 5
"""An onset day shared by at least this many turbines marks a common-cause cluster (post-hoc choice)."""


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sm = _load("withheld_hot2025_summarise")


def _subset(row: dict, keep: np.ndarray) -> dict:
    ep = row["episodes"]
    return {
        "episodes": {k: [v for v, k_ in zip(ep[k], keep, strict=True) if k_] for k in ("u", "m", "det", "ttd", "dur")}
    }


def main() -> None:
    res, run, commit = sm.latest_clean("withheld_hot2025")
    OUT.mkdir(parents=True, exist_ok=True)
    eps = pd.DataFrame(res["scored_episodes"])
    nu, nm = res["n_units"], len(res["months"])
    share = eps.groupby("onset")["unit"].transform("nunique")
    cluster = (share >= CLUSTER_MIN_UNITS).to_numpy()
    comp = {r["method"]: r for r in res["competitors"]}
    matched = {r["mode"].split(":", 1)[1]: r for r in res["matched"]}
    rows = [{"item": "episodes", "value": len(eps)},
            {"item": f"episodes on an onset day shared by >= {CLUSTER_MIN_UNITS} turbines", "value": int(cluster.sum())},
            {"item": "onset days of those clusters", "value": ",".join(sorted(set(eps.loc[cluster, "onset"])))}]  # fmt: skip
    for scope, keep in (("all", np.ones(len(eps), bool)), ("without_cluster", ~cluster)):
        for name in sm.COMPETITORS:
            b = sm.boot(_subset(matched[name], keep), _subset(comp[name], keep), nu, nm)
            rows.append({"item": f"{scope}: matched {name}", "n": b["n"], "recall_ours_matched": b["recall_ours"],
                         "recall_competitor": b["recall_comp"], "diff": b["diff"], "ci_lo": b["lo"], "ci_hi": b["hi"]})  # fmt: skip
        det = np.asarray(res["outage"]["episodes"]["det"], dtype=bool)[keep]
        rows.append(
            {"item": f"{scope}: ours published recall", "n": int(keep.sum()), "recall_ours_matched": float(det.mean())}
        )
    tk = pd.DataFrame(res["outage"]["tickets"])
    tk["unit"] = [res["units"][int(u)] for u in tk["u"]]
    tk["month"] = [res["months"][int(m)] for m in tk["m"]]
    by_unit = tk.groupby("unit")[["false", "false_ex"]].sum().astype(int).sort_values("false_ex", ascending=False)
    by_month = tk.groupby("month")[["false", "false_ex"]].sum().astype(int)
    by_unit.assign(share=by_unit["false_ex"] / by_unit["false_ex"].sum()).to_csv(OUT / "false_by_unit.csv")
    by_month.to_csv(OUT / "false_by_month.csv")
    missed = eps[~np.asarray(res["outage"]["episodes"]["det"], dtype=bool)]
    missed.to_csv(OUT / "missed_episodes.csv", index=False)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "summary.csv", index=False)
    print(f"source run {run} commit {commit[:7]}")
    print(t.round(3).to_string(index=False))
    print("false outage alarms (exempt) by turbine, top 6 and share:")
    print(by_unit.assign(share=(by_unit["false_ex"] / by_unit["false_ex"].sum()).round(3)).head(6).to_string())
    print("false outage alarms by month:\n", by_month.T.to_string())
    print("missed episodes:\n", missed.to_string(index=False))


if __name__ == "__main__":
    main()
