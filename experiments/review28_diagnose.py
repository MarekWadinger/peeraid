# type: ignore
# ruff: noqa: E501
"""Post hoc diagnosis of ``review28`` at Hill of Towie: drift of the first-year power curve (median of E / Ê and share of
days below 0.7 by year) and the native Papatheou limits at its 2.2-false-alarm setting. Writes
``results/review28/N1_hot_diagnosis.csv``. Run: ``uv run python experiments/review28_diagnose.py``."""

import gzip
import importlib.util
import json
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("experiments.review28", Path(__file__).with_name("review28.py"))
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)

if __name__ == "__main__":
    c = m._sb._core().bench_core()
    b = c.Bench("hot", fold=m._w6.hot_fold(c))
    units = list(b.ctx.units)
    run = ROOT / "results" / "review28" / "20261102T145641Z-7dbd322"
    fleet = next(
        f for f in json.loads(gzip.decompress((run / "result.json.gz").read_bytes()))["fleets"] if f["fleet"] == "hot"
    )
    t = next(r["knob"] for r in fleet["rows"] if r["method"] == "papatheou_native" and r["mode"] == "false2.2")
    P, W = m.scada("hot")
    q, E, _ = m.daily_native(P, W, b.ctx.hist.index[-1] + pd.Timedelta(days=1))
    nat = m.Native(q, E, b.ctx.hist.index, b.ctx.mon.index, units)
    level = (1 - 10.0 ** (-t)) ** 7
    limits = [float((stats.genextreme if k == "gev" else stats.gumbel_r).ppf(level, *p)) for k, *p in nat.gev.values()]
    qy = q.reindex(columns=units)
    out = pd.DataFrame({"median_q": qy.groupby(qy.index.year).median().median(axis=1),
                        "share_below_0_7": (qy < 0.7).groupby(qy.index.year).mean().mean(axis=1)})  # fmt: skip
    out.attrs["run"] = run.name
    out.to_csv(ROOT / "results" / "review28" / "N1_hot_diagnosis.csv")
    print(out.round(3).to_string())
    print(run.name, "t", round(t, 2), "limits above 1:", sum(x > 1 for x in limits), "of", len(limits))
