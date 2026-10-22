# type: ignore
"""Old versus corrected rolling-quantile numbers (post-hoc erratum of ``research/results/jam.md``).

Reads the committed runs only: old ``jam_design_rq`` (``OLD_DESIGN``) vs the latest, and ``results/jam_erratum``.
Writes ``results/jam_erratum/*.csv`` and prints the tables.
Usage: ``uv run python experiments/jam_erratum_summarise.py``.
"""

import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OLD_DESIGN = "20261021T174855Z-dd8ab39"
OUT = ROOT / "results" / "jam_erratum"


def _summ():
    spec = importlib.util.spec_from_file_location("jam_summarise", Path(__file__).with_name("jam_summarise.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _read(p: Path) -> dict:
    return json.loads(gzip.open(p, "rt").read() if p.suffix == ".gz" else p.read_text())


def _design(js, run: Path) -> pd.DataFrame:
    d = _read(next(run.glob("result.json*")))
    rows = [
        {"fleet": f["fleet"], "fold": f["fold"], "fold_episodes": f["n_episodes"], **r}
        for f in d["folds"]
        for r in f["rows"]
    ]
    return pd.DataFrame(rows)


def main() -> None:
    js = _summ()
    runs = sorted((ROOT / "results" / "jam_design_rq").glob("*"))
    old_run = next(r for r in runs if r.name == OLD_DESIGN)
    new_run = runs[-1]
    out = []
    for lab, run in (("old", old_run), ("corrected", new_run)):
        df = _design(js, run)
        keys = {k for k in df["key"].unique() if k.endswith("|n5|m7")}
        t = js.select_amr(df, "rq", keys)
        t["run"] = lab
        out.append(t)
        print(lab, "selected:", js.pick(t)["key"], run.name)
    t = pd.concat(out)
    t.to_csv(OUT / "design_rq_old_vs_corrected.csv", index=False)
    print(t.round(3).to_string(index=False))
    run = sorted(OUT.glob("2*"))[-1]
    d = _read(next(run.glob("result.json*")))
    print("assessable share:", json.dumps(d["assessable_share"]))
    rows = []
    for r in d["rows"]:
        rows.append(
            {
                "fleet": r["fleet"],
                "eps": r["eps"],
                "mode": r["mode"],
                **{
                    f"old_{k}": v
                    for k, v in r["old"].items()
                    if k in ("n_open", "false_rate_exempt", "ratio", "recall")
                },
                **{
                    f"new_{k}": v
                    for k, v in r["new"].items()
                    if k in ("n_open", "false_rate_exempt", "ratio", "recall")
                },
            }
        )
    h = pd.DataFrame(rows)
    h.to_csv(OUT / "heldout_rq_old_vs_corrected.csv", index=False)
    nom = h[h["mode"] == "nominal"]
    for lab in ("old", "new"):
        inb = (nom[f"{lab}_ratio"] >= 0.5) & (nom[f"{lab}_ratio"] <= 1.2)
        prim = nom[nom["fleet"].isin(["7333", "penmanshiel", "kelmarsh"])]
        pin = (prim[f"{lab}_ratio"] >= 0.5) & (prim[f"{lab}_ratio"] <= 1.2)
        print(
            lab,
            "RQ-30 cells in band: 12 primary",
            int(pin.sum()),
            "of",
            len(prim),
            "; all 16",
            int(inb.sum()),
            "; median abs log ratio primary",
            float(np.median(np.abs(np.log((prim[f"{lab}_false_rate_exempt"] * 1.0 + 1e-9) / prim["eps"])))),
        )
    print(h.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
