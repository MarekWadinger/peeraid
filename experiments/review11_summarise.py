# type: ignore
# ruff: noqa: E501, E731
"""Tables of H1, H2, H3 of ``review11_prestatement.md`` into ``results/review11/*.csv`` from the latest clean run of ``review11``.

Bootstrap: unit x calendar-month paired, 2000 draws, 95 % percentile (``review_summarise.boot``; notice gained as ``review9_summarise.boot_notice``).
Run: ``uv run python experiments/review11_summarise.py``.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# RUN_SUFFIX="_b22" reads the runs at 2.2 exempt false alarms per turbine-year (``*_b22``) and writes beside the
# planned tables, never over them.
SUF = os.environ.get("RUN_SUFFIX", "")
OUT = ROOT / "results" / ("review11" + SUF)
WIND = ("hot", "penmanshiel", "kelmarsh")
A, T = ("ours_1d", "matched:rule_xy"), ("ours_3d", "matched:rule_xy")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rs = _load("review_summarise")
r9 = _load("review9_summarise")


def main() -> None:
    res = rs.latest("review11" + SUF)
    fl = {f["fleet"]: f for f in res["fleets"]}
    prov = {"run": res["_run"], "commit": res["_commit"]}
    h1(fl, prov)
    h2(fl, prov)
    h3(fl, prov)


def h1(fl, prov) -> None:
    cls_rows, bin_rows, rec_rows = [], [], []
    allcls = ["site", "remote", "commanded", "none"]
    grp = {"any logged action": lambda c: c != "none", "no logged action": lambda c: c == "none"}
    dbin = lambda n: "0-1" if n <= 1 else ("2" if n == 2 else ">=3")  # noqa: E731
    lbin = lambda d: "<=3 d" if d <= 3 else ">3 d"  # noqa: E731
    for scope in (*WIND, "pooled"):
        used = WIND if scope == "pooled" else (scope,)
        cl = np.array([s["cls"] for f in used for s in fl[f]["stops"]])
        nd = np.concatenate([fl[f]["n_def"] for f in used])
        du = np.concatenate([fl[f]["dur_days"] for f in used])
        for k in allcls:
            cls_rows.append(
                {
                    "scope": scope,
                    "class": k,
                    "n": int((cl == k).sum()),
                    "share": float((cl == k).mean()),
                    "n_stops": len(cl),
                }
            )
        for kind, fn, order in (("deficit_days", dbin, ("0-1", "2", ">=3")), ("stop_length", lbin, ("<=3 d", ">3 d"))):
            vals = np.array([fn(v) for v in (nd if kind == "deficit_days" else du)])
            for b in order:
                m = vals == b
                for k in (*allcls, "any logged action"):
                    sel = (cl != "none") if k == "any logged action" else (cl == k)
                    bin_rows.append({"scope": scope, "by": kind, "bin": b, "class": k, "n": int((m & sel).sum()), "n_in_bin": int(m.sum()),
                                     "share_in_bin": float((m & sel).sum() / m.sum()) if m.sum() else np.nan})  # fmt: skip
        items_all = [rs._item(fl[f], rs.row_of(fl[f], *A), rs.row_of(fl[f], *T)) for f in used]
        for g, fn in grp.items():
            items = []
            for f, it in zip(used, items_all, strict=True):
                msk = np.array([fn(s["cls"]) for s in fl[f]["stops"]])
                items.append({**it, "_m": msk})
            r = rs.boot(items, "all", mask_fn=lambda it: it["_m"])
            rec_rows.append({"scope": scope, "group": g, "n_stops": r["n"], "recall_1d": r["recall_a"], "recall_3d": r["recall_b"], "diff_1d_minus_3d": r["diff"],
                             "diff_lo": r["lo"], "diff_hi": r["hi"]})  # fmt: skip
        r = rs.boot(items_all, "all")
        rec_rows.append({"scope": scope, "group": "all stops", "n_stops": r["n"], "recall_1d": r["recall_a"], "recall_3d": r["recall_b"], "diff_1d_minus_3d": r["diff"], "diff_lo": r["lo"], "diff_hi": r["hi"]})  # fmt: skip
    for name, rows in (("H1_classes", cls_rows), ("H1_class_by_bin", bin_rows), ("H1_recall_by_group", rec_rows)):
        pd.DataFrame(rows).assign(**prov).to_csv(OUT / f"{name}.csv", index=False)


def h2(fl, prov) -> None:
    out = []
    for lab, ma, mb in (("primary: 1d openings = 3d openings at its A1 cut", ("ours_1d", "open:3d"), T),
                        ("secondary: both at the duration rule's total openings", ("ours_1d", "open:rule_xy"), ("ours_3d", "open:rule_xy"))):  # fmt: skip
        items, rows = {}, []
        for f in WIND:
            a, b3 = rs.row_of(fl[f], *ma), rs.row_of(fl[f], *mb)
            ok = a["ok"] is not False and b3["ok"] is not False
            ea, eb = a["episodes"], b3["episodes"]
            t1, t3 = np.array(ea["ttd"], float), np.array(eb["ttd"], float)
            both = (t1 >= 0) & (t3 >= 0)
            info = {"match": lab, "scope": f, "match_ok": ok, "n_labelled": len(t1), "n_det_1d": int((t1 >= 0).sum()), "n_det_3d": int((t3 >= 0).sum()),
                    "cut_1d": a["knob"], "cut_3d": b3["knob"], "open_1d": a["metrics"]["n_open"], "open_3d": b3["metrics"]["n_open"],
                    "share_earlier": float(((t3 - t1)[both] > 0).mean()), "share_later": float(((t3 - t1)[both] < 0).mean())}  # fmt: skip
            if ok:
                items[f] = {
                    "gain": (t3 - t1)[both],
                    "u": np.array(ea["u"])[both],
                    "m": np.array(ea["m"])[both],
                    "nu": len(fl[f]["units"]),
                    "nm": len(fl[f]["months"]),
                }
                rows.append({**info, **r9.boot_notice([items[f]])})
            else:
                rows.append(info)
        rows.append(
            {
                "match": lab,
                "scope": "pooled",
                "match_ok": all(r["match_ok"] for r in rows),
                **r9.boot_notice(list(items.values())),
                "farms_used": ",".join(items),
            }
        )
        out += rows
    pd.DataFrame(out).assign(**prov).to_csv(OUT / "H2_notice_label_free.csv", index=False)


def h3(fl, prov) -> None:
    out = []
    for eps in (0.5, 1.0):
        mode = f"budget:{eps}"
        rows = rs.compare(fl, ("ours_1d", mode), ("ours_3d", mode), {"fa_per_turbine_year": eps}, bins=("all",))
        for r in rows:
            f = r["scope"]
            if f in fl:
                a, b = rs.row_of(fl[f], "ours_1d", mode), rs.row_of(fl[f], "ours_3d", mode)
                r |= {"cut_1d": a["knob"], "cut_3d": b["knob"], "target": a["params"]["target_false_exempt"], "realised_1d": a["params"]["realised_false_exempt"],
                      "realised_3d": b["params"]["realised_false_exempt"], "bracket_hi_1d": a["params"]["bracket_hi"], "bracket_hi_3d": b["params"]["bracket_hi"],
                      "ok_1d": a["ok"], "ok_3d": b["ok"]}  # fmt: skip
            out.append(r)
    pd.DataFrame(out).assign(**prov).to_csv(OUT / "H3_low_budget_per_farm.csv", index=False)


if __name__ == "__main__":
    main()
