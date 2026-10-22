"""Summaries of the CARE native-protocol track: ``results/care_native/`` and ``results/care_repro/`` summary.csv.

Reads the latest run of ``care_native_a`` / ``_b`` / ``_c`` (our methods) and ``care_repro`` (EnergyFaultDetector
baselines) and scores with ``anomalydetection.care.care_score``. Only clean runs (``git_dirty`` false) are read.
Two event sets: ``all95`` (every dataset; ours predict "all normal" where they cannot run) and ``scorable``
(the datasets on which our methods ran, ``status == "ok"``; the baselines are rescored on exactly these).
Also writes the run ids.

Run: uv run python experiments/care_summarise.py
"""

import csv
import json
from pathlib import Path

import numpy as np

from anomalydetection.care import EventEval, care_score, care_unpack_eval

RESULTS = Path("results")
FARMS = ("A", "B", "C")


def _latest(name: str) -> Path:
    runs = sorted(p for p in (RESULTS / name).iterdir() if p.is_dir())
    for run in reversed(runs):
        meta = json.loads((run / "meta.json").read_text())
        if not meta["git_dirty"]:
            return run
    raise FileNotFoundError(f"no clean run of {name}")


_EVENT_FIELDS = (
    "event_id", "asset_id", "label", "status", "n_pred_steps", "n_history_days", "n_monitored_days",
    "n_evaluable_days", "median_peers",
)  # fmt: skip


def _row(evals: list[EventEval]) -> dict[str, float | int]:
    s = care_score(evals)
    return {
        "n_events": len(evals), "n_anomaly": s.n_anomaly, "n_normal": s.n_normal, "score": s.score,
        "coverage": s.coverage, "earliness": s.earliness, "reliability": s.reliability, "accuracy": s.accuracy,
        "detected_anomaly": s.n_detected_anomaly, "alarmed_normal": s.n_detected_normal,
    }  # fmt: skip


N_BOOT = 1000


def _bootstrap(runs: list[list[EventEval]], seed: int = 0) -> tuple[float, float]:
    """95 % percentile interval of the pooled CARE score (mean over the runs / seeds) resampling events.

    Anomaly and normal events are resampled separately (strata), the same events in every run. ``runs`` hold the same
    events in the same order. Events are the resampling unit; turbines are not (36 turbines, 95 events).
    """
    rng = np.random.default_rng(seed)
    anomaly = [i for i, e in enumerate(runs[0]) if e.label == "anomaly"]
    normal = [i for i, e in enumerate(runs[0]) if e.label == "normal"]
    draws = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = np.concatenate([rng.choice(anomaly, len(anomaly)), rng.choice(normal, len(normal))])
        draws[b] = np.mean(
            [care_score([run[i].model_copy(update={"event_id": k}) for k, i in enumerate(pick)]).score for run in runs]
        )
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def ours() -> tuple[list[dict], dict[str, str], dict[int, str]]:
    rows: list[dict] = []
    runs: dict[str, str] = {}
    by_farm: dict[str, list[dict]] = {}
    for farm in FARMS:
        run = _latest(f"care_native_{farm.lower()}")
        runs[f"care_native_{farm.lower()}"] = run.name
        by_farm[farm] = json.loads((run / "result.json").read_text())["events"]
    status = {e["event_id"]: e["status"] for farm in FARMS for e in by_farm[farm]}
    _write(
        RESULTS / "care_native" / "events.csv",
        [
            {"farm": farm}
            | {k: e[k] for k in _EVENT_FIELDS}
            | {"true_share_amr_sb": e["true_share"].get("amr_sb|eps=0.5|lag=1")}
            for farm in FARMS
            for e in by_farm[farm]
        ],
    )
    keys = list(by_farm["A"][0]["evals"])
    for key in keys:
        method, eps, lag = (part.split("=")[-1] if "=" in part else part for part in key.split("|"))
        for subset in ("all95", "scorable"):
            for sel in ("all", *FARMS):
                evs = [
                    care_unpack_eval(e["evals"][key], e["event_id"], e["label"])
                    for farm in FARMS
                    if sel in ("all", farm)
                    for e in by_farm[farm]
                    if subset == "all95" or e["status"] == "ok"
                ]
                if not any(e.label == "anomaly" for e in evs) or not any(e.label == "normal" for e in evs):
                    continue
                row = {"method": method, "eps": eps, "lag": lag, "selection": sel, "subset": subset} | _row(evs)
                if sel == "all" and (eps in ("na", "0.5")) and lag in ("1", "na"):
                    row["score_lo"], row["score_hi"] = _bootstrap([evs])
                rows.append(row)
    return rows, runs, status


def baselines(status: dict[int, str]) -> tuple[list[dict], str]:
    run = _latest("care_repro")
    data = json.loads((run / "result.json").read_text())
    by_run: dict[tuple[str, str, int], list[tuple[str, int, EventEval]]] = {}
    for text in data["events"]:
        version, method, seed, farm, event_id, label, packed = text.split("|", 6)
        ev = care_unpack_eval(packed, int(event_id), label)  # type: ignore[arg-type]
        by_run.setdefault((version, method, int(seed)), []).append((farm, int(event_id), ev))
    rows: list[dict] = []
    groups = sorted({(v, m) for v, m, _ in by_run})
    for version, method in groups:
        seeds = sorted(s for v, m, s in by_run if (v, m) == (version, method))
        for subset in ("all95", "scorable"):
            for sel in ("all", *FARMS):
                per_seed = []
                seed_evals: list[list[EventEval]] = []
                for s in seeds:
                    evs = [
                        ev
                        for farm, event_id, ev in by_run[(version, method, s)]
                        if (sel in ("all", farm)) and (subset == "all95" or status.get(event_id) == "ok")
                    ]
                    labels = {e.label for e in evs}
                    if labels != {"anomaly", "normal"}:
                        continue
                    per_seed.append(_row(evs))
                    seed_evals.append(evs)
                if not per_seed:
                    continue
                agg: dict[str, float | int | str] = {
                    "version": version, "method": method, "selection": sel, "subset": subset,
                    "n_seeds": len(per_seed), "n_events": per_seed[0]["n_events"],
                    "n_anomaly": per_seed[0]["n_anomaly"], "n_normal": per_seed[0]["n_normal"],
                }  # fmt: skip
                for k in (
                    "score",
                    "coverage",
                    "earliness",
                    "reliability",
                    "accuracy",
                    "detected_anomaly",
                    "alarmed_normal",
                ):
                    vals = np.array([r[k] for r in per_seed], dtype=float)
                    agg[f"{k}_mean"] = float(vals.mean())
                    agg[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
                agg["score_per_seed"] = " ".join(f"{r['score']:.4f}" for r in per_seed)
                if sel == "all":
                    agg["score_lo"], agg["score_hi"] = _bootstrap(seed_evals)
                rows.append(agg)
    return rows, run.name


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    o_rows, o_runs, status = ours()
    b_rows, b_run = baselines(status)
    _write(RESULTS / "care_native" / "summary.csv", o_rows)
    _write(RESULTS / "care_repro" / "summary.csv", b_rows)
    (RESULTS / "care_native" / "runs.json").write_text(json.dumps({**o_runs, "care_repro": b_run}, indent=2) + "\n")
    print(json.dumps({**o_runs, "care_repro": b_run}, indent=2))


if __name__ == "__main__":
    main()
