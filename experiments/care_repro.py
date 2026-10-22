"""Reproduce the CARE baselines (autoencoder, isolation forest, random, all-anomaly, all-normal) per dataset version.

The runs themselves are made by ``scripts/care_efd_run.py`` with EnergyFaultDetector at commit 43ee4a2 in a separate
interpreter (Python 3.12 + TensorFlow; not a dependency of this project). Its protocol is the package's notebook
"CARE to Compare" (one model per event dataset, trained on the status-0 rows of the training part, official
``CAREScore.evaluate_event`` with criticality 72). This experiment aggregates the cached per-event evaluations with the
package's official ``CAREScore.get_final_score`` (``scripts/care_efd_score.py``, run in that interpreter) and checks
that ``anomalydetection.care.care_score`` (the port our own methods are scored with) gives the same numbers.

Run: make experiment EXP=care_repro. The per-event predictions stay in ``data/external/care_v6/efd_runs`` (gitignored,
CC BY-SA derived data); this run's result.json holds every per-event evaluation.
"""

import json
import subprocess  # nosec B404 - fixed interpreter and script, no shell
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import DirectoryPath, FilePath, PositiveInt

from anomalydetection.care import EventEval, care_pack_eval, care_score
from anomalydetection.experiment import ExperimentConfig, ExperimentResult


class Config(ExperimentConfig):
    efd_python: FilePath
    """Interpreter with EnergyFaultDetector installed (``uv venv --python 3.12`` + ``uv pip install``)."""
    efd_commit: str
    scorer: FilePath = Path("scripts/care_efd_score.py")
    runs: dict[str, DirectoryPath]
    """Dataset version label -> directory written by ``scripts/care_efd_run.py`` (``<method>/seed<k>/<farm>/``)."""
    expected_events: PositiveInt = 95
    published: dict[str, float] = {"ae": 0.66, "random": 0.5, "all_anomaly": 0.0, "all_normal": 0.0}
    """CARE paper (journal §4.3, arXiv v2 Fig. 3): AE NBM 0.66, random 0.50, trivial strategies 0, IF below 0.5."""


class Score(ExperimentResult):
    """Official ``CAREScore`` aggregation of one (version, method, seed, selection)."""

    version: str
    method: str
    seed: int
    selection: str
    """``all`` or a farm letter."""
    n_events: int
    score: float
    coverage: float
    earliness: float
    reliability: float
    accuracy: float
    n_anomaly: int
    n_normal: int
    n_detected_anomaly: int
    n_detected_normal: int
    port_score: float
    """The same final score from ``anomalydetection.care.care_score`` on the per-event records."""


class Result(ExperimentResult):
    efd_commit: str
    efd_version_note: str
    scores: list[Score]
    events: list[str]
    """One text per event evaluation: ``version|method|seed|farm|event_id|label|`` + ``care.care_pack_eval``
    (``weighted_score|max_criticality|tp|fp|tn|fn``); the package's own record of every event, kept compact."""
    port_max_abs_diff: float
    """Largest |official - port| over every final score and sub-score."""
    n_events_by_run: dict[str, int]


def _nan(value: Any) -> float:
    return float("nan") if value is None else float(value)


def _days(value: Any) -> float | None:
    """``early_detection_time`` of the package's record: a Timedelta rendered as text, or NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return float(pd.Timedelta(value).total_seconds() / 86400)


def _evals(records: list[dict[str, Any]]) -> list[EventEval]:
    return [
        EventEval(
            event_id=r["event_id"], label=r["event_label"], weighted_score=_nan(r["weighted_score"]),
            max_criticality=int(r["max_criticality"]), early_detection_days=_nan(_days(r["early_detection_time"])),
            f_beta_score=_nan(r["f_beta_score"]), accuracy=float(r["accuracy"]),
            tp=int(r["tp"]), fp=int(r["fp"]), tn=int(r["tn"]), fn=int(r["fn"]),
        )
        for r in records
    ]  # fmt: skip


def run(config: Config) -> Result:
    scores: list[Score] = []
    events: list[str] = []
    worst = 0.0
    n_by_run: dict[str, int] = {}
    for version, directory in config.runs.items():
        proc = subprocess.run(  # nosec B603
            [str(config.efd_python), "-I", str(config.scorer), "--runs", str(directory)],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        data = json.loads(proc.stdout)
        for method, by_seed in data.items():
            for seed, entry in by_seed.items():
                records = entry["records"]
                n_by_run[f"{version}|{method}|{seed}"] = len(records)
                for r, ev in zip(records, _evals(records), strict=True):
                    head = f"{version}|{method}|{seed}|{r['farm']}|{r['event_id']}|{r['event_label']}|"
                    events.append(head + care_pack_eval(ev))
                for selection in ("all", "A", "B", "C"):
                    off = entry[selection]
                    if off is None:
                        continue
                    chosen = [r for r in records if selection == "all" or r["farm"] == selection]
                    port = care_score(_evals(chosen))
                    for key in ("score", "coverage", "earliness", "reliability", "accuracy"):
                        worst = max(worst, abs(off[key] - getattr(port, key)))
                    scores.append(
                        Score(
                            version=version, method=method, seed=int(seed), selection=selection,
                            n_events=len(chosen), port_score=port.score, **off,
                        )
                    )  # fmt: skip
    if not np.isfinite(worst):
        raise RuntimeError("non-finite score difference")
    return Result(
        efd_commit=config.efd_commit,
        efd_version_note="EnergyFaultDetector installed from the git checkout at efd_commit into a separate venv",
        scores=scores, events=events, port_max_abs_diff=worst, n_events_by_run=n_by_run,
    )  # fmt: skip
