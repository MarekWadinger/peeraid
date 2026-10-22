# ruff: noqa: E501
"""Re-create the 2021 readout for module 1.6.7 with the code of the tag ``method-2021`` (opponent fix M3).

Run with the tag's source first on the path, from this worktree:

    PYTHONPATH=<worktree at method-2021>/src uv run python scripts/readout_2021.py <data json> <out root>

The 2021 pipeline (``anomaly_detection.tidy_detection`` at the tag): ``json_to_df``, a RANDOM 80 % split of the days
(``train_test_split``, seed 42), KNN ensemble trained on the train days with the 2021 contamination estimator, outlier
labels and scores evaluated on ALL days with ``negative_aware=True``. Hence the 2021 readout is in-sample for the 80 %
train days and non-causal (days after a day are in the training set). The 2021 data snapshot is not archived: the file
is the final one (to 2022-02-16); the paper's Figure 1 axis ends in mid September 2021, so the pipeline is run on the final
file and on the file cut at 2021-09-15 and 2021-09-30 (cuts are our approximation of the snapshot).

Writes ``<out root>/readout_2021/<run_id>/{config,meta,result}.json`` (meta: tag commit, this script's commit, dirty flag).
"""

import hashlib
import json
import subprocess  # nosec B404
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

import anomalydetection
from anomalydetection.anomaly_detection import tidy_detection
from anomalydetection.core.load import get_se_as_df

STORY = "1.6.7"
CUTS = {"final": None, "cut_2021-09-30": "2021-09-30", "cut_2021-09-15": "2021-09-15"}
MIN_OUTLIERS = 15
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
"""Other seeds of the random 80 % day split (the 2021 run used 42), a robustness check of the readout."""


def git(*a: str, cwd: str | None = None) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True, cwd=cwd).stdout.strip()  # nosec


def readout(data: pd.DataFrame, story: str, seed: int = 42) -> dict:
    out, sc = tidy_detection(data, random_state_num=seed, report=False, plot=False)
    out = out.loc[:, ~out.columns.duplicated()].astype(float)
    sc = sc.loc[:, ~sc.columns.duplicated()].astype(float)
    n_out = out.sum()
    s = sc[story]
    ma = s.rolling(7, min_periods=1).mean()
    flags = out[story] > 0
    first = s.index[flags.to_numpy()][:1]
    return {
        "n_modules": int(out.shape[1]), "n_days": int(len(out)), "first_day": str(out.index[0].date()),
        "last_day": str(out.index[-1].date()),
        "story_n_outliers": int(n_out[story]), "story_first_outlier": str(first[0].date()) if len(first) else None,
        "story_outlier_days": [str(d.date()) for d in s.index[flags.to_numpy()]],
        "story_outliers_from_2021_08_05": int(flags[flags.index >= "2021-08-05"].sum()),
        "story_outliers_before_2021_08_05": int(flags[flags.index < "2021-08-05"].sum()),
        "modules_above_15": int((n_out > MIN_OUTLIERS).sum()),
        "story_rank_by_outliers": int(1 + (n_out > n_out[story]).sum()),
        "story_scores": [float(v) for v in s], "story_score_ma7": [float(v) for v in ma],
        "dates": [str(d.date()) for d in s.index],
        "n_outliers_top10": {k: int(v) for k, v in n_out.sort_values(ascending=False).head(10).items()},
    }  # fmt: skip


def main(data_path: str, out_root: str) -> None:
    started = datetime.now(UTC)
    tag_dir = str(Path(anomalydetection.__file__).resolve().parents[2])
    tag_commit = git("rev-parse", "HEAD", cwd=tag_dir)
    full = get_se_as_df(data_path)  # raw daily frame, one column per entity
    res = {}
    for name, cut in CUTS.items():
        frame = full if cut is None else full[full.index.tz_localize(None) <= pd.Timestamp(cut)]
        res[name] = readout(frame.copy(), STORY)
        res[name]["seed_sensitivity"] = {}
        for seed in SEEDS:
            r = readout(frame.copy(), STORY, seed)
            res[name]["seed_sensitivity"][str(seed)] = {
                "story_n_outliers": r["story_n_outliers"],
                "flagged_2021_08_05": "2021-08-05" in r["story_outlier_days"],
                "story_rank_by_outliers": r["story_rank_by_outliers"],
                "modules_above_15": r["modules_above_15"],
                "first_outlier_from_2021_08_01": next((d for d in r["story_outlier_days"] if d >= "2021-08-01"), None),
            }
    here = str(Path(__file__).resolve().parents[1])
    run_id = f"{started:%Y%m%dT%H%M%SZ}-{git('rev-parse', '--short', 'HEAD', cwd=here)}"
    d = Path(out_root) / "readout_2021" / run_id
    d.mkdir(parents=True)
    dirty = bool(git("status", "--porcelain", "--", "src", "experiments", "scripts", cwd=here))
    (d / "config.json").write_text(json.dumps({"data": data_path, "cuts": CUTS, "story": STORY, "min_outliers": MIN_OUTLIERS,
                                               "classifier": "K Nearest Neighbors", "outliers_rate": 0.0046, "seed": 42, "seeds_sensitivity": list(SEEDS)}, indent=2))  # fmt: skip
    (d / "meta.json").write_text(json.dumps({
        "experiment": "readout_2021", "run_id": run_id, "tag": "method-2021", "tag_commit": tag_commit,
        "git_commit": git("rev-parse", "HEAD", cwd=here), "git_dirty": dirty,
        "data_md5": hashlib.md5(Path(data_path).read_bytes()).hexdigest(),  # nosec
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
        "pyod": version("pyod"), "started": started.isoformat(), "finished": datetime.now(UTC).isoformat(),
    }, indent=2))  # fmt: skip
    (d / "result.json").write_text(json.dumps(res))
    print(d)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
