"""Run EnergyFaultDetector's CARE baselines (AE, isolation forest, trivial) with its official ``CAREScore``.

One-off script, run with the *EnergyFaultDetector* interpreter (Python 3.12 + TensorFlow, installed at commit
43ee4a2 outside this project's environment), not with the project's: ``experiments/care_repro.py`` launches it.

Protocol = the package's notebook ``CARE to Compare.ipynb`` ("Create model per event"): per event dataset one model
trained on the training part rows with status 0, predictions on the prediction part, ``CAREScore.evaluate_event`` with
``ignore_normal_index`` = True for farm A (status there is failure-log derived) and False for B and C, criticality 72.
Per-event results are cached (resumable): ``<out>/<method>/seed<k>/<farm>/<event>.json`` plus the predictions
(``.npz``: time stamps, predicted anomaly, normal index), so any later scoring can be repeated.

Deviations from the notebook, stated: the notebook says the paper's numbers additionally need the farm-C filter
(rows with wind speed outside [cut-in, cut-off] or power < 0.01 removed from the training rows); implemented here with
cut-in / cut-off read from the training part's binned power curve (the notebook gives no formula). The isolation
forest is not in the package: built from the paper's description (sklearn, 100 trees, contamination 0.09, PCA keeping
99 % of the variance; the unstated scaler and imputer are standard / median). Seeds are set globally (keras / numpy /
random); the package exposes no seed of its own. Nothing is selected over seeds (the notebook suggests "select the
best of 5-10 runs"; we report every seed).
"""

import argparse
import json
import logging
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger("care_efd_run")
METHODS = ("ae", "iforest", "random", "all_anomaly", "all_normal")
IGNORE_NORMAL_INDEX = {"A": True, "B": False, "C": False}
POWER_WIND_C = ("power_6_avg", "wind_speed_236_avg")  # farm C active power, wind speed (anonymised names)


def _extract(zip_path: Path, member: str, dest_root: Path, nested: str = "") -> Path:
    """Extract one member (never executes anything); returns the path.

    ``nested``: name of a stored zip inside ``zip_path`` that holds the member (record versions 1 and 2 ship one zip
    per farm inside the outer archive; stored entries are seekable, so nothing but the member is written to disk).
    """
    target = dest_root / member
    if not target.exists():
        with zipfile.ZipFile(zip_path) as outer:
            if nested:
                with outer.open(nested) as fh, zipfile.ZipFile(fh) as z:
                    z.extract(member, dest_root)
            else:
                outer.extract(member, dest_root)
    return target


def _training_mask_c(x_train: pd.DataFrame, status_normal: pd.Series, colmap: dict[str, str]) -> pd.Series:
    """Farm-C training filter of the notebook (cut-in / cut-off from the binned power curve of the normal rows)."""
    p = x_train[colmap[POWER_WIND_C[0]]]
    w = x_train[colmap[POWER_WIND_C[1]]]
    ok = status_normal & p.notna() & w.notna()
    bins = np.floor(w[ok] / 0.5) * 0.5
    med = p[ok].groupby(bins).median()
    cnt = p[ok].groupby(bins).size()
    active = med[(med > 0.01) & (cnt >= 20)]
    if active.empty:
        return status_normal
    cut_in, cut_off = float(active.index.min()), float(active.index.max()) + 0.5
    in_range = (w >= cut_in) & (w < cut_off)
    drop = ~in_range | (p < 0.01)
    return status_normal & ~drop.fillna(False)


def _predict_iforest(x_train: pd.DataFrame, train_mask: pd.Series, x_test: pd.DataFrame, seed: int) -> pd.Series:
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    fit = x_train.loc[train_mask]
    keep = fit.columns[fit.notna().any()]
    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        PCA(n_components=0.99, svd_solver="full", random_state=seed),
        IsolationForest(n_estimators=100, contamination=0.09, random_state=seed),
    )
    pipe.fit(fit[keep].to_numpy(dtype=float))
    return pd.Series(pipe.predict(x_test[keep].to_numpy(dtype=float)) == -1, index=x_test.index)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="directory holding 'Wind Farm A/B/C' (CARE_To_Compare)")
    ap.add_argument("--zip", type=Path, required=True, help="archive to extract missing event csvs from")
    ap.add_argument("--zip-prefix", default="CARE_To_Compare", help="top-level folder inside the archive")
    ap.add_argument(
        "--nested-prefix", default=None, help="archive has one stored zip per farm: path prefix of 'Wind Farm X.zip'"
    )
    ap.add_argument("--index-column", choices=["time_stamp", "id"], default="time_stamp")
    ap.add_argument("--configs", type=Path, required=True, help="c2c_configs directory of the package")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--farm", choices=["A", "B", "C"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--events", default="", help="comma list of event ids (default: all of the farm)")
    ap.add_argument("--delete-extracted", action="store_true", help="remove each event csv after use")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    methods = args.methods.split(",")

    import os

    os.environ["TF_NUM_INTRAOP_THREADS"] = str(args.threads)
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    import keras
    from energy_fault_detector.config import Config
    from energy_fault_detector.evaluation import Care2CompareDataset, CAREScore
    from energy_fault_detector.fault_detector import FaultDetector

    wf = args.farm
    nested = f"{args.nested_prefix}Wind Farm {wf}.zip" if args.nested_prefix is not None else ""
    if nested:  # stage every farm's metadata files so the package's loader finds its layout
        for farm in "ABC":
            outer_member = f"{args.nested_prefix}Wind Farm {farm}.zip"
            for name in ("event_info.csv", "feature_description.csv"):
                _extract(args.zip, f"Wind Farm {farm}/{name}", args.root, outer_member)
    c2c = Care2CompareDataset(path=args.root, download_dataset=False)
    config = Config(str(args.configs / f"windfarm_{wf}.yaml"))
    c2c.update_c2c_config(config, wf)
    colmap = c2c._get_column_map(wf)
    info = c2c.event_info_all
    info = info[info["wind_farm"] == wf]
    ids = [int(e) for e in args.events.split(",")] if args.events else [int(e) for e in info["event_id"]]
    scorer = CAREScore(coverage_beta=0.5, reliability_beta=0.5, anomaly_detection_method="criticality")

    for event_id in ids:
        todo = [m for m in methods if not (args.out / m / f"seed{args.seed}" / wf / f"{event_id}.json").exists()]
        if not todo:
            continue
        t0 = time.time()
        if nested:
            member = f"Wind Farm {wf}/datasets/{event_id}.csv"
            path = _extract(args.zip, member, args.root, nested)
        else:
            member = f"{args.zip_prefix}/Wind Farm {wf}/datasets/{event_id}.csv"
            path = _extract(args.zip, member, args.root.parent)
        row = info[info["event_id"] == event_id].iloc[0]
        x_train, x_test = c2c.load_event_dataset(event_id, index_column=args.index_column)
        y_train = x_train["status_type_id"] == 0
        y_test = x_test["status_type_id"] == 0
        drop = ["asset_id", "status_type_id", "time_stamp"]
        x_train = x_train.drop(drop, axis=1, errors="ignore")
        x_test = x_test.drop(drop, axis=1, errors="ignore")
        train_mask = _training_mask_c(x_train, y_train, colmap) if wf == "C" else y_train
        rng = np.random.default_rng(args.seed * 100003 + event_id)
        for m in todo:
            keras.utils.set_random_seed(args.seed * 1000 + event_id)
            if m == "ae":
                model = FaultDetector(config)
                model.fit(sensor_data=x_train, normal_index=train_mask, save_models=False)
                pred = model.predict(x_test).predicted_anomalies.astype(bool)
            elif m == "iforest":
                pred = _predict_iforest(x_train, train_mask, x_test, args.seed)
            elif m == "random":
                pred = pd.Series(rng.random(len(x_test)) < 0.5, index=x_test.index)
            elif m == "all_anomaly":
                pred = pd.Series(True, index=x_test.index)
            else:
                pred = pd.Series(False, index=x_test.index)
            pred = pred.reindex(x_test.index).fillna(False).astype(bool)
            scorer._evaluated_events = []
            by_id = args.index_column == "id"
            start, end = (
                (row["event_start_id"], row["event_end_id"]) if by_id else (row["event_start"], row["event_end"])
            )
            ev = scorer.evaluate_event(
                event_id=event_id,
                event_start=start,
                event_end=end,
                event_label=row["event_label"],
                normal_index=y_test,
                predicted_anomalies=pred,
                ignore_normal_index=IGNORE_NORMAL_INDEX[wf],
            )
            out_dir = args.out / m / f"seed{args.seed}" / wf
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_dir / f"{event_id}.npz",
                time=x_test.index.values.astype("int64")
                if by_id
                else x_test.index.values.astype("datetime64[ns]").astype("int64"),
                pred=pred.to_numpy(),
                normal=y_test.to_numpy(),
                event_start=int(start) if by_id else np.datetime64(start, "ns").astype("int64"),
                event_end=int(end) if by_id else np.datetime64(end, "ns").astype("int64"),
                index_column=args.index_column,
            )
            rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in ev.items()}
            rec |= {
                "method": m, "seed": args.seed, "farm": wf, "event_label": str(row["event_label"]),
                "first_time_detected": str(ev["first_time_detected"]),
                "n_train_rows": int(train_mask.sum()), "n_test_rows": int(len(x_test)),
            }  # fmt: skip
            (out_dir / f"{event_id}.json").write_text(json.dumps(rec, default=str))
        LOG.info("farm %s event %s seed %s methods %s: %.0fs", wf, event_id, args.seed, todo, time.time() - t0)
        if args.delete_extracted and path.exists():
            path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
