import math

import numpy as np
import pandas as pd
import pytest

from anomalydetection.metrics import detection_metrics, estimation_error

UNITS = ["a", "b"]
INDEX = pd.date_range("2021-01-01", periods=6, freq="D")


def frame(a: list, b: list, dtype: type = bool) -> pd.DataFrame:
    return pd.DataFrame({"a": a, "b": b}, index=INDEX).astype(dtype)


def test_estimation_error_values() -> None:
    c = pd.Series([0.1, 0.2, 0.3], index=["x", "y", "z"])
    c_hat = pd.Series([0.35, 0.1, 0.2], index=["z", "x", "y"])  # other order, +0.05 on z
    out = estimation_error(c_hat, c)
    assert out["mae"] == pytest.approx(0.05 / 3)
    assert out["median_ae"] == pytest.approx(0.0)
    assert out["bias"] == pytest.approx(0.05 / 3)
    assert out["spearman"] == pytest.approx(1.0)
    assert out["kendall"] == pytest.approx(1.0)
    assert out["n"] == 3


def test_estimation_error_constant_has_no_rank_correlation() -> None:
    c = pd.Series([0.1, 0.2], index=["x", "y"])
    out = estimation_error(pd.Series([0.01, 0.01], index=["x", "y"]), c)
    assert math.isnan(out["spearman"]) and math.isnan(out["kendall"])


def test_estimation_error_rejects_other_units() -> None:
    with pytest.raises(ValueError, match="same unique units"):
        estimation_error(pd.Series([0.1], index=["x"]), pd.Series([0.1], index=["y"]))


def test_detection_metrics_by_hand() -> None:
    y = frame([0, 1, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0])
    alarms = frame([0, 0, 1, 1, 0, 0], [1, 0, 0, 0, 0, 0])
    scores = frame([0.0, 0.8, 0.9, 0.7, 0.6, 0.1], [0.5, 0.1, 0.1, 0.1, 0.1, 0.1], float)
    out = detection_metrics(alarms, scores, y)
    # pooled: TP 1 (a@2), FP 2 (a@3, b@0), FN 2 (a@1, a@4), TN 7
    assert (out["tp"], out["fp"], out["fn"], out["tn"]) == (1, 2, 2, 7)
    assert out["far"] == pytest.approx(2 / 9)
    assert out["mar"] == pytest.approx(2 / 3)
    assert out["precision"] == pytest.approx(1 / 3)
    assert out["recall"] == pytest.approx(1 / 3)
    assert out["f1"] == pytest.approx(1 / 3)
    assert out["false_alarms_per_unit_step"] == pytest.approx(2 / 12)
    # segments of a: [1, 2] detected with delay 1, [4] missed
    assert out["n_segments"] == 2
    assert out["mean_delay"] == pytest.approx(1.0)
    assert out["missed_segment_share"] == pytest.approx(0.5)
    # per unit: b has no positives, so its MAR, AUPRC and AUROC are skipped
    assert out["unit_mar"] == pytest.approx(2 / 3)
    assert out["unit_far"] == pytest.approx((1 / 3 + 1 / 6) / 2)
    assert out["unit_auroc"] == pytest.approx(8 / 9)  # a: positives 0.8, 0.9, 0.6 vs negatives 0.0, 0.7, 0.1
    assert 0 < out["auprc"] <= 1 and 0 < out["auroc"] <= 1


def test_detection_metrics_perfect_scores_and_column_order() -> None:
    y = frame([0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0])
    scores = y.astype(float)[["b", "a"]]
    out = detection_metrics(y[["b", "a"]], scores, y)
    assert out["auprc"] == pytest.approx(1.0) and out["auroc"] == pytest.approx(1.0)
    assert out["f1"] == pytest.approx(1.0) and out["mean_delay"] == 0.0
    assert out["unit_auprc"] == pytest.approx(1.0)


def test_detection_metrics_no_positives_no_alarms() -> None:
    y = frame([0] * 6, [0] * 6)
    out = detection_metrics(y, frame([0.0] * 6, [0.0] * 6, float), y)
    assert out["far"] == 0.0 and out["n_segments"] == 0
    for key in ("mar", "precision", "recall", "f1", "auprc", "auroc", "mean_delay", "missed_segment_share"):
        assert math.isnan(out[key]), key
    for key in ("unit_mar", "unit_auprc", "unit_auroc"):
        assert math.isnan(out[key]), key


def test_detection_metrics_all_missed() -> None:
    y = frame([1] * 6, [0, 1, 0, 1, 0, 0])
    out = detection_metrics(frame([0] * 6, [0] * 6), frame(list(np.arange(6.0)), [0.0] * 6, float), y)
    assert out["mar"] == 1.0 and math.isnan(out["precision"]) and out["f1"] == 0.0
    assert (
        math.isnan(out["mean_delay"]) and out["missed_segment_share"] == 1.0 and out["n_segments"] == 2
    )  # a: censored


@pytest.mark.parametrize("bad", ["index", "columns", "duplicate"])
def test_detection_metrics_rejects_misaligned(bad: str) -> None:
    y = frame([0] * 6, [0] * 6)
    alarms = {
        "index": y.iloc[1:],
        "columns": y.rename(columns={"b": "c"}),
        "duplicate": pd.concat([y, y[["a"]]], axis=1),
    }[bad]
    with pytest.raises(ValueError, match="unique units of y"):
        detection_metrics(alarms, y.astype(float), y)


def test_delay_skips_segment_running_at_window_start():
    idx = pd.date_range("2021-01-01", periods=6, freq="h")
    y = pd.DataFrame({"u": [True, True, False, False, True, True]}, index=idx)
    alarms = pd.DataFrame({"u": [False, False, False, False, False, True]}, index=idx)
    out = detection_metrics(alarms, alarms.astype(float), y)
    assert out["n_segments"] == 1 and out["mean_delay"] == 1.0
