"""Smoke tests for reporting, plotting and high-level helpers (headless; see conftest.py)."""

import datetime
import json

import pytest

from anomalydetection import se_api_download
from anomalydetection._validation import ScaleOption
from anomalydetection.anomaly_detection import (
    get_most_anomalous,
    get_most_anomalous_days,
    get_sma,
    list_most_anomalous,
    plot_anomaly,
    plot_daily_anomaly,
    plot_daily_anomaly_count,
    scale_df,
    tidy_detection,
)
from anomalydetection.core.plot import plot_outlier_detection, plot_outlier_detection_plotly
from anomalydetection.core.reporting import report_anomaly


def test_report_matches_revised_pipeline(pipeline: dict) -> None:
    # values of the revised estimator; guards the report alongside the outlier-count test in test_data.py.
    # The 2021 values (98.71 %, 1.2.17 at 93.02 %, 2022-02-12) live in tag method-2021.
    report = report_anomaly(pipeline["outliers"])
    assert report.anomaly_rate is not None and report.bad_module_rate is not None and report.bad_day is not None
    assert 100 - report.anomaly_rate == pytest.approx(92.82)
    assert report.bad_module == "1.3.16"
    assert 100 - report.bad_module_rate == pytest.approx(60.47)
    assert str(report.bad_day.date()) == "2022-02-12"


@pytest.mark.parametrize("scale", [None, "min", "max", "minmax", "minmin", "maxmax"])
def test_scale_df_keeps_shape(pipeline: dict, scale: ScaleOption | None) -> None:
    scaled, _ = scale_df(pipeline["scores"], scale)
    assert scaled.shape == pipeline["scores"].shape


def test_ranking_helpers(pipeline: dict) -> None:
    assert isinstance(list_most_anomalous(pipeline["outliers"], min_anomalies=10), list)
    assert isinstance(get_most_anomalous_days(pipeline["scores"], min_cum_score=0), dict)
    assert get_sma(pipeline["scores"], window=7).shape == pipeline["scores"].shape


def test_plots_render(pipeline: dict) -> None:
    plot_anomaly(pipeline["outliers"], pipeline["scores"], window=7, min_anomalies=10)
    plot_daily_anomaly(pipeline["scores"])
    plot_daily_anomaly_count(pipeline["scores"])


def test_decision_boundary_plots_render(pipeline: dict) -> None:
    module = pipeline["df"].stack(future_stack=True).xs("1.6.7", level=1)
    clf = pipeline["models"]["1.6.7"]
    plot_outlier_detection(module, clf.predict(module), clf, "KNN")
    plot_outlier_detection_plotly(module, clf.predict(module), clf, "KNN")


def test_tidy_detection_with_report(capsys: pytest.CaptureFixture[str]) -> None:
    df_outliers, df_scores = tidy_detection("data/se_daily.json", report=True)
    assert df_outliers.shape == df_scores.shape
    assert "Health of grid" in capsys.readouterr().out


def test_get_most_anomalous(pipeline: dict) -> None:
    get_most_anomalous(pipeline["outliers"], min_anomalies=1)


def test_plot_anomaly_low_threshold(pipeline: dict) -> None:
    plot_anomaly(pipeline["outliers"], pipeline["scores"], window=7, min_anomalies=1)


def test_tidy_detection_with_plot() -> None:
    tidy_detection("data/se_daily.json", plot=True)


def test_get_se_daily_downloads_each_day(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    class Response:
        text = json.dumps({"Panel 1.1.1": {"energy_kWh": 1.0}})

    def fake_get(url, params, timeout):
        calls.append(params["before"])
        return Response()

    monkeypatch.setattr(se_api_download.requests, "get", fake_get)
    monkeypatch.setattr(se_api_download, "TODAY_DATE", se_api_download.FIRST_DATE + datetime.timedelta(days=2))
    results = se_api_download.get_se_daily(url="https://example.org/telemetry")
    assert len(calls) == 2
    assert results[0] == {"Module 1.1.1": {"energy_kWh": 1.0}}  # "Panel" renamed to "Module"
