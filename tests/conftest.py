import matplotlib
import pytest

matplotlib.use("Agg")  # headless: no GUI windows in tests or CI


@pytest.fixture(autouse=True)
def _no_figure_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plot functions call .show(); render nothing instead of opening browser tabs or windows."""
    import plotly.basedatatypes
    from matplotlib import pyplot as plt

    monkeypatch.setattr(plotly.basedatatypes.BaseFigure, "show", lambda *a, **k: None)
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)


@pytest.fixture(scope="session")
def pipeline() -> dict:
    """Original pipeline on the case-study data, computed once per test session."""
    from anomalydetection.anomaly_detection import json_to_df
    from anomalydetection.core.model import evaluate_model, train_model
    from anomalydetection.core.preprocess import train_test_split

    df = json_to_df("data/se_daily.json")
    df_train, df_test = train_test_split(df)
    models = train_model(df_train)
    df_outliers, df_scores = evaluate_model(models, df_test)
    return {"df": df, "train": df_train, "models": models, "outliers": df_outliers, "scores": df_scores}
