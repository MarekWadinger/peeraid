"""A loader's missing file triggers its fetch script once, only under the main data directory."""

import json
import subprocess

import pandas as pd
import pytest

from anomalydetection import datasets


def test_present_file_skips_the_script(tmp_path, monkeypatch):
    # Arrange
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: calls.append(a))
    path = tmp_path / "x.csv"
    path.write_text("a\n")
    # Act
    out = datasets._fetch(path, tmp_path, "fetch_smd.py")
    # Assert
    assert out == path
    assert calls == []


def test_missing_file_runs_the_script_under_the_main_root(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.setattr(datasets, "EXTERNAL_DIR", tmp_path)
    path = tmp_path / "smd" / "x.txt"
    calls = []

    def fake_run(command, check):
        calls.append(command[1:])
        path.parent.mkdir()
        path.write_text("1\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    # Act
    datasets._fetch(path, tmp_path, "fetch_smd.py", "--flag")
    # Assert
    assert calls == [[str(datasets._SCRIPTS / "fetch_smd.py"), "--root", str(tmp_path), "--flag"]]


def test_missing_file_elsewhere_names_the_command(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.setattr(datasets, "EXTERNAL_DIR", tmp_path / "main")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must not fetch outside the main root"))
    # Act / Assert
    with pytest.raises(FileNotFoundError, match=r"fetch_smd\.py --root"):
        datasets._fetch(tmp_path / "x.txt", tmp_path, "fetch_smd.py")


def _record_runs(monkeypatch) -> list[list[str]]:
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda command, check: calls.append(command[2:]))
    return calls


def test_withheld_year_is_never_fetched_into_the_main_root(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.setattr(datasets, "EXTERNAL_DIR", tmp_path)
    calls = _record_runs(monkeypatch)
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="2025"):
        datasets._hot_years(tmp_path, [2025])
    assert calls == []


def test_held_out_root_fetches_only_its_missing_years(tmp_path, monkeypatch):
    # Arrange: 2016 already there (scada and alarms), 2017-2019 missing
    monkeypatch.setattr(datasets, "EXTERNAL_DIR", tmp_path)
    hot = tmp_path / datasets.HOT_HELDOUT / datasets.HOT_DIR
    hot.mkdir(parents=True)
    (hot / "scada_2016.csv.gz").touch()
    (hot / "alarms_2016.csv.gz").touch()
    calls = _record_runs(monkeypatch)
    # Act
    with pytest.raises(FileNotFoundError):  # the recorded run writes nothing
        datasets._hot_years(tmp_path / datasets.HOT_HELDOUT, None)
    # Assert
    assert calls == [["--root", str(tmp_path / datasets.HOT_HELDOUT), "--years", "2017", "2018", "2019"]]


def test_roots_fetch_only_the_years_asked_for(tmp_path, monkeypatch):
    # Arrange
    monkeypatch.setattr(datasets, "EXTERNAL_DIR", tmp_path)
    calls = _record_runs(monkeypatch)
    # Act
    picks = datasets._hot_pick(tmp_path / datasets.HOT_HELDOUT, [2023])
    # Assert
    assert picks == []
    assert calls == []


def test_unfinished_care_download_is_resumed(tmp_path, monkeypatch):
    # Arrange: the zip is preallocated to full size while its chunk log says it is unfinished
    monkeypatch.setattr(datasets, "EXTERNAL_DIR", tmp_path)
    zip_path = tmp_path / datasets.CARE_ZIP
    zip_path.parent.mkdir()
    zip_path.touch()
    zip_path.with_suffix(".chunks").touch()
    calls = _record_runs(monkeypatch)
    # Act
    datasets._care_zip(tmp_path)
    # Assert
    assert calls == [["--root", str(tmp_path)]]


@pytest.mark.parametrize(("source", "runs"), [(None, 0), ({"complete": True}, 0), ({"complete": False}, 1)])
def test_cubico_refetches_only_an_unfinished_download(tmp_path, monkeypatch, source, runs):
    # Arrange
    monkeypatch.setattr(datasets, "EXTERNAL_DIR", tmp_path)
    parts = tmp_path / "kelmarsh" / "parts"
    parts.mkdir(parents=True)
    pd.DataFrame({"time": ["2020-01-01"], "turbine": ["1"]}).to_csv(parts / "x_SCADA_2020.scada.csv.gz", index=False)
    if source is not None:
        (tmp_path / "kelmarsh" / "SOURCE.json").write_text(json.dumps(source))
    calls = _record_runs(monkeypatch)
    # Act
    datasets._cubico_parts(tmp_path, "kelmarsh", "scada", None)
    # Assert
    assert len(calls) == runs
