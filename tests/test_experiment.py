import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from anomalydetection.experiment import RunMeta, run_experiment

MODULE = """
from anomalydetection.experiment import ExperimentConfig, ExperimentResult

class Config(ExperimentConfig):
    scale: float = 1.0

class Result(ExperimentResult):
    total: float

def run(config):
    return {RETURN}
"""


def make_experiment(tmp_path: Path, toml: str, returns: str = "Result(total=config.scale * sum(config.seeds))") -> Path:
    (tmp_path / "exp.py").write_text(MODULE.replace("{RETURN}", returns))
    (tmp_path / "exp.toml").write_text(toml)
    return tmp_path / "exp.toml"


def test_run_writes_config_meta_and_result(tmp_path: Path) -> None:
    run_dir = run_experiment(make_experiment(tmp_path, "seeds = [1, 2]\nscale = 2.0\n"), results_root=tmp_path / "res")

    assert run_dir.parent == tmp_path / "res" / "exp"
    assert json.loads((run_dir / "config.json").read_text()) == {"seeds": [1, 2], "scale": 2.0}
    assert json.loads((run_dir / "result.json").read_text()) == {"total": 6.0}
    meta = RunMeta.model_validate_json((run_dir / "meta.json").read_text())
    assert meta.experiment == "exp" and len(meta.git_commit) == 40 and "pandas" in meta.packages


def test_unknown_config_key_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="scael"):
        run_experiment(make_experiment(tmp_path, "scael = 2.0\n"), results_root=tmp_path / "res")


def test_result_not_matching_schema_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="total"):
        run_experiment(make_experiment(tmp_path, "", returns="{'totl': 1}"), results_root=tmp_path / "res")
    assert not (tmp_path / "res").exists()  # nothing recorded for a failed run


def test_module_must_define_config_result_and_run(tmp_path: Path) -> None:
    (tmp_path / "bad.py").write_text("def run(config):\n    return {}\n")
    (tmp_path / "bad.toml").write_text("")
    with pytest.raises(TypeError, match="Config"):
        run_experiment(tmp_path / "bad.toml", results_root=tmp_path / "res")
