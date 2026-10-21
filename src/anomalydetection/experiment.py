"""Reproducible experiment runs: pydantic-validated configs, results traced to a git commit.

An experiment is ``experiments/<name>.py`` defining

- ``Config``: subclass of :class:`ExperimentConfig` (unknown keys are rejected),
- ``Result``: subclass of :class:`ExperimentResult`,
- ``run(config: Config) -> Result``,

plus its parameters in ``experiments/<name>.toml``. ``make experiment EXP=<name>`` validates the
TOML, runs the experiment, validates the result and writes ``results/<name>/<run_id>/``:
``config.json``, ``meta.json`` (commit, dirty flag, versions, timing), ``result.json``, and
``git.diff`` when ``src/`` or ``experiments/`` had uncommitted changes.
"""

import importlib.util
import platform
import subprocess  # nosec B404 - fixed git commands only
import sys
import tomllib
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from anomalydetection._validation import ExistingFile, validated

TRACKED_PACKAGES = ("anomalydetection", "numpy", "pandas", "scikit-learn", "scipy", "pyod", "pydantic")
CODE_PATHS = ("src", "experiments")


class ExperimentConfig(BaseModel):
    """Base for experiment parameters. Frozen; unknown keys (typos) are errors."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seeds: list[NonNegativeInt] = Field(default=[0], min_length=1)


class ExperimentResult(BaseModel):
    """Base for experiment outputs. Frozen; unknown fields are errors."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class RunMeta(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment: str
    run_id: str
    git_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    git_dirty: bool
    python: str
    packages: dict[str, str]
    started: datetime
    finished: datetime


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout  # nosec B603 B607


def _load(module_path: Path):
    spec = importlib.util.spec_from_file_location(f"experiments.{module_path.stem}", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, base in (("Config", ExperimentConfig), ("Result", ExperimentResult)):
        cls = getattr(module, name, None)
        if not (isinstance(cls, type) and issubclass(cls, base)):
            raise TypeError(f"{module_path} must define {name}, a subclass of {base.__name__}")
    if not callable(getattr(module, "run", None)):
        raise TypeError(f"{module_path} must define run(config) -> Result")
    return module


@validated
def run_experiment(config_path: ExistingFile, results_root: Path = Path("results")) -> Path:
    """Validate, run and record one experiment; return its run directory."""
    config_path = Path(config_path)
    module = _load(config_path.with_suffix(".py"))
    with config_path.open("rb") as f:
        config = module.Config.model_validate(tomllib.load(f))

    started = datetime.now(UTC)
    commit = _git("rev-parse", "HEAD").strip()
    dirty = bool(_git("status", "--porcelain", "--", *CODE_PATHS).strip())
    result = module.Result.model_validate(module.run(config))
    finished = datetime.now(UTC)

    run_id = f"{started:%Y%m%dT%H%M%SZ}-{commit[:7]}"
    meta = RunMeta(
        experiment=config_path.stem,
        run_id=run_id,
        git_commit=commit,
        git_dirty=dirty,
        python=platform.python_version(),
        packages={p: version(p) for p in TRACKED_PACKAGES},
        started=started,
        finished=finished,
    )
    run_dir = Path(results_root) / config_path.stem / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(config.model_dump_json(indent=2) + "\n")
    (run_dir / "meta.json").write_text(meta.model_dump_json(indent=2) + "\n")
    (run_dir / "result.json").write_text(result.model_dump_json(indent=2) + "\n")
    if dirty:
        (run_dir / "git.diff").write_text(_git("diff", "HEAD", "--", *CODE_PATHS))
    return run_dir


if __name__ == "__main__":
    # under `python -m` this file is __main__; use the package module so experiments subclass the same bases
    from anomalydetection.experiment import run_experiment as _run

    print(_run(sys.argv[1]))
