"""simple bench run: the code of experiments/simple_bench.py with its own TOML (one fleet per run)."""

import importlib.util
from pathlib import Path


def _sibling(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"experiments.{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_shared = _sibling("simple_bench")
Config = _shared.Config
Result = _shared.Result
run = _shared.run
