"""Contract: every public function in the package validates its arguments with pydantic.

A new public function (human- or AI-written) without ``@validated`` from
``anomalydetection._validation`` fails here, naming the function.
"""

import importlib
import pkgutil
from collections.abc import Callable, Iterator

import pytest

import anomalydetection


def _public_functions() -> Iterator[tuple[str, Callable]]:
    for info in pkgutil.walk_packages(anomalydetection.__path__, "anomalydetection."):
        if info.name.rsplit(".", 1)[-1].startswith("_"):
            continue
        module = importlib.import_module(info.name)
        for name, obj in vars(module).items():
            if name.startswith("_") or isinstance(obj, type) or not callable(obj):
                continue
            if getattr(obj, "__module__", None) == module.__name__:  # defined here, not imported
                yield f"{info.name}.{name}", obj


FUNCTIONS = dict(_public_functions())


def test_contract_sees_the_api() -> None:
    assert FUNCTIONS, "function discovery found nothing; the contract would pass vacuously"


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_public_function_is_validated(name: str) -> None:
    assert hasattr(FUNCTIONS[name], "raw_function"), f"{name} is missing @validated (anomalydetection._validation)"
