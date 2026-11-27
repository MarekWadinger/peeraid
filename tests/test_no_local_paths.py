"""Guard: committed code and configs carry no machine-local absolute paths.

Data lives under ``data/external`` (a symlink to the main checkout's in worktrees), sibling repositories come from
``anomalydetection.settings.Paths`` and separate interpreters from ``.venv-*/``. Run records under ``results/`` stay
as recorded and are not checked; neither is prose (``*.md``).
"""

import subprocess  # nosec B404 - fixed git command
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Split so this file does not match itself
FORBIDDEN = ("/" + "Users/", "/" + "private/tmp")
CODE_DIRS = ("experiments", "scripts", "src", "tests")
CODE_SUFFIXES = {".py", ".toml", ".sh", ".cfg", ".ini", ".yaml", ".yml", ".json"}


def _committed_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout  # nosec B603 B607
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    files = [Path(line) for line in out.splitlines()]
    return [
        f
        for f in files
        if (f.parts[0] in CODE_DIRS and f.suffix in CODE_SUFFIXES) or f.suffix == ".toml" or f.name == "Makefile"
    ]


def test_scan_sees_the_code() -> None:
    names = {f.as_posix() for f in _committed_files()}
    assert "pyproject.toml" in names and "src/anomalydetection/settings.py" in names, "scan would pass vacuously"


def test_no_machine_local_paths() -> None:
    hits = []
    for f in _committed_files():
        path = ROOT / f
        if not path.is_file():  # deleted in the working tree
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if any(s in line for s in FORBIDDEN):
                hits.append(f"{f}:{n}: {line.strip()[:120]}")
    assert not hits, "machine-local absolute paths (use data/external, settings.Paths or .venv-*/):\n" + "\n".join(hits)
