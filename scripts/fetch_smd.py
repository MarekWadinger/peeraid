"""Download SMD (Server Machine Dataset, OmniAnomaly, MIT) into data/external/smd/.

Fetches train/, test/ and test_label/ for all 28 machines from GitHub at a pinned commit (~500 MB).
Existing files are skipped.

    uv run python scripts/fetch_smd.py [--root DIR]
"""

import argparse
import json
import urllib.request
from pathlib import Path

from anomalydetection.datasets import EXTERNAL_DIR, SMD_MACHINES

REPO = "NetManAIOps/OmniAnomaly"
COMMIT = "7fb0e0acf89ea49908896bcc9f9e80fcfff6baf4"  # master on 2026-10-20
RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/ServerMachineDataset"


def _fetch(url: str, dest: Path, retries: int = 5) -> None:
    tmp = dest.with_suffix(".part")
    for _ in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                tmp.write_bytes(response.read())
            tmp.rename(dest)
            return
        except OSError as error:  # URLError, timeouts and resets are OSErrors
            print(f"retrying {url} after: {error}")
    raise SystemExit(f"failed to download {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=EXTERNAL_DIR, help="data/external directory")
    args = parser.parse_args()

    dest_dir = args.root / "smd"
    for split in ("train", "test", "test_label"):
        (dest_dir / split).mkdir(parents=True, exist_ok=True)
        for machine in SMD_MACHINES:
            dest = dest_dir / split / f"{machine}.txt"
            if dest.exists():
                continue
            _fetch(f"{RAW}/{split}/{machine}.txt", dest)
            print(dest)
    meta = {"repo": f"https://github.com/{REPO}", "commit": COMMIT, "license": "MIT"}
    (dest_dir / "SOURCE.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"ok: {dest_dir}")


if __name__ == "__main__":
    main()
