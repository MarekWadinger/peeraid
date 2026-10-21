"""Download CARE to Compare (wind-turbine SCADA, Zenodo, CC BY-SA 4.0) into data/external/care/.

Resolves the latest Zenodo version of the concept record (never record 14006163 = v2, which Zenodo
flags for timestamp bugs), downloads the single zip (~5.5 GB) in parallel byte ranges with resume, and
checks its md5. The zip is not extracted (~20 GB unpacked); ``anomalydetection.datasets.load_care``
reads its members in place.

    uv run python scripts/fetch_care.py [--root DIR]
"""

import argparse
import hashlib
import http.client
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from anomalydetection.datasets import EXTERNAL_DIR

CONCEPT = "10958774"  # all versions of "Wind Turbine SCADA Data For Early Fault Detection"
BANNED = {"14006163"}
API = "https://zenodo.org/api/records/"
CHUNK = 1 << 25  # 32 MiB


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as file:
        while chunk := file.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch_chunk(url: str, dest: Path, start: int, stop: int, retries: int = 20) -> None:
    # Zenodo throttles each connection (~0.2-0.4 MB/s) and silently cuts long transfers: write what
    # arrives and re-request the rest of the range; give up after `retries` attempts without progress
    stalls = 0
    while start < stop and stalls < retries:
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
        before = start
        try:
            with urllib.request.urlopen(request, timeout=120) as response, dest.open("r+b") as file:
                if response.status != 206:
                    raise SystemExit("server ignored the Range header")
                file.seek(start)
                while start < stop and (data := response.read(min(1 << 20, stop - start))):
                    file.write(data)
                    start += len(data)
        except (OSError, http.client.HTTPException) as error:  # timeouts, resets, incomplete reads
            print(f"\nretrying bytes {start}-{stop} after: {error!r}")
        stalls = 0 if start > before else stalls + 1
    if start < stop:
        raise SystemExit(f"bytes {start}-{stop} stalled after {retries} attempts; rerun to resume")


def _download(url: str, dest: Path, size: int, workers: int = 8) -> None:
    """Parallel ranged download into a preallocated file; finished chunks are logged so a rerun resumes."""
    log = dest.with_suffix(".chunks")
    have = dest.stat().st_size if dest.exists() else 0
    if have == size and not log.exists():
        return
    if log.exists():
        done = set(map(int, log.read_text().split()))
    else:  # fresh start, or a plain prefix from an interrupted serial download
        done = {s for s in range(0, have - CHUNK + 1, CHUNK)}
        log.write_text("".join(f"{s}\n" for s in sorted(done)))
    with dest.open("ab") as file:
        file.truncate(size)
    starts = [s for s in range(0, size, CHUNK) if s not in done]
    with ThreadPoolExecutor(workers) as pool, log.open("a") as record:
        futures = {pool.submit(_fetch_chunk, url, dest, s, min(s + CHUNK, size)): s for s in starts}
        for k, future in enumerate(as_completed(futures), 1):
            future.result()
            record.write(f"{futures[future]}\n")
            record.flush()
            print(f"\r{len(done) + k} / {len(done) + len(starts)} chunks", end="", flush=True)
    print()
    log.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=EXTERNAL_DIR, help="data/external directory")
    args = parser.parse_args()

    record = _get_json(f"{API}{CONCEPT}/versions/latest")
    if str(record["id"]) in BANNED:
        raise SystemExit(f"latest record {record['id']} is banned (timestamp bugs)")
    dest_dir = args.root / "care"
    dest_dir.mkdir(parents=True, exist_ok=True)
    (file_meta,) = record["files"]
    dest = dest_dir / file_meta["key"]
    _download(file_meta["links"]["self"], dest, file_meta["size"])
    expected = file_meta["checksum"].removeprefix("md5:")
    if (actual := _md5(dest)) != expected:
        raise SystemExit(f"md5 mismatch for {dest}: {actual} != {expected}; delete it and rerun")
    meta = {
        "record": record["id"],
        "doi": record["doi"],
        "published": record["metadata"]["publication_date"],
        "license": record["metadata"]["license"]["id"],
        "file": file_meta["key"],
        "size": file_meta["size"],
        "md5": expected,
    }
    (dest_dir / "SOURCE.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"ok: {dest} ({meta})")


if __name__ == "__main__":
    main()
