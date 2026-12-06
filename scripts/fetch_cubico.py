"""Download the Cubico wind farms Penmanshiel and Kelmarsh (Zenodo, CC BY 4.0) into data/external/<farm>/.

Penmanshiel: 14 Senvion MM82 (no WT03), Kelmarsh: 6 Senvion MM92, 10-min SCADA and the Greenbyte status /
event log per turbine, 2016-2024 (Plumley and Takeuchi; bib keys ``Plumley2022Penmanshiel`` /
``Plumley2022Kelmarsh``; latest versions, records below). The year zips are 0.1-0.7 GB compressed but up to 3.8 GB
per turbine-year uncompressed, so only members are fetched (central directory and byte ranges over HTTP, as in
scripts/fetch_hill_of_towie.py) and each ``Turbine_Data_*`` member is inflated as a stream, CRC-checked and cut to
``FIELDS``; ``Status_*`` members are kept whole. Nothing is stored compressed-whole (disk is tight). Per zip this
writes ``parts/<zip stem>.scada.csv.gz`` (time, turbine, FIELDS) and ``parts/<zip stem>.status.csv.gz`` (all status
columns plus turbine); the static turbine table and the signal mapping are copied (md5-checked). Zips already in
``SOURCE.json`` are skipped. ``SOURCE.json`` records record, DOI, licence, zip md5, member CRCs and the sha256 of
every written file.

    uv run python -I scripts/fetch_cubico.py --farm penmanshiel kelmarsh [--root DIR] [--workers 6]
"""

import argparse
import datetime as dt
import hashlib
import importlib.util
import io
import json
import re
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from anomalydetection.datasets import EXTERNAL_DIR

_spec = importlib.util.spec_from_file_location("fetch_hot", Path(__file__).with_name("fetch_hill_of_towie.py"))
assert _spec is not None and _spec.loader is not None
_hot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hot)  # our own script: the range-request helpers

RECORDS = {"penmanshiel": "16807304", "kelmarsh": "16807551"}  # 2025-08 versions, data to end of 2024
API = "https://zenodo.org/api/records/"
FIELDS = (
    "Energy Export (kWh)",
    "Power (kW)",
    "Wind speed (m/s)",
    "Lost Production to Downtime (kWh)",
    "Data Availability",
)
TIME = "Date and time"
_MEMBER = re.compile(
    r"^(Turbine_Data|Status)_(Penmanshiel|Kelmarsh)_(\d+)_(\d{4}-\d\d-\d\d)_-_(\d{4}-\d\d-\d\d)_\d+\.csv$"
)
CHUNK = 64 << 20  # compressed bytes per range request (Zenodo answers 429 to many small ones)


class _Inflate(io.RawIOBase):
    """Stream a deflated zip member from its byte range, inflating on the fly; checks the CRC at EOF."""

    def __init__(self, url: str, start: int, size: int, crc: int) -> None:
        self.url, self.pos, self.stop, self.crc_expected = url, start, start + size, crc
        self.inflate, self.crc, self.out = zlib.decompressobj(-15), 0, b""

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while not self.out:
            if self.inflate.unconsumed_tail:
                self.out = self.inflate.decompress(self.inflate.unconsumed_tail, 1 << 22)
            elif self.pos < self.stop:
                stop = min(self.pos + CHUNK, self.stop)
                self.out = self.inflate.decompress(_hot._get_range(self.url, self.pos, stop), 1 << 22)
                self.pos = stop
            else:
                self.out = self.inflate.flush()
                if not self.out:
                    if self.crc != self.crc_expected:
                        raise SystemExit(f"CRC mismatch in {self.url} @ {self.stop}")
                    return 0
            self.crc = zlib.crc32(self.out, self.crc)
        n = min(len(buffer), len(self.out))
        buffer[:n], self.out = self.out[:n], self.out[n:]
        return n


def _data_start(url: str, info: zipfile.ZipInfo) -> int:
    header = _hot._get_range(url, info.header_offset, info.header_offset + 30)
    name_len, extra_len = int.from_bytes(header[26:28], "little"), int.from_bytes(header[28:30], "little")
    return info.header_offset + 30 + name_len + extra_len


def _turbine_data(url: str, info: zipfile.ZipInfo, turbine: str) -> tuple[pd.DataFrame, list[str]]:
    if info.compress_type != zipfile.ZIP_DEFLATED:
        raise SystemExit(f"unsupported compression in {info.filename}")
    text = io.TextIOWrapper(
        io.BufferedReader(_Inflate(url, _data_start(url, info), info.compress_size, info.CRC), 1 << 20),
        encoding="utf-8-sig",
    )
    while (line := text.readline()) and TIME not in line:
        pass
    names = next(iter(pd.read_csv(io.StringIO(line), header=None).itertuples(index=False)))
    names = [str(n).removeprefix("# ").strip() for n in names]
    keep = [c for c in (TIME, *FIELDS) if c in names]
    frames = [
        chunk
        for chunk in pd.read_csv(text, header=None, names=names, usecols=keep, chunksize=200_000, low_memory=False)
    ]
    for _ in text:  # drain to EOF so the CRC is checked
        pass
    frame = pd.concat(frames).reindex(columns=[TIME, *FIELDS]).rename(columns={TIME: "time"})
    frame.insert(1, "turbine", turbine)
    return frame, [c for c in FIELDS if c not in keep]


def _status(url: str, info: zipfile.ZipInfo, turbine: str) -> pd.DataFrame:
    raw = _hot._member(url, info).decode("utf-8-sig")
    lines = raw.splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith("Timestamp start"))
    frame = pd.read_csv(io.StringIO("\n".join(lines[head:])), dtype=str, keep_default_na=False)
    frame.insert(0, "turbine", turbine)
    return frame


def _job(url: str, info: zipfile.ZipInfo) -> tuple[str, str, Any]:
    match = _MEMBER.match(info.filename)
    if match is None:
        raise SystemExit(f"unexpected member {info.filename}")
    kind, _, number, _, _ = match.groups()
    turbine = f"WT{int(number):02d}"
    if kind == "Status":
        return kind, info.filename, _status(url, info, turbine)
    return kind, info.filename, _turbine_data(url, info, turbine)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def _zip(url: str, size: int, stem: str, dest: Path, workers: int) -> dict[str, Any]:
    infos = [i for i in zipfile.ZipFile(_hot._RangeFile(url, size)).infolist() if _MEMBER.match(i.filename)]
    scada, status, missing = [], [], {}
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_job, url, info) for info in infos]
        for future in as_completed(futures):
            kind, name, out = future.result()
            if kind == "Status":
                status.append(out)
            else:
                scada.append(out[0])
                if out[1]:
                    missing[name] = out[1]
            print(f"  {name}", flush=True)
    files = {}
    for suffix, frames, keys in (("scada", scada, ["time", "turbine"]), ("status", status, ["Timestamp start"])):
        path = dest / "parts" / f"{stem}.{suffix}.csv.gz"
        pd.concat(frames).sort_values(keys, kind="stable").to_csv(path, index=False, float_format="%.6g")
        files[path.name] = _sha256(path)
    return {
        "members": [{"member": i.filename, "crc32": f"{i.CRC:08x}", "compressed_size": i.compress_size} for i in infos],
        "missing_fields": missing,
        "files_sha256": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--farm", nargs="+", choices=sorted(RECORDS), default=sorted(RECORDS))
    parser.add_argument("--root", type=Path, default=EXTERNAL_DIR, help="data/external directory")
    parser.add_argument("--workers", type=int, default=4, help="parallel member downloads (processes)")
    args = parser.parse_args()

    for farm in args.farm:
        with urllib.request.urlopen(f"{API}{RECORDS[farm]}", timeout=60) as response:  # noqa: S310 (fixed URL)
            record = json.load(response)
        dest = args.root / farm
        (dest / "parts").mkdir(parents=True, exist_ok=True)
        source_path = dest / "SOURCE.json"
        meta: dict[str, Any] = json.loads(source_path.read_text()) if source_path.is_file() else {"zips": {}}
        meta.update(
            {
                "dataset": record["metadata"]["title"],
                "record": record["id"],
                "url": f"https://zenodo.org/records/{record['id']}",
                "doi": record["doi"],
                "concept_doi": record["conceptdoi"],
                "published": record["metadata"]["publication_date"],
                "license": record["metadata"]["license"]["id"],
                "fields": [TIME, *FIELDS],
                "note": "parts/*.scada.csv.gz: column subsets of the Turbine_Data members (UTC, Greenbyte export); "
                "parts/*.status.csv.gz: the Status members unchanged plus a turbine column; scripts/fetch_cubico.py",
                "metadata_files": {},
                "complete": False,  # set after the last zip, so an interrupted run is resumed on first use
            }
        )
        files = {f["key"]: f for f in record["files"]}
        for key, item in files.items():
            if key.endswith(("_static.csv", "dataSignalMapping.csv", "dataSignalMapping.xlsx")):
                with urllib.request.urlopen(item["links"]["self"], timeout=60) as response:  # noqa: S310
                    data = response.read()
                if hashlib.md5(data, usedforsecurity=False).hexdigest() != item["checksum"].removeprefix("md5:"):
                    raise SystemExit(f"md5 mismatch for {key}")
                (dest / key).write_bytes(data)
                meta["metadata_files"][key] = {"md5": item["checksum"], "sha256": hashlib.sha256(data).hexdigest()}
        for key in sorted(k for k in files if "_SCADA_" in k):
            stem = key.removesuffix(".zip").replace(" ", "_")
            if key in meta["zips"] and all((dest / "parts" / f).is_file() for f in meta["zips"][key]["files_sha256"]):
                print(f"{key}: present, skipped", flush=True)
                continue
            print(f"{key} ({files[key]['size'] >> 20} MB)", flush=True)
            entry = _zip(files[key]["links"]["self"], files[key]["size"], stem, dest, args.workers)
            meta["zips"][key] = {"md5": files[key]["checksum"], "size": files[key]["size"], **entry}
            meta["retrieved"] = dt.date.today().isoformat()
            source_path.write_text(json.dumps(meta, indent=2) + "\n")
        meta["complete"] = True
        source_path.write_text(json.dumps(meta, indent=2) + "\n")
        print(f"ok: {dest}")


if __name__ == "__main__":
    main()
