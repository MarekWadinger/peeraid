"""Download a minimal Hill of Towie subset (Zenodo, CC BY 4.0) into data/external/hill_of_towie/.

The year zips are ~1.5 GB each, so only the needed members are fetched: the zip's central directory is
read with HTTP range requests, and each monthly CSV of ``tblSCTurGrid`` (active power), ``tblSCTurbine``
(power setpoint, wind speed), ``tblSCTurFlag`` (ready / stop-cause timers) and ``tblAlarmLog`` is
downloaded as its compressed byte range, CRC-checked, decompressed in memory and cut to the columns in
``FIELDS``. Per year this writes ``scada_<year>.csv.gz`` (10-min, one row per turbine and period) and
``alarms_<year>.csv.gz``, ~0.6 GB of network (~10 min) and ~14 MB of disk per year. Small metadata files (AeroUp
dates, turbine metadata, alarm lookup, README, data dictionary, changelog) are copied as they are and
md5-checked. Existing year files are skipped; ``SOURCE.json`` records the record, licence and every
member's CRC.

    uv run python scripts/fetch_hill_of_towie.py [--years 2019 2020 ...] [--root DIR]
"""

import argparse
import hashlib
import http.client
import io
import json
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from anomalydetection.datasets import EXTERNAL_DIR

RECORD = "22662930"  # v2.1.0 (2026-09-08); concept DOI 10.5281/zenodo.14870021, data identical to v2.0.0
API = "https://zenodo.org/api/records/"
YEARS = tuple(range(2020, 2025))  # T13 AeroUp 2021-09, fleet rollout 2022-07..2023-05, TuneUp 2024-03..08
META_FILES = (
    "Hill_of_Towie_AeroUp_install_dates.csv",
    "Hill_of_Towie_turbine_metadata.csv",
    "Hill_of_Towie_alarms_description.csv",
    "Hill_of_Towie_data_dictionary.md",
    "README.md",
    "CHANGELOG.md",
)
KEYS = ["TimeStamp", "StationId"]
FIELDS = {
    "tblSCTurGrid": ["wtc_ActPower_mean"],
    "tblSCTurbine": ["wtc_PowerRef_endvalue", "wtc_AcWindSp_mean"],
    "tblSCTurFlag": [
        "wtc_ScReToOp_timeon",
        "wtc_ScTurSto_timeon",
        "wtc_ScGrdSto_timeon",
        "wtc_ScEnvSto_timeon",
        "wtc_ScComSto_timeon",
    ],
}
ALARMS = "tblAlarmLog"
NOTE = (
    "scada_<year>.csv.gz / alarms_<year>.csv.gz are column subsets of the monthly CSVs, rows unchanged except "
    "exact (TimeStamp, StationId) duplicates dropped (last kept); see scripts/fetch_hill_of_towie.py"
)


class _RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests (for the zip directory)."""

    def __init__(self, url: str, size: int) -> None:
        self.url, self.size, self.pos = url, size, 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, size: int = -1) -> bytes:
        stop = self.size if size < 0 else min(self.pos + size, self.size)
        data = _get_range(self.url, self.pos, stop) if stop > self.pos else b""
        self.pos += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _get_range(url: str, start: int, stop: int, retries: int = 20) -> bytes:
    # Zenodo cuts long transfers now and then: keep what arrived and re-request the rest
    out = bytearray()
    for attempt in range(retries):
        request = urllib.request.Request(url, headers={"Range": f"bytes={start + len(out)}-{stop - 1}"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise SystemExit("server ignored the Range header")
                while len(out) < stop - start and (data := response.read(1 << 20)):
                    out += data
        except (OSError, http.client.HTTPException) as error:
            print(f"retrying bytes {start + len(out)}-{stop} after: {error!r}", flush=True)
            time.sleep(min(2**attempt, 30))
        if len(out) == stop - start:
            return bytes(out)
    raise SystemExit(f"bytes {start}-{stop} of {url} incomplete after {retries} attempts")


def _member(url: str, info: zipfile.ZipInfo) -> bytes:
    """Fetch one zip member by its byte range, inflate it and check its CRC."""
    header = _get_range(url, info.header_offset, info.header_offset + 30)
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    raw = _get_range(url, start, start + info.compress_size)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(raw, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise SystemExit(f"unsupported compression {info.compress_type} in {info.filename}")
    if zlib.crc32(raw) != info.CRC:
        raise SystemExit(f"CRC mismatch in {info.filename}")
    return raw


def _read_table(url: str, info: zipfile.ZipInfo, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(_member(url, info)), usecols=lambda c: c in columns)
    return frame.reindex(columns=columns)


def _year(url: str, size: int, year: int, dest: Path, workers: int) -> list[dict]:
    names = {i.filename: i for i in zipfile.ZipFile(_RangeFile(url, size)).infolist()}
    months = [f"{year}_{m:02d}" for m in range(1, 13) if f"{ALARMS}_{year}_{m:02d}.csv" in names]
    jobs = {(t, m): KEYS + f for t, f in FIELDS.items() for m in months} | {
        (ALARMS, m): ["TimeOn", "TimeOff", "StationNr", "Alarmcode"] for m in months
    }
    with ThreadPoolExecutor(workers) as pool:
        futures = {k: pool.submit(_read_table, url, names[f"{k[0]}_{k[1]}.csv"], c) for k, c in jobs.items()}
        tables = {k: f.result() for k, f in futures.items()}
    scada: list[pd.DataFrame] = []
    for month in months:
        merged: pd.DataFrame | None = None
        for table in FIELDS:
            part = tables[table, month].drop_duplicates(KEYS, keep="last")
            merged = part if merged is None else merged.merge(part, on=KEYS, how="outer")
        if merged is not None:
            scada.append(merged)
    out = pd.concat(scada).drop_duplicates(KEYS, keep="last")  # adjacent months share their edge stamp
    out.sort_values(KEYS).to_csv(dest / f"scada_{year}.csv.gz", index=False, float_format="%.6g")
    alarms = pd.concat(tables[ALARMS, m] for m in months).sort_values(["TimeOn", "StationNr"])
    alarms.to_csv(dest / f"alarms_{year}.csv.gz", index=False)
    return [
        {"member": i.filename, "crc32": f"{i.CRC:08x}", "compressed_size": i.compress_size}
        for k in sorted(jobs)
        for i in [names[f"{k[0]}_{k[1]}.csv"]]
    ]


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=int, nargs="+", default=list(YEARS), help="SCADA years (2016-2026)")
    parser.add_argument("--root", type=Path, default=EXTERNAL_DIR, help="data/external directory")
    parser.add_argument("--workers", type=int, default=8, help="parallel member downloads")
    args = parser.parse_args()

    with urllib.request.urlopen(f"{API}{RECORD}", timeout=60) as response:
        record = json.load(response)
    files = {f["key"]: f for f in record["files"]}
    dest = args.root / "hill_of_towie"
    dest.mkdir(parents=True, exist_ok=True)
    source_path = dest / "SOURCE.json"
    meta: dict[str, Any] = json.loads(source_path.read_text()) if source_path.is_file() else {"years": {}}
    for key in META_FILES:
        with urllib.request.urlopen(files[key]["links"]["self"], timeout=60) as response:
            data = response.read()
        if _md5(data) != files[key]["checksum"].removeprefix("md5:"):
            raise SystemExit(f"md5 mismatch for {key}")
        (dest / key).write_bytes(data)
    for year in args.years:
        if (dest / f"scada_{year}.csv.gz").is_file() and str(year) in meta["years"]:
            print(f"{year}: present, skipped", flush=True)
            continue
        zip_meta = files[f"{year}.zip"]
        started = time.time()
        members = _year(zip_meta["links"]["self"], zip_meta["size"], year, dest, args.workers)
        meta["years"][str(year)] = {"zip": zip_meta["key"], "zip_md5": zip_meta["checksum"], "members": members}
        print(f"{year}: {len(members)} members in {time.time() - started:.0f} s", flush=True)
        meta.update(
            {
                "record": record["id"],
                "doi": record["doi"],
                "concept_doi": record["conceptdoi"],
                "version": record["metadata"]["version"],
                "published": record["metadata"]["publication_date"],
                "license": record["metadata"]["license"]["id"],
                "metadata_files": {k: files[k]["checksum"] for k in META_FILES},
                "fields": FIELDS | {ALARMS: ["TimeOn", "TimeOff", "StationNr", "Alarmcode"]},
                "note": NOTE,
            }
        )
        source_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"ok: {dest}")


if __name__ == "__main__":
    main()
