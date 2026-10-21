"""Download the fresh PVDAQ fleets 7333 and 9068 (NREL, OEDI data lake, CC BY 4.0) into data/external/pvdaq_<id>/.

Source: s3://oedi-data-lake/pvdaq/2023-solar-data-prize/ over public HTTPS (DOI 10.25984/1846021, bib key
``Deline2021PVDAQ``), the same release as 2107 / 9069 (scripts/fetch_pvdaq.py, whose ranged download helpers are
reused), but systems never used in this repo before:

- **7333** "Shine On Solar Facility" (CA, 257.6 MW DC, single-axis trackers, 112 identical string-inverter
  blocks): the 5-min roll-up ``7333_5_min_OEDI/data/7333_5_min_ac_<year>.csv`` (~1 GB per year, 2016-11..2023-10,
  UTC). Only ``utc_measured_on`` and the 112 ``sos-BB-NNN-inv1-power-kw`` columns are kept
  (``raw/power_<year>.csv.gz``), then integrated to daily kWh on the local standard-time day (UTC-8) with
  ``daily_energy(freq="15min")`` over the whole fleet (``daily_energy.csv``).
- **9068** "SR_CO" (Kersey CO, 4.7 MW DC CdTe, single-axis trackers, 2 inverters x 12 DC combiners): the combiner
  files ``9068_dc_combiner_data.csv`` (2017-08..2023-11) and ``..._20240101_20250430.csv``, local time. The 24
  ``combiner_dc_output_<inv>.<nn>_dc_current`` columns are kept (``raw/current_<file>.csv.gz``) and integrated to
  daily Ah with ``daily_energy(freq="15min")`` (``daily_energy.csv``).

For the outage labels of both, ``daily_lit_peak`` (same slots and lit window) writes the per unit-day peak slot value
(``daily_peak.csv``) and the count of lit 15-min slots with data (``daily_slots.csv``): a stopped 7333 inverter logs
only a few zero readings a day, so its daily energy is NaN (below 80 % valid slots) while its peak is 0.

Each source CSV is downloaded whole into ``tmp/`` (parallel byte ranges, resumable, md5-checked when the ETag is a
plain md5), cut, and deleted. ``SOURCE.json`` records URLs, sizes, ETags, licence, retrieval date and the sha256
of every written file.

    uv run python -I scripts/fetch_pvdaq_fleets.py [--system 7333 9068] [--root DIR] [--workers 8]
"""

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

from anomalydetection.datasets import EXTERNAL_DIR, PVDAQ_DAILY, PVDAQ_PEAK, PVDAQ_SLOTS, daily_energy, daily_lit_peak

_spec = importlib.util.spec_from_file_location("fetch_pvdaq", Path(__file__).with_name("fetch_pvdaq.py"))
assert _spec is not None and _spec.loader is not None
_pv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pv)  # our own script: S3 listing and ranged download helpers

PREFIX = "pvdaq/2023-solar-data-prize/"
LICENSE = "CC-BY-4.0"
SOURCES = {
    "7333": (PREFIX + "7333_5_min_OEDI/data/", re.compile(r"7333_5_min_ac_(\d{4})\d{4}_\d{8}\.csv$")),
    "9068": (PREFIX + "9068_OEDI/data/", re.compile(r"9068_dc_combiner_data(_\d{8}_\d{8})?\.csv$")),
}
METADATA = {
    "7333": [PREFIX + "7333_5_min_OEDI/metadata/7333_system_metadata.json"],
    "9068": [PREFIX + "9068_OEDI/metadata/9068_system_metadata.json"],
}
_POWER_7333 = re.compile(r"^sos-(\d\d)-(\d{3})-inv1-power-kw__\d+$")
_CURRENT_9068 = re.compile(r"^combiner_dc_output_(\d)\.(\d\d)_dc_current_\(a\)_o_\d+$")
UTC_OFFSET_7333 = pd.Timedelta(hours=-8)  # PVDAQ timezone_code 8: local standard time, no DST


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def _cut(system: str, path: Path) -> pd.DataFrame:
    """time x unit of the kept channels (7333: kW, local standard time; 9068: A, local time)."""
    if system == "7333":
        frame = pd.read_csv(path, usecols=lambda c: c == "utc_measured_on" or bool(_POWER_7333.match(c)))
        time = pd.to_datetime(frame.pop("utc_measured_on")) + UTC_OFFSET_7333
        names = {c: "7333.b{}i{}".format(*_pv._match(_POWER_7333, c).groups()) for c in frame.columns}
    else:
        frame = pd.read_csv(path, usecols=lambda c: c == "measured_on" or bool(_CURRENT_9068.match(c)))
        time = pd.to_datetime(frame.pop("measured_on"))
        names = {c: "9068.c{}_{}".format(*_pv._match(_CURRENT_9068, c).groups()) for c in frame.columns}
    frame = frame.rename(columns=names).set_axis(pd.DatetimeIndex(time, name="time"))
    return frame[sorted(frame.columns)].astype(float)


def fetch(system: str, root: Path, workers: int) -> dict:
    dest = root / f"pvdaq_{system}"
    for sub in ("raw", "tmp"):
        (dest / sub).mkdir(parents=True, exist_ok=True)
    prefix, pattern = SOURCES[system]
    objects = [o for o in _pv._list(prefix) if pattern.search(o["key"])]
    record: dict = {"files": {}, "written": {}}
    parts = []
    for obj in sorted(objects, key=lambda o: o["key"]):
        name = obj["key"].rsplit("/", 1)[1]
        out = dest / "raw" / f"{'power' if system == '7333' else 'current'}_{name.removesuffix('.csv')}.csv.gz"
        if not out.is_file():
            tmp = dest / "tmp" / name
            print(f"{name}: {obj['size'] >> 20} MB", flush=True)
            _pv._download(obj, tmp, workers)
            _cut(system, tmp).to_csv(out, float_format="%.6g")
            tmp.unlink()
        record["files"][name] = {"url": _pv._url(obj["key"]), "size": obj["size"], "etag": obj["etag"]}
        record["written"][out.name] = _sha256(out)
        parts.append(pd.read_csv(out, index_col="time", parse_dates=["time"]))
    samples = pd.concat(parts).sort_index()
    samples = samples[~samples.index.duplicated(keep="last")]
    daily = daily_energy(samples, freq="15min")
    daily.to_csv(dest / PVDAQ_DAILY, float_format="%.6g")
    peak, slots = daily_lit_peak(samples, freq="15min")
    peak.to_csv(dest / PVDAQ_PEAK, float_format="%.6g")
    slots.to_csv(dest / PVDAQ_SLOTS)
    for name in (PVDAQ_DAILY, PVDAQ_PEAK, PVDAQ_SLOTS):
        record["written"][name] = _sha256(dest / name)
    for key in METADATA[system]:
        meta = dest / key.rsplit("/", 1)[1]
        obj = next(o for o in _pv._list(key) if o["key"] == key)
        _pv._download(obj, meta, workers)
        record["files"][meta.name] = {"url": _pv._url(key), "size": obj["size"], "etag": obj["etag"]}
        record["written"][meta.name] = _sha256(meta)
    (dest / "tmp").rmdir()
    print(f"{system}: {daily.shape[1]} units, {daily.index[0].date()}..{daily.index[-1].date()}", flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=EXTERNAL_DIR, help="data/external directory")
    parser.add_argument("--system", nargs="+", default=sorted(SOURCES), choices=sorted(SOURCES))
    parser.add_argument("--workers", type=int, default=8, help="parallel byte-range downloads")
    args = parser.parse_args()
    for system in args.system:
        record = fetch(system, args.root, args.workers)
        source = {
            "dataset": f"PVDAQ system {system}, DOE Solar Data Prize 2023 release (NREL, Deline et al. 2021)",
            "bib": "Deline2021PVDAQ",
            "doi": "10.25984/1846021",
            "license": LICENSE,
            "bucket": _pv.BUCKET + SOURCES[system][0],
            "retrieved": dt.date.today().isoformat(),
            "note": "raw/*.csv.gz keep only the unit channels named in scripts/fetch_pvdaq_fleets.py; "
            "daily_energy.csv = daily_energy(freq='15min') of the whole fleet; daily_peak.csv / daily_slots.csv = "
            "daily_lit_peak(freq='15min')",
            **record,
        }
        (args.root / f"pvdaq_{system}" / "SOURCE.json").write_text(json.dumps(source, indent=2) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
