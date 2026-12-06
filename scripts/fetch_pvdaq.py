"""Download PVDAQ systems 2107 and 9069 (NREL, OEDI data lake, CC BY 4.0) into data/external/pvdaq/.

Source: s3://oedi-data-lake/pvdaq/2023-solar-data-prize/<system>_OEDI/ over public HTTPS
(DOI 10.25984/1846021, bib key ``Deline2021PVDAQ``). Writes ``pvdaq/<system>/daily_energy.csv`` for
``anomalydetection.datasets.load_pvdaq_2107`` / ``load_pvdaq_9069`` and records provenance (URLs, sizes,
ETags, licence, retrieval date) in ``pvdaq/SOURCE.json``.

- 2107: downloads the three raw electrical files (~615 MB, kept for re-derivation; parallel byte ranges,
  resumable, md5-checked where the ETag is one) and integrates the 24 inverter AC powers to daily kWh
  (``pvdaq_2107_daily``).
- 9069: the full set is 2,522 string files (13.3 GB, each 2016-02..2022-07). Each selected file is cut to
  ``--years`` with HTTP byte ranges (rows are chronological; the boundaries are found by interpolation
  search), and the cut currents of each combiner are cached in ``pvdaq/9069/raw/<combiner>.csv.gz`` (~2 MB
  each) so a rerun resumes and the daily table can be re-derived offline. Each combiner is integrated jointly
  (its strings set the lit window) to daily Ah with ``daily_energy(freq="15min", stuck_samples=4)``.
  Combiners that fail to download are reported and left out; rerun to add them.

    uv run python scripts/fetch_pvdaq.py [--root DIR] [--system 2107 9069] [--years 2019 2020]
                                         [--combiners 01.01 04.02 ...] [--workers 4]
                                         [--files-2107 2107_electrical_data_2024.csv ...]
"""

import argparse
import datetime as dt
import hashlib
import io
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from anomalydetection.datasets import (
    EXTERNAL_DIR,
    PVDAQ_2107_RAW,
    PVDAQ_DAILY,
    PVDAQ_DIR,
    daily_energy,
    pvdaq_2107_daily,
)

BUCKET = "https://oedi-data-lake.s3.amazonaws.com/"
PREFIX = "pvdaq/2023-solar-data-prize/"
LICENSE = "CC-BY-4.0"
DOI = "10.25984/1846021"
# default 9069 subset: combiners .01 and .02 of every third inverter (01, 04, ..., 28): 20 combiners, ~250 channels
COMBINERS = tuple(f"{i:02d}.{c:02d}" for i in range(1, 29, 3) for c in (1, 2))
WINDOW = 1 << 16  # byte-range search tolerance; the extra bytes are cheaper than more probes
CHUNK = 1 << 22  # 4 MiB download chunks
STUCK_SAMPLES = 4  # 1 h of identical nonzero 15-min currents
_STRING = re.compile(r"Combiner DC Input_(\d\d\.\d\d)\.(\d\d)_DC CURRENT STRING \d+ \(A\)\.csv$")


def _ts(text: str) -> pd.Timestamp:
    out = pd.Timestamp(text)
    if not isinstance(out, pd.Timestamp):
        raise ValueError(f"not a timestamp: {text!r}")
    return out


def _match(pattern: re.Pattern[str] | str, text: str) -> re.Match[str]:
    if (found := re.compile(pattern, re.S).search(text) if isinstance(pattern, str) else pattern.search(text)) is None:
        raise ValueError(f"{pattern!r} not found")
    return found


def _url(key: str) -> str:
    return BUCKET + urllib.parse.quote(key)


def _stream(key: str, start: int, stop: int, sink, retries: int = 30) -> None:
    """Stream bytes [start, stop) of an object into ``sink(offset, data)``, resuming after stalls."""
    pos, stalls = start, 0
    while pos < stop:
        before = pos
        request = urllib.request.Request(_url(key), headers={"Range": f"bytes={pos}-{stop - 1}"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                while pos < stop and (data := response.read(min(1 << 20, stop - pos))):
                    sink(pos, data)
                    pos += len(data)
        except OSError as error:  # timeouts, resets, incomplete reads
            print(f"\nretry {key.rsplit('/', 1)[1]} @{pos} after {error!r}", flush=True)
        stalls = 0 if pos > before else stalls + 1
        if stalls >= retries:
            raise OSError(f"{key}: no progress after {retries} attempts at byte {pos}")
        if pos < stop and pos == before:
            time.sleep(min(60, 2**stalls))


def _get(key: str, start: int, stop: int) -> bytes:
    buffer = bytearray()
    _stream(key, start, stop, lambda _, data: buffer.extend(data))
    return bytes(buffer)


def _list(prefix: str) -> list[dict]:
    """ListObjectsV2 over HTTPS: key, size, etag of every object under ``prefix``."""
    out, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix} | ({"continuation-token": token} if token else {})
        text = urllib.request.urlopen(BUCKET + "?" + urllib.parse.urlencode(query), timeout=60).read().decode()
        for block in re.findall(r"<Contents>(.*?)</Contents>", text, re.S):
            field = {k: _match(f"<{k}>(.*?)</{k}>", block).group(1) for k in ("Key", "Size", "ETag")}
            out.append({"key": field["Key"], "size": int(field["Size"]), "etag": field["ETag"].replace("&quot;", "")})
        if not (match := re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", text)):
            return out
        token = match.group(1)


def _download(obj: dict, dest: Path, workers: int) -> None:
    """Parallel ranged download of a *text* object into a preallocated file, resumable.

    Unwritten bytes are NUL, which never occur in CSV/JSON text, so a rerun refetches each chunk from its first
    NUL byte. A plain-md5 ETag (single-part upload) is checked at the end.
    """
    size = obj["size"]
    with dest.open("ab") as file:
        file.truncate(max(size, dest.stat().st_size))
    todo = []
    with dest.open("rb") as file:
        for start in range(0, size, CHUNK):
            file.seek(start)
            if (hole := file.read(min(CHUNK, size - start)).find(b"\0")) >= 0:
                todo.append((start + hole, min(start + CHUNK, size)))
    if todo:

        def fill(span: tuple[int, int]) -> None:
            with dest.open("r+b") as file:

                def sink(offset: int, data: bytes) -> None:
                    file.seek(offset)
                    file.write(data)

                _stream(obj["key"], *span, sink)

        with ThreadPoolExecutor(workers) as pool:
            for k, future in enumerate(as_completed([pool.submit(fill, s) for s in todo]), 1):
                future.result()
                print(f"\r{dest.name}: {k} / {len(todo)} chunks", end="", flush=True)
        print()
    if re.fullmatch(r"[0-9a-f]{32}", obj["etag"]):
        digest = hashlib.md5(usedforsecurity=False)
        with dest.open("rb") as file:
            while chunk := file.read(1 << 24):
                digest.update(chunk)
        if digest.hexdigest() != obj["etag"]:
            raise SystemExit(f"md5 mismatch for {dest}; delete it and rerun")


def _row_time(key: str, offset: int) -> pd.Timestamp:
    """Timestamp of the first complete row after byte ``offset`` (rows start with ISO timestamps)."""
    line = _get(key, offset, offset + 256).decode().split("\n")[1]  # skip the partial row (at 0: the header)
    return _ts(line.split(",", 1)[0])


def _offset(key: str, size: int, when: pd.Timestamp) -> int:
    """Byte offset at most ``WINDOW`` before the first row at or after ``when`` (interpolation search).

    Rows are near-uniform in time, so each round probes a ``WINDOW``-wide bracket around the interpolated
    offset; one or two rounds (2-4 small requests) usually suffice where bisection needs ~20.
    """
    lo, hi = 0, size - 256
    t_lo, t_hi = _row_time(key, lo), _row_time(key, hi)
    if t_hi < when:
        return size
    if t_lo >= when:
        return 0
    while hi - lo > WINDOW:
        guess = lo + int((when - t_lo) / (t_hi - t_lo) * (hi - lo))
        for probe in (max(lo + 1, guess - WINDOW // 2), min(hi - 1, guess + WINDOW // 2)):
            if not lo < probe < hi:
                continue
            if (t := _row_time(key, probe)) < when:
                lo, t_lo = probe, t
            else:
                hi, t_hi = probe, t
    return lo


def _string_current(obj: dict, start: pd.Timestamp, stop: pd.Timestamp) -> tuple[pd.Series, dict]:
    """Raw 15-min current (A) of one string channel over [start, stop), fetched by byte range."""
    header = _get(obj["key"], 0, 512).decode().split("\n", 1)[0]
    lo, hi = _offset(obj["key"], obj["size"], start), _offset(obj["key"], obj["size"], stop)
    body = _get(obj["key"], lo, min(hi + WINDOW + 4096, obj["size"])).decode()  # stop row is within hi + WINDOW
    body = body.split("\n", 1)[1]  # drop the partial first row (or, at offset 0, the header)
    body = body.rsplit("\n", 1)[0]  # drop the partial last row (the file ends with a newline)
    current = pd.read_csv(io.StringIO(header + "\n" + body), index_col=0, parse_dates=[0]).iloc[:, 0]
    current = current[(current.index >= start) & (current.index < stop)]
    combiner, channel = _match(_STRING, obj["key"]).groups()
    record = {"url": _url(obj["key"]), "size": obj["size"], "etag": obj["etag"], "bytes": [lo, hi]}
    return current.rename(f"{combiner}.{channel}"), record


def fetch_2107(root: Path, workers: int, files_2107: list[str]) -> dict:
    dest = root / PVDAQ_DIR / "2107"
    dest.mkdir(parents=True, exist_ok=True)
    listing = {o["key"].rsplit("/", 1)[1]: o for o in _list(PREFIX + "2107_OEDI/")}
    files = []
    for name in (*files_2107, "2107_system_metadata.json"):
        obj = listing[name]
        _download(obj, dest / name, workers)
        files.append({"file": name, "url": _url(obj["key"]), "size": obj["size"], "etag": obj["etag"]})
    daily = pvdaq_2107_daily(dest, tuple(files_2107))
    daily.to_csv(dest / PVDAQ_DAILY, float_format="%.4f")
    return {
        "files": files,
        "daily": f"2107/{PVDAQ_DAILY}",
        "units": daily.shape[1],
        "days": daily.shape[0],
        "span": [str(daily.index.min().date()), str(daily.index.max().date())],
        "processing": "inv_NN_ac_power (kW, interval avg) -> 15-min slot means -> daily kWh; a unit-day is NaN "
        "below 80 % valid slots of the fleet's lit window; duplicate timestamps across files keep the newest "
        "file; negative power counts as 0",
    }


def fetch_9069(root: Path, combiners: list[str], years: list[int], workers: int) -> dict:
    dest = root / PVDAQ_DIR / "9069"
    (dest / "raw").mkdir(parents=True, exist_ok=True)
    listing = _list(PREFIX + "9069_OEDI/")
    meta = next(o for o in listing if o["key"].endswith("9069_system_metadata.json"))
    _download(meta, dest / "9069_system_metadata.json", workers)
    strings = [o for o in listing if (m := _STRING.search(o["key"])) and m.group(1) in combiners]
    start, stop = _ts(f"{min(years)}-01-01"), _ts(f"{max(years) + 1}-01-01")
    files, daily, failed = [], [], []
    for k, combiner in enumerate(combiners, 1):
        cache, record = dest / "raw" / f"{combiner}.csv.gz", dest / "raw" / f"{combiner}.json"
        group = [o for o in strings if _match(_STRING, o["key"]).group(1) == combiner]
        if not (cache.exists() and record.exists()):
            try:
                with ThreadPoolExecutor(workers) as pool:
                    results = list(pool.map(lambda o: _string_current(o, start, stop), group))
            except OSError as error:
                print(f"combiner {combiner} failed: {error}", flush=True)
                failed.append(combiner)
                continue
            pd.concat([s for s, _ in results], axis=1).sort_index(axis=1).to_csv(cache, float_format="%.3f")
            record.write_text(json.dumps([r for _, r in results], indent=1) + "\n")
        current = pd.read_csv(cache, index_col=0, parse_dates=[0])
        daily.append(daily_energy(current, freq="15min", stuck_samples=STUCK_SAMPLES))
        files += json.loads(record.read_text())
        print(f"combiner {combiner}: {len(group)} channels ({k}/{len(combiners)})", flush=True)
    if failed:  # a daily table without them would pass for the complete fleet; cached combiners make a rerun cheap
        raise SystemExit(f"combiners {failed} failed; rerun to resume")
    table = pd.concat(daily, axis=1).reindex(pd.date_range(start, stop - pd.Timedelta("1D"), name="date"))
    table.to_csv(dest / PVDAQ_DAILY, float_format="%.4f")
    included = [c for c in combiners if c not in failed]
    return {
        "subset": {"combiners": included, "years": years, "of": "2,522 channels in 207 combiners, 2016-02..2022-07"},
        "failed": failed,
        "files": files,
        "metadata": {"url": _url(meta["key"]), "size": meta["size"], "etag": meta["etag"]},
        "raw": "9069/raw/<combiner>.csv.gz (cut currents, A)",
        "daily": f"9069/{PVDAQ_DAILY}",
        "units": table.shape[1],
        "days": table.shape[0],
        "bytes_downloaded": sum(f["bytes"][1] - f["bytes"][0] for f in files),
        "processing": f"string current (A) cut to {min(years)}..{max(years)} by byte range; runs of >= "
        f"{STUCK_SAMPLES} identical nonzero samples invalid; 15-min slot means -> daily Ah per combiner; a unit-day "
        "is NaN below 80 % valid slots of the combiner's lit window; negative current counts as 0",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=EXTERNAL_DIR, help="data/external directory")
    parser.add_argument("--system", nargs="+", default=["2107", "9069"], choices=["2107", "9069"])
    parser.add_argument("--years", nargs="+", type=int, default=[2019, 2020], help="9069 calendar years")
    parser.add_argument("--combiners", nargs="+", default=list(COMBINERS), help="9069 combiners <inv>.<cmb>")
    parser.add_argument(
        "--files-2107", nargs="+", default=list(PVDAQ_2107_RAW), choices=PVDAQ_2107_RAW, help="2107 raw files"
    )
    parser.add_argument("--workers", type=int, default=4, help="parallel connections")
    args = parser.parse_args()

    source_path = args.root / PVDAQ_DIR / "SOURCE.json"
    source = json.loads(source_path.read_text()) if source_path.exists() else {}
    source |= {
        "dataset": "Photovoltaic Data Acquisition (PVDAQ) Public Datasets, NREL (Deline et al. 2021)",
        "doi": DOI,
        "bib": "Deline2021PVDAQ",
        "license": LICENSE,
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "landing": "https://data.openei.org/submissions/4568",
        "bucket": BUCKET + PREFIX,
    }
    systems = source.setdefault("systems", {})
    today = str(dt.date.today())
    if "2107" in args.system:
        systems["2107"] = fetch_2107(args.root, args.workers, args.files_2107) | {"retrieved": today}
    if "9069" in args.system:
        systems["9069"] = fetch_9069(args.root, args.combiners, args.years, args.workers) | {"retrieved": today}
    source_path.write_text(json.dumps(source, indent=1) + "\n")
    print(f"ok: {source_path}")


if __name__ == "__main__":
    main()
