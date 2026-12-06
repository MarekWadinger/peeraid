"""Download LEAD1.0 (Gulati and Arjunan 2022) and the BDG2 building metadata into data/external/lead/.

LEAD1.0 (``Gulati2022LEAD``) is the annotated subset of ASHRAE GEPIII used as the training set of the Kaggle
"Large-scale Energy Anomaly Detection" competition: 200 buildings, hourly electricity meter readings for 2016, a
0/1 anomaly label per reading. The official source is the authors' repository github.com/samy101/lead-dataset
(``data/lead1.0-small.zip``, pinned to a commit below). Its labels carry **no licence**: use them for evaluation
and cite the paper, never redistribute them or any derived labelled file (data/external is gitignored; keep it so).

The site of each building (the GEPIII ``site_id``, used as the peer group) and its floor area come from the
Building Data Genome 2 metadata (``Miller2020BDG2``, CC BY-SA 4.0; github.com/buds-lab/building-data-genome-project-2,
``data/metadata/metadata.csv``, a Git LFS file, pinned), which maps ``building_id_kaggle`` to ``site_id_kaggle``.
Both files are checked against their sha256 and recorded in ``SOURCE.json``. Nothing is extracted;
``anomalydetection.datasets.load_lead`` reads the zip in place.

    uv run python scripts/fetch_lead.py [--root DIR]
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from anomalydetection.datasets import EXTERNAL_DIR, LEAD_DIR, LEAD_METADATA, LEAD_ZIP

LEAD_COMMIT = "80e1368228413d8550690ffbce67118bc4f6ea9d"  # last commit touching data/lead1.0-small.zip (2022-06-28)
BDG2_COMMIT = "1391a34d4e7ae2bcadf990dc1f5f120244048bb5"  # last commit touching metadata.csv (2020-05-21)
FILES = {
    LEAD_ZIP: (
        f"https://raw.githubusercontent.com/samy101/lead-dataset/{LEAD_COMMIT}/data/lead1.0-small.zip",
        "b0e34c66c0c4ce780b7bb19b199d33e19210675f16be102a5ac32d6b22e39d8f",
    ),
    LEAD_METADATA: (
        f"https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/{BDG2_COMMIT}"
        "/data/metadata/metadata.csv",
        "992d0b29f24f96ad4332bc4dbb534b7bdd7dd2689aad093f94e93068ecddca02",
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=EXTERNAL_DIR, help="data/external directory")
    args = parser.parse_args()

    dest_dir = args.root / LEAD_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "dataset": "LEAD1.0 (Gulati and Arjunan 2022), Kaggle LEAD competition training set",
        "bib": "Gulati2022LEAD",
        "license": "none (labels unlicensed): evaluate and cite only, never redistribute",
        "metadata": "Building Data Genome 2 (Miller et al. 2020), CC BY-SA 4.0",
        "metadata_bib": "Miller2020BDG2",
        "files": {},
    }
    for name, (url, expected) in FILES.items():
        dest = dest_dir / name
        if not dest.is_file() or _sha256(dest) != expected:
            print(f"downloading {url}")
            part = dest.with_suffix(".part")  # renamed when complete, so a cut-off download never looks finished
            urllib.request.urlretrieve(url, part)  # noqa: S310 (fixed https URLs above)
            part.rename(dest)
        if (actual := _sha256(dest)) != expected:
            raise SystemExit(f"sha256 mismatch for {dest}: {actual} != {expected}; delete it and rerun")
        meta["files"][name] = {"url": url, "sha256": expected, "size": dest.stat().st_size}
    (dest_dir / "SOURCE.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"ok: {dest_dir}")


if __name__ == "__main__":
    main()
