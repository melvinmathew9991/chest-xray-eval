"""Download the raw data into data/raw/ (run on your own machine).

Needs:
  * a Kaggle account that has accepted the RSNA Pneumonia Detection Challenge rules
    (https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/rules)
  * a Kaggle API token in ~/.kaggle/kaggle.json (Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json)

Downloads:
  1. RSNA competition files (~3.9 GB zip)            -> data/raw/rsna/
  2. RSNA->NIH mapping JSON (published by RSNA)      -> data/raw/nih/
  3. NIH Data_Entry_2017.csv (text-mined labels)     -> data/raw/nih/
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

RSNA_COMPETITION = "rsna-pneumonia-detection-challenge"
MAPPING_URL = ("https://s3.amazonaws.com/east1.public.rsna.org/AI/2018/"
               "pneumonia-challenge-dataset-mappings_2018.json")
NIH_DATASET = "nih-chest-xrays/data"
NIH_ENTRY_FILE = "Data_Entry_2017.csv"


def kaggle(*args: str) -> None:
    cmd = [sys.executable, "-m", "kaggle", *args]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def unzip_all(folder: Path) -> None:
    for archive in folder.glob("*.zip"):
        print(f"unzipping {archive.name}")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(folder)
        archive.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--skip-rsna", action="store_true")
    args = parser.parse_args()

    rsna_dir = Path(args.root) / "rsna"
    nih_dir = Path(args.root) / "nih"
    rsna_dir.mkdir(parents=True, exist_ok=True)
    nih_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_rsna:
        kaggle("competitions", "download", "-c", RSNA_COMPETITION, "-p", str(rsna_dir))
        unzip_all(rsna_dir)

    mapping_path = nih_dir / MAPPING_URL.rsplit("/", 1)[1]
    print(f"downloading {MAPPING_URL}")
    urllib.request.urlretrieve(MAPPING_URL, mapping_path)

    kaggle("datasets", "download", NIH_DATASET, "-f", NIH_ENTRY_FILE, "-p", str(nih_dir))
    unzip_all(nih_dir)

    n_dcm = len(list((rsna_dir / "stage_2_train_images").glob("*.dcm")))
    print(f"done: {n_dcm} training DICOMs, mapping at {mapping_path}")


if __name__ == "__main__":
    main()
