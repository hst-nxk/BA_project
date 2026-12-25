"""Download the seven OULAD tables into data/raw and check every file by SHA-256.

Sources, tried in this order:
1. Kaggle  - anlgrbz/student-demographics-online-education-dataoulad (the dataset named in the project brief)
2. UCI     - the Open University's own release in the UCI Machine Learning Repository

Both hold the same rows and values. Only the marker of a missing value differs (Kaggle: empty, UCI: "?"), so each file
has two accepted hashes in data/raw/raw_manifest.json. The readers in src/edtech treat both markers as missing.

Usage:  python scripts/download_oulad.py
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from edtech import config as C  # noqa: E402
from edtech.oulad import verify_raw  # noqa: E402

SOURCES = {
    "Kaggle": "https://www.kaggle.com/api/v1/datasets/download/anlgrbz/student-demographics-online-education-dataoulad",
    "UCI": "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip",
}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=120) as r:
        chunks, done = [], 0
        while chunk := r.read(1 << 20):
            chunks.append(chunk)
            done += len(chunk)
            print(f"\r  {done / 1e6:5.1f} MB", end="", flush=True)
    print()
    return b"".join(chunks)


def extract(blob: bytes) -> None:
    z = zipfile.ZipFile(io.BytesIO(blob))
    inner = next((n for n in z.namelist() if n.endswith(".zip")), None)      # the UCI archive wraps a second zip
    if inner:
        z = zipfile.ZipFile(io.BytesIO(z.read(inner)))
    for n in z.namelist():
        if n.endswith(".csv"):
            (C.RAW / Path(n).name).write_bytes(z.read(n))


def main() -> None:
    C.RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        print(f"downloading OULAD from {name} (about 45 MB, 464 MB unpacked)")
        try:
            extract(fetch(url))
        except (OSError, zipfile.BadZipFile) as exc:
            print(f"  {name} failed: {exc!r}")
            continue
        check = verify_raw()
        print(check.to_string(index=False))
        if check.verified.all():
            return
        print(f"  files from {name} do not match the recorded hashes")
    sys.exit("OULAD could not be downloaded. Get it from "
             "https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad "
             f"and put the seven CSV files into {C.RAW}")


if __name__ == "__main__":
    main()
