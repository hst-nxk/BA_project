"""Run the whole project: execute notebooks/_src/*.py (jupytext percent format) in order and save them as .ipynb.

Usage:  python scripts/run_notebooks.py            # all notebooks, 01 to 07
        python scripts/run_notebooks.py 03 04      # only notebooks whose name starts with 03 / 04

Before the first notebook the script checks the Python version and downloads OULAD if data/raw is incomplete.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

if not (3, 10) <= sys.version_info[:2] <= (3, 12):
    print(f"Warning: the project is tested with Python 3.10, 3.11 and 3.12, not with {sys.version.split()[0]}. "
          "If packages are missing, create the environment with Python 3.11.", flush=True)

import jupytext  # noqa: E402
import nbformat  # noqa: E402
from nbclient import NotebookClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "_src"
OUT = ROOT / "notebooks"
RAW_FILES = ["assessments", "courses", "studentAssessment", "studentInfo", "studentRegistration", "studentVle", "vle"]


def prepare() -> None:
    missing = [f"{n}.csv" for n in RAW_FILES if not (ROOT / "data" / "raw" / f"{n}.csv").exists()]
    if missing:
        print("data/raw is incomplete, missing:", ", ".join(missing), flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "download_oulad.py")], check=True)
    if sys.version_info[:2] <= (3, 11) and not (os.environ.get("JAVA_HOME") or shutil.which("java")):
        print("Java not found: the click log is aggregated with pandas instead of Spark (same output tables).", flush=True)


def run(path: Path) -> None:
    nb = jupytext.read(path)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    print(f"running {path.stem} ...", flush=True)
    t0 = time.time()
    client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(OUT)}})
    try:
        client.execute()
    finally:
        nbformat.write(nb, OUT / (path.stem + ".ipynb"))
    print(f"OK  {path.stem}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    prefixes = sys.argv[1:]
    prepare()
    start = time.time()
    for p in sorted(SRC.glob("*.py")):
        if not prefixes or any(p.stem.startswith(x) for x in prefixes):
            run(p)
    print(f"finished in {(time.time() - start) / 60:.1f} minutes")
