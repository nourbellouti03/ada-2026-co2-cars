"""Build the committed 2024 EEA extract from the original EEA file.

The original French 2024 EEA final file (data/raw/data2024fr.csv, about
434 MB) is above GitHub's 100 MB file limit. This script keeps every row and
only the columns used anywhere in the pipeline, then writes a gzip-compressed
CSV that pandas reads directly. Values are copied as text, unchanged.

Run once, from the repository root, when the original file is available:
    python scripts/make_2024_extract.py
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import EEA_2024_ORIGINAL_FILE, EEA_2024_EXTRACT_FILE  # noqa: E402

KEEP = [
    "ID", "Country", "MS", "Status", "year", "Ft", "Fm", "r",
    "Enedc (g/km)", "Ewltp (g/km)", "m (kg)", "Mt", "ep (KW)", "ec (cm3)",
    "Cn", "Mk", "Mp", "Mh", "IT", "Vf",
]


def main() -> None:
    src, dst = EEA_2024_ORIGINAL_FILE, EEA_2024_EXTRACT_FILE
    if not src.exists():
        raise FileNotFoundError(f"Original EEA 2024 file not found: {src}")
    rows = 0
    first = True
    with pd.io.common.get_handle(dst, "w", compression={"method": "gzip", "compresslevel": 9, "mtime": 0}) as h:
        for chunk in pd.read_csv(src, usecols=lambda c: c in KEEP, dtype=str,
                                 keep_default_na=False, chunksize=200_000):
            chunk = chunk[[c for c in KEEP if c in chunk.columns]]
            chunk.to_csv(h.handle, index=False, header=first)
            first = False
            rows += len(chunk)
    print(f"Wrote {rows:,} rows to {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
