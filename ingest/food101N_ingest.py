"""Ingest the Food-101N archive into two validated tables saved as Parquet:

* ``Food101N`` - one ``FileRecord`` row per file in the archive.
* ``Food101NEntries`` - one ``Entry`` row per image, mapped one-to-one from the
  image file records and joined with the human verification labels.

The raw archive is treated as read-only: files are only ever opened in read
mode, nothing is written, moved, renamed or chmod-ed inside it. All derived
data lives in the DataFrames and the Parquet output under ``data/``.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ingest.food101N_schema import (
    ARCHIVE_ROOT,
    DATA_DIR,
    ENTRY_COLUMNS,
    FILE_RECORD_COLUMNS,
    EntrySchema,
    FileRecordSchema,
    save_entries,
    save_file_records,
)

META_DIR = ARCHIVE_ROOT / "meta"
CHUNK_SIZE = 1024 * 1024  # 1 MiB reads keep memory flat on large files


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:  # read-only; the archive is never modified
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_row(path: Path) -> tuple[str, str | None, str, int, str]:
    rel = path.relative_to(ARCHIVE_ROOT)
    parts = rel.parts
    source = parts[0] if len(parts) > 1 else "root"
    # images/<class_name>/<key>.jpg -> label is the class directory
    label = parts[1] if source == "images" and len(parts) == 3 else None
    return (rel.as_posix(), label, source, path.stat().st_size, _sha256(path))


def _iter_files(root: Path):
    # followlinks=False so a symlink can never pull in files from outside the archive
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.is_file() and not p.is_symlink():
                yield p


def build_food101n(
    root: Path = ARCHIVE_ROOT, workers: int | None = None
) -> pd.DataFrame:
    ''' Walk the archive and return one FileRecord row per file, sorted by path. '''
    if not root.is_dir():
        raise FileNotFoundError(f"Food-101N archive not found at {root}")
    files = list(_iter_files(root))
    workers = workers or min(32, (os.cpu_count() or 4) * 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # map preserves input order, so the rows stay deterministically sorted
        rows = list(pool.map(_make_row, files, chunksize=256))
    df = pd.DataFrame.from_records(rows, columns=FILE_RECORD_COLUMNS)
    return FileRecordSchema.validate(df, lazy=True)


def _read_verified(name: str) -> pd.DataFrame:
    # meta/verified_*.tsv columns: class_name/key, verification_label (1 = correct)
    df = pd.read_csv(META_DIR / name, sep="\t")
    return pd.DataFrame(
        {
            "raw_path": "images/" + df["class_name/key"],
            "verified_label": df["verification_label"].astype(bool),
        }
    )


def build_entries(file_records: pd.DataFrame) -> pd.DataFrame:
    ''' Map each image FileRecord one-to-one onto an Entry.

    split is "val" for images in meta/verified_val.tsv and "train" for the rest.
    verified_label comes from meta/verified_{train,val}.tsv where the image has one.
    '''
    images = file_records[file_records["source"] == "images"]
    entries = pd.DataFrame(
        {"raw_path": images["path"].to_numpy(), "label": images["label"].to_numpy()}
    )

    train, val = _read_verified("verified_train.tsv"), _read_verified("verified_val.tsv")
    verified = pd.concat([train, val], ignore_index=True)
    # validate="one_to_one" guarantees the merge can never add or drop images
    entries = entries.merge(verified, on="raw_path", how="left", validate="one_to_one")
    entries["split"] = entries["raw_path"].isin(val["raw_path"]).map(
        {True: "val", False: "train"}
    )

    # Fields filled in by later pipeline stages start at the Entry defaults
    entries["processed_path"] = pd.NA
    entries["decode_error"] = pd.NA
    entries["phash"] = pd.NA
    entries["dup_group"] = pd.NA
    entries["undersized"] = False
    entries["is_dup_keeper"] = True
    entries["label_issue"] = False

    unmatched = (~verified["raw_path"].isin(entries["raw_path"])).sum()
    if unmatched:
        print(f"  note: {unmatched} verification row(s) match no image path, skipped")

    return EntrySchema.validate(entries[ENTRY_COLUMNS], lazy=True)


if __name__ == "__main__":
    if DATA_DIR.resolve().is_relative_to(ARCHIVE_ROOT.parent):
        raise ValueError(f"Refusing to write inside the raw archive: {DATA_DIR}")

    Food101N = build_food101n()
    Food101NEntries = build_entries(Food101N)
    records_out = save_file_records(Food101N)
    entries_out = save_entries(Food101NEntries)

    print(f"Food101N: {len(Food101N)} files, {Food101N['filesize'].sum():,} bytes")
    print(f"  by source: {Food101N['source'].value_counts().to_dict()}")
    print(f"  saved to: {records_out}")
    print(f"Food101NEntries: {len(Food101NEntries)} images, "
          f"{Food101NEntries['label'].nunique()} labels")
    print(f"  by split: {Food101NEntries['split'].value_counts().to_dict()}")
    print("  verified_label: "
          f"{Food101NEntries['verified_label'].value_counts(dropna=False).to_dict()}")
    print(f"  saved to: {entries_out}")
