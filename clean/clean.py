"""Implements file level checks, perceptual hashing for near duplicates, and
standardizing to RGB, for any image set described by an Entry table.

Input is any Parquet table that validates against ``EntrySchema``, plus the
directory its ``raw_path`` values are relative to (the raw root). Nothing here
is specific to one dataset; the defaults just point at the Food-101N tables.

Pipeline, for every Entry in the table:

1. File checks (Pillow): non-empty, recognised as an image, passes
   ``Image.verify()``, decodes fully with truncated images disallowed, JPEGs end
   with an end-of-image marker, not a decompression bomb, not tiny, not blank.
   Any failure is recorded in ``Entry.decode_error`` and the image is skipped.
2. Normalise: apply the EXIF orientation, then convert to RGB (transparent
   images are composited onto white first).
3. Write to ``<out root>/<raw_path>`` and record that relative path in
   ``Entry.processed_path``. Images that were already upright RGB JPEGs are
   copied byte-for-byte (no re-encoding loss); the rest are re-encoded as JPEG
   with a ``.jpg`` suffix.
4. Perceptual hash (64-bit pHash) of the normalised image -> ``Entry.phash``.
5. Group images whose hashes are within ``--threshold`` bits of each other.
   Each group gets a ``dup_group`` id and a row in the DupGroup table; one
   member is the keeper, the rest get ``is_dup_keeper=False``.

The raw root is only ever read, and the out root may not overlap it. The
Entry table is updated in place (or written to ``--entries-out``) and the
DupGroup table is written alongside it. Run from the project root:

    python -m clean.clean                      # Food-101N defaults
    python -m clean.clean --limit 2000         # quick trial, saves nothing
    python -m clean.clean --entries my_entries.parquet \
        --raw-root /data/my_images --out-root /data/my_images_processed

From Python, call ``clean_entries(entries, raw_root, out_root)``.
"""

from __future__ import annotations

import argparse
import io
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageFile, ImageOps, ImageStat, UnidentifiedImageError
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ingest.food101N_schema import (
    ARCHIVE_ROOT,
    DUP_GROUP_COLUMNS,
    DUP_GROUPS_PATH,
    ENTRIES_PATH,
    PROCESSED_ROOT,
    EntrySchema,
    check_dup_consistency,
    load_entries,
    save_dup_groups,
    save_entries,
)

PHASH_THRESHOLD = 4      # max Hamming distance (of 64 bits) to count as near-duplicate
MIN_SIDE = 32            # images smaller than this on either side are rejected
UNDERSIZED_SIDE = 128    # images with a side smaller than this are flagged
BLANK_STDDEV = 2.0       # greyscale std-dev below this = blank / uniform image
JPEG_QUALITY = 95        # only used for images that had to be re-encoded
JPEG_EOI = b"\xff\xd9"   # JPEG end-of-image marker


class ImageCheckError(Exception):
    """An image failed a file-level check; the message becomes decode_error."""


@dataclass(frozen=True, slots=True)
class CleanResult:
    """What one worker learned about one image."""

    raw_path: str
    processed_path: str | None
    decode_error: str | None
    phash: str | None
    pixels: int  # width * height after normalisation; 0 when the image failed
    undersized: bool # True if either side of img < 128 px


# --------------------------------------------------------------------------
# Per-image work (runs in worker processes)
# --------------------------------------------------------------------------


def _init_worker() -> None:
    ImageFile.LOAD_TRUNCATED_IMAGES = False  # truncated data must raise, not pad
    warnings.simplefilter("error", Image.DecompressionBombWarning)


def check_image(data: bytes) -> Image.Image:
    """Run the file-level checks and return the fully decoded image."""
    if not data:
        raise ImageCheckError("empty file")

    try:
        probe = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise ImageCheckError("not a recognised image format") from None
    with probe:
        fmt = probe.format
        probe.verify()  # structural check; the image can't be used afterwards

    img = Image.open(io.BytesIO(data))
    img.load()  # full decode; raises OSError on truncated or corrupt data

    if fmt == "JPEG" and data.rfind(JPEG_EOI, -4096) == -1:
        raise ImageCheckError("missing JPEG end-of-image marker (truncated)")
    if min(img.size) < MIN_SIDE:
        raise ImageCheckError(f"too small ({img.width}x{img.height})")
    return img


def normalize(img: Image.Image) -> tuple[Image.Image, bool]:
    """Apply EXIF orientation and convert to RGB. Returns (image, changed)."""
    orientation = img.getexif().get(0x0112, 1)
    was_plain_rgb_jpeg = img.format == "JPEG" and img.mode == "RGB"
    out = ImageOps.exif_transpose(img)
    has_alpha = out.mode in ("RGBA", "LA", "PA") or (
        out.mode == "P" and "transparency" in out.info
    )
    if has_alpha:
        rgba = out.convert("RGBA")
        out = Image.new("RGB", rgba.size, (255, 255, 255))
        out.paste(rgba, mask=rgba.getchannel("A"))
    elif out.mode != "RGB":
        out = out.convert("RGB")

    changed = orientation != 1 or not was_plain_rgb_jpeg
    return out, changed


def _write_atomic(dest: Path, write) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    write(tmp)
    tmp.replace(dest)


def _inside(root: Path, rel: str) -> Path:
    """root / rel, refusing paths (e.g. with "..") that resolve outside root."""
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        raise ImageCheckError(f"path escapes its root directory: {rel}")
    return path


def process_one(raw_path: str, raw_root: Path, out_root: Path) -> CleanResult:
    """Check, normalise, save and hash one image. Never raises.

    raw_root and out_root must already be resolved (absolute) paths.
    """
    try:
        src = _inside(raw_root, raw_path)
        with open(src, "rb") as f:  # read-only; the raw images are never modified
            data = f.read()
        img = check_image(data)
        rgb, changed = normalize(img)
        if ImageStat.Stat(rgb.convert("L")).stddev[0] < BLANK_STDDEV:
            raise ImageCheckError("blank image (near-uniform pixels)")

        # Re-encoded output is always JPEG, so give it a matching suffix
        processed_path = Path(raw_path).with_suffix(".jpg").as_posix() if changed \
            else raw_path
        dest = _inside(out_root, processed_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if changed:
            _write_atomic(dest, lambda p: rgb.save(
                p, "JPEG", quality=JPEG_QUALITY, subsampling=0))
        else:
            _write_atomic(dest, lambda p: p.write_bytes(data))

        undersized = rgb.width < UNDERSIZED_SIDE or rgb.height < UNDERSIZED_SIDE

        return CleanResult(raw_path, processed_path, None,
                           str(imagehash.phash(rgb)), rgb.width * rgb.height, undersized)
    # One odd file must never kill a large run: Pillow plugins can raise
    # OSError, SyntaxError, ValueError, struct.error, IndexError, ... on bad data.
    except Exception as exc:  # pylint: disable=broad-exception-caught
        reason = str(exc) or type(exc).__name__
        if not isinstance(exc, ImageCheckError):
            reason = f"{type(exc).__name__}: {reason}"
        return CleanResult(raw_path, None, reason, None, 0, False)


# --------------------------------------------------------------------------
# Near-duplicate grouping
# --------------------------------------------------------------------------


def _band_widths(threshold: int) -> list[int]:
    # Split the 64 bits into threshold+1 bands. By pigeonhole, two hashes within
    # `threshold` bits of each other must match exactly on at least one band.
    bands = threshold + 1
    return [64 // bands + (1 if i < 64 % bands else 0) for i in range(bands)]


def find_near_duplicate_pairs(hashes: np.ndarray, threshold: int) -> np.ndarray:
    """Return an (n, 2) array of index pairs whose hashes differ by <= threshold bits.

    Exact (no pairs missed): candidates come from exact band matches, then every
    candidate pair is checked on the full 64-bit distance.
    """
    found: list[np.ndarray] = []
    shift = 0
    for width in _band_widths(threshold):
        keys = (hashes >> np.uint64(shift)) & np.uint64((1 << width) - 1)
        order = np.argsort(keys, kind="stable")
        bounds = np.flatnonzero(np.diff(keys[order])) + 1
        for bucket in np.split(order, bounds):
            if len(bucket) < 2:
                continue
            h = hashes[bucket]
            for start in range(0, len(bucket), 2048):  # cap memory on big buckets
                dist = np.bitwise_count(h[start:start + 2048, None] ^ h[None, :])
                i, j = np.nonzero(dist <= threshold)
                i += start
                keep = i < j
                found.append(np.stack([bucket[i[keep]], bucket[j[keep]]], axis=1))
        shift += width
    if not found:
        return np.empty((0, 2), dtype=np.int64)
    return np.unique(np.concatenate(found), axis=0)


def _duplicate_components(entries: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Connected components of the near-duplicate graph, for groups of 2+ images.

    Returns one row per grouped entry (indexed like entries) with its component
    id and its hash as an integer.
    """
    hashed = entries.index[entries["phash"].notna()]
    hashes = np.array([int(h, 16) for h in entries.loc[hashed, "phash"]],
                      dtype=np.uint64)
    pairs = find_near_duplicate_pairs(hashes, threshold)
    n = len(hashed)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, component = connected_components(graph, directed=False)

    members = pd.DataFrame({"component": component, "hash": hashes}, index=hashed)
    sizes = members["component"].map(members["component"].value_counts())
    return members[sizes >= 2]


def group_duplicates(
    entries: pd.DataFrame, pixels: pd.Series, threshold: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign dup_group / is_dup_keeper on entries and build the DupGroup table.

    Keeper priority within a group:
      1. val split (so val images never have a copy left in train - no leakage)
      2. verified_label True, then unverified, then verified False
      3. most pixels
      4. raw_path, for determinism
    """
    entries = entries.copy()
    entries["dup_group"] = pd.NA
    entries["is_dup_keeper"] = True

    members = _duplicate_components(entries, threshold)
    if members.empty:
        return entries, pd.DataFrame(columns=DUP_GROUP_COLUMNS)

    rank = entries.loc[members.index].assign(
        component=members["component"],
        hash=members["hash"],
        split_rank=lambda d: (d["split"] != "val").astype(int),
        verified_rank=lambda d: d["verified_label"].map({True: 0, False: 2})
        .astype("Int64").fillna(1),
        neg_pixels=-pixels.loc[members.index],
    ).sort_values(["component", "split_rank", "verified_rank", "neg_pixels", "raw_path"])

    keepers = rank.groupby("component").head(1)
    # Number groups in order of their keeper's path, so ids are stable across runs
    group_id = pd.Series(range(len(keepers)),
                         index=keepers.sort_values("raw_path")["component"].to_numpy())
    rank["dup_group"] = rank["component"].map(group_id)
    keeper_hash = rank["component"].map(keepers.set_index("component")["hash"])
    rank["distance"] = np.bitwise_count(
        rank["hash"].to_numpy(np.uint64) ^ keeper_hash.to_numpy(np.uint64))

    entries.loc[rank.index, "dup_group"] = rank["dup_group"]
    entries.loc[rank.index, "is_dup_keeper"] = False
    entries.loc[keepers.index, "is_dup_keeper"] = True

    groups = rank.groupby("dup_group").agg(
        size=("raw_path", "size"),
        n_labels=("label", "nunique"),
        cross_split=("split", lambda s: s.nunique() > 1),
        max_distance=("distance", "max"),
    )
    groups["keeper_path"] = (
        rank.loc[keepers.index].set_index("dup_group")["raw_path"]
    )
    groups = groups.reset_index().sort_values("dup_group")[DUP_GROUP_COLUMNS]
    return entries, groups.reset_index(drop=True)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _check_roots(raw_root: Path, out_root: Path) -> None:
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw image root not found: {raw_root}")
    if out_root.is_relative_to(raw_root) or raw_root.is_relative_to(out_root):
        raise ValueError(
            f"Out root {out_root} overlaps raw root {raw_root}; refusing to write "
            "where the raw images live"
        )


def run_checks(
    raw_paths: list[str], raw_root: Path, out_root: Path, workers: int
) -> pd.DataFrame:
    """Process every image in parallel and return one row of results per image."""
    work = partial(process_one, raw_root=raw_root, out_root=out_root)
    results: list[CleanResult] = []
    started = time.monotonic()
    step = max(len(raw_paths) // 10, 1)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        for res in pool.map(work, raw_paths, chunksize=64):
            results.append(res)
            if len(results) % step == 0:
                print(f"  {len(results):,}/{len(raw_paths):,} images "
                      f"({time.monotonic() - started:.0f}s)", flush=True)
    return pd.DataFrame(results).set_index("raw_path")


def clean_entries(
    entries: pd.DataFrame,
    raw_root: Path,
    out_root: Path,
    threshold: int = PHASH_THRESHOLD,
    workers: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean any image set described by an Entry table.

    entries   table validating against EntrySchema; raw_path is relative to raw_root
    raw_root  directory holding the raw images (only ever read)
    out_root  directory for normalised images (must not overlap raw_root)

    Returns (updated entries, DupGroup table), both validated. Nothing is saved;
    pass them to save_entries / save_dup_groups to persist.
    """
    raw_root, out_root = raw_root.resolve(), out_root.resolve()
    _check_roots(raw_root, out_root)
    entries = EntrySchema.validate(entries, lazy=True).copy()

    res = run_checks(entries["raw_path"].tolist(), raw_root, out_root,
                     workers or os.cpu_count() or 4)
    by_path = entries["raw_path"]
    for col in ("processed_path", "decode_error", "phash"):
        entries[col] = by_path.map(res[col]).astype("string")
    entries["undersized"] = by_path.map(res["undersized"]).astype("boolean")
    pixels = by_path.map(res["pixels"])


    entries, groups = group_duplicates(entries, pixels, threshold)
    check_dup_consistency(entries, groups)
    return EntrySchema.validate(entries, lazy=True), groups


def _print_summary(entries: pd.DataFrame, groups: pd.DataFrame) -> None:
    failed = entries["decode_error"].notna()
    print(f"Decode failures: {failed.sum():,}")
    for reason, count in (entries.loc[failed, "decode_error"]
                          .str.split(":").str[0].value_counts().head(10).items()):
        print(f"  {count:6,}  {reason}")
    print(f"Near-duplicate groups: {len(groups):,} "
          f"({int(groups['size'].sum()) if len(groups) else 0:,} images, "
          f"{int((~entries['is_dup_keeper'].astype(bool)).sum()):,} not kept)")
    if len(groups):
        print(f"  with conflicting labels: {int((groups['n_labels'] > 1).sum()):,}")
        print(f"  spanning train and val:  {int(groups['cross_split'].sum()):,}")


def main() -> None:
    """Parse arguments and run the cleaning step end to end."""
    parser = argparse.ArgumentParser(
        description="Check, normalise and dedupe the images in an Entry table."
    )
    parser.add_argument("--entries", type=Path, default=ENTRIES_PATH,
                        help="Entry table (Parquet) to clean [default: Food-101N]")
    parser.add_argument("--raw-root", type=Path, default=ARCHIVE_ROOT,
                        help="directory the raw_path values are relative to")
    parser.add_argument("--out-root", type=Path, default=PROCESSED_ROOT,
                        help="directory to write normalised images to")
    parser.add_argument("--entries-out", type=Path, default=None,
                        help="where to save the updated Entry table "
                             "[default: overwrite --entries]")
    parser.add_argument("--dup-groups-out", type=Path, default=None,
                        help="where to save the DupGroup table "
                             "[default: <entries stem>_dup_groups.parquet beside it]")
    parser.add_argument("--threshold", type=int, default=PHASH_THRESHOLD,
                        help="max pHash Hamming distance for near-duplicates")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--limit", type=int, default=None,
                        help="only process the first N images and save no tables")
    args = parser.parse_args()

    entries_out = args.entries_out or args.entries
    dup_groups_out = args.dup_groups_out or (
        DUP_GROUPS_PATH if args.entries == ENTRIES_PATH
        else args.entries.with_name(f"{args.entries.stem}_dup_groups.parquet")
    )

    entries = load_entries(args.entries)
    if args.limit:
        entries = entries.head(args.limit)
    print(f"Cleaning {len(entries):,} images from {args.raw_root} "
          f"with {args.workers} workers")

    entries, groups = clean_entries(entries, args.raw_root, args.out_root,
                                    args.threshold, args.workers)
    _print_summary(entries, groups)

    if args.limit:
        print("--limit given: tables not saved")
        return
    print(f"Saved {save_entries(entries, entries_out)}")
    print(f"Saved {save_dup_groups(groups, dup_groups_out)}")


if __name__ == "__main__":
    main()
