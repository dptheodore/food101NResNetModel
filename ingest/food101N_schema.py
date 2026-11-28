"""Record types and pandera schemas for the Food-101N tables.

Three tables, stored as Parquet under ``data/``:

* ``FileRecord`` / ``FileRecordSchema`` - one row per file in the raw archive
  (images and metadata), as produced by ``food101N_ingest.py``.
* ``Entry`` / ``EntrySchema`` - one row per image, mapped one-to-one from the
  image ``FileRecord`` rows (``Entry.raw_path == FileRecord.path``). Later
  pipeline stages (decoding, dedup, cleanlab) fill in the optional fields.
* ``DupGroup`` / ``DupGroupSchema`` - one row per group of near-duplicate
  images. Members are the entries sharing its ``dup_group`` id; exactly one of
  them (``keeper_path``) has ``is_dup_keeper=True``.

Every load and save goes through the pandera schema, so a bad table fails
early and loud instead of going silently into training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, TypeVar

import pandas as pd
import pandera.pandas as pa
from pandera.api.pandas.model_config import BaseConfig
from pandera.typing.pandas import DataFrame, Series

INGEST_DIR = Path(__file__).resolve().parent
ARCHIVE_ROOT = INGEST_DIR / "archive" / "Food-101N_release"  # raw, never modified
PROCESSED_ROOT = INGEST_DIR / "processed_archive"            # written by clean step

DATA_DIR = INGEST_DIR.parent / "data"
FILE_RECORDS_PATH = DATA_DIR / "food101N.parquet"
ENTRIES_PATH = DATA_DIR / "food101N_entries.parquet"
DUP_GROUPS_PATH = DATA_DIR / "food101N_dup_groups.parquet"

SOURCES = ["images", "meta", "root"]
SPLITS = ["train", "val"]


# --------------------------------------------------------------------------
# Record types
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FileRecord:
    """One file in the raw archive. Immutable: it describes the raw data."""

    path: str            # relative to the archive root
    label: Optional[str] # food class for images, None for metadata files
    source: str          # top-level section of the archive: images, meta or root
    filesize: int        # bytes
    checksum: str        # SHA-256 hex digest of the file contents


@dataclass
class Entry:  # pylint: disable=too-many-instance-attributes
    """One image and everything the pipeline learns about it."""

    raw_path: str                            # relative to ARCHIVE_ROOT
    label: str
    split: str
    processed_path: Optional[str] = None     # relative to PROCESSED_ROOT
    decode_error: Optional[str] = None       # None = image is fine
    undersized: bool = False                 # Image's shorter side < 128 px
    phash: Optional[str] = None
    dup_group: Optional[int] = None          # DupGroup id; None = no near-duplicates
    is_dup_keeper: bool = True               # False = redundant copy
    label_issue: bool = False                # filled in later by cleanlab
    verified_label: Optional[bool] = None    # Food-101N ground truth, where available

    @property
    def usable(self) -> bool:
        """True when the image decoded, is not a redundant copy and has no label issue."""
        return (self.decode_error is None
                and self.is_dup_keeper
                and not self.label_issue)


@dataclass(frozen=True, slots=True)
class DupGroup:
    """A set of near-duplicate images (2+ entries sharing ``dup_group``)."""

    dup_group: int
    keeper_path: str     # raw_path of the one member kept (is_dup_keeper=True)
    size: int            # number of member entries, keeper included
    n_labels: int        # distinct labels among members; >1 means conflicting labels
    cross_split: bool    # members span both train and val
    max_distance: int    # largest phash Hamming distance from any member to keeper


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------


class FileRecordSchema(pa.DataFrameModel):
    """Validates the table of raw archive files."""

    path: Series[pd.StringDtype] = pa.Field(unique=True)
    label: Series[pd.StringDtype] = pa.Field(nullable=True)
    source: Series[pd.StringDtype] = pa.Field(isin=SOURCES)
    filesize: Series[pd.Int64Dtype] = pa.Field(ge=0)
    checksum: Series[pd.StringDtype] = pa.Field(str_matches=r"^[0-9a-f]{64}$")

    class Config(BaseConfig):  # pylint: disable=too-few-public-methods
        """Reject unknown columns and coerce dtypes on load."""

        strict = True
        coerce = True

    @pa.dataframe_check
    @classmethod
    def label_only_on_images(cls, df: pd.DataFrame) -> pd.Series:
        """Images must have a label; metadata files must not."""
        is_image: pd.Series = df["source"].eq("images")
        has_label: pd.Series = df["label"].notna()
        return is_image.eq(has_label)


class EntrySchema(pa.DataFrameModel):
    """Validates the table of image entries."""

    raw_path: Series[pd.StringDtype] = pa.Field(
        unique=True, str_matches=r"^images/[^/]+/[^/]+\.jpg$"
    )
    label: Series[pd.StringDtype]
    split: Series[pd.StringDtype] = pa.Field(isin=SPLITS)
    processed_path: Series[pd.StringDtype] = pa.Field(nullable=True)
    decode_error: Series[pd.StringDtype] = pa.Field(nullable=True)
    undersized: Series[pd.BooleanDtype]
    phash: Series[pd.StringDtype] = pa.Field(
        nullable=True, str_matches=r"^[0-9a-f]{16}$"
    )
    dup_group: Series[pd.Int64Dtype] = pa.Field(nullable=True, ge=0)
    is_dup_keeper: Series[pd.BooleanDtype]
    label_issue: Series[pd.BooleanDtype]
    verified_label: Series[pd.BooleanDtype] = pa.Field(nullable=True)

    class Config(BaseConfig):  # pylint: disable=too-few-public-methods
        """Reject unknown columns and coerce dtypes on load."""

        strict = True
        coerce = True

    @pa.dataframe_check
    @classmethod
    def label_matches_directory(cls, df: pd.DataFrame) -> pd.Series:
        """images/<label>/<key>.jpg: the label must be the image's class directory."""
        return df["raw_path"].str.split("/").str[1] == df["label"]


class DupGroupSchema(pa.DataFrameModel):
    """Validates the table of near-duplicate groups."""

    dup_group: Series[pd.Int64Dtype] = pa.Field(unique=True, ge=0)
    keeper_path: Series[pd.StringDtype] = pa.Field(
        unique=True, str_matches=r"^images/[^/]+/[^/]+\.jpg$"
    )
    size: Series[pd.Int64Dtype] = pa.Field(ge=2)
    n_labels: Series[pd.Int64Dtype] = pa.Field(ge=1)
    cross_split: Series[pd.BooleanDtype]
    max_distance: Series[pd.Int64Dtype] = pa.Field(ge=0, le=64)

    class Config(BaseConfig):  # pylint: disable=too-few-public-methods
        """Reject unknown columns and coerce dtypes on load."""

        strict = True
        coerce = True


FILE_RECORD_COLUMNS = list(FileRecordSchema.to_schema().columns)
ENTRY_COLUMNS = list(EntrySchema.to_schema().columns)
DUP_GROUP_COLUMNS = list(DupGroupSchema.to_schema().columns)


def check_dup_consistency(entries: pd.DataFrame, groups: pd.DataFrame) -> None:
    """Cross-table checks the per-table schemas can't express.

    Every group must list exactly the entries carrying its id, its keeper must be
    one of them, and every group must have exactly one keeper. Entries outside any
    group are always keepers.
    """
    grouped = entries[entries["dup_group"].notna()]
    problems: list[str] = []

    if not (entries.loc[entries["dup_group"].isna(), "is_dup_keeper"]).all():
        problems.append("entries without a dup_group must have is_dup_keeper=True")
    if set(grouped["dup_group"]) != set(groups["dup_group"]):
        problems.append("dup_group ids in entries and DupGroup table differ")

    keepers = grouped[grouped["is_dup_keeper"].astype(bool)]
    if keepers["dup_group"].duplicated().any():
        problems.append("some dup_groups have more than one keeper")
    expected = groups.set_index("dup_group")
    actual_keeper = keepers.set_index("dup_group")["raw_path"]
    if not actual_keeper.reindex(expected.index).eq(expected["keeper_path"]).all():
        problems.append("keeper_path doesn't match the entry flagged is_dup_keeper")
    sizes = grouped.groupby("dup_group").size()
    if not sizes.reindex(expected.index).eq(expected["size"]).all():
        problems.append("DupGroup.size doesn't match its member count")

    if problems:
        raise ValueError("Dup group consistency check failed: " + "; ".join(problems))


# --------------------------------------------------------------------------
# Validated Load & Save
# --------------------------------------------------------------------------


S = TypeVar("S", bound=pa.DataFrameModel)


def _read(path: Path, schema: type[S]) -> DataFrame[S]:
    return schema.validate(pd.read_parquet(path, engine="pyarrow"), lazy=True)


def _write(df: pd.DataFrame, path: Path, schema: type[pa.DataFrameModel]) -> Path:
    df = schema.validate(df, lazy=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file then rename, so a crash never leaves a half-written file
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, engine="pyarrow", index=False)
    tmp.replace(path)
    return path


def load_file_records(path: Path = FILE_RECORDS_PATH) -> DataFrame[FileRecordSchema]:
    """Load the archive file table and validate it against FileRecordSchema."""
    return _read(path, FileRecordSchema)


def load_entries(path: Path = ENTRIES_PATH) -> DataFrame[EntrySchema]:
    """Load the image entry table and validate it against EntrySchema."""
    return _read(path, EntrySchema)


def load_dup_groups(path: Path = DUP_GROUPS_PATH) -> DataFrame[DupGroupSchema]:
    """Load the near-duplicate group table and validate it against DupGroupSchema."""
    return _read(path, DupGroupSchema)


def save_dup_groups(df: pd.DataFrame, path: Path = DUP_GROUPS_PATH) -> Path:
    """Validate against DupGroupSchema, then write to Parquet."""
    return _write(df, path, DupGroupSchema)


def save_file_records(df: pd.DataFrame, path: Path = FILE_RECORDS_PATH) -> Path:
    """Validate against FileRecordSchema, then write to Parquet."""
    return _write(df, path, FileRecordSchema)


def save_entries(df: pd.DataFrame, path: Path = ENTRIES_PATH) -> Path:
    """Validate against EntrySchema, then write to Parquet."""
    return _write(df, path, EntrySchema)


# --------------------------------------------------------------------------
# DataFrame <-> dataclass conversion
# --------------------------------------------------------------------------

T = TypeVar("T", FileRecord, Entry, DupGroup)


def _to_records(df: pd.DataFrame, cls: type[T], columns: list[str]) -> list[T]:
    # pandas missing values (<NA>) become None so the dataclasses see plain Python types
    plain = df[columns].astype(object).where(df[columns].notna(), None)
    return [cls(*row) for row in plain.itertuples(index=False, name=None)]


def file_records_from_frame(df: pd.DataFrame) -> list[FileRecord]:
    """Validate df, then turn each row into a FileRecord."""
    return _to_records(FileRecordSchema.validate(df), FileRecord, FILE_RECORD_COLUMNS)


def entries_from_frame(df: pd.DataFrame) -> list[Entry]:
    """Validate df, then turn each row into an Entry."""
    return _to_records(EntrySchema.validate(df), Entry, ENTRY_COLUMNS)


def frame_from_entries(entries: list[Entry]) -> DataFrame[EntrySchema]:
    """Turn Entry objects back into a validated DataFrame (e.g. after cleanlab)."""
    rows = [[getattr(e, c) for c in ENTRY_COLUMNS] for e in entries]
    return EntrySchema.validate(pd.DataFrame(rows, columns=ENTRY_COLUMNS))


def dup_groups_from_frame(df: pd.DataFrame) -> list[DupGroup]:
    """Validate df, then turn each row into a DupGroup."""
    return _to_records(DupGroupSchema.validate(df), DupGroup, DUP_GROUP_COLUMNS)
