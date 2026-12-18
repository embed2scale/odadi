"""On-disk layout of the released ODADi dataset.

A dataset root holds the metadata tables and one patch directory per crop size::

    splits.parquet                      sample_id, fold_id
    patch_geometry.parquet              sample_id, crs, transform (10 m), mgrs_tile
    timeline.parquet                    one row per (sample_id, sensor, t)
    labels.parquet, samples.parquet,    written locally by ``scripts/prepare_labels.py``
    classes.json                        (DISFOR annotations, never redistributed)
    patches/<size>/rumi_headers.parquet
    patches/<size>/<sample_id>/<array>.rumi

Every array of a size-``s`` version holds the annotated pixel at index ``s // 2``.
The crop rules are defined here so the converter, the loader and the tests share them.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from src.data.components.sensors import SensorType, SensorWithGSD

SOURCE_PATCH_SIZE = 252
DEFAULT_PATCH_SIZES: tuple[int, ...] = (252, 132, 1)
# A crop must start on a 60 m pixel edge and keep the annotation centred, so every
# size other than 1 must be a multiple of 12 pixels (120 m).
PATCH_SIZE_STEP = 12

TIMELINE_FILENAME = "timeline.parquet"
PATCH_GEOMETRY_FILENAME = "patch_geometry.parquet"
SPLITS_FILENAME = "splits.parquet"
LABELS_FILENAME = "labels.parquet"
SAMPLES_FILENAME = "samples.parquet"
CLASSES_FILENAME = "classes.json"
PATCHES_DIRNAME = "patches"
RUMI_HEADERS_FILENAME = "rumi_headers.parquet"

ARRAY_GSD_METERS: dict[SensorWithGSD, int] = {
    SensorWithGSD.S1: 10,
    SensorWithGSD.S2_10M: 10,
    SensorWithGSD.S2_20M: 20,
    SensorWithGSD.S2_60M: 60,
    SensorWithGSD.S2_SCL: 20,
}

# Arrays stored per sensor in the release. ``s2_scl`` is the scene classification
# (cloud mask); the S2 model input uses only the three spectral arrays.
RELEASE_ARRAYS: dict[SensorType, tuple[SensorWithGSD, ...]] = {
    SensorType.S1: (SensorWithGSD.S1,),
    SensorType.S2: (
        SensorWithGSD.S2_10M,
        SensorWithGSD.S2_20M,
        SensorWithGSD.S2_60M,
        SensorWithGSD.S2_SCL,
    ),
}

TIMELINE_SCHEMA: dict[str, pl.DataType] = {
    "sample_id": pl.Int64,
    "sensor": pl.String,
    "t": pl.Int64,
    "date": pl.Date,
    "datetime": pl.Datetime("us", "UTC"),
    "platform": pl.String,
    # Sentinel-1 only.
    "orbit": pl.Int64,
    "direction": pl.String,
    "incidence_angle": pl.Float64,
    # Sentinel-2 only.
    "cloud_frac": pl.Float64,
    "centre_cloud_frac": pl.Float64,
    "is_clear": pl.Boolean,
    "has_spectral": pl.Boolean,
    "processing_baseline": pl.String,
    "boa_offset_applied": pl.Boolean,
    "sun_azimuth": pl.Float64,
    "sun_elevation": pl.Float64,
}

PATCH_GEOMETRY_SCHEMA: dict[str, pl.DataType] = {
    "sample_id": pl.Int64,
    "crs": pl.String,
    "transform": pl.List(pl.Float64),
    "mgrs_tile": pl.String,
}

SPLITS_SCHEMA: dict[str, pl.DataType] = {
    "sample_id": pl.Int64,
    "fold_id": pl.Int64,
}

# Columns of the frame index consumed by the datasets. ``t`` indexes the time axis
# of the sensor's stored arrays.
FRAME_COLUMNS = ("sample_id", "sensor", "date", "t", "orbit", "direction")
FRAME_SCHEMA: dict[str, pl.DataType] = {
    "sample_id": pl.Int64,
    "sensor": pl.String,
    "date": pl.Date,
    "t": pl.Int64,
    "orbit": pl.Int64,
    "direction": pl.String,
}


def validate_patch_size(size: int) -> int:
    """Return ``size`` if a centred crop of that many 10 m pixels is valid."""
    if isinstance(size, bool) or not isinstance(size, int):
        raise TypeError(f"Patch size must be an integer, got {size!r}.")
    if size == 1:
        return size
    if not PATCH_SIZE_STEP <= size <= SOURCE_PATCH_SIZE or size % PATCH_SIZE_STEP:
        raise ValueError(
            f"Patch size {size} is invalid: use 1 or a multiple of {PATCH_SIZE_STEP} "
            f"up to {SOURCE_PATCH_SIZE} so every resolution crops on whole 60 m pixels."
        )
    return size


def array_scale(array_name: SensorWithGSD | str) -> int:
    """Return how many 10 m pixels one pixel of ``array_name`` spans."""
    return ARRAY_GSD_METERS[SensorWithGSD(array_name)] // 10


def crop_window(size: int, array_name: SensorWithGSD | str) -> tuple[int, int]:
    """Return the native ``(offset, length)`` of a size-``size`` crop of one array.

    Offsets and lengths count native pixels of the array, on both spatial axes.
    Size 1 keeps the single pixel that holds the annotation at each resolution.
    """
    validate_patch_size(size)
    scale = array_scale(array_name)
    full = SOURCE_PATCH_SIZE // scale
    if size == 1:
        return full // 2, 1
    return (SOURCE_PATCH_SIZE - size) // 2 // scale, size // scale


def crop_offset_10m(size: int, array_name: SensorWithGSD | str) -> int:
    """Return the crop origin in 10 m pixels of the 252-pixel source patch."""
    offset, _ = crop_window(size, array_name)
    return offset * array_scale(array_name)


def crop_transform(
    transform_10m: Sequence[float],
    size: int,
    array_name: SensorWithGSD | str,
) -> tuple[float, float, float, float, float, float]:
    """Return the affine transform of a cropped array.

    ``transform_10m`` is the rasterio-ordered transform of the 252-pixel 10 m patch.
    The origin moves by the crop offset and the pixel size scales with the GSD.
    """
    if len(transform_10m) != 6:
        raise ValueError(f"Expected 6 affine coefficients, got {len(transform_10m)}.")
    a, b, c, d, e, f = (float(value) for value in transform_10m)
    offset = crop_offset_10m(size, array_name)
    scale = array_scale(array_name)
    return (
        a * scale,
        b * scale,
        c + (a + b) * offset,
        d * scale,
        e * scale,
        f + (d + e) * offset,
    )


def patch_dir(data_root: str | Path, size: int) -> Path:
    """Return the directory that holds the size-``size`` RUMI arrays."""
    return Path(data_root) / PATCHES_DIRNAME / str(validate_patch_size(size))


def is_release_root(data_root: str | Path) -> bool:
    """Return ``True`` when ``data_root`` follows the release layout."""
    return (Path(data_root) / TIMELINE_FILENAME).is_file()


def available_patch_sizes(data_root: str | Path) -> list[int]:
    """Return the sizes with a header catalog under ``data_root/patches``."""
    root = Path(data_root) / PATCHES_DIRNAME
    if not root.is_dir():
        return []
    return sorted(
        int(path.name)
        for path in root.iterdir()
        if path.name.isdigit() and (path / RUMI_HEADERS_FILENAME).is_file()
    )


def resolve_patch_root(data_root: str | Path, patch_size: int | None) -> Path:
    """Return the directory a dataset reads its patch arrays from.

    Release roots resolve to ``patches/<patch_size>``. With ``patch_size=None`` a root
    holding a single size uses it. Other roots (precomputed embeddings, or the original
    Zarr stores) hold their arrays directly.
    """
    root = Path(data_root)
    if not (root / PATCHES_DIRNAME).is_dir() or not available_patch_sizes(root):
        return root
    if patch_size is None:
        sizes = available_patch_sizes(root)
        if len(sizes) > 1:
            raise ValueError(
                f"{root} holds patch sizes {sizes}; set patch_size (data.patch_size in the "
                "Hydra configs) to one of them."
            )
        patch_size = sizes[0]
    directory = patch_dir(root, patch_size)
    if not (directory / RUMI_HEADERS_FILENAME).is_file():
        raise FileNotFoundError(
            f"Patch size {patch_size} is not available under {root}; "
            f"found sizes {available_patch_sizes(root)}."
        )
    return directory


def load_timeline(data_root: str | Path) -> pl.DataFrame:
    """Read ``timeline.parquet`` with the release column types."""
    path = Path(data_root) / TIMELINE_FILENAME
    timeline = pl.read_parquet(path)
    missing = set(TIMELINE_SCHEMA) - set(timeline.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}.")
    return timeline.select(list(TIMELINE_SCHEMA)).cast(TIMELINE_SCHEMA)


def select_model_frames(
    timeline: pl.DataFrame,
    *,
    legacy_cloud_filter: bool = False,
) -> pl.DataFrame:
    """Select the frames the models read from a release timeline.

    - Sentinel-1: one acquisition per date, the one with the smallest relative
      orbit (ties: the earliest ``t``).
    - Sentinel-2: frames whose spectral bands hold data (``has_spectral``). Frames
      stored with the scene classification only are cloudy look-ups.
    - ``legacy_cloud_filter`` additionally keeps only S2 frames with a patch cloud
      fraction below 50 % or ``is_clear`` (the rule used before October 2026).

    Returns:
        Frame index with ``FRAME_COLUMNS`` sorted by sample, sensor and date.
    """
    s1 = (
        timeline.filter(pl.col("sensor") == str(SensorType.S1))
        .sort(["sample_id", "date", "orbit", "t"], nulls_last=True)
        .unique(subset=["sample_id", "date"], keep="first", maintain_order=True)
    )
    s2_keep = pl.col("has_spectral")
    if legacy_cloud_filter:
        s2_keep = s2_keep & ((pl.col("cloud_frac") < 50) | pl.col("is_clear"))
    s2 = timeline.filter((pl.col("sensor") == str(SensorType.S2)) & s2_keep.fill_null(False))
    return (
        pl.concat([s1, s2])
        .select(list(FRAME_COLUMNS))
        .cast(FRAME_SCHEMA)
        .sort(["sample_id", "sensor", "date", "t"])
    )


def load_frame_index(
    data_root: str | Path,
    *,
    legacy_cloud_filter: bool = False,
) -> pl.DataFrame:
    """Return the model frame index of a dataset root.

    Release and embedding roots carry ``timeline.parquet``. Older roots fall back to
    the legacy frame index (``zarr_frames.parquet``).
    """
    root = Path(data_root)
    if is_release_root(root):
        return select_model_frames(load_timeline(root), legacy_cloud_filter=legacy_cloud_filter)
    from src.data.components.legacy_frames import load_legacy_frame_index

    return load_legacy_frame_index(root, legacy_cloud_filter=legacy_cloud_filter)


def load_official_timeline(data_root: str | Path) -> pl.DataFrame:
    """Return the usable acquisitions per sample as ``sample_id, date, sensor``.

    These are the dates the evaluators treat as observations: every S1 date and
    every S2 date with spectral bands.
    """
    root = Path(data_root)
    if is_release_root(root):
        frames = load_frame_index(root)
    else:
        from src.data.components.legacy_frames import load_legacy_observations

        frames = load_legacy_observations(root)
    return (
        frames.select(pl.col("sample_id").cast(pl.Int64), pl.col("date").cast(pl.Date), "sensor")
        .unique()
        .sort(["sample_id", "date", "sensor"])
    )


def load_splits(path: str | Path) -> pl.DataFrame:
    """Read a split table as long form ``sample_id, fold_id, split``.

    The release stores one row per sample with the fold in which it is validated
    (``sample_id, fold_id``); every other fold trains on it. The long form with an
    explicit ``split`` column is accepted unchanged.
    """
    table = pl.read_parquet(path)
    if "split" in table.columns:
        return table.with_columns(
            pl.col("sample_id").cast(pl.Int64), pl.col("fold_id").cast(pl.Int64)
        )
    missing = set(SPLITS_SCHEMA) - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}.")
    compact = table.select(list(SPLITS_SCHEMA)).cast(SPLITS_SCHEMA)
    if compact["sample_id"].n_unique() != compact.height:
        raise ValueError(f"{path} must list each sample once.")
    return _expand_splits(compact)


def compact_splits(splits: pl.DataFrame) -> pl.DataFrame:
    """Convert a long split table to the release form ``sample_id, fold_id``."""
    if "split" not in splits.columns:
        return splits.select(list(SPLITS_SCHEMA)).cast(SPLITS_SCHEMA).sort("sample_id")
    unknown = set(splits["split"].unique().to_list()) - {"train", "val"}
    if unknown:
        raise ValueError(f"Cannot compact splits with values {sorted(unknown)}.")
    val = splits.filter(pl.col("split") == "val")
    if val["sample_id"].n_unique() != val.height:
        raise ValueError("A sample is validated in more than one fold.")
    if set(val["sample_id"].to_list()) != set(splits["sample_id"].to_list()):
        raise ValueError("Every sample must be validated in exactly one fold.")
    compact = val.select(list(SPLITS_SCHEMA)).cast(SPLITS_SCHEMA).sort("sample_id")
    original = splits.select(
        pl.col("sample_id").cast(pl.Int64), pl.col("fold_id").cast(pl.Int64), "split"
    ).sort(["sample_id", "fold_id"])
    if not _expand_splits(compact).equals(original):
        raise ValueError("The long split table is not one validation fold per sample.")
    return compact


def _expand_splits(compact: pl.DataFrame) -> pl.DataFrame:
    folds = sorted(compact["fold_id"].unique().to_list())
    return (
        compact.rename({"fold_id": "val_fold"})
        .join(pl.DataFrame({"fold_id": folds}, schema={"fold_id": pl.Int64}), how="cross")
        .with_columns(
            pl.when(pl.col("fold_id") == pl.col("val_fold"))
            .then(pl.lit("val"))
            .otherwise(pl.lit("train"))
            .alias("split")
        )
        .select("sample_id", "fold_id", "split")
        .sort(["sample_id", "fold_id"])
    )
