"""Frame index of dataset roots older than the release layout (``zarr_frames.parquet``).

Those roots index frames by ``zarr_id``, the slot on a Zarr store's time axis (or,
for older RUMI conversions, on the RUMI time axis). Reading the index needs no Zarr.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.data.components.layout import FRAME_COLUMNS, FRAME_SCHEMA

__all__ = [
    "LEGACY_FRAMES_FILENAME",
    "LEGACY_INDEX_COLUMN",
    "legacy_frames_to_index",
    "load_legacy_frame_index",
    "load_legacy_observations",
]

LEGACY_FRAMES_FILENAME = "zarr_frames.parquet"
LEGACY_INDEX_COLUMN = "zarr_id"


def legacy_frames_to_index(frames: pl.DataFrame) -> pl.DataFrame:
    """Rename the legacy ``zarr_id`` column to ``t`` and add missing metadata."""
    if LEGACY_INDEX_COLUMN in frames.columns:
        frames = frames.rename({LEGACY_INDEX_COLUMN: "t"})
    missing_core = {"sample_id", "sensor", "date", "t"} - set(frames.columns)
    if missing_core:
        raise ValueError(f"Frame index is missing required columns: {sorted(missing_core)}.")
    additions: list[pl.Expr] = []
    if "orbit" not in frames.columns:
        additions.append(pl.lit(None, dtype=pl.Int64).alias("orbit"))
    if "direction" not in frames.columns:
        additions.append(pl.lit(None, dtype=pl.String).alias("direction"))
    if additions:
        frames = frames.with_columns(additions)
    return frames.select(list(FRAME_COLUMNS)).cast(FRAME_SCHEMA)


def load_legacy_frame_index(
    data_root: str | Path,
    *,
    legacy_cloud_filter: bool = False,
) -> pl.DataFrame:
    """Read ``zarr_frames.parquet`` of an older dataset root as a frame index."""
    root = Path(data_root)
    path = root / LEGACY_FRAMES_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{root} has neither timeline.parquet nor the legacy {LEGACY_FRAMES_FILENAME}."
        )
    frames = legacy_frames_to_index(pl.read_parquet(path))
    if not legacy_cloud_filter:
        return frames
    quality = (
        pl.scan_parquet(root / "frames.parquet")
        .filter(pl.col("sensor") == "s2_10m")
        .select(
            pl.col("sample_id").cast(pl.Int64),
            "date",
            ((pl.col("cloud_frac") < 50) | pl.col("is_clear")).alias("__keep_s2"),
        )
        .collect()
    )
    joined = frames.join(
        quality, on=["sample_id", "date"], how="left", validate="m:1", maintain_order="left"
    )
    if joined.filter(pl.col("sensor") == "s2")["__keep_s2"].null_count():
        raise ValueError("Legacy cloud filtering requires quality metadata for every S2 frame.")
    return joined.filter((pl.col("sensor") != "s2") | pl.col("__keep_s2")).drop("__keep_s2")


def load_legacy_observations(data_root: str | Path) -> pl.DataFrame:
    """Read ``sample_id, sensor, date`` from ``zarr_frames.parquet`` (no index needed)."""
    path = Path(data_root) / LEGACY_FRAMES_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{data_root} has neither timeline.parquet nor the legacy {LEGACY_FRAMES_FILENAME}."
        )
    return pl.read_parquet(path, columns=["sample_id", "sensor", "date"])
