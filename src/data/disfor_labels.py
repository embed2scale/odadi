"""Fetch the DISFOR annotations at a pinned revision and convert them for the loader.

The ODADi dataset does not redistribute the DISFOR labels or sample metadata. This
module downloads ``labels.parquet``, ``samples.parquet`` and ``classes.json`` from
the DISFOR Hugging Face repository at a fixed commit, checks their SHA-256, and
writes the converted tables into a dataset root.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import warnings
from collections.abc import Mapping
from pathlib import Path

import polars as pl

from src.data.components.layout import CLASSES_FILENAME, LABELS_FILENAME, SAMPLES_FILENAME

DISFOR_REPO_ID = "JR-DIGITAL/DISFOR"
# Tag 0.2.1 of the DISFOR dataset repository.
DISFOR_REVISION = "61993f10cc89a0052de29576b4fe0edc33fd52cc"
DISFOR_SHA256: dict[str, str] = {
    "labels.parquet": "cf742dc08ca91d412a0d5ec7726618042ad43cc87d1d75daa6fb57e972a1130f",
    "samples.parquet": "fea12863181d6003df2377e39f21ce2b4b94ae8ca509a385460c340610db5a9f",
    "classes.json": "8c0ee798c8e2ba2fc85e98584f35647fd720f7845b2e684ad5ae14d54fc3150e",
}

# Whether a label period is a dated event (a disturbance with a start date) or a
# state (healthy, regrowth, slow decline). Taken from the labels the benchmark was
# scored on; it is a modelling choice, not a DISFOR field.
LABEL_IS_EVENT: dict[int, bool] = {
    110: False,
    120: False,
    121: False,
    122: False,
    123: False,
    200: True,
    211: True,
    212: True,
    213: True,
    220: True,
    221: True,
    222: True,
    230: False,
    231: False,
    232: False,
    241: False,
    242: True,
    243: True,
    245: True,
}

LABELS_SCHEMA: dict[str, pl.DataType] = {
    "sample_id": pl.UInt16,
    "period_idx": pl.UInt8,
    "label": pl.UInt16,
    "start": pl.Date,
    "end_evidence": pl.Date,
    "end_validity": pl.Date,
    "is_event": pl.Boolean,
    "has_overlap_with_next": pl.Boolean,
    "overlap_days": pl.Int32,
}

SAMPLES_SCHEMA: dict[str, pl.DataType] = {
    "sample_id": pl.UInt16,
    "original_sample_id": pl.Int64,
    "lon": pl.Float64,
    "lat": pl.Float64,
    "geometry": pl.Binary,
    "mgrs_tile": pl.String,
    "dataset": pl.UInt8,
    "source": pl.String,
    "source_description": pl.String,
    "interpreter": pl.String,
    "cluster_id": pl.String,
    "cluster_description": pl.String,
    "comment": pl.String,
    "confidence": pl.String,
    "window_start": pl.Date,
    "window_end": pl.Date,
}


def sha256_file(path: str | Path) -> str:
    """Return the hex SHA-256 of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_sha256(paths: Mapping[str, Path]) -> None:
    """Raise unless every file matches its pinned SHA-256."""
    for name, path in paths.items():
        digest = sha256_file(path)
        if digest != DISFOR_SHA256[name]:
            raise ValueError(
                f"{path} has SHA-256 {digest}, expected {DISFOR_SHA256[name]} for "
                f"{DISFOR_REPO_ID}@{DISFOR_REVISION}."
            )


def fetch_disfor_files(
    *,
    source_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
) -> dict[str, Path]:
    """Return local paths of the three pinned DISFOR files, checked by SHA-256.

    Args:
        source_dir: Directory already holding the three files (offline use).
        cache_dir: Hugging Face cache directory for the download.
        token: Optional Hugging Face token.
    """
    if source_dir is not None:
        paths = {name: Path(source_dir) / name for name in DISFOR_SHA256}
    else:
        from huggingface_hub import hf_hub_download

        paths = {
            name: Path(
                hf_hub_download(
                    repo_id=DISFOR_REPO_ID,
                    repo_type="dataset",
                    filename=name,
                    revision=DISFOR_REVISION,
                    cache_dir=cache_dir,
                    token=token,
                )
            )
            for name in DISFOR_SHA256
        }
    check_sha256(paths)
    return paths


def read_disfor_parquet(path: str | Path) -> pl.DataFrame:
    """Read a DISFOR parquet, keeping the GeoArrow geometry as plain WKB bytes."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Extension type 'geoarrow.wkb'")
        return pl.read_parquet(path)


def convert_labels(raw: pl.DataFrame) -> pl.DataFrame:
    """Convert DISFOR label periods into the flat 9-column schema used by the loader.

    - ``period_idx``: rank of the period within its sample, by start date.
    - ``end_evidence``: last date with visual evidence (DISFOR ``end``).
    - ``end_validity``: start of the next period (DISFOR ``start_next_label``).
    - ``is_event``: from ``LABEL_IS_EVENT``.
    - ``overlap_days``: days by which the evidence outlasts the next period's start.
    """
    for column in ("sample_id", "label", "start", "end"):
        if raw[column].null_count():
            raise ValueError(f"DISFOR labels have null {column!r} values.")
    if raw.select("sample_id", "start").unique().height != raw.height:
        raise ValueError("Two DISFOR labels share a sample and start; order is ambiguous.")
    unknown = set(raw["label"].unique().to_list()) - set(LABEL_IS_EVENT)
    if unknown:
        raise ValueError(f"DISFOR labels use codes without an event flag: {sorted(unknown)}.")
    ordered = raw.sort(["sample_id", "start"])
    expected_next = ordered.select(pl.col("start").shift(-1).over("sample_id"))
    if not ordered["start_next_label"].eq_missing(expected_next.to_series()).all():
        raise ValueError("DISFOR start_next_label disagrees with the chronological order.")
    if ordered.filter(pl.col("end") < pl.col("start")).height:
        raise ValueError("A DISFOR label ends before it starts.")

    flags = pl.DataFrame(
        {"label": list(LABEL_IS_EVENT), "is_event": list(LABEL_IS_EVENT.values())},
        schema={"label": raw.schema["label"], "is_event": pl.Boolean},
    )
    return (
        ordered.select(
            "sample_id",
            "label",
            pl.col("start").dt.date(),
            pl.col("end").dt.date().alias("end_evidence"),
            pl.col("start_next_label").dt.date().alias("end_validity"),
        )
        .with_columns(pl.int_range(pl.len()).over("sample_id").alias("period_idx"))
        .join(flags, on="label", how="left", validate="m:1")
        .with_columns(
            (pl.col("end_evidence") - pl.col("end_validity"))
            .dt.total_days()
            .clip(lower_bound=0)
            .fill_null(0)
            .alias("overlap_days")
        )
        .with_columns((pl.col("overlap_days") > 0).alias("has_overlap_with_next"))
        .select(list(LABELS_SCHEMA))
        .cast(LABELS_SCHEMA, strict=True)
        .sort(["sample_id", "period_idx"])
    )


def _wkb_point(value: bytes) -> tuple[float, float]:
    """Return ``(lon, lat)`` of a 2-D WKB point."""
    byte_order = "<" if value[0] == 1 else ">"
    (geometry_type,) = struct.unpack(f"{byte_order}I", value[1:5])
    if geometry_type != 1 or len(value) != 21:
        raise ValueError("DISFOR sample geometries must be 2-D WKB points.")
    lon, lat = struct.unpack(f"{byte_order}dd", value[5:21])
    return lon, lat


def convert_samples(raw: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """Convert DISFOR samples to the loader schema.

    Adds ``lon``/``lat`` (read from the WKB point), renames ``s2_tile`` to
    ``mgrs_tile``, and adds the annotated window (first label start, last evidence).
    """
    points = [_wkb_point(value) for value in raw["geometry"].to_list()]
    windows = labels.group_by("sample_id").agg(
        pl.col("start").min().alias("window_start"),
        pl.col("end_evidence").max().alias("window_end"),
    )
    return (
        raw.rename({"s2_tile": "mgrs_tile"})
        .with_columns(
            pl.Series("lon", [lon for lon, _ in points], dtype=pl.Float64),
            pl.Series("lat", [lat for _, lat in points], dtype=pl.Float64),
        )
        .join(windows, on="sample_id", how="left", validate="1:1")
        .select(list(SAMPLES_SCHEMA))
        .cast(SAMPLES_SCHEMA, strict=True)
        .sort("sample_id")
    )


def prepare_labels(
    data_root: str | Path,
    *,
    source_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
) -> dict[str, Path]:
    """Write ``labels.parquet``, ``samples.parquet`` and ``classes.json`` into ``data_root``.

    Args:
        data_root: Dataset root.
        source_dir: Directory holding the three DISFOR files, instead of downloading.
        cache_dir: Hugging Face cache directory for the download.
        token: Optional Hugging Face token.

    Returns:
        Paths of the written files.
    """
    root = Path(data_root)
    sources = fetch_disfor_files(source_dir=source_dir, cache_dir=cache_dir, token=token)
    raw_labels = read_disfor_parquet(sources["labels.parquet"])
    raw_samples = read_disfor_parquet(sources["samples.parquet"])
    labels = convert_labels(raw_labels)
    samples = convert_samples(raw_samples, labels)
    if set(labels["sample_id"].to_list()) != set(samples["sample_id"].to_list()):
        raise ValueError("DISFOR labels and samples cover different sample IDs.")

    root.mkdir(parents=True, exist_ok=True)
    outputs = {
        LABELS_FILENAME: root / LABELS_FILENAME,
        SAMPLES_FILENAME: root / SAMPLES_FILENAME,
        CLASSES_FILENAME: root / CLASSES_FILENAME,
    }
    for name, frame in ((LABELS_FILENAME, labels), (SAMPLES_FILENAME, samples)):
        temporary = outputs[name].with_name(f".{name}.{os.getpid()}.tmp")
        frame.write_parquet(temporary)
        os.replace(temporary, outputs[name])
    temporary = outputs[CLASSES_FILENAME].with_name(f".{CLASSES_FILENAME}.{os.getpid()}.tmp")
    shutil.copyfile(sources["classes.json"], temporary)
    os.replace(temporary, outputs[CLASSES_FILENAME])
    return outputs


def disfor_sample_ids(*, source_dir: str | Path | None = None) -> list[int]:
    """Return the 3777 sample IDs of the pinned DISFOR ``samples.parquet``."""
    path = fetch_disfor_files(source_dir=source_dir)["samples.parquet"]
    return sorted(read_disfor_parquet(path)["sample_id"].cast(pl.Int64).to_list())
