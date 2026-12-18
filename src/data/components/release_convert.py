"""Convert the per-sample Zarr stores into the released RUMI layout.

Each store is read once and every requested crop size is written from that read
(``patches/<size>/<sample_id>/<array>.rumi``). Per-sample results go to a work
directory, so the conversion resumes after an interruption and runs as a SLURM
array (``shard_sample_ids``). ``finalize`` merges the per-sample records into the
root tables and ``verify_sample`` decodes every written file and compares it bit
for bit with the Zarr crop.

Needs the optional ``zarr`` dependency group; the loader never imports this module.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import rumi

from src.data.components.layout import (
    DEFAULT_PATCH_SIZES,
    PATCH_GEOMETRY_FILENAME,
    PATCH_GEOMETRY_SCHEMA,
    RELEASE_ARRAYS,
    RUMI_HEADERS_FILENAME,
    SOURCE_PATCH_SIZE,
    SPLITS_FILENAME,
    TIMELINE_FILENAME,
    TIMELINE_SCHEMA,
    compact_splits,
    crop_transform,
    crop_window,
    patch_dir,
    validate_patch_size,
)
from src.data.components.rumi_store import (
    DEFAULT_RUMI_RECIPE,
    DEFAULT_RUMI_TILE_SIZE,
    RUMI_HEADERS_SCHEMA,
    write_rumi_cube,
)
from src.data.components.sensors import SensorType, SensorWithGSD

try:
    import zarr
except ImportError as error:  # pragma: no cover - exercised only without the zarr group
    raise ImportError(
        "The RUMI converter reads Zarr stores: `uv sync --group zarr` first."
    ) from error

BAND_NAMES: dict[SensorWithGSD, list[str]] = {
    SensorWithGSD.S1: [
        "VV, Sentinel-1 GRD vertical-vertical backscatter",
        "VH, Sentinel-1 GRD vertical-horizontal backscatter",
    ],
    SensorWithGSD.S2_10M: [
        "B02, Blue, 490nm",
        "B03, Green, 560nm",
        "B04, Red, 665nm",
        "B08, NIR, 842nm",
    ],
    SensorWithGSD.S2_20M: [
        "B05, Red Edge 1, 705nm",
        "B06, Red Edge 2, 740nm",
        "B07, Red Edge 3, 783nm",
        "B8A, Narrow NIR, 865nm",
        "B11, SWIR 1, 1610nm",
        "B12, SWIR 2, 2190nm",
    ],
    SensorWithGSD.S2_60M: [
        "B01, Coastal aerosol, 443nm",
        "B09, Water vapour, 945nm",
    ],
    SensorWithGSD.S2_SCL: ["SCL, Sen2Cor scene classification"],
}

# Zarr array holding each sensor's per-frame attributes.
_TIMELINE_SOURCE = {SensorType.S1: "s1", SensorType.S2: "s2_scl"}
# Store attribute -> timeline column, per sensor.
_ATTRIBUTE_COLUMNS: dict[SensorType, dict[str, str]] = {
    SensorType.S1: {
        "platforms": "platform",
        "orbits": "orbit",
        "directions": "direction",
        "incidence_angles": "incidence_angle",
    },
    SensorType.S2: {
        "platforms": "platform",
        "cloud_fracs": "cloud_frac",
        "centre_cloud_frac": "centre_cloud_frac",
        "is_clear": "is_clear",
        "has_spectral": "has_spectral",
        "processing_baselines": "processing_baseline",
        "boa_offset_applied": "boa_offset_applied",
        "sun_azimuths": "sun_azimuth",
        "sun_elevations": "sun_elevation",
    },
}
_SPECTRAL_ARRAYS = (SensorWithGSD.S2_10M, SensorWithGSD.S2_20M, SensorWithGSD.S2_60M)
DONE_FILENAME = "done.json"


@dataclass(frozen=True)
class ConvertConfig:
    """Paths and encoding parameters of one conversion run."""

    source_root: Path
    output_root: Path
    work_dir: Path
    sizes: tuple[int, ...] = DEFAULT_PATCH_SIZES
    tile_size: int = DEFAULT_RUMI_TILE_SIZE
    recipe: str = DEFAULT_RUMI_RECIPE
    num_threads: int = 8

    def __post_init__(self) -> None:
        sizes = tuple(dict.fromkeys(validate_patch_size(int(size)) for size in self.sizes))
        if not sizes:
            raise ValueError("Give at least one patch size.")
        object.__setattr__(self, "sizes", sizes)
        if self.output_root.resolve() == self.source_root.resolve():
            raise ValueError("Source and output roots must differ.")


@dataclass
class SampleTimeline:
    """Chronological timeline of one sample, with the source index of each frame."""

    rows: pl.DataFrame
    source_index: dict[SensorType, list[int]] = field(default_factory=dict)


def default_work_dir(output_root: Path) -> Path:
    """Return the work directory beside (not inside) the output root."""
    return output_root.parent / f"{output_root.name}.convert_state"


def shard_sample_ids(sample_ids: Sequence[int], shard: int, num_shards: int) -> list[int]:
    """Return the ``shard``-th of ``num_shards`` interleaved slices of the sorted IDs."""
    if num_shards <= 0 or not 0 <= shard < num_shards:
        raise ValueError(f"Invalid shard {shard} of {num_shards}.")
    return sorted(int(sample_id) for sample_id in sample_ids)[shard::num_shards]


def check_input_ids(
    source_root: Path,
    expected_ids: Iterable[int],
    *,
    only: Sequence[int] | None = None,
) -> list[int]:
    """Assert that the source tables and stores carry exactly ``expected_ids``.

    ``samples.parquet`` and ``splits.parquet`` of the source must list the expected
    IDs. Without ``only`` the Zarr stores must match them too; with ``only`` (a
    trial on a few samples) each requested store must exist.

    Returns:
        Sorted IDs to convert.
    """
    expected = {int(sample_id) for sample_id in expected_ids}
    for name in ("samples.parquet", SPLITS_FILENAME):
        found = set(pl.read_parquet(source_root / name, columns=["sample_id"])["sample_id"])
        if found != expected:
            raise ValueError(
                f"{source_root / name} has {len(found)} sample IDs that differ from the "
                f"{len(expected)} expected IDs: {_diff(found, expected)}."
            )
    patches_root = source_root / "patches"
    if only is None:
        stores = {int(path.name[: -len(".zarr")]) for path in patches_root.glob("*.zarr")}
        if stores != expected:
            raise ValueError(
                f"{patches_root} holds {len(stores)} stores that differ from the "
                f"{len(expected)} expected IDs: {_diff(stores, expected)}."
            )
        return sorted(expected)
    selected = sorted({int(sample_id) for sample_id in only})
    unknown = set(selected) - expected
    if unknown:
        raise ValueError(f"Requested IDs are not DISFOR samples: {sorted(unknown)}.")
    absent = [sid for sid in selected if not (patches_root / f"{sid}.zarr").is_dir()]
    if absent:
        raise FileNotFoundError(f"No Zarr store for samples {absent} under {patches_root}.")
    return selected


def _diff(found: set[int], expected: set[int]) -> str:
    extra = sorted(found - expected)[:10]
    missing = sorted(expected - found)[:10]
    return f"unexpected {extra}, missing {missing}"


def read_sample_timeline(group: zarr.Group, sample_id: int) -> SampleTimeline:
    """Build the chronological timeline of one store from its array attributes.

    ``t`` is the position in calendar order (date, then acquisition time); the
    store's own time axis is in download order. ``has_spectral`` is filled in by
    ``convert_sample`` once the spectral arrays are read.
    """
    frames: list[pl.DataFrame] = []
    source_index: dict[SensorType, list[int]] = {}
    for sensor, source_name in _TIMELINE_SOURCE.items():
        array = group[source_name]
        attrs = dict(array.attrs)
        length = int(array.shape[0])
        raw_dates = _attribute(attrs, "dates", length, sample_id, source_name, required=True)
        dates = [date.fromisoformat(str(value)) for value in raw_dates]
        raw_times = _attribute(attrs, "datetimes", length, sample_id, source_name)
        times = [_parse_datetime(value) for value in raw_times]
        order = sorted(
            range(length),
            key=lambda k: (dates[k], times[k] or datetime.max.replace(tzinfo=UTC), k),
        )
        if sensor is SensorType.S2 and len(set(dates)) != length:
            raise ValueError(f"Sample {sample_id} has duplicate S2 dates.")
        columns: dict[str, list[Any]] = {
            "sample_id": [sample_id] * length,
            "sensor": [str(sensor)] * length,
            "t": list(range(length)),
            "date": [dates[k] for k in order],
            "datetime": [times[k] for k in order],
        }
        for attribute, column in _ATTRIBUTE_COLUMNS[sensor].items():
            values = _attribute(attrs, attribute, length, sample_id, source_name)
            columns[column] = [values[k] for k in order]
        frame = pl.DataFrame(
            columns, schema={name: TIMELINE_SCHEMA[name] for name in columns}, strict=False
        )
        missing = [name for name in TIMELINE_SCHEMA if name not in frame.columns]
        frame = frame.with_columns(
            pl.lit(None, dtype=TIMELINE_SCHEMA[name]).alias(name) for name in missing
        ).select(list(TIMELINE_SCHEMA))
        frames.append(frame)
        source_index[sensor] = order
    return SampleTimeline(rows=pl.concat(frames), source_index=source_index)


def _attribute(
    attrs: Mapping[str, Any],
    name: str,
    length: int,
    sample_id: int,
    source_name: str,
    *,
    required: bool = False,
) -> list[Any]:
    if name not in attrs:
        if required:
            raise ValueError(f"Sample {sample_id} array {source_name!r} has no {name!r}.")
        return [None] * length
    values = attrs[name]
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"Sample {sample_id} array {source_name!r} has an invalid {name!r}.")
    if len(values) != length:
        raise ValueError(
            f"Sample {sample_id} array {source_name!r} has {len(values)} {name} "
            f"for {length} frames."
        )
    return list(values)


def _parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _read_chronological(array: zarr.Array, order: list[int]) -> np.ndarray:
    """Read every frame of ``array`` in ``order`` as ``(T, B, H, W)``."""
    if not order:
        shape = (0, *array.shape[1:])
        cube = np.empty(shape, dtype=array.dtype)
    else:
        selection = (np.asarray(order, dtype=np.int64),) + (slice(None),) * (len(array.shape) - 1)
        cube = np.asarray(array.get_orthogonal_selection(selection))
    if cube.ndim == 3:
        cube = cube[:, None]
    return cube


def crop_cube(cube: np.ndarray, size: int, array_name: SensorWithGSD) -> np.ndarray:
    """Return the size-``size`` spatial crop of a ``(T, B, H, W)`` cube (a view)."""
    offset, length = crop_window(size, array_name)
    expected = SOURCE_PATCH_SIZE // (SOURCE_PATCH_SIZE // cube.shape[-1])
    if cube.shape[-2:] != (expected, expected):
        raise ValueError(f"{array_name} has spatial shape {cube.shape[-2:]}, not square.")
    return cube[..., offset : offset + length, offset : offset + length]


def _sample_dir(work_dir: Path, sample_id: int) -> Path:
    return work_dir / "samples" / str(sample_id)


def done_sizes(work_dir: Path, sample_id: int) -> set[int]:
    """Return the sizes already converted for ``sample_id``."""
    marker = _sample_dir(work_dir, sample_id) / DONE_FILENAME
    if not marker.is_file():
        return set()
    return {int(size) for size in json.loads(marker.read_text())["sizes"]}


def _atomic_write_parquet(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.write_parquet(temporary)
    os.replace(temporary, path)


def _atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def convert_sample(
    config: ConvertConfig,
    sample_id: int,
    *,
    pool: ThreadPoolExecutor | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Convert one store to every configured size and record it in the work directory.

    Returns:
        The per-sample record written to ``done.json``.
    """
    sizes = (
        list(config.sizes)
        if overwrite
        else [size for size in config.sizes if size not in done_sizes(config.work_dir, sample_id)]
    )
    sample_dir = _sample_dir(config.work_dir, sample_id)
    if not sizes:
        return json.loads((sample_dir / DONE_FILENAME).read_text())

    group = zarr.open_group(config.source_root / "patches" / f"{sample_id}.zarr", mode="r")
    attrs = dict(group.attrs)
    if "sample_id" in attrs and int(attrs["sample_id"]) != sample_id:
        raise ValueError(f"Store {sample_id}.zarr declares sample_id {attrs['sample_id']}.")
    transform = attrs.get("patch_transform")
    if attrs.get("crs") is None or transform is None or len(transform) != 6:
        raise ValueError(f"Store {sample_id}.zarr lacks crs or patch_transform.")

    timeline = read_sample_timeline(group, sample_id)
    header_rows: dict[int, list[dict[str, Any]]] = {size: [] for size in sizes}
    spectral_present: np.ndarray | None = None
    for sensor, array_names in RELEASE_ARRAYS.items():
        order = timeline.source_index[sensor]
        dates = timeline.rows.filter(pl.col("sensor") == str(sensor)).sort("t")["date"].to_list()
        for array_name in array_names:
            cube = _read_chronological(group[str(array_name)], order)
            if cube.shape[0] != len(order):
                raise ValueError(
                    f"Sample {sample_id} {array_name} has {cube.shape[0]} frames, "
                    f"its timeline {len(order)}."
                )
            if array_name in _SPECTRAL_ARRAYS:
                present = cube.reshape(cube.shape[0], -1).any(axis=1)
                if array_name is SensorWithGSD.S2_60M:
                    spectral_present = present
            for size in sizes:
                header_rows[size].append(
                    _write_array(
                        config,
                        sample_id=sample_id,
                        size=size,
                        array_name=array_name,
                        cube=crop_cube(cube, size, array_name),
                        dates=dates,
                        crs=str(attrs["crs"]),
                        transform=transform,
                        pool=pool,
                    )
                )
            del cube

    assert spectral_present is not None
    timeline_rows, spectral_counts = _apply_spectral_presence(
        timeline.rows, spectral_present, sample_id
    )
    geometry = pl.DataFrame(
        {
            "sample_id": [sample_id],
            "crs": [str(attrs["crs"])],
            "transform": [[float(value) for value in transform]],
            "mgrs_tile": [attrs.get("tile")],
        },
        schema=PATCH_GEOMETRY_SCHEMA,
    )
    _atomic_write_parquet(timeline_rows, sample_dir / TIMELINE_FILENAME)
    _atomic_write_parquet(geometry, sample_dir / PATCH_GEOMETRY_FILENAME)
    for size, rows in header_rows.items():
        _atomic_write_parquet(
            pl.DataFrame(rows, schema=RUMI_HEADERS_SCHEMA), sample_dir / f"headers_{size}.parquet"
        )
    record = {
        "sample_id": sample_id,
        "sizes": sorted(
            set(sizes) | (set() if overwrite else done_sizes(config.work_dir, sample_id))
        ),
        "frames": {str(sensor): len(timeline.source_index[sensor]) for sensor in RELEASE_ARRAYS},
        **spectral_counts,
    }
    _atomic_write_text(json.dumps(record, indent=2) + "\n", sample_dir / DONE_FILENAME)
    return record


def _apply_spectral_presence(
    rows: pl.DataFrame, present: np.ndarray, sample_id: int
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Set S2 ``has_spectral`` to the store flag AND non-zero stored bands.

    A frame flagged as spectral whose bands are all zero (source no-data) becomes
    ``False``, which matches the frame selection the models were trained with.
    """
    s2 = rows.filter(pl.col("sensor") == str(SensorType.S2)).sort("t")
    flag = s2["has_spectral"]
    flagged = flag.fill_null(True).to_numpy().astype(bool)
    unflagged_data = int((~flagged & present).sum())
    if unflagged_data:
        raise ValueError(
            f"Sample {sample_id} has {unflagged_data} S2 frames with band data but "
            "has_spectral=False."
        )
    s2 = s2.with_columns(pl.Series("has_spectral", flagged & present, dtype=pl.Boolean))
    counts = {
        "spectral_frames": int((flagged & present).sum()),
        "spectral_flag_but_empty": int((flagged & ~present).sum()),
    }
    return pl.concat([rows.filter(pl.col("sensor") != str(SensorType.S2)), s2]), counts


def _write_array(
    config: ConvertConfig,
    *,
    sample_id: int,
    size: int,
    array_name: SensorWithGSD,
    cube: np.ndarray,
    dates: list[date],
    crs: str,
    transform: Sequence[float],
    pool: ThreadPoolExecutor | None,
) -> dict[str, Any]:
    rel_path = f"{sample_id}/{array_name}.rumi"
    row: dict[str, Any] = {
        "sample_id": sample_id,
        "array_name": str(array_name),
        "rel_path": "",
        "header": b"",
        "shape_t": int(cube.shape[0]),
        "shape_b": int(cube.shape[1]),
        "shape_h": int(cube.shape[2]),
        "shape_w": int(cube.shape[3]),
    }
    if cube.shape[0] == 0:
        return row
    path = patch_dir(config.output_root, size) / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    header = write_rumi_cube(
        temporary,
        cube=cube,
        bands=BAND_NAMES[array_name],
        dates=dates,
        crs=crs,
        transform=crop_transform(transform, size, array_name),
        tile_size=config.tile_size,
        recipe=config.recipe,
        pool=pool,
    )
    os.replace(temporary, path)
    row["rel_path"] = rel_path
    row["header"] = header
    return row


def convert(
    config: ConvertConfig,
    sample_ids: Sequence[int],
    *,
    overwrite: bool = False,
    progress: Callable[[int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Convert ``sample_ids``, skipping samples already done for every size."""
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=config.num_threads) as pool:
        for sample_id in sample_ids:
            record = convert_sample(
                config,
                int(sample_id),
                pool=pool,
                overwrite=overwrite,
            )
            records.append(record)
            if progress is not None:
                progress(int(sample_id), record)
    return records


def finalize(config: ConvertConfig, sample_ids: Sequence[int]) -> dict[str, Any]:
    """Merge the per-sample records into the root tables of the output.

    Writes ``timeline.parquet``, ``patch_geometry.parquet``, ``splits.parquet`` and
    ``patches/<size>/rumi_headers.parquet``. Fails unless every sample is done for
    every size.
    """
    ids = sorted(int(sample_id) for sample_id in sample_ids)
    incomplete = [sid for sid in ids if not set(config.sizes) <= done_sizes(config.work_dir, sid)]
    if incomplete:
        raise RuntimeError(
            f"{len(incomplete)} samples are not converted for sizes {config.sizes}: "
            f"{incomplete[:10]}."
        )
    sample_dirs = [_sample_dir(config.work_dir, sid) for sid in ids]
    timeline = pl.concat([pl.read_parquet(path / TIMELINE_FILENAME) for path in sample_dirs]).sort(
        ["sample_id", "sensor", "t"]
    )
    geometry = pl.concat(
        [pl.read_parquet(path / PATCH_GEOMETRY_FILENAME) for path in sample_dirs]
    ).sort("sample_id")
    splits = compact_splits(pl.read_parquet(config.source_root / SPLITS_FILENAME)).filter(
        pl.col("sample_id").is_in(ids)
    )
    if splits.height != len(ids):
        raise ValueError("The split table does not cover every converted sample.")

    config.output_root.mkdir(parents=True, exist_ok=True)
    _atomic_write_parquet(timeline, config.output_root / TIMELINE_FILENAME)
    _atomic_write_parquet(geometry, config.output_root / PATCH_GEOMETRY_FILENAME)
    _atomic_write_parquet(splits, config.output_root / SPLITS_FILENAME)
    report: dict[str, Any] = {
        "samples": len(ids),
        "timeline_rows": timeline.height,
        "frames": dict(timeline.group_by("sensor").len().sort("sensor").iter_rows()),
        "spectral_flag_but_empty": 0,
        "sizes": {},
    }
    for sid_dir in sample_dirs:
        record = json.loads((sid_dir / DONE_FILENAME).read_text())
        report["spectral_flag_but_empty"] += int(record.get("spectral_flag_but_empty", 0))
    for size in config.sizes:
        headers = pl.concat(
            [pl.read_parquet(path / f"headers_{size}.parquet") for path in sample_dirs]
        ).sort(["sample_id", "array_name"])
        directory = patch_dir(config.output_root, size)
        _atomic_write_parquet(headers, directory / RUMI_HEADERS_FILENAME)
        report["sizes"][str(size)] = {
            "files": int((headers["rel_path"] != "").sum()),
            "bytes": sum((directory / rel).stat().st_size for rel in headers["rel_path"] if rel),
        }
    _atomic_write_text(
        json.dumps(report, indent=2) + "\n", config.work_dir / "finalize_report.json"
    )
    return report


def verify_sample(config: ConvertConfig, sample_id: int) -> list[str]:
    """Decode every written file of ``sample_id`` and compare it with the Zarr store.

    Each ``t`` of ``timeline.parquet`` is matched back to its store slot through
    the acquisition key (S1: acquisition time, S2: date), independently of the
    ordering used by the converter. Checks pixel values (bit-exact), dtype, shape,
    dates, band names, CRS and transform of every array and size.

    Returns:
        Human-readable mismatches; empty when the sample is identical.
    """
    errors: list[str] = []
    group = zarr.open_group(config.source_root / "patches" / f"{sample_id}.zarr", mode="r")
    attrs = dict(group.attrs)
    timeline = pl.read_parquet(config.output_root / TIMELINE_FILENAME).filter(
        pl.col("sample_id") == sample_id
    )
    geometry = pl.read_parquet(config.output_root / PATCH_GEOMETRY_FILENAME).filter(
        pl.col("sample_id") == sample_id
    )
    if geometry.height != 1:
        return [f"{sample_id}: {geometry.height} geometry rows"]
    if geometry["crs"][0] != attrs["crs"] or list(geometry["transform"][0]) != [
        float(v) for v in attrs["patch_transform"]
    ]:
        errors.append(f"{sample_id}: geometry differs from the store attributes")
    epsg = int(str(attrs["crs"]).split(":")[-1])

    for sensor, array_names in RELEASE_ARRAYS.items():
        rows = timeline.filter(pl.col("sensor") == str(sensor)).sort("t")
        source_attrs = dict(group[_TIMELINE_SOURCE[sensor]].attrs)
        try:
            order = _source_order(rows, source_attrs, sensor)
        except ValueError as error:
            errors.append(f"{sample_id} {sensor}: {error}")
            continue
        if rows["t"].to_list() != list(range(rows.height)):
            errors.append(f"{sample_id} {sensor}: t is not 0..T-1")
        dates = rows["date"].to_list()
        for array_name in array_names:
            source = _read_chronological(group[str(array_name)], order)
            for size in config.sizes:
                errors.extend(
                    _verify_array(
                        config,
                        sample_id=sample_id,
                        size=size,
                        array_name=array_name,
                        expected=crop_cube(source, size, array_name),
                        dates=dates,
                        epsg=epsg,
                        transform=crop_transform(attrs["patch_transform"], size, array_name),
                    )
                )
    return errors


def _source_order(rows: pl.DataFrame, attrs: Mapping[str, Any], sensor: SensorType) -> list[int]:
    if sensor is SensorType.S1:
        keys = [_parse_datetime(value) for value in attrs["datetimes"]]
        wanted = rows["datetime"].to_list()
    else:
        keys = [date.fromisoformat(value) for value in attrs["dates"]]
        wanted = rows["date"].to_list()
    lookup = {key: k for k, key in enumerate(keys)}
    if len(lookup) != len(keys):
        raise ValueError("acquisition keys are not unique in the store")
    if len(wanted) != len(keys):
        raise ValueError(f"timeline has {len(wanted)} frames, the store {len(keys)}")
    try:
        return [lookup[key] for key in wanted]
    except KeyError as error:
        raise ValueError(f"timeline frame {error} is not in the store") from error


def _verify_array(
    config: ConvertConfig,
    *,
    sample_id: int,
    size: int,
    array_name: SensorWithGSD,
    expected: np.ndarray,
    dates: list[date],
    epsg: int,
    transform: tuple[float, ...],
) -> list[str]:
    label = f"{sample_id} size {size} {array_name}"
    headers = pl.read_parquet(patch_dir(config.output_root, size) / RUMI_HEADERS_FILENAME).filter(
        (pl.col("sample_id") == sample_id) & (pl.col("array_name") == str(array_name))
    )
    if headers.height != 1:
        return [f"{label}: {headers.height} header rows"]
    row = headers.row(0, named=True)
    shape = (row["shape_t"], row["shape_b"], row["shape_h"], row["shape_w"])
    if shape != expected.shape:
        return [f"{label}: header shape {shape} != {expected.shape}"]
    if expected.shape[0] == 0:
        return [] if not row["rel_path"] else [f"{label}: empty array has a file"]
    path = patch_dir(config.output_root, size) / row["rel_path"]
    errors: list[str] = []
    try:
        metadata = rumi.info(source=str(path), header=row["header"])
    except Exception as error:  # rumi raises its own error types
        return [f"{label}: header does not match the file ({error})"]
    if list(metadata.time) != dates:
        errors.append(f"{label}: dates differ")
    if list(metadata.bands) != BAND_NAMES[array_name]:
        errors.append(f"{label}: band names differ")
    if int(metadata.crs) != epsg:
        errors.append(f"{label}: CRS {metadata.crs} != {epsg}")
    if tuple(metadata.transform) != transform:
        errors.append(f"{label}: transform {metadata.transform} != {transform}")
    decoded = rumi.read(str(path), row["header"])
    if decoded.dtype != expected.dtype or decoded.shape != expected.shape:
        errors.append(
            f"{label}: decoded {decoded.dtype}{decoded.shape} != {expected.dtype}{expected.shape}"
        )
    elif not np.array_equal(decoded, expected):
        errors.append(f"{label}: {int((decoded != expected).sum())} pixel values differ")
    return errors


def remove_work_dir(work_dir: Path) -> None:
    """Delete the per-sample records once the output is finalized and verified."""
    shutil.rmtree(work_dir)
