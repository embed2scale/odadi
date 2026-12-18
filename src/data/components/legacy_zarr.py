"""Readers for the original per-sample Zarr stores (optional ``zarr`` dependency group).

The released dataset is RUMI-only and never imports this module. It serves the
RUMI converter, older dataset roots that still hold ``patches/<sample_id>.zarr``
stores or Zarr embedding archives, and their ``zarr_frames.parquet`` index.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from datetime import date
from numbers import Integral
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import polars as pl
import torch

from src.data.components.layout import FRAME_SCHEMA
from src.data.components.legacy_frames import (
    LEGACY_FRAMES_FILENAME,
    LEGACY_INDEX_COLUMN,
)
from src.data.components.sensors import DATE_SOURCE, SensorType, SensorWithGSD

try:
    import zarr
    from zarr.storage import ZipStore
except ImportError as error:  # pragma: no cover - exercised only without the zarr group
    raise ImportError(
        "Reading Zarr patch stores needs the optional zarr dependency: "
        "`uv sync --group zarr` or `pip install 'zarr>=3'`."
    ) from error


def is_zarr_group(value: Any) -> bool:
    """Return ``True`` for an open Zarr group."""
    return isinstance(value, zarr.Group)


def is_zarr_array(value: Any) -> bool:
    """Return ``True`` for a Zarr array."""
    return isinstance(value, zarr.Array)


@contextmanager
def open_zarr_group(store_root: str | Path, sample_id: int) -> Iterator[zarr.Group]:
    """Open ``patches/<sample_id>.zarr.zip`` or ``patches/<sample_id>.zarr`` read-only."""
    patches_root = Path(store_root) / "patches"
    archive_path = patches_root / f"{sample_id}.zarr.zip"
    if archive_path.is_file():
        with ZipStore(archive_path, mode="r") as store:
            yield zarr.open_group(store=store, mode="r")
        return
    yield zarr.open_group(patches_root / f"{sample_id}.zarr", mode="r")


def ensure_legacy_frame_index(
    data_root: str | Path, sample_ids: Sequence[int], *, rebuild: bool = False
) -> Path:
    """Return ``zarr_frames.parquet``, writing it from the stores when absent or stale."""
    output_path = Path(data_root) / LEGACY_FRAMES_FILENAME
    if output_path.exists() and not rebuild:
        existing_columns = set(pl.scan_parquet(output_path).collect_schema().names())
        if {"sample_id", "sensor", "date", LEGACY_INDEX_COLUMN} <= existing_columns:
            return output_path
    return write_legacy_frame_index(data_root, sample_ids)


def write_legacy_frame_index(data_root: str | Path, sample_ids: Sequence[int]) -> Path:
    """Rebuild ``zarr_frames.parquet`` from the Zarr stores of ``data_root``."""
    root = Path(data_root)
    output_path = root / LEGACY_FRAMES_FILENAME
    frames = load_frames_from_zarr(root / "patches", sample_ids).rename({"t": LEGACY_INDEX_COLUMN})
    temporary_path = root / f".{output_path.name}.{uuid4().hex}.tmp"
    try:
        frames.write_parquet(temporary_path)
        temporary_path.replace(output_path)
    except OSError as error:
        raise RuntimeError(f"Failed to generate {output_path}: {error}") from error
    finally:
        with suppress(OSError):
            temporary_path.unlink(missing_ok=True)
    return output_path


def load_frames_from_zarr(
    patches_root: str | Path,
    sample_ids: Sequence[int],
) -> pl.DataFrame:
    """Build physical frame timelines from per-sample Zarr attributes.

    Args:
        patches_root: Directory containing one ``{sample_id}.zarr`` group per sample.
        sample_ids: Sample identifiers whose physical timelines should be indexed.

    Returns:
        Frames sorted chronologically per sample and physical sensor. ``t`` is the
        position in the corresponding Zarr date attribute (the store's time axis is
        not calendar-sorted). When acquisitions share a date, the one with the
        smallest orbit is retained. S2 frames are kept only when their ``s2_60m``
        crop has non-zero data, which excludes cloudy SCL-only observations stored
        as zero-filled spectral placeholders.
    """
    root = Path(patches_root)
    chunks: list[pl.DataFrame] = []
    for sample_id in sample_ids:
        group = zarr.open_group(root / f"{sample_id}.zarr", mode="r")
        rows: list[dict[str, int | str | date | None]] = []
        for sensor, source in DATE_SOURCE.items():
            source_name = str(source)
            if source_name not in group:
                raise ValueError(
                    f"Sample {sample_id} is missing metadata array {source_name!r} "
                    f"for the {sensor!s} timeline."
                )
            array = group[source_name]
            if "dates" not in array.attrs:
                raise ValueError(
                    f"Sample {sample_id} array {source_name!r} is missing its 'dates' attribute."
                )
            raw_dates = array.attrs["dates"]
            if isinstance(raw_dates, (str, bytes)) or not isinstance(raw_dates, Sequence):
                raise ValueError(
                    f"Sample {sample_id} array {source_name!r} has an invalid 'dates' attribute."
                )
            if len(raw_dates) != array.shape[0]:
                raise ValueError(
                    f"Sample {sample_id} array {source_name!r} has {len(raw_dates)} dates "
                    f"but its first dimension is {array.shape[0]}."
                )
            parsed_dates: list[date] = []
            for raw_date in raw_dates:
                try:
                    parsed_dates.append(date.fromisoformat(raw_date))
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Sample {sample_id} array {source_name!r} contains invalid ISO date "
                        f"{raw_date!r}."
                    ) from error
            orbits = _optional_orbits(
                array=array,
                expected_length=len(parsed_dates),
                sample_id=int(sample_id),
                source_name=source_name,
            )
            directions = _optional_directions(
                array=array,
                expected_length=len(parsed_dates),
                sample_id=int(sample_id),
                source_name=source_name,
            )
            selected = _select_time_indices(
                parsed_dates=parsed_dates,
                orbits=orbits,
                sample_id=int(sample_id),
                source_name=source_name,
            )
            if sensor is SensorType.S2:
                selected = _filter_s2_spectral_indices(
                    group=group,
                    selected=selected,
                    timeline_length=array.shape[0],
                    sample_id=int(sample_id),
                )
            for parsed_date, index in selected.items():
                rows.append(
                    {
                        "sample_id": int(sample_id),
                        "sensor": str(sensor),
                        "date": parsed_date,
                        "t": index,
                        "orbit": None if orbits is None else orbits[index],
                        "direction": None if directions is None else directions[index],
                    }
                )
        chunks.append(pl.DataFrame(rows, schema=FRAME_SCHEMA))

    if not chunks:
        return pl.DataFrame(schema=FRAME_SCHEMA)
    return pl.concat(chunks).sort(["sample_id", "sensor", "date"])


def _filter_s2_spectral_indices(
    *,
    group: zarr.Group,
    selected: dict[date, int],
    timeline_length: int,
    sample_id: int,
) -> dict[date, int]:
    if not selected:
        return selected

    spectral_array_name = "s2_60m"
    if spectral_array_name not in group:
        raise ValueError(
            f"Sample {sample_id} is missing spectral array {spectral_array_name!r} "
            "required to filter zero-filled S2 observations."
        )

    spectral_array = group[spectral_array_name]
    if spectral_array.shape[0] != timeline_length:
        raise ValueError(
            f"Sample {sample_id} array {spectral_array_name!r} has first dimension "
            f"{spectral_array.shape[0]} but the S2 timeline has {timeline_length} dates."
        )

    has_spectral_data = np.asarray(spectral_array[:]).reshape(timeline_length, -1).any(axis=1)
    return {
        parsed_date: index
        for parsed_date, index in selected.items()
        if bool(has_spectral_data[index])
    }


def _select_time_indices(
    *,
    parsed_dates: list[date],
    orbits: list[int] | None,
    sample_id: int,
    source_name: str,
) -> dict[date, int]:
    if len(set(parsed_dates)) == len(parsed_dates):
        return {parsed_date: index for index, parsed_date in enumerate(parsed_dates)}

    if orbits is None:
        raise ValueError(
            f"Sample {sample_id} array {source_name!r} has duplicate dates but no "
            "'orbits' attribute."
        )
    selected: dict[date, tuple[int, int]] = {}
    for index, (parsed_date, orbit) in enumerate(zip(parsed_dates, orbits, strict=True)):
        if not isinstance(orbit, Integral) or isinstance(orbit, bool):
            raise ValueError(
                f"Sample {sample_id} array {source_name!r} contains invalid orbit {orbit!r}."
            )
        candidate = (int(orbit), index)
        selected[parsed_date] = min(candidate, selected.get(parsed_date, candidate))
    return {parsed_date: orbit_and_index[1] for parsed_date, orbit_and_index in selected.items()}


def _optional_orbits(
    *,
    array: zarr.Array,
    expected_length: int,
    sample_id: int,
    source_name: str,
) -> list[int] | None:
    values = _optional_sequence_attribute(
        array=array,
        names=("orbits",),
        expected_length=expected_length,
        sample_id=sample_id,
        source_name=source_name,
    )
    if values is None:
        return None

    parsed: list[int] = []
    for orbit in values:
        if not isinstance(orbit, Integral) or isinstance(orbit, bool):
            raise ValueError(
                f"Sample {sample_id} array {source_name!r} contains invalid orbit {orbit!r}."
            )
        parsed.append(int(orbit))
    return parsed


def _optional_directions(
    *,
    array: zarr.Array,
    expected_length: int,
    sample_id: int,
    source_name: str,
) -> list[str] | None:
    values = _optional_sequence_attribute(
        array=array,
        names=("directions", "orbit_directions"),
        expected_length=expected_length,
        sample_id=sample_id,
        source_name=source_name,
    )
    if values is None:
        return None

    parsed: list[str] = []
    for direction in values:
        if not isinstance(direction, str) or not direction:
            raise ValueError(
                f"Sample {sample_id} array {source_name!r} contains invalid direction "
                f"{direction!r}."
            )
        parsed.append(direction)
    return parsed


def _optional_sequence_attribute(
    *,
    array: zarr.Array,
    names: tuple[str, ...],
    expected_length: int,
    sample_id: int,
    source_name: str,
) -> list[object] | None:
    present_names = [name for name in names if name in array.attrs]
    if not present_names:
        return None
    if len(present_names) > 1:
        raise ValueError(
            f"Sample {sample_id} array {source_name!r} defines conflicting metadata "
            f"attributes {present_names}."
        )

    name = present_names[0]
    values = array.attrs[name]
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(
            f"Sample {sample_id} array {source_name!r} has an invalid {name!r} attribute."
        )
    if len(values) != expected_length:
        raise ValueError(
            f"Sample {sample_id} array {source_name!r} has {len(values)} {name} "
            f"but {expected_length} dates."
        )
    return list(values)


def center_crop_slices(
    *,
    array_name: str,
    array_shape: tuple[int, ...],
    image_size: int | None,
) -> tuple[slice, slice]:
    """Return centred spatial slices of ``image_size`` pixels (all pixels if ``None``)."""
    height, width = array_shape[-2:]
    if image_size is None:
        return slice(None), slice(None)

    if image_size > height or image_size > width:
        raise ValueError(
            f"image_size {image_size} exceeds spatial shape {(height, width)!r} "
            f"for sensor array {array_name!r}."
        )
    top = height // 2 - image_size // 2
    left = width // 2 - image_size // 2
    return slice(top, top + image_size), slice(left, left + image_size)


def _slice_length(value: slice, dimension: int) -> int:
    start, stop, step = value.indices(dimension)
    return len(range(start, stop, step))


def load_zarr_array(
    patch_store: zarr.Group,
    *,
    array_name: SensorWithGSD,
    time_indices: list[int],
    image_size: int | None = None,
) -> torch.Tensor:
    """Read selected time steps and a centred crop of one physical Zarr array."""
    name = str(array_name)
    if name not in patch_store:
        raise KeyError(f"Sample patch store is missing required sensor array {name!r}.")
    array = patch_store[name]
    if not isinstance(array, zarr.Array):
        raise TypeError(f"Required sensor {name!r} must be a Zarr array.")
    if len(array.shape) != 4:
        raise ValueError(
            f"Required sensor array {name!r} must have shape (time, channel, height, width)."
        )
    height_slice, width_slice = center_crop_slices(
        array_name=name,
        array_shape=array.shape,
        image_size=image_size,
    )
    if not time_indices:
        return torch.empty(
            (
                0,
                array.shape[1],
                _slice_length(height_slice, array.shape[-2]),
                _slice_length(width_slice, array.shape[-1]),
            ),
            dtype=torch.float32,
        )

    selection = (
        np.asarray(time_indices, dtype=np.int64),
        slice(None),
        height_slice,
        width_slice,
    )
    return torch.as_tensor(array[selection], dtype=torch.float32)


def load_zarr_embedding_array(
    patch_store: zarr.Group,
    *,
    sensor: SensorType,
    time_indices: list[int],
    image_size: int | None,
    view_index: int,
) -> torch.Tensor:
    """Read selected time steps of one ``(view, time, embedding, h, w)`` Zarr array."""
    name = str(sensor)
    try:
        array = patch_store[name]
    except KeyError as error:
        raise KeyError(f"Sample embedding store is missing sensor array {name!r}.") from error
    if not isinstance(array, zarr.Array) or len(array.shape) != 5:
        raise ValueError(
            f"Embedding array {name!r} must have shape (view, time, embedding, height, width)."
        )
    if view_index < 0 or view_index >= array.shape[0]:
        raise IndexError(
            f"Embedding view_index={view_index} is outside [0, {array.shape[0]}) "
            f"for sensor {name!r}."
        )
    height_slice, width_slice = center_crop_slices(
        array_name=name,
        array_shape=array.shape,
        image_size=image_size,
    )
    if not time_indices:
        return torch.empty(
            (
                0,
                array.shape[2],
                _slice_length(height_slice, array.shape[-2]),
                _slice_length(width_slice, array.shape[-1]),
            ),
            dtype=torch.float32,
        )
    selection = (
        view_index,
        np.asarray(time_indices, dtype=np.int64),
        slice(None),
        height_slice,
        width_slice,
    )
    return torch.as_tensor(array[selection], dtype=torch.float32)


def cached_zarr_embedding_views(
    group: zarr.Group,
    *,
    sensor: SensorType,
    num_views: int,
    image_size: int | None,
) -> list[torch.Tensor]:
    """Return the cropped embedding timeline of each view, at stored precision."""
    array = group[str(sensor)]
    assert isinstance(array, zarr.Array) and len(array.shape) == 5
    assert array.shape[0] >= num_views
    assert array.dtype in (np.dtype("float16"), np.dtype("float32"))
    height_slice, width_slice = center_crop_slices(
        array_name=str(sensor), array_shape=array.shape, image_size=image_size
    )
    return [
        torch.from_numpy(array[view_index, :, :, height_slice, width_slice])
        for view_index in range(num_views)
    ]
