from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4
from zipfile import ZIP_STORED

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from src.data.components.disfor_dataset import load_sensor_arrays
from src.data.components.frames import FRAME_COLUMNS
from src.data.components.layout import (
    PATCH_GEOMETRY_FILENAME,
    RUMI_HEADERS_FILENAME,
    SAMPLES_FILENAME,
    TIMELINE_FILENAME,
    TIMELINE_SCHEMA,
    is_release_root,
    load_frame_index,
    load_timeline,
    resolve_patch_root,
)
from src.data.components.patch_store import PatchGroup, open_patch_group
from src.data.components.rumi_store import (
    RUMI_HEADERS_SCHEMA,
    RumiSampleGroup,
    clear_rumi_store_cache,
    is_rumi_dataset,
    write_rumi_embedding_cube,
)
from src.data.components.sensors import DATE_SOURCE, S1_BANDS, S2_BANDS, SensorType
from src.data.embeddings.base import ImageEmbeddingExtractor
from src.data.embeddings.metadata import (
    EMBEDDING_DATASET_FORMAT,
    EMBEDDING_FORMAT_VERSION,
    EMBEDDING_MANIFEST_NAME,
)

if TYPE_CHECKING:
    pass

# Metadata tables copied from the source root. The timeline is rewritten because the
# embedding cubes hold only the frames the models read.
_COPIED_METADATA = ("splits.parquet", "labels.parquet", SAMPLES_FILENAME, PATCH_GEOMETRY_FILENAME)


def preprocess_embedding_dataset(
    *,
    source_root: str | Path,
    output_dir: str | Path,
    extractor: ImageEmbeddingExtractor,
    sensors: Sequence[str] = ("s1", "s2"),
    saved_patch_size: int = 1,
    batch_size: int = 64,
    device: str = "auto",
    output_dtype: Literal["float16", "float32"] = "float16",
    storage_format: Literal["rumi", "zarr"] = "rumi",
    random_offset: int = 0,
    seed: int = 0,
    generation_config: Mapping[str, Any] | None = None,
    source_patch_size: int | None = 252,
) -> Path:
    """Precompute independent-frame embeddings into a loader-compatible dataset.

    When ``storage_format == "rumi"`` (default), each ``(sample_id, sensor)``
    timeline is written in chronological order as a Rumi cube using
    ``t b (row h) (col w) -> row col (h w t b)`` and indexed in
    ``rumi_headers.parquet``. The output ``timeline.parquet`` lists the embedded
    frames with ``t = 0..T-1`` and keeps the frames of unembedded sensors (``t`` null)
    so evaluation sees the complete observation timeline.
    When ``storage_format == "zarr"`` (legacy Zarr sources only), derived Zarr
    ZipStore archives use ``view, time, embedding, height, width`` storage. Both
    retain the public ``time, embedding, height, width`` tensor contract.

    Args:
        source_root: Physical dataset root (released RUMI layout or legacy Zarr).
        output_dir: Destination for the derived dataset root.
        extractor: Frozen independent-frame embedding model.
        sensors: Logical physical sensors to embed.
        saved_patch_size: Odd spatial output size centered on the original label point.
        batch_size: Source frames loaded per sensor batch.
        device: Torch device or ``auto`` for CUDA when available.
        output_dtype: Floating-point dtype persisted on disk.
        storage_format: Output storage backend (``"rumi"`` or ``"zarr"``).
        random_offset: Maximum model-input crop shift in source pixels on either axis.
        seed: Seed for a single offset per sample, shared by every fold and sensor.
        generation_config: Optional resolved Hydra configuration to record.
        source_patch_size: Patch size version read from a released dataset root.
            It must cover the extractor input plus twice ``random_offset``.

    Returns:
        Path to the generated embedding manifest.
    """
    source = Path(source_root).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Source dataset root does not exist: {source}.")
    if (
        source == destination
        or source.is_relative_to(destination)
        or destination.is_relative_to(source)
    ):
        raise ValueError(
            "Embedding source_root and output_dir must be disjoint directories: "
            f"{source} and {destination}."
        )
    if destination.exists():
        raise FileExistsError(f"Embedding destination already exists: {destination}.")
    if saved_patch_size <= 0 or saved_patch_size % 2 == 0:
        raise ValueError("saved_patch_size must be a positive odd integer.")
    if random_offset < 0:
        raise ValueError("random_offset must be non-negative.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if output_dtype not in ("float16", "float32"):
        raise ValueError("output_dtype must be 'float16' or 'float32'.")
    if storage_format not in ("rumi", "zarr"):
        raise ValueError(f"storage_format must be 'rumi' or 'zarr', got {storage_format!r}.")

    if storage_format == "zarr" and (is_release_root(source) or is_rumi_dataset(source)):
        raise ValueError("storage_format='zarr' needs a legacy Zarr source; use 'rumi'.")

    parsed_sensors = tuple(SensorType(sensor) for sensor in sensors)
    if not parsed_sensors:
        raise ValueError("At least one sensor must be configured.")
    if len(parsed_sensors) != len(set(parsed_sensors)):
        raise ValueError("Configured sensors must be unique.")
    sample_ids = _load_sample_ids(source)
    source_frames = _load_source_frames(source, sample_ids)
    store_root = resolve_patch_root(source, source_patch_size)
    frames_by_sample = {
        int(key[0]): group
        for key, group in source_frames.partition_by("sample_id", as_dict=True).items()
    }
    empty_frames = source_frames.head(0)
    sample_locations = _load_sample_locations(source)
    torch_device = _resolve_device(device)
    storage_dtype = torch.float16 if output_dtype == "float16" else torch.float32

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.parent / f".{destination.name}.{uuid4().hex}.tmp"
    temporary.mkdir()
    try:
        _copy_metadata(
            source,
            temporary,
            source_frames=source_frames,
            write_frames=storage_format == "zarr",
        )
        (temporary / "patches").mkdir()
        extractor = extractor.eval().to(torch_device)
        output_shapes = _probe_output_shapes(
            extractor,
            sensors=parsed_sensors,
            saved_patch_size=saved_patch_size,
            random_offset=random_offset,
            device=torch_device,
        )
        header_rows: list[dict[str, Any]] = []
        remapped_chunks: list[pl.DataFrame] = []
        with tqdm(total=len(sample_ids), desc="Embedding samples", unit="sample") as progress:
            for sample_id in sample_ids:
                sample_frames = frames_by_sample.get(sample_id, empty_frames)
                offset = (0, 0)
                if random_offset:
                    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
                    rng = random.Random(int.from_bytes(digest[:8], byteorder="big"))
                    offset = (
                        rng.randint(-random_offset, random_offset),
                        rng.randint(-random_offset, random_offset),
                    )
                if storage_format == "rumi":
                    sample_headers, sample_remapped = _embed_sample_rumi(
                        source_root=store_root,
                        output_root=temporary,
                        sample_id=sample_id,
                        sample_frames=sample_frames,
                        sample_locations=sample_locations,
                        sensors=parsed_sensors,
                        extractor=extractor,
                        output_shapes=output_shapes,
                        offset=offset,
                        random_offset=random_offset,
                        saved_patch_size=saved_patch_size,
                        batch_size=batch_size,
                        device=torch_device,
                        storage_dtype=storage_dtype,
                    )
                    header_rows.extend(sample_headers)
                    remapped_chunks.extend(sample_remapped)
                else:
                    _embed_sample(
                        source_root=store_root,
                        output_root=temporary,
                        sample_id=sample_id,
                        sample_frames=sample_frames,
                        sample_locations=sample_locations,
                        sensors=parsed_sensors,
                        extractor=extractor,
                        output_shapes=output_shapes,
                        offsets=[offset],
                        random_offset=random_offset,
                        saved_patch_size=saved_patch_size,
                        batch_size=batch_size,
                        device=torch_device,
                        storage_dtype=storage_dtype,
                    )
                progress.update()

        if storage_format == "rumi":
            # Keep the official timeline for scoring when a sensor has no stored embeddings.
            unembedded_frames = source_frames.filter(
                ~pl.col("sensor").is_in([str(sensor) for sensor in parsed_sensors])
            ).with_columns(pl.col("t").alias("__source_t"), pl.lit(None, dtype=pl.Int64).alias("t"))
            index = pl.concat([unembedded_frames, *remapped_chunks], how="diagonal_relaxed")
            _embedding_timeline(source, index).write_parquet(temporary / TIMELINE_FILENAME)
            pl.DataFrame(header_rows, schema=RUMI_HEADERS_SCHEMA).write_parquet(
                temporary / RUMI_HEADERS_FILENAME
            )

        manifest = {
            "format": EMBEDDING_DATASET_FORMAT,
            "format_version": EMBEDDING_FORMAT_VERSION,
            "storage_format": storage_format,
            "source_root": str(source),
            "num_samples": len(sample_ids),
            "sensors": [str(sensor) for sensor in parsed_sensors],
            "input_size": extractor.input_size,
            "saved_patch_size": saved_patch_size,
            "output_dtype": output_dtype,
            "random_offset": random_offset,
            "seed": seed,
            "extractor": _json_compatible(extractor.configuration()),
            "generation_config": _json_compatible(generation_config or {}),
        }
        _write_json(temporary / EMBEDDING_MANIFEST_NAME, manifest)
        _install_dataset(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    if storage_format == "rumi":
        clear_rumi_store_cache()
    return destination / EMBEDDING_MANIFEST_NAME


def _embed_sample_rumi(
    *,
    source_root: Path,
    output_root: Path,
    sample_id: int,
    sample_frames: pl.DataFrame,
    sample_locations: Mapping[int, tuple[float, float]],
    sensors: tuple[SensorType, ...],
    extractor: ImageEmbeddingExtractor,
    output_shapes: Mapping[SensorType, tuple[int, int, int]],
    offset: tuple[int, int],
    random_offset: int,
    saved_patch_size: int,
    batch_size: int,
    device: torch.device,
    storage_dtype: torch.dtype,
) -> tuple[list[dict[str, Any]], list[pl.DataFrame]]:
    header_rows: list[dict[str, Any]] = []
    remapped_chunks: list[pl.DataFrame] = []
    np_dtype = np.float16 if storage_dtype is torch.float16 else np.float32

    x_offset, y_offset = offset
    expanded_size = extractor.input_size + 2 * random_offset
    sample_dir = output_root / "patches" / str(sample_id)
    sample_dir.mkdir(parents=True, exist_ok=True)

    with open_patch_group(source_root, sample_id) as source_group:
        location = _sample_location(source_group, sample_id, sample_locations)
        for sensor in sensors:
            sensor_name = str(sensor)
            embedding_dim, output_height, output_width = output_shapes[sensor]
            sensor_frames = sample_frames.filter(pl.col("sensor") == sensor_name).sort(
                ["date", "t"]
            )
            if sensor_frames.is_empty():
                header_rows.append(
                    {
                        "sample_id": sample_id,
                        "array_name": sensor_name,
                        "rel_path": "",
                        "header": b"",
                        "shape_t": 0,
                        "shape_b": embedding_dim,
                        "shape_h": saved_patch_size,
                        "shape_w": saved_patch_size,
                    }
                )
                continue

            orig_ids = [int(i) for i in sensor_frames["t"].to_list()]
            timeline_dates = tuple(sensor_frames["date"].to_list())
            remapped = (
                sensor_frames.select(list(FRAME_COLUMNS))
                .with_columns(pl.col("t").alias("__source_t"))
                .with_columns(pl.Series("t", list(range(len(orig_ids))), dtype=pl.Int64))
            )
            remapped_chunks.append(remapped)

            timeline_length = len(orig_ids)
            buffered_output = np.empty(
                (timeline_length, embedding_dim, saved_patch_size, saved_patch_size),
                dtype=np_dtype,
            )

            for start in range(0, timeline_length, batch_size):
                stop = min(start + batch_size, timeline_length)
                source_batch = load_sensor_arrays(
                    patch_store=source_group,
                    sensor=sensor,
                    time_indices=orig_ids[start:stop],
                    image_size=expanded_size,
                )
                model_inputs = _crop_model_input(
                    source_batch,
                    input_size=extractor.input_size,
                    x_offset=x_offset,
                    y_offset=y_offset,
                ).to(device)
                batch_dates = timeline_dates[start:stop]
                model_outputs = _extract(
                    extractor,
                    model_inputs,
                    sensor=sensor,
                    dates=batch_dates,
                    location=location,
                )
                expected_batch = stop - start
                if model_outputs.shape[0] != expected_batch:
                    raise ValueError(
                        f"Extractor returned batch size {model_outputs.shape[0]}, "
                        f"expected {expected_batch}."
                    )
                if tuple(model_outputs.shape[1:]) != (embedding_dim, output_height, output_width):
                    raise ValueError(
                        "Extractor output shape changed between the geometry probe and source data: "
                        f"{output_shapes[sensor]} versus {tuple(model_outputs.shape[1:])}."
                    )
                cropped = _crop_original_center(
                    model_outputs,
                    input_size=extractor.input_size,
                    x_offset=x_offset,
                    y_offset=y_offset,
                    saved_patch_size=saved_patch_size,
                )
                buffered_output[start:stop] = cropped.to(dtype=storage_dtype).cpu().numpy()

            rel_path = f"patches/{sample_id}/{sensor_name}.rumi"
            header = write_rumi_embedding_cube(
                output_root / rel_path,
                cube=buffered_output,
                dates=timeline_dates,
            )
            header_rows.append(
                {
                    "sample_id": sample_id,
                    "array_name": sensor_name,
                    "rel_path": rel_path,
                    "header": header,
                    "shape_t": int(buffered_output.shape[0]),
                    "shape_b": int(buffered_output.shape[1]),
                    "shape_h": int(buffered_output.shape[2]),
                    "shape_w": int(buffered_output.shape[3]),
                }
            )
    return header_rows, remapped_chunks


def _embed_sample(
    *,
    source_root: Path,
    output_root: Path,
    sample_id: int,
    sample_frames: pl.DataFrame,
    sample_locations: Mapping[int, tuple[float, float]],
    sensors: tuple[SensorType, ...],
    extractor: ImageEmbeddingExtractor,
    output_shapes: Mapping[SensorType, tuple[int, int, int]],
    offsets: list[tuple[int, int]],
    random_offset: int,
    saved_patch_size: int,
    batch_size: int,
    device: torch.device,
    storage_dtype: torch.dtype,
) -> None:
    import zarr
    from zarr.storage import ZipStore

    with open_patch_group(source_root, sample_id) as source_group:
        output_store = ZipStore(
            output_root / "patches" / f"{sample_id}.zarr.zip",
            mode="w",
            compression=ZIP_STORED,
        )
        try:
            output_group = zarr.group(
                store=output_store,
                overwrite=True,
                attributes={
                    **dict(source_group.attrs),
                    "data_kind": EMBEDDING_DATASET_FORMAT,
                    "format_version": EMBEDDING_FORMAT_VERSION,
                    "source_sample_id": sample_id,
                    "view_offsets": [{"x": x, "y": y} for x, y in offsets],
                },
            )

            expanded_size = extractor.input_size + 2 * random_offset
            location = _sample_location(source_group, sample_id, sample_locations)
            for sensor in sensors:
                timeline_length = _timeline_length(source_group, sample_frames, sensor)
                timeline_dates = _timeline_dates(source_group, sample_frames, sensor)
                embedding_dim, output_height, output_width = output_shapes[sensor]
                output_shape = (
                    len(offsets),
                    timeline_length,
                    embedding_dim,
                    saved_patch_size,
                    saved_patch_size,
                )
                compact_chunks = saved_patch_size == 1
                buffered_output = (
                    np.empty(
                        output_shape,
                        dtype=np.float16 if storage_dtype is torch.float16 else np.float32,
                    )
                    if compact_chunks
                    else None
                )
                output_array = (
                    None
                    if compact_chunks
                    else output_group.create_array(
                        str(sensor),
                        shape=output_shape,
                        chunks=(
                            1,
                            max(1, min(batch_size, timeline_length)),
                            embedding_dim,
                            saved_patch_size,
                            saved_patch_size,
                        ),
                        dtype="f2" if storage_dtype is torch.float16 else "f4",
                        attributes=_timeline_attributes(source_group, sensor, timeline_dates),
                    )
                )

                for start in range(0, timeline_length, batch_size):
                    stop = min(start + batch_size, timeline_length)
                    source_frames = load_sensor_arrays(
                        patch_store=source_group,
                        sensor=sensor,
                        time_indices=list(range(start, stop)),
                        image_size=expanded_size,
                    )
                    model_inputs = torch.cat(
                        [
                            _crop_model_input(
                                source_frames,
                                input_size=extractor.input_size,
                                x_offset=x_offset,
                                y_offset=y_offset,
                            )
                            for x_offset, y_offset in offsets
                        ]
                    ).to(device)
                    batch_dates = tuple(timeline_dates[start:stop]) * len(offsets)
                    model_outputs = _extract(
                        extractor,
                        model_inputs,
                        sensor=sensor,
                        dates=batch_dates,
                        location=location,
                    )
                    expected_batch = len(offsets) * (stop - start)
                    if model_outputs.shape[0] != expected_batch:
                        raise ValueError(
                            f"Extractor returned batch size {model_outputs.shape[0]}, "
                            f"expected {expected_batch}."
                        )
                    if tuple(model_outputs.shape[1:]) != output_shapes[sensor]:
                        raise ValueError(
                            "Extractor output shape changed between the geometry probe and source data: "
                            f"{output_shapes[sensor]} versus {tuple(model_outputs.shape[1:])}."
                        )
                    per_view = model_outputs.reshape(
                        len(offsets),
                        stop - start,
                        embedding_dim,
                        output_height,
                        output_width,
                    )
                    for view_index, (x_offset, y_offset) in enumerate(offsets):
                        cropped = _crop_original_center(
                            per_view[view_index],
                            input_size=extractor.input_size,
                            x_offset=x_offset,
                            y_offset=y_offset,
                            saved_patch_size=saved_patch_size,
                        )
                        stored = cropped.to(dtype=storage_dtype).cpu().numpy()
                        if buffered_output is not None:
                            buffered_output[view_index, start:stop] = stored
                        else:
                            assert output_array is not None
                            output_array[view_index, start:stop] = stored

                if buffered_output is not None:
                    output_array = output_group.create_array(
                        str(sensor),
                        data=buffered_output,
                        chunks=(
                            1,
                            max(1, timeline_length),
                            embedding_dim,
                            1,
                            1,
                        ),
                        shards=(
                            len(offsets),
                            max(1, timeline_length),
                            embedding_dim,
                            1,
                            1,
                        ),
                        attributes=_timeline_attributes(source_group, sensor, timeline_dates),
                    )
        finally:
            output_store.close()


def _probe_output_shapes(
    extractor: ImageEmbeddingExtractor,
    *,
    sensors: tuple[SensorType, ...],
    saved_patch_size: int,
    random_offset: int,
    device: torch.device,
) -> dict[SensorType, tuple[int, int, int]]:
    shapes: dict[SensorType, tuple[int, int, int]] = {}
    for sensor in sensors:
        channel_count = len(S1_BANDS if sensor is SensorType.S1 else S2_BANDS)
        example = torch.zeros(
            (1, channel_count, extractor.input_size, extractor.input_size),
            dtype=torch.float32,
            device=device,
        )
        output = _extract(
            extractor,
            example,
            sensor=sensor,
            dates=(date(2000, 1, 1),),
            location=(0.0, 0.0),
        )
        shapes[sensor] = tuple(int(size) for size in output.shape[1:])
        _validate_output_geometry(
            input_size=extractor.input_size,
            output_height=output.shape[-2],
            output_width=output.shape[-1],
            offsets=((-random_offset, -random_offset), (random_offset, random_offset)),
            saved_patch_size=saved_patch_size,
        )
    return shapes


@torch.inference_mode()
def _extract(
    extractor: ImageEmbeddingExtractor,
    images: torch.Tensor,
    *,
    sensor: SensorType,
    dates: tuple[date, ...],
    location: tuple[float, float],
) -> torch.Tensor:
    if len(dates) != images.shape[0]:
        raise ValueError(
            f"Extractor received {images.shape[0]} images but {len(dates)} acquisition dates."
        )
    output = extractor(images, sensor=str(sensor), dates=dates, location=location)
    if not isinstance(output, torch.Tensor) or output.ndim != 4:
        shape = None if not isinstance(output, torch.Tensor) else tuple(output.shape)
        raise TypeError(f"Extractor must return a 4D tensor, got {shape!r}.")
    if not output.is_floating_point():
        raise TypeError("Extractor output must use a floating-point dtype.")
    return output


def _sample_location(
    source_group: PatchGroup,
    sample_id: int,
    sample_locations: Mapping[int, tuple[float, float]],
) -> tuple[float, float]:
    """Return the sample center as ``(latitude, longitude)`` in degrees."""
    if "lat" in source_group.attrs and "lon" in source_group.attrs:
        try:
            latitude = float(source_group.attrs["lat"])
            longitude = float(source_group.attrs["lon"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Source sample must define numeric 'lat' and 'lon' attributes."
            ) from error
    elif sample_id in sample_locations:
        latitude, longitude = sample_locations[sample_id]
    else:
        raise ValueError(
            f"Source sample {sample_id} must define numeric 'lat' and 'lon' in patch attributes "
            "or samples.parquet."
        )
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
        raise ValueError(
            f"Source sample location is outside valid bounds: {(latitude, longitude)}."
        )
    return latitude, longitude


def _crop_model_input(
    frames: torch.Tensor,
    *,
    input_size: int,
    x_offset: int,
    y_offset: int,
) -> torch.Tensor:
    height, width = frames.shape[-2:]
    top = height // 2 + y_offset - input_size // 2
    left = width // 2 + x_offset - input_size // 2
    bottom = top + input_size
    right = left + input_size
    if top < 0 or left < 0 or bottom > height or right > width:
        raise ValueError(
            f"Offset {(x_offset, y_offset)} and input_size={input_size} exceed "
            f"the loaded source patch {(height, width)}."
        )
    return frames[..., top:bottom, left:right]


def _crop_original_center(
    embeddings: torch.Tensor,
    *,
    input_size: int,
    x_offset: int,
    y_offset: int,
    saved_patch_size: int,
) -> torch.Tensor:
    output_height, output_width = embeddings.shape[-2:]
    output_y = _original_center_coordinate(input_size, output_height, y_offset)
    output_x = _original_center_coordinate(input_size, output_width, x_offset)
    radius = saved_patch_size // 2
    return embeddings[
        ...,
        output_y - radius : output_y + radius + 1,
        output_x - radius : output_x + radius + 1,
    ]


def _validate_output_geometry(
    *,
    input_size: int,
    output_height: int,
    output_width: int,
    offsets: Sequence[tuple[int, int]],
    saved_patch_size: int,
) -> None:
    if not offsets:
        raise ValueError("At least one view offset is required.")

    radius = saved_patch_size // 2
    for x_offset, y_offset in offsets:
        output_y = _original_center_coordinate(input_size, output_height, y_offset)
        output_x = _original_center_coordinate(input_size, output_width, x_offset)
        max_radius = min(
            output_y,
            output_height - output_y - 1,
            output_x,
            output_width - output_x - 1,
        )
        if radius > max_radius:
            raise ValueError(
                f"saved_patch_size={saved_patch_size} cannot remain centered on the original "
                f"point for offset {(x_offset, y_offset)} and extractor output "
                f"{(output_height, output_width)}. Maximum odd size at this offset is "
                f"{2 * max_radius + 1}."
            )


def _original_center_coordinate(input_size: int, output_size: int, offset: int) -> int:
    coordinate = input_size // 2 - offset
    if not 0 <= coordinate < input_size:
        raise ValueError(
            f"Offset {offset} moves the original center outside the {input_size}-pixel model input."
        )
    return coordinate * output_size // input_size


def _load_sample_ids(source_root: Path) -> list[int]:
    path = source_root / "splits.parquet"
    sample_ids = (
        pl.read_parquet(path)
        .select(pl.col("sample_id").cast(pl.Int64))
        .unique()
        .sort("sample_id")["sample_id"]
        .to_list()
    )
    if not sample_ids:
        raise ValueError(f"No samples found in {path}.")
    return sample_ids


def _load_source_frames(source_root: Path, sample_ids: list[int]) -> pl.DataFrame:
    if is_release_root(source_root) or is_rumi_dataset(source_root):
        return load_frame_index(source_root)
    from src.data.components.legacy_frames import LEGACY_FRAMES_FILENAME, load_legacy_frame_index

    if (source_root / LEGACY_FRAMES_FILENAME).is_file():
        return load_legacy_frame_index(source_root)
    from src.data.components.legacy_zarr import load_frames_from_zarr

    return load_frames_from_zarr(source_root / "patches", sample_ids)


def _embedding_timeline(source_root: Path, index: pl.DataFrame) -> pl.DataFrame:
    """Attach the source per-frame metadata to the embedding frame index.

    ``index`` holds ``FRAME_COLUMNS`` with ``t`` pointing into the embedding cubes
    (null for unembedded sensors) and ``__source_t`` pointing into the source arrays.
    """
    if is_release_root(source_root):
        metadata = (
            load_timeline(source_root)
            .drop("date", "orbit", "direction")
            .rename({"t": "__source_t"})
        )
        timeline = index.join(
            metadata, on=["sample_id", "sensor", "__source_t"], how="left", validate="1:1"
        )
    else:
        timeline = index.with_columns(
            (pl.col("sensor") == str(SensorType.S2)).alias("has_spectral")
        )
    missing = [name for name in TIMELINE_SCHEMA if name not in timeline.columns]
    timeline = timeline.with_columns(
        pl.lit(None, dtype=TIMELINE_SCHEMA[name]).alias(name) for name in missing
    )
    return (
        timeline.select(list(TIMELINE_SCHEMA))
        .cast(TIMELINE_SCHEMA)
        .sort(["sample_id", "sensor", "date", "t"], nulls_last=True)
    )


def _load_sample_locations(source_root: Path) -> dict[int, tuple[float, float]]:
    samples_path = source_root / "samples.parquet"
    if not samples_path.is_file():
        return {}
    table = pl.read_parquet(samples_path)
    if not {"sample_id", "lat", "lon"} <= set(table.columns):
        return {}
    locations: dict[int, tuple[float, float]] = {}
    for row in table.select(["sample_id", "lat", "lon"]).iter_rows(named=True):
        if row["lat"] is not None and row["lon"] is not None:
            locations[int(row["sample_id"])] = (float(row["lat"]), float(row["lon"]))
    return locations


def _copy_metadata(
    source_root: Path,
    output_root: Path,
    *,
    source_frames: pl.DataFrame,
    write_frames: bool,
) -> None:
    for name in _COPIED_METADATA:
        if (source_root / name).is_file():
            shutil.copy2(source_root / name, output_root / name)

    if write_frames:
        from src.data.components.legacy_frames import (
            LEGACY_FRAMES_FILENAME,
            LEGACY_INDEX_COLUMN,
        )

        source_frames.rename({"t": LEGACY_INDEX_COLUMN}).write_parquet(
            output_root / LEGACY_FRAMES_FILENAME
        )


def _timeline_length(
    group: PatchGroup,
    sample_frames: pl.DataFrame,
    sensor: SensorType,
) -> int:
    if not isinstance(group, RumiSampleGroup):
        source_name = str(DATE_SOURCE[sensor])
        if source_name not in group:
            raise KeyError(f"Source sample is missing timeline array {source_name!r}.")
        return int(group[source_name].shape[0])
    sensor_frames = sample_frames.filter(pl.col("sensor") == str(sensor))
    return sensor_frames.height


def _timeline_dates(
    group: PatchGroup,
    sample_frames: pl.DataFrame,
    sensor: SensorType,
) -> tuple[date, ...]:
    """Parse acquisition dates in source timeline order (array attrs for Zarr, frame order for Rumi)."""
    if isinstance(group, RumiSampleGroup):
        sensor_frames = sample_frames.filter(pl.col("sensor") == str(sensor)).sort("t")
        return tuple(sensor_frames["date"].to_list())
    source_name = str(DATE_SOURCE[sensor])
    source_array = group[source_name]
    raw_dates = source_array.attrs.get("dates")
    if isinstance(raw_dates, (str, bytes)) or not isinstance(raw_dates, Sequence):
        raise ValueError(f"Source timeline array {source_name!r} has an invalid 'dates' attribute.")
    if len(raw_dates) != source_array.shape[0]:
        raise ValueError(
            f"Source timeline array {source_name!r} has {len(raw_dates)} dates but "
            f"{source_array.shape[0]} frames."
        )
    try:
        return tuple(date.fromisoformat(value) for value in raw_dates)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Source timeline array {source_name!r} contains a non-ISO acquisition date."
        ) from error


def _timeline_attributes(
    source_group: PatchGroup,
    sensor: SensorType,
    timeline_dates: tuple[date, ...],
) -> dict[str, Any]:
    if not isinstance(source_group, RumiSampleGroup):
        source_array = source_group[str(DATE_SOURCE[sensor])]
        return dict(source_array.attrs)
    return {"dates": [d.isoformat() for d in timeline_dates]}


def _resolve_device(configured: str) -> torch.device:
    if configured == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(configured)


def _install_dataset(temporary: Path, destination: Path) -> None:
    temporary.replace(destination)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _json_compatible(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise TypeError(f"Embedding generation config contains unsupported {type(value).__name__}.")
