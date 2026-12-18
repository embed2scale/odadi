from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import ceil, prod
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import torch
from jaxtyping import Float
from numpy.typing import NDArray
from torch.nn import functional as F
from torch.utils.data import Dataset

from src.data.components.frames import ensure_frame_columns, get_selectable_frames
from src.data.components.labels import LabelTarget, targets_for_dates
from src.data.components.layout import array_scale
from src.data.components.patch_store import PatchGroup, open_patch_group
from src.data.components.rumi_store import (
    RumiSampleGroup,
    load_rumi_array,
    use_rumi_device,
)
from src.data.components.sample import Sample, SensorTimeSeries, TimeSeries
from src.data.components.sensors import S1_BANDS, S2_BANDS, SENSOR_ARRAYS, SensorType, SensorWithGSD
from src.data.embeddings.metadata import EMBEDDING_DATASET_FORMAT, load_embedding_manifest

NormalizationValue = float | Sequence[float]


@dataclass(frozen=True)
class NormalizationStats:
    """Broadcastable normalization statistics for one physical sensor type."""

    mean: Float[torch.Tensor, "..."]  # noqa: F722
    std: Float[torch.Tensor, "..."]  # noqa: F722

    def apply_inplace(self, values: torch.Tensor) -> torch.Tensor:
        """Normalize ``values`` in place on ``values.device``."""
        device = values.device
        mean = self.mean if self.mean.device == device else self.mean.to(device)
        std = self.std if self.std.device == device else self.std.to(device)
        return values.sub_(mean).div_(std)


@dataclass(frozen=True)
class _SensorFrameIndex:
    """Sorted NumPy index for one ``(sample_id, sensor)`` timeline."""

    dates_ord: NDArray[np.int64]
    py_dates: list[date]
    time_indices: NDArray[np.int64]
    orbits: NDArray[np.int64] | None = None
    orbit_valid: NDArray[np.bool_] | None = None
    directions: list[str | None] | None = None

    def window_positions(
        self,
        *,
        start_ord: int,
        end_ord: int,
        closed: Literal["both", "left", "right", "none"] = "both",
    ) -> slice:
        left_side: Literal["left", "right"] = "left" if closed in ("both", "left") else "right"
        right_side: Literal["left", "right"] = "right" if closed in ("both", "right") else "left"
        lo = int(np.searchsorted(self.dates_ord, start_ord, side=left_side))
        hi = int(np.searchsorted(self.dates_ord, end_ord, side=right_side))
        return slice(lo, hi)


class DisforDataset(Dataset[dict[str, Any]]):
    """DataFrame-backed DISFOR dataset that loads windows of sensor arrays.

    Args:
        data_root: Patch store directory: ``<dataset root>/patches/<size>`` for the
            released dataset, the root of an embedding dataset, or a legacy Zarr root.
        frames: Frame metadata for the dataset split.
        labels: Cleaned label metadata.
        disturbance_label_id_map: Optional disturbance label code to compact ID mapping.
        revegetalisation_label_id_map: Optional continuous revegetalisation state mapping.
        no_disturbance_class_id: Compact disturbance class ID for no valid event.
        ignored_label_codes: Semantic label codes encoded as ignored targets.
        filtered_label_codes: Semantic label codes excluded from target lookup.
        sensors: Physical sensors to load from each sample's patch group.
        image_size: Optional square center patch size to load.
            For S2 this is the final 10m output size.
        cache_sensor_timelines: Whether to cache complete cropped timelines on CPU in
            each dataset worker. Intended for dense evaluation with tiny crops.
        normalization_stats: Optional scalar or per-band mean and standard deviation
            keyed by physical sensor type.
        transform: Optional transform applied to each assembled sample.
    """

    def __init__(
        self,
        *,
        data_root: str | Path,
        frames: pl.DataFrame,
        labels: pl.DataFrame,
        disturbance_label_id_map: Mapping[int, int] | None = None,
        revegetalisation_label_id_map: Mapping[int, int] | None = None,
        no_disturbance_class_id: int | None = None,
        ignored_label_codes: list[int] | None = None,
        filtered_label_codes: list[int] | None = None,
        sensors: list[SensorType],
        days_before: int = 15,
        years_context: int = 1,
        days_context: int = 15,
        days_context_before: int | None = None,
        days_context_after: int | None = None,
        yearly_window_closed: Literal["both", "left", "right", "none"] = "both",
        target_sensors: list[SensorType] | None = None,
        match_target_orbit: bool = False,
        image_size: int | None = None,
        cache_sensor_timelines: bool = False,
        normalization_stats: Mapping[str, Mapping[str, NormalizationValue]] | None = None,
        transform: Callable[[Sample], Sample] | None = None,
        s2_interpolation_mode: Literal["bilinear", "bicubic"] = "bilinear",
        num_views: int = 1,
    ) -> None:
        self.data_root = Path(data_root)
        self.frames = ensure_frame_columns(frames).sort(["sample_id", "sensor", "date", "t"])
        self.labels = labels
        self.frames_by_sample = _partition_by_sample_id(self.frames)
        if no_disturbance_class_id is None:
            raise ValueError("no_disturbance_class_id must be configured.")
        self.ignored_label_codes = frozenset(ignored_label_codes or ())
        self.filtered_label_codes = frozenset(filtered_label_codes or ())
        self.disturbance_label_id_map = (
            {} if disturbance_label_id_map is None else dict(disturbance_label_id_map)
        )
        self.revegetalisation_label_id_map = (
            {} if revegetalisation_label_id_map is None else dict(revegetalisation_label_id_map)
        )
        self.no_disturbance_class_id = no_disturbance_class_id
        self.sensors = sensors
        self.days_before = days_before
        self.years_context = years_context
        self.days_context = days_context
        self.days_context_before = (
            days_context if days_context_before is None else days_context_before
        )
        self.days_context_after = days_context if days_context_after is None else days_context_after
        if self.days_context_before < 0:
            raise ValueError("days_context_before must be non-negative.")
        if self.days_context_after < 0:
            raise ValueError("days_context_after must be non-negative.")
        self.yearly_window_closed = yearly_window_closed
        self.target_sensors = sensors if target_sensors is None else target_sensors
        unknown_target_sensors = set(self.target_sensors) - set(sensors)
        if unknown_target_sensors:
            names = ", ".join(sorted(str(sensor) for sensor in unknown_target_sensors))
            raise ValueError(f"Target sensors must also be loaded input sensors; unknown: {names}.")
        self.match_target_orbit = match_target_orbit
        if match_target_orbit and set(self.target_sensors) != {SensorType.S1}:
            raise ValueError("match_target_orbit requires target_sensors=['s1'].")
        if image_size is not None and image_size <= 0:
            raise ValueError("image_size must be positive.")
        self.image_size = image_size
        self.cache_sensor_timelines = cache_sensor_timelines
        self._sensor_timeline_cache: dict[tuple[int, SensorType, int], torch.Tensor] = {}
        self._shared_embeddings: Float[torch.Tensor, "values"] | None = None  # noqa: F821
        self._shared_embedding_offsets: dict[
            tuple[int, SensorType, int], tuple[int, tuple[int, ...]]
        ] = {}
        self.s2_interpolation_mode = s2_interpolation_mode
        if num_views <= 0:
            raise ValueError("num_views must be positive.")
        self.num_views = num_views
        self.normalization_stats = _parse_normalization_stats(
            normalization_stats,
            required_sensor_types=set(sensors),
        )
        self.transform = transform
        self.selectable_frames = get_selectable_frames(
            self.frames,
            labels,
            days_before=days_before,
            years_context=years_context,
            days_context_before=self.days_context_before,
            days_context_after=self.days_context_after,
            yearly_window_closed=self.yearly_window_closed,
        )
        self.selectable_frames = self.selectable_frames.filter(
            pl.col("sensor").is_in([str(sensor) for sensor in self.target_sensors])
        ).sort(["sample_id", "date", "sensor", "t"])
        if match_target_orbit and self.selectable_frames["orbit"].null_count() > 0:
            raise ValueError(
                "match_target_orbit requires orbit metadata for every selectable target frame."
            )
        self.target_metadata = targets_for_dates(
            self.labels,
            self.selectable_frames,
            disturbance_label_id_map=self.disturbance_label_id_map,
            revegetalisation_label_id_map=self.revegetalisation_label_id_map,
            no_disturbance_class_id=self.no_disturbance_class_id,
            ignored_label_codes=self.ignored_label_codes,
            filtered_label_codes=self.filtered_label_codes,
        )
        self._sensor_indices = _build_sensor_frame_indices(
            self.frames_by_sample,
            sensors=self.sensors,
            include_orbit=self.match_target_orbit,
        )
        self._target_sample_ids = self.target_metadata["sample_id"].to_list()
        self._target_dates = self.target_metadata["date"].to_list()
        self._target_sensors = self.target_metadata["sensor"].to_list()
        self._target_orbits = self.target_metadata["orbit"].to_list()
        self._target_directions = self.target_metadata["direction"].to_list()
        self._target_disturbance_ids = self.target_metadata["disturbance_id"].to_list()
        self._target_time_since = self.target_metadata["time_since_last_event"].to_list()
        self._target_last_start = self.target_metadata["last_event_start"].to_list()
        self._target_last_end = self.target_metadata["last_event_end"].to_list()
        self._target_reveg = self.target_metadata["revegetalisation_state"].to_list()
        self._target_is_period = self.target_metadata["is_period"].to_list()

    def prepare_shared_embedding_cache(self) -> None:
        """Preload cropped embedding timelines once for all spawned workers.

        The cache retains stored floating-point precision in one shared allocation.
        Only selected windows are converted to float32 during sample loading.
        """
        assert not self.cache_sensor_timelines, "Choose either shared or per-worker caching."
        assert self._shared_embeddings is None, "Shared cache is already initialized."
        manifest = load_embedding_manifest(self.data_root)
        empty_dtype = (
            torch.float16
            if manifest is not None and manifest.get("output_dtype") == "float16"
            else torch.float32
        )
        timelines: list[Float[torch.Tensor, "values"]] = []  # noqa: F821
        offset = 0
        for sample_id in self.frames_by_sample:
            with open_patch_group(self.data_root, sample_id) as group:
                assert group.attrs.get("data_kind") == EMBEDDING_DATASET_FORMAT, (
                    "Shared caching requires an embedding dataset."
                )
                if isinstance(group, RumiSampleGroup):
                    assert self.num_views == 1, "Rumi embedding stores support num_views=1."
                    for sensor in self.sensors:
                        entry = group[str(sensor)]
                        if entry.shape[0] == 0:
                            height_slice, width_slice = _center_crop_slices(
                                array_name=str(sensor),
                                array_shape=entry.shape,
                                image_size=self.image_size,
                            )
                            timeline = torch.empty(
                                (
                                    0,
                                    entry.shape[1],
                                    _slice_length(height_slice, entry.shape[-2]),
                                    _slice_length(width_slice, entry.shape[-1]),
                                ),
                                dtype=empty_dtype,
                            )
                        else:
                            timeline = load_rumi_array(
                                group,
                                array_name=sensor,
                                time_indices=None,
                                image_size=self.image_size,
                                device="cpu",
                                dtype=None,
                            )
                        assert timeline.dtype in (torch.float16, torch.float32)
                        timelines.append(timeline.flatten())
                        self._shared_embedding_offsets[sample_id, sensor, 0] = (
                            offset,
                            tuple(timeline.shape),
                        )
                        offset += timeline.numel()
                    continue
                from src.data.components.legacy_zarr import cached_zarr_embedding_views

                for sensor in self.sensors:
                    views = cached_zarr_embedding_views(
                        group, sensor=sensor, num_views=self.num_views, image_size=self.image_size
                    )
                    for view_index, timeline in enumerate(views):
                        timelines.append(timeline.flatten())
                        self._shared_embedding_offsets[sample_id, sensor, view_index] = (
                            offset,
                            tuple(timeline.shape),
                        )
                        offset += timeline.numel()
        assert timelines, "Cannot cache an empty embedding split."
        self._shared_embeddings = torch.cat(timelines).share_memory_()

    def __len__(self) -> int:
        """Return the number of frame samples."""
        return self.target_metadata.height * self.num_views

    def sampling_weights(self, alpha: float) -> torch.Tensor:
        """Return per-sample inverse-frequency weights for disturbance classes.

        Args:
            alpha: Exponent applied to inverse class frequency. ``0`` produces
                uniform weights, ``1`` produces inverse-frequency weights.

        Returns:
            Float tensor with one weight per selectable frame.
        """
        return _sampling_weights(self.target_metadata, alpha).repeat(self.num_views)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load and return the input sample, metadata, and targets for one frame.

        Args:
            index: Row index into the split frame table.

        Returns:
            Dictionary with the loaded sample, frame metadata, and resolved model
            targets.
        """
        if index < 0 or index >= len(self):
            raise IndexError(index)
        base_num_samples = self.target_metadata.height
        row_idx = index % base_num_samples
        view_index = index // base_num_samples
        sample = self.load_sample_for_date(
            sample_id=self._target_sample_ids[row_idx],
            target_date=self._target_dates[row_idx],
            target_sensor=self._target_sensors[row_idx],
            target_orbit=self._target_orbits[row_idx],
            target_direction=self._target_directions[row_idx],
            view_index=view_index,
        )
        target: LabelTarget = {
            "disturbance_id": int(self._target_disturbance_ids[row_idx]),
            "time_since_last_event": float(self._target_time_since[row_idx]),
            "last_event_start": float(self._target_last_start[row_idx]),
            "last_event_end": float(self._target_last_end[row_idx]),
            "revegetalisation_state": int(self._target_reveg[row_idx]),
            "is_period": bool(self._target_is_period[row_idx]),
        }
        return {
            "sample": sample,
            "target": target,
        }

    def load_sample_for_date(
        self,
        *,
        sample_id: int,
        target_date: date | datetime | str,
        target_sensor: str | None = None,
        target_orbit: int | None = None,
        target_direction: str | None = None,
        view_index: int = 0,
    ) -> Sample:
        """Load an input-only sample for one sample id and target date.

        Args:
            sample_id: DISFOR sample id to load.
            target_date: Target date defining the recent and yearly context windows.
            target_sensor: Optional sensor whose frame supplied the target date.
            target_orbit: Optional Sentinel-1 relative orbit of the target frame.
            target_direction: Optional Sentinel-1 orbit direction of the target frame.
            view_index: Precomputed embedding view to load.

        Returns:
            Sample with one recent time series and ``years_context`` centered yearly
            time series per sensor.
        """
        query_date = _to_date(target_date)
        if self.match_target_orbit and target_orbit is None:
            raise ValueError("match_target_orbit requires a target orbit.")
        store_context = (
            nullcontext(None)
            if self._shared_embeddings is not None
            else open_patch_group(self.data_root, sample_id)
        )
        with store_context as patch_store:
            sample = Sample(
                sample_id=sample_id,
                target_date=query_date,
                sensors={
                    str(sensor): self._load_sensor_sample(
                        sample_id=sample_id,
                        patch_store=patch_store,
                        sensor=sensor,
                        target_date=query_date,
                        target_orbit=target_orbit,
                        target_direction=target_direction,
                        view_index=view_index,
                    )
                    for sensor in self.sensors
                },
                target_sensor=target_sensor,
                target_orbit=target_orbit,
                target_direction=target_direction,
            )
        return self.transform(sample) if self.transform is not None else sample

    def _load_sensor_sample(
        self,
        *,
        sample_id: int,
        patch_store: PatchGroup | None,
        sensor: SensorType,
        target_date: date,
        target_orbit: int | None,
        target_direction: str | None,
        view_index: int,
    ) -> SensorTimeSeries:
        frame_index = self._sensor_indices.get((sample_id, sensor))
        if frame_index is None:
            empty_loaded = self._load_sensor_arrays(
                sample_id=sample_id,
                patch_store=patch_store,
                sensor=sensor,
                time_indices=[],
                view_index=view_index,
            )
            empty_ts = TimeSeries(dates=[], values=empty_loaded)
            return SensorTimeSeries(recent=empty_ts, yearly=[empty_ts] * self.years_context)

        window_slices: list[tuple[list[date], list[int]]] = []
        recent_start = (target_date - timedelta(days=self.days_before)).toordinal()
        recent_end = target_date.toordinal()
        window_specs: list[tuple[int, int, Literal["both", "left", "right", "none"]]] = [
            (recent_start, recent_end, "both")
        ]
        yearly_before = timedelta(days=self.days_context_before)
        yearly_after = timedelta(days=self.days_context_after)
        for years in range(1, self.years_context + 1):
            center = _subtract_years(target_date, years)
            window_specs.append(
                (
                    (center - yearly_before).toordinal(),
                    (center + yearly_after).toordinal(),
                    self.yearly_window_closed,
                )
            )

        filter_orbit = self.match_target_orbit and sensor is SensorType.S1
        unique_ids: set[int] = set()
        for start_ord, end_ord, closed in window_specs:
            sl = frame_index.window_positions(start_ord=start_ord, end_ord=end_ord, closed=closed)
            if sl.start >= sl.stop:
                window_slices.append(([], []))
                continue
            if filter_orbit:
                assert frame_index.orbits is not None
                assert frame_index.orbit_valid is not None
                orbits_slice = frame_index.orbits[sl]
                mask = frame_index.orbit_valid[sl] & (orbits_slice == target_orbit)
                if target_direction is not None:
                    assert frame_index.directions is not None
                    dirs_slice = frame_index.directions[sl]
                    mask = mask & np.array(
                        [d == target_direction for d in dirs_slice], dtype=np.bool_
                    )
                local_pos = np.flatnonzero(mask)
                w_dates = [frame_index.py_dates[sl.start + int(p)] for p in local_pos]
                w_ids = [int(frame_index.time_indices[sl.start + int(p)]) for p in local_pos]
            else:
                w_dates = frame_index.py_dates[sl]
                w_ids = frame_index.time_indices[sl].tolist()
            unique_ids.update(w_ids)
            window_slices.append((w_dates, w_ids))

        time_indices = sorted(unique_ids)
        loaded = self._load_sensor_arrays(
            sample_id=sample_id,
            patch_store=patch_store,
            sensor=sensor,
            time_indices=time_indices,
            view_index=view_index,
        )
        if stats := self.normalization_stats.get(sensor):
            stats.apply_inplace(loaded)
        id_to_position = {index: position for position, index in enumerate(time_indices)}

        series = [
            TimeSeries(
                dates=w_dates,
                values=(
                    loaded.new_empty((0, *loaded.shape[1:]))
                    if not w_ids
                    else loaded[[id_to_position[index] for index in w_ids]]
                ),
            )
            for w_dates, w_ids in window_slices
        ]
        return SensorTimeSeries(recent=series[0], yearly=series[1:])

    def _load_sensor_arrays(
        self,
        *,
        sample_id: int,
        patch_store: PatchGroup | None,
        sensor: SensorType,
        time_indices: list[int],
        view_index: int,
    ) -> torch.Tensor:
        if self._shared_embeddings is not None:
            offset, shape = self._shared_embedding_offsets[sample_id, sensor, view_index]
            timeline = self._shared_embeddings[offset : offset + prod(shape)].view(shape)
            return timeline[time_indices].float()
        assert patch_store is not None, "Uncached embedding reads require an open patch store."
        if not self.cache_sensor_timelines:
            return load_sensor_arrays(
                patch_store=patch_store,
                sensor=sensor,
                time_indices=time_indices,
                image_size=self.image_size,
                s2_interpolation_mode=self.s2_interpolation_mode,
                view_index=view_index,
            )

        cache_key = (sample_id, sensor, view_index)
        if cache_key not in self._sensor_timeline_cache:
            first_array_name = (
                str(sensor)
                if patch_store.attrs.get("data_kind") == EMBEDDING_DATASET_FORMAT
                else str(SENSOR_ARRAYS[sensor][0])
            )
            first_array = patch_store[first_array_name]
            if not isinstance(getattr(first_array, "shape", None), tuple):
                raise TypeError(
                    f"Required sensor {first_array_name!r} must be a Rumi entry or Zarr array."
                )
            with use_rumi_device("cpu"):
                self._sensor_timeline_cache[cache_key] = load_sensor_arrays(
                    patch_store=patch_store,
                    sensor=sensor,
                    time_indices=list(range(first_array.shape[-4])),
                    image_size=self.image_size,
                    s2_interpolation_mode=self.s2_interpolation_mode,
                    view_index=view_index,
                )

        return self._sensor_timeline_cache[cache_key][time_indices]


def _target_from_row(row: Mapping[str, Any]) -> LabelTarget:
    return {
        "disturbance_id": int(row["disturbance_id"]),
        "time_since_last_event": float(row["time_since_last_event"]),
        "last_event_start": float(row["last_event_start"]),
        "last_event_end": float(row["last_event_end"]),
        "revegetalisation_state": int(row["revegetalisation_state"]),
        "is_period": bool(row["is_period"]),
    }


def filter_frames_by_split(
    frames: pl.DataFrame,
    splits: pl.DataFrame,
    fold_id: int,
    split: str,
) -> pl.DataFrame:
    """Filter frame metadata to samples assigned to a split.

    Args:
        frames: Cleaned frame metadata.
        splits: Split assignment table with sample ids, fold ids, and split names.
        fold_id: Cross-validation fold id.
        split: Split name to select.

    Returns:
        Frames whose sample ids belong to the requested split.
    """
    split_sample_ids = splits.filter(
        (pl.col("fold_id") == fold_id) & (pl.col("split") == split)
    ).select("sample_id")

    return frames.join(split_sample_ids, on="sample_id", how="inner")


def _sampling_weights(targets: pl.DataFrame, alpha: float) -> torch.Tensor:
    if alpha < 0:
        raise ValueError("alpha must be non-negative.")
    if targets.is_empty():
        return torch.empty(0, dtype=torch.float64)

    counts = targets.group_by("disturbance_id").len()
    weights = targets.join(counts, on="disturbance_id", how="left").select(
        pl.col("len").cast(pl.Float64).pow(-alpha)
    )
    return torch.tensor(weights.to_series().to_list(), dtype=torch.float64)


def _build_sensor_frame_indices(
    frames_by_sample: Mapping[int, pl.DataFrame],
    *,
    sensors: Sequence[SensorType],
    include_orbit: bool,
) -> dict[tuple[int, SensorType], _SensorFrameIndex]:
    indices: dict[tuple[int, SensorType], _SensorFrameIndex] = {}
    for sample_id, sample_frames in frames_by_sample.items():
        for sensor in sensors:
            sensor_frames = sample_frames.filter(pl.col("sensor") == str(sensor))
            if sensor_frames.is_empty():
                continue
            py_dates = sensor_frames["date"].to_list()
            dates_ord = np.array([d.toordinal() for d in py_dates], dtype=np.int64)
            time_indices = sensor_frames["t"].to_numpy().astype(np.int64, copy=False)
            orbits: NDArray[np.int64] | None = None
            orbit_valid: NDArray[np.bool_] | None = None
            directions: list[str | None] | None = None
            if include_orbit and sensor is SensorType.S1:
                raw_orbits = sensor_frames["orbit"].to_list()
                orbit_valid = np.array([o is not None for o in raw_orbits], dtype=np.bool_)
                orbits = np.array([0 if o is None else int(o) for o in raw_orbits], dtype=np.int64)
                directions = sensor_frames["direction"].to_list()
            indices[(sample_id, sensor)] = _SensorFrameIndex(
                dates_ord=dates_ord,
                py_dates=py_dates,
                time_indices=time_indices,
                orbits=orbits,
                orbit_valid=orbit_valid,
                directions=directions,
            )
    return indices


def _partition_by_sample_id(frames: pl.DataFrame) -> dict[int, pl.DataFrame]:
    """Index a metadata table by sample ID."""
    if frames.is_empty() or "sample_id" not in frames.columns:
        return {}

    return {
        int(sample_id[0]): sample_frames
        for sample_id, sample_frames in frames.partition_by("sample_id", as_dict=True).items()
    }


def _to_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def _subtract_years(value: date, years: int) -> date:
    target_year = value.year - years
    if value.month == 2 and value.day == 29:
        return value.replace(year=target_year, day=28)
    return value.replace(year=target_year)


def load_sensor_arrays(
    *,
    patch_store: PatchGroup,
    sensor: SensorType,
    time_indices: list[int],
    image_size: int | None = None,
    s2_interpolation_mode: Literal["bilinear", "bicubic"] = "bilinear",
    view_index: int = 0,
) -> torch.Tensor:
    """Load one physical sensor timeline from a sample Rumi group or legacy Zarr group.

    Args:
        patch_store: Open sample Rumi group or Zarr group.
        sensor: Physical sensor to load.
        time_indices: Indices into the sensor's stored time axis (``t``).
        image_size: Optional final 10 m center crop size.
        s2_interpolation_mode: Interpolation mode used when reconstructing S2 at
            the 10 m grid.
        view_index: Precomputed embedding view index. Ignored for physical arrays.

    Returns:
        Float tensor with shape ``time, channel, height, width``.
    """
    if patch_store.attrs.get("data_kind") == EMBEDDING_DATASET_FORMAT:
        if isinstance(patch_store, RumiSampleGroup):
            if view_index != 0:
                raise IndexError(
                    f"Embedding view_index={view_index} is outside [0, 1) for sensor {str(sensor)!r}."
                )
            return load_rumi_array(
                patch_store,
                array_name=sensor,
                time_indices=time_indices,
                image_size=image_size,
            )
        from src.data.components.legacy_zarr import load_zarr_embedding_array

        return load_zarr_embedding_array(
            patch_store,
            sensor=sensor,
            time_indices=time_indices,
            image_size=image_size,
            view_index=view_index,
        )
    if view_index != 0:
        raise ValueError("Physical sensor arrays only provide view_index=0.")

    if isinstance(patch_store, RumiSampleGroup):
        arrays = [
            load_rumi_array(
                patch_store,
                array_name=array_name,
                time_indices=time_indices,
                image_size=_native_image_size(image_size, array_name),
            )
            for array_name in SENSOR_ARRAYS[sensor]
        ]
    else:
        from src.data.components.legacy_zarr import load_zarr_array

        arrays = [
            load_zarr_array(
                patch_store,
                array_name=array_name,
                time_indices=time_indices,
                image_size=_native_image_size(image_size, array_name),
            )
            for array_name in SENSOR_ARRAYS[sensor]
        ]
    if sensor is SensorType.S1:
        return arrays[0]

    target_size = arrays[0].shape[-2:]
    s2_10m, s2_20m, s2_60m = [
        values
        if values.shape[-2:] == target_size
        else F.interpolate(
            values,
            size=target_size,
            mode=s2_interpolation_mode,
            align_corners=False,
        )
        for values in arrays
    ]
    return torch.cat(
        (
            s2_60m[:, :1],  # B01
            s2_10m[:, :3],  # B02, B03, B04
            s2_20m[:, :3],  # B05, B06, B07
            s2_10m[:, 3:],  # B08
            s2_20m[:, 3:4],  # B8A
            s2_60m[:, 1:],  # B09
            s2_20m[:, 4:],  # B11, B12
        ),
        dim=1,
    )


def _native_image_size(
    image_size: int | None,
    array_name: SensorWithGSD,
) -> int | None:
    if image_size is None:
        return None

    return ceil(image_size / array_scale(array_name))


def _center_crop_slices(
    *,
    array_name: str,
    array_shape: tuple[int, ...],
    image_size: int | None,
) -> tuple[slice, slice]:
    height, width = array_shape[-2:]
    if image_size is None:
        return slice(None), slice(None)

    if image_size > height or image_size > width:
        raise ValueError(
            f"image_size {image_size} exceeds spatial shape {(height, width)!r} "
            f"for sensor array {array_name!r}."
        )
    center_height = height // 2
    center_width = width // 2
    top = center_height - image_size // 2
    left = center_width - image_size // 2
    return slice(top, top + image_size), slice(left, left + image_size)


def _slice_length(value: slice, dimension: int) -> int:
    start, stop, step = value.indices(dimension)
    return len(range(start, stop, step))


def _parse_normalization_stats(
    configured: Mapping[str, Mapping[str, NormalizationValue]] | None,
    *,
    required_sensor_types: set[SensorType],
) -> dict[SensorType, NormalizationStats]:
    if configured is None:
        return {}

    parsed: dict[SensorType, NormalizationStats] = {}
    for sensor_name, values in configured.items():
        try:
            sensor_type = SensorType(sensor_name)
        except ValueError as error:
            raise ValueError(f"Unknown normalization sensor type {sensor_name!r}.") from error

        if set(values) != {"mean", "std"}:
            raise ValueError(
                f"Normalization statistics for {sensor_name!r} must contain only 'mean' and 'std'."
            )
        mean = torch.as_tensor(values["mean"], dtype=torch.float32)
        std = torch.as_tensor(values["std"], dtype=torch.float32)
        expected_channels = len(S1_BANDS if sensor_type is SensorType.S1 else S2_BANDS)
        if mean.ndim > 1 or std.ndim > 1 or mean.shape != std.shape:
            raise ValueError(
                f"Normalization mean and standard deviation for {sensor_name!r} "
                "must be equally shaped scalars or one-dimensional lists."
            )
        if mean.ndim == 1 and mean.numel() != expected_channels:
            raise ValueError(
                f"Normalization statistics for {sensor_name!r} require "
                f"{expected_channels} band values, got {mean.numel()}."
            )
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError(
                f"Normalization statistics for {sensor_name!r} require a finite mean "
                "and a finite, positive standard deviation."
            )
        if mean.ndim == 1:
            mean = mean[:, None, None]
            std = std[:, None, None]
        parsed[sensor_type] = NormalizationStats(mean=mean, std=std)

    missing = required_sensor_types - parsed.keys()
    if missing:
        names = ", ".join(sorted(str(sensor) for sensor in missing))
        raise ValueError(f"Missing normalization statistics for configured sensor types: {names}.")
    return parsed
