from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl
import torch
from torch.utils.data import Dataset

from src.data.components.disfor_dataset import (
    NormalizationValue,
    _parse_normalization_stats,
    _sampling_weights,
    load_sensor_arrays,
)
from src.data.components.labels import (
    LabelTarget,
    targets_for_dates,
)
from src.data.components.patch_store import PatchGroup, open_patch_group
from src.data.components.sample import FullTimeSeriesSample, SingleImageSample, TimeSeries
from src.data.components.sensors import SensorType


class SingleImageDataset(Dataset[dict[str, Any]]):
    """Frame-indexed DISFOR dataset that loads one physical sensor image."""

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
        image_size: int | None = None,
        normalization_stats: Mapping[str, Mapping[str, NormalizationValue]] | None = None,
        transform: Callable[[SingleImageSample], SingleImageSample] | None = None,
        s2_interpolation_mode: Literal["bilinear", "bicubic"] = "bilinear",
        num_views: int = 1,
    ) -> None:
        self.data_root = Path(data_root)
        self.frames = frames.filter(pl.col("sensor").is_in([str(sensor) for sensor in sensors]))
        self.frames = self.frames.sort(["sample_id", "date", "sensor", "t"])
        self.labels = labels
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
        if image_size is not None and image_size <= 0:
            raise ValueError("image_size must be positive.")
        self.image_size = image_size
        self.s2_interpolation_mode = s2_interpolation_mode
        if num_views <= 0:
            raise ValueError("num_views must be positive.")
        self.num_views = num_views
        self.normalization_stats = _parse_normalization_stats(
            normalization_stats,
            required_sensor_types=set(sensors),
        )
        self.transform = transform
        self.target_metadata = targets_for_dates(
            self.labels,
            self.frames,
            disturbance_label_id_map=self.disturbance_label_id_map,
            revegetalisation_label_id_map=self.revegetalisation_label_id_map,
            no_disturbance_class_id=self.no_disturbance_class_id,
            ignored_label_codes=self.ignored_label_codes,
            filtered_label_codes=self.filtered_label_codes,
        )

    def __len__(self) -> int:
        """Return the number of physical frames."""
        return self.target_metadata.height * self.num_views

    def sampling_weights(self, alpha: float) -> torch.Tensor:
        """Return per-image inverse-frequency weights for disturbance classes.

        Args:
            alpha: Exponent applied to inverse class frequency. ``0`` produces
                uniform weights, ``1`` produces inverse-frequency weights.

        Returns:
            Float tensor with one weight per physical frame.
        """
        return _sampling_weights(self.target_metadata, alpha).repeat(self.num_views)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one physical image, metadata, and resolved targets."""
        if index < 0 or index >= len(self):
            raise IndexError(index)
        base_num_samples = self.target_metadata.height
        frame = self.target_metadata.row(index % base_num_samples, named=True)
        view_index = index // base_num_samples
        sample = self.load_image(
            sample_id=frame["sample_id"],
            sensor=frame["sensor"],
            t=frame["t"],
            frame_date=frame["date"],
            view_index=view_index,
        )
        return {"sample": sample, "target": _target_from_row(frame)}

    def load_image(
        self,
        *,
        sample_id: int,
        sensor: str | SensorType,
        t: int,
        frame_date: object,
        view_index: int = 0,
    ) -> SingleImageSample:
        """Load one image from a sample's physical sensor timeline."""
        sensor_type = SensorType(sensor)
        with open_patch_group(self.data_root, int(sample_id)) as patch_store:
            values = load_sensor_arrays(
                patch_store=patch_store,
                sensor=sensor_type,
                time_indices=[int(t)],
                image_size=self.image_size,
                s2_interpolation_mode=self.s2_interpolation_mode,
                view_index=view_index,
            )
        if stats := self.normalization_stats.get(sensor_type):
            stats.apply_inplace(values)
        sample = SingleImageSample(
            sample_id=int(sample_id),
            date=_to_date(frame_date),
            sensor=str(sensor_type),
            values=values[0],
        )
        return self.transform(sample) if self.transform is not None else sample


class FullTimeSeriesDataset(Dataset[dict[str, FullTimeSeriesSample]]):
    """Sample-indexed DISFOR dataset that loads complete sensor timelines."""

    def __init__(
        self,
        *,
        data_root: str | Path,
        frames: pl.DataFrame,
        labels: pl.DataFrame,
        sensors: list[SensorType],
        image_size: int | None = None,
        normalization_stats: Mapping[str, Mapping[str, NormalizationValue]] | None = None,
        transform: Callable[[FullTimeSeriesSample], FullTimeSeriesSample] | None = None,
        s2_interpolation_mode: Literal["bilinear", "bicubic"] = "bilinear",
        num_views: int = 1,
    ) -> None:
        self.data_root = Path(data_root)
        self.frames = frames.sort(["sample_id", "sensor", "date", "t"])
        self.labels = labels
        self.sensors = sensors
        if image_size is not None and image_size <= 0:
            raise ValueError("image_size must be positive.")
        self.image_size = image_size
        self.s2_interpolation_mode = s2_interpolation_mode
        if num_views <= 0:
            raise ValueError("num_views must be positive.")
        self.num_views = num_views
        self.normalization_stats = _parse_normalization_stats(
            normalization_stats,
            required_sensor_types=set(sensors),
        )
        self.transform = transform
        self.frames_by_sample = _partition_by_sample_id(self.frames)
        self.labels_by_sample = _partition_by_sample_id(self.labels)
        self.sample_ids = sorted(self.frames_by_sample)

    def __len__(self) -> int:
        """Return the number of samples with at least one configured frame."""
        return len(self.sample_ids) * self.num_views

    def __getitem__(self, index: int) -> dict[str, FullTimeSeriesSample]:
        """Load complete configured sensor timelines for one sample."""
        if index < 0 or index >= len(self):
            raise IndexError(index)
        sample_count = len(self.sample_ids)
        sample_id = self.sample_ids[index % sample_count]
        view_index = index // sample_count
        sample = self.load_sample(sample_id, view_index=view_index)
        return {"sample": sample}

    def load_sample(self, sample_id: int, *, view_index: int = 0) -> FullTimeSeriesSample:
        """Load complete configured sensor timelines for ``sample_id``.

        Args:
            sample_id: DISFOR sample identifier.
            view_index: Precomputed embedding view to load.

        Returns:
            Full timeline sample with one chronological ``TimeSeries`` per
            configured sensor.
        """
        sample_frames = self.frames_by_sample.get(sample_id)
        if sample_frames is None:
            raise KeyError(f"Unknown sample_id={sample_id}.")

        with open_patch_group(self.data_root, sample_id) as patch_store:
            sensors = {
                str(sensor): self._load_sensor_timeline(
                    patch_store=patch_store,
                    sample_frames=sample_frames,
                    sensor=sensor,
                    view_index=view_index,
                )
                for sensor in self.sensors
            }
        sample = FullTimeSeriesSample(
            sample_id=sample_id,
            sensors=sensors,
            labels=[
                dict(row)
                for row in self.labels_by_sample.get(sample_id, self.labels.head(0)).iter_rows(
                    named=True
                )
            ],
        )
        return self.transform(sample) if self.transform is not None else sample

    def _load_sensor_timeline(
        self,
        *,
        patch_store: PatchGroup,
        sample_frames: pl.DataFrame,
        sensor: SensorType,
        view_index: int,
    ) -> TimeSeries:
        sensor_frames = sample_frames.filter(pl.col("sensor") == str(sensor)).sort(["date", "t"])
        time_indices = [int(index) for index in sensor_frames["t"].to_list()]
        values = load_sensor_arrays(
            patch_store=patch_store,
            sensor=sensor,
            time_indices=time_indices,
            image_size=self.image_size,
            s2_interpolation_mode=self.s2_interpolation_mode,
            view_index=view_index,
        )
        if stats := self.normalization_stats.get(sensor):
            stats.apply_inplace(values)
        return TimeSeries(dates=sensor_frames["date"].to_list(), values=values)


def _partition_by_sample_id(frames: pl.DataFrame) -> dict[int, pl.DataFrame]:
    if frames.is_empty() or "sample_id" not in frames.columns:
        return {}
    return {
        int(sample_id[0]): sample_frames
        for sample_id, sample_frames in frames.partition_by("sample_id", as_dict=True).items()
    }


def _to_date(value: date | datetime | str | object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise TypeError(f"Expected date-like value, got {type(value).__name__}.")


def _target_from_row(row: Mapping[str, Any]) -> LabelTarget:
    return {
        "disturbance_id": int(row["disturbance_id"]),
        "time_since_last_event": float(row["time_since_last_event"]),
        "last_event_start": float(row["last_event_start"]),
        "last_event_end": float(row["last_event_end"]),
        "revegetalisation_state": int(row["revegetalisation_state"]),
        "is_period": bool(row["is_period"]),
    }
