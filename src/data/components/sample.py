from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import torch
from jaxtyping import Bool, Float, Int

from src.data.components.labels import LabelTarget
from src.data.components.target import TargetBatch


@dataclass(frozen=True)
class TimeSeries:
    """Variable-length tensor series with acquisition-date metadata."""

    dates: list[date]
    values: Float[torch.Tensor, "time channel height width"]  # noqa: F722


@dataclass(frozen=True)
class SensorTimeSeries:
    """Recent and yearly time series for one sensor."""

    recent: TimeSeries
    yearly: list[TimeSeries]


@dataclass(frozen=True)
class Sample:
    """Input-only DISFOR sample for one sample id and target date."""

    sample_id: int
    target_date: date
    sensors: dict[str, SensorTimeSeries]
    target_sensor: str | None = None
    target_orbit: int | None = None
    target_direction: str | None = None


@dataclass(frozen=True)
class SingleImageSample:
    """Input-only DISFOR sample containing one physical sensor image."""

    sample_id: int
    date: date
    sensor: str
    values: Float[torch.Tensor, "channel height width"]  # noqa: F722


@dataclass(frozen=True)
class FullTimeSeriesSample:
    """Input-only DISFOR sample containing complete sensor timelines."""

    sample_id: int
    sensors: dict[str, TimeSeries]
    labels: list[dict[str, object]]


@dataclass(frozen=True)
class DenseTimeSeriesSample:
    """Chronological acquisitions with dense supervision and prior-year partners.

    Sensor IDs index the ordered keys of ``sensors``; sensor indices locate each
    acquisition within its sensor timeline. Targets contain only supervised
    dates, in chronological order. A prior-year index of -1 means no earlier date.
    """

    sample_id: int
    sensors: dict[str, TimeSeries]
    dates: Int[torch.Tensor, "time"]  # noqa: F821
    sensor_ids: Int[torch.Tensor, "time"]  # noqa: F821
    sensor_indices: Int[torch.Tensor, "time"]  # noqa: F821
    prior_year_indices: Int[torch.Tensor, "time"]  # noqa: F821
    supervision_mask: Bool[torch.Tensor, "time"]  # noqa: F821
    targets: list[LabelTarget]


@dataclass
class TimeSeriesBatch:
    """Padded time series and a mask identifying valid acquisitions."""

    dates: Int[torch.Tensor, "batch time"]  # noqa: F722
    values: Float[torch.Tensor, "batch time channel height width"]  # noqa: F722
    valid_mask: Bool[torch.Tensor, "batch time"]  # noqa: F722

    def pin_memory(self) -> TimeSeriesBatch:
        """Return a copy whose tensors reside in pinned CPU memory."""
        return TimeSeriesBatch(
            dates=self.dates.pin_memory(),
            values=self.values.pin_memory(),
            valid_mask=self.valid_mask.pin_memory(),
        )


@dataclass
class SensorTimeSeriesBatch:
    """Batched recent and yearly time series for one sensor."""

    recent: TimeSeriesBatch
    yearly: list[TimeSeriesBatch]

    def pin_memory(self) -> SensorTimeSeriesBatch:
        """Return a copy whose tensors reside in pinned CPU memory."""
        return SensorTimeSeriesBatch(
            recent=self.recent.pin_memory(),
            yearly=[series.pin_memory() for series in self.yearly],
        )


@dataclass
class SampleBatch:
    """Tensor batch of DISFOR model inputs."""

    sample_ids: Int[torch.Tensor, "batch"]  # noqa: F722, F821
    target_dates: Int[torch.Tensor, "batch"]  # noqa: F722, F821
    target_sensors: list[str]
    target_orbits: list[int | None]
    target_directions: list[str | None]
    sensors: dict[str, SensorTimeSeriesBatch]

    def pin_memory(self) -> SampleBatch:
        """Return a copy whose tensors reside in pinned CPU memory."""
        return SampleBatch(
            sample_ids=self.sample_ids.pin_memory(),
            target_dates=self.target_dates.pin_memory(),
            target_sensors=self.target_sensors,
            target_orbits=self.target_orbits,
            target_directions=self.target_directions,
            sensors={name: series.pin_memory() for name, series in self.sensors.items()},
        )


@dataclass
class DisforBatch:
    """Complete model input, target, and source-frame metadata batch."""

    samples: SampleBatch
    targets: TargetBatch

    @property
    def batch_size(self) -> int:
        """Return the number of samples in the batch."""
        return int(self.samples.sample_ids.shape[0])

    def pin_memory(self) -> DisforBatch:
        """Return a copy whose tensors reside in pinned CPU memory."""
        return DisforBatch(
            samples=self.samples.pin_memory(),
            targets=self.targets.pin_memory(),
        )


@dataclass
class SingleImageBatch:
    """Tensor batch of single-image DISFOR inputs."""

    sample_ids: Int[torch.Tensor, "batch"]  # noqa: F722, F821
    dates: Int[torch.Tensor, "batch"]  # noqa: F722, F821
    sensors: list[str]
    values: Float[torch.Tensor, "batch channel height width"]  # noqa: F722
    targets: TargetBatch

    @property
    def batch_size(self) -> int:
        """Return the number of samples in the batch."""
        return int(self.sample_ids.shape[0])

    def pin_memory(self) -> SingleImageBatch:
        """Return a copy whose tensors reside in pinned CPU memory."""
        return SingleImageBatch(
            sample_ids=self.sample_ids.pin_memory(),
            dates=self.dates.pin_memory(),
            sensors=self.sensors,
            values=self.values.pin_memory(),
            targets=self.targets.pin_memory(),
        )


@dataclass
class FullTimeSeriesBatch:
    """Padded batch of complete DISFOR sensor timelines."""

    sample_ids: Int[torch.Tensor, "batch"]  # noqa: F722, F821
    sensors: dict[str, TimeSeriesBatch]
    labels: list[list[dict[str, object]]]

    @property
    def batch_size(self) -> int:
        """Return the number of samples in the batch."""
        return int(self.sample_ids.shape[0])

    def pin_memory(self) -> FullTimeSeriesBatch:
        """Return a copy whose tensors reside in pinned CPU memory."""
        return FullTimeSeriesBatch(
            sample_ids=self.sample_ids.pin_memory(),
            sensors={name: series.pin_memory() for name, series in self.sensors.items()},
            labels=self.labels,
        )


@dataclass
class DenseTimeSeriesBatch:
    """Padded dense timelines and targets ordered by ``supervision_mask.nonzero()``.

    Each row is one sequence. Losses should be averaged over supervised dates
    within each row before averaging across rows. Sensor IDs index ``sensors``;
    sensor indices index that sensor's padded timeline. Padding is never supervised.
    """

    sample_ids: Int[torch.Tensor, "batch"]  # noqa: F821
    sensors: dict[str, TimeSeriesBatch]
    dates: Int[torch.Tensor, "batch time"]  # noqa: F722
    valid_mask: Bool[torch.Tensor, "batch time"]  # noqa: F722
    sensor_ids: Int[torch.Tensor, "batch time"]  # noqa: F722
    sensor_indices: Int[torch.Tensor, "batch time"]  # noqa: F722
    prior_year_indices: Int[torch.Tensor, "batch time"]  # noqa: F722
    supervision_mask: Bool[torch.Tensor, "batch time"]  # noqa: F722
    targets: TargetBatch

    @property
    def batch_size(self) -> int:
        """Return the number of sequences in the batch."""
        return int(self.sample_ids.shape[0])

    def pin_memory(self) -> DenseTimeSeriesBatch:
        """Return a copy whose tensors reside in pinned CPU memory."""
        return DenseTimeSeriesBatch(
            sample_ids=self.sample_ids.pin_memory(),
            sensors={name: series.pin_memory() for name, series in self.sensors.items()},
            dates=self.dates.pin_memory(),
            valid_mask=self.valid_mask.pin_memory(),
            sensor_ids=self.sensor_ids.pin_memory(),
            sensor_indices=self.sensor_indices.pin_memory(),
            prior_year_indices=self.prior_year_indices.pin_memory(),
            supervision_mask=self.supervision_mask.pin_memory(),
            targets=self.targets.pin_memory(),
        )
