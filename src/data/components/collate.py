from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
from torch.nn.utils.rnn import pad_sequence

from src.data.components.labels import LabelTarget
from src.data.components.sample import (
    DenseTimeSeriesBatch,
    DenseTimeSeriesSample,
    DisforBatch,
    FullTimeSeriesBatch,
    FullTimeSeriesSample,
    Sample,
    SampleBatch,
    SensorTimeSeriesBatch,
    SingleImageBatch,
    SingleImageSample,
    TimeSeries,
    TimeSeriesBatch,
)
from src.data.components.target import TargetBatch


def collate_disfor(items: Sequence[Mapping[str, Any]]) -> DisforBatch:
    """Pad variable-length DISFOR samples into one tensor batch.

    Dates are represented by their proleptic Gregorian ordinals. Padded dates and
    values are zero; ``valid_mask`` identifies the actual acquisitions.

    Args:
        items: Dataset items returned by ``DisforDataset.__getitem__``.

    Returns:
        Batched samples, targets, and source-frame sensor metadata.

    Raises:
        ValueError: If the batch is empty or samples have inconsistent structures.
    """
    if not items:
        raise ValueError("Cannot collate an empty DISFOR batch.")

    samples = [cast(Sample, item["sample"]) for item in items]
    if any(sample.target_sensor is None for sample in samples):
        raise ValueError("All collated samples must define a target sensor.")
    sensor_names = list(samples[0].sensors)
    expected_sensor_names = set(sensor_names)
    for sample in samples[1:]:
        if set(sample.sensors) != expected_sensor_names:
            raise ValueError("All samples in a batch must contain the same sensors.")

    batched_sensors: dict[str, SensorTimeSeriesBatch] = {}
    for sensor_name in sensor_names:
        sensor_series = [sample.sensors[sensor_name] for sample in samples]
        yearly_count = len(sensor_series[0].yearly)
        if any(len(series.yearly) != yearly_count for series in sensor_series[1:]):
            raise ValueError("All samples in a batch must have the same yearly context count.")
        batched_sensors[sensor_name] = SensorTimeSeriesBatch(
            recent=_collate_timeseries([series.recent for series in sensor_series]),
            yearly=[
                _collate_timeseries([series.yearly[index] for series in sensor_series])
                for index in range(yearly_count)
            ],
        )

    targets = [cast(LabelTarget, item["target"]) for item in items]
    return DisforBatch(
        samples=SampleBatch(
            sample_ids=torch.tensor([sample.sample_id for sample in samples], dtype=torch.long),
            target_dates=torch.tensor(
                [sample.target_date.toordinal() for sample in samples], dtype=torch.long
            ),
            target_sensors=[cast(str, sample.target_sensor) for sample in samples],
            target_orbits=[sample.target_orbit for sample in samples],
            target_directions=[sample.target_direction for sample in samples],
            sensors=batched_sensors,
        ),
        targets=TargetBatch(
            disturbance_ids=torch.tensor(
                [target["disturbance_id"] for target in targets], dtype=torch.long
            ),
            time_since_last_event=torch.tensor(
                [target["time_since_last_event"] for target in targets], dtype=torch.float32
            ),
            last_event_starts=torch.tensor(
                [target["last_event_start"] for target in targets], dtype=torch.float32
            ),
            last_event_ends=torch.tensor(
                [target["last_event_end"] for target in targets], dtype=torch.float32
            ),
            revegetalisation_states=torch.tensor(
                [target["revegetalisation_state"] for target in targets], dtype=torch.long
            ),
            is_period=torch.tensor([target["is_period"] for target in targets], dtype=torch.bool),
        ),
    )


def collate_single_image(items: Sequence[Mapping[str, Any]]) -> SingleImageBatch:
    """Stack single-image DISFOR samples into one tensor batch.

    Args:
        items: Dataset items returned by ``SingleImageDataset.__getitem__``.

    Returns:
        Batched images, frame metadata, and resolved targets.
    """
    if not items:
        raise ValueError("Cannot collate an empty single-image batch.")

    samples = [cast(SingleImageSample, item["sample"]) for item in items]
    targets = [cast(LabelTarget, item["target"]) for item in items]
    return SingleImageBatch(
        sample_ids=torch.tensor([sample.sample_id for sample in samples], dtype=torch.long),
        dates=torch.tensor([sample.date.toordinal() for sample in samples], dtype=torch.long),
        sensors=[sample.sensor for sample in samples],
        values=torch.stack([sample.values for sample in samples]),
        targets=_collate_targets(targets),
    )


def collate_full_timeseries(items: Sequence[Mapping[str, Any]]) -> FullTimeSeriesBatch:
    """Pad complete full-timeline samples into one tensor batch.

    Args:
        items: Dataset items returned by ``FullTimeSeriesDataset.__getitem__``.

    Returns:
        Batched full timelines with per-sample labels kept as Python metadata.
    """
    if not items:
        raise ValueError("Cannot collate an empty full-timeseries batch.")

    samples = [cast(FullTimeSeriesSample, item["sample"]) for item in items]
    sensor_names = list(samples[0].sensors)
    expected_sensor_names = set(sensor_names)
    for sample in samples[1:]:
        if set(sample.sensors) != expected_sensor_names:
            raise ValueError("All samples in a batch must contain the same sensors.")

    return FullTimeSeriesBatch(
        sample_ids=torch.tensor([sample.sample_id for sample in samples], dtype=torch.long),
        sensors={
            sensor_name: _collate_timeseries([sample.sensors[sensor_name] for sample in samples])
            for sensor_name in sensor_names
        },
        labels=[sample.labels for sample in samples],
    )


def _collate_targets(targets: Sequence[LabelTarget]) -> TargetBatch:
    return TargetBatch(
        disturbance_ids=torch.tensor(
            [target["disturbance_id"] for target in targets], dtype=torch.long
        ),
        time_since_last_event=torch.tensor(
            [target["time_since_last_event"] for target in targets], dtype=torch.float32
        ),
        last_event_starts=torch.tensor(
            [target["last_event_start"] for target in targets], dtype=torch.float32
        ),
        last_event_ends=torch.tensor(
            [target["last_event_end"] for target in targets], dtype=torch.float32
        ),
        revegetalisation_states=torch.tensor(
            [target["revegetalisation_state"] for target in targets], dtype=torch.long
        ),
        is_period=torch.tensor([target["is_period"] for target in targets], dtype=torch.bool),
    )


def collate_dense_timeseries(items: Sequence[DenseTimeSeriesSample]) -> DenseTimeSeriesBatch:
    """Pad dense sequences, keeping flattened targets in sequence/date order.

    Args:
        items: Dense dataset samples, with separate image tensors per sensor.

    Returns:
        Chronological metadata, padded sensor timelines, and supervised targets.
    """
    if not items:
        raise ValueError("Cannot collate an empty dense-timeseries batch.")
    sensor_names = list(items[0].sensors)
    if any(list(item.sensors) != sensor_names for item in items):
        raise ValueError("All dense samples must contain sensors in the same order.")
    if any(len(item.targets) != int(item.supervision_mask.sum()) for item in items):
        raise ValueError("Dense targets must match the supervised acquisition count.")
    dates = pad_sequence([item.dates for item in items], batch_first=True)
    lengths = torch.tensor([item.dates.numel() for item in items])
    return DenseTimeSeriesBatch(
        sample_ids=torch.tensor([item.sample_id for item in items], dtype=torch.long),
        sensors={
            name: _collate_timeseries([item.sensors[name] for item in items])
            for name in sensor_names
        },
        dates=dates,
        valid_mask=torch.arange(dates.shape[1]).unsqueeze(0) < lengths.unsqueeze(1),
        sensor_ids=pad_sequence(
            [item.sensor_ids for item in items], batch_first=True, padding_value=-1
        ),
        sensor_indices=pad_sequence(
            [item.sensor_indices for item in items], batch_first=True, padding_value=-1
        ),
        prior_year_indices=pad_sequence(
            [item.prior_year_indices for item in items], batch_first=True, padding_value=-1
        ),
        supervision_mask=pad_sequence([item.supervision_mask for item in items], batch_first=True),
        targets=_collate_targets([target for item in items for target in item.targets]),
    )


def _collate_timeseries(series: Sequence[TimeSeries]) -> TimeSeriesBatch:
    values = pad_sequence([item.values for item in series], batch_first=True)
    lengths = torch.tensor([len(item.dates) for item in series], dtype=torch.long)
    valid_mask = torch.arange(values.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    dates = pad_sequence(
        [
            torch.tensor([value.toordinal() for value in item.dates], dtype=torch.long)
            for item in series
        ],
        batch_first=True,
    )
    return TimeSeriesBatch(dates=dates, values=values, valid_mask=valid_mask)
