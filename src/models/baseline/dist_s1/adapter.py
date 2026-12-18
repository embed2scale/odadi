from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite

import numpy as np
import polars as pl
import torch
from jaxtyping import Float

from src.data.components.sample import DisforBatch, TimeSeriesBatch
from src.data.components.sensors import S1_BANDS
from src.models.baseline.dist_s1.engine import (
    FIRST_HIGH_CONFIDENCE_STATUS,
    FIRST_LOW_CONFIDENCE_STATUS,
    NODATA_STATUS,
    DistS1InferenceParameters,
    DistS1Result,
    NormalParameterEstimator,
    run_dist_s1_sample,
)


@dataclass(frozen=True)
class DistS1AdapterParameters:
    """Temporal curation parameters matching DIST-S1 multi-window enumeration."""

    max_pre_images_per_window: tuple[int, ...] = (4, 3, 3)
    min_pre_images: int = 1


@dataclass(frozen=True)
class DistS1SampleInput:
    """One DISFOR target converted to DIST-S1 baseline and post-image inputs."""

    sample_id: int
    target_date: date
    target_orbit: int
    target_direction: str | None
    baseline_dates: tuple[date, ...]
    baseline_db: Float[torch.Tensor, "baseline 2 height width"]  # noqa: F722
    post_db: Float[torch.Tensor, "2 height width"]  # noqa: F722
    target_id: int
    target_time: float


@dataclass(frozen=True)
class DistS1BatchInputs:
    """Curated DIST-S1 inputs and samples skipped for insufficient history."""

    samples: tuple[DistS1SampleInput, ...]
    skipped_sample_ids: tuple[int, ...]

    @property
    def processed_samples(self) -> int:
        """Return the number of targets with enough baseline observations."""
        return len(self.samples)

    @property
    def skipped_samples(self) -> int:
        """Return the number of targets without enough baseline observations."""
        return len(self.skipped_sample_ids)


@dataclass(frozen=True)
class BatchDistS1Output:
    """Prediction rows and accounting for one processed windowed batch."""

    rows: tuple[dict[str, object], ...]
    processed_samples: int
    skipped_samples: int
    low_confidence_alerts: int
    high_confidence_alerts: int
    nodata_samples: int

    @property
    def metrics(self) -> dict[str, int]:
        """Return counters accumulated by the shared baseline runner."""
        return {
            "processed_samples": self.processed_samples,
            "skipped_samples": self.skipped_samples,
            "low_confidence_alerts": self.low_confidence_alerts,
            "high_confidence_alerts": self.high_confidence_alerts,
            "nodata_samples": self.nodata_samples,
        }


def dist_s1_inputs_from_batch(
    batch: DisforBatch,
    *,
    parameters: DistS1AdapterParameters | None = None,
) -> DistS1BatchInputs:
    """Convert a standard windowed DISFOR batch to DIST-S1 model inputs.

    Each yearly window is capped independently by keeping its most recent
    acquisitions. The retained windows are then sorted into one chronological
    baseline. Samples with less than ``min_pre_images`` are reported as skipped;
    malformed batch structure fails fast.

    Args:
        batch: Collated windowed DISFOR batch configured for S1 target frames.
        parameters: Multi-window acquisition caps and minimum baseline length.

    Returns:
        Curated sample inputs plus identifiers skipped for insufficient history.
    """
    parameters = DistS1AdapterParameters() if parameters is None else parameters
    _validate_parameters(parameters)
    samples = batch.samples
    batch_size = batch.batch_size
    _validate_batch_metadata(batch)
    if "s1" not in samples.sensors:
        raise ValueError("DisforBatch does not contain sensor 's1'.")

    s1 = samples.sensors["s1"]
    if len(s1.yearly) != len(parameters.max_pre_images_per_window):
        raise ValueError(
            "DIST-S1 expects one yearly window per max_pre_images_per_window value; "
            f"got {len(s1.yearly)} windows and "
            f"{len(parameters.max_pre_images_per_window)} caps."
        )
    _validate_series_batch(s1.recent, batch_size=batch_size, name="recent S1")
    for window_index, window in enumerate(s1.yearly):
        _validate_series_batch(
            window,
            batch_size=batch_size,
            name=f"yearly S1 window {window_index}",
        )

    curated: list[DistS1SampleInput] = []
    skipped_sample_ids: list[int] = []
    for sample_index in range(batch_size):
        sample_id = int(samples.sample_ids[sample_index].item())
        target_ordinal = int(samples.target_dates[sample_index].item())
        target_orbit = samples.target_orbits[sample_index]
        if target_orbit is None:
            raise ValueError(f"DIST-S1 sample {sample_id} is missing its target orbit.")

        post_db = _target_frame(
            s1.recent,
            sample_index=sample_index,
            target_ordinal=target_ordinal,
            sample_id=sample_id,
        )
        baseline_dates, baseline_db = _baseline_frames(
            s1.yearly,
            sample_index=sample_index,
            caps=parameters.max_pre_images_per_window,
        )
        if len(baseline_dates) < parameters.min_pre_images:
            skipped_sample_ids.append(sample_id)
            continue

        curated.append(
            DistS1SampleInput(
                sample_id=sample_id,
                target_date=date.fromordinal(target_ordinal),
                target_orbit=target_orbit,
                target_direction=samples.target_directions[sample_index],
                baseline_dates=baseline_dates,
                baseline_db=baseline_db,
                post_db=post_db,
                target_id=int(batch.targets.disturbance_ids[sample_index].item()),
                target_time=float(batch.targets.time_since_last_event[sample_index].item()),
            )
        )

    return DistS1BatchInputs(
        samples=tuple(curated),
        skipped_sample_ids=tuple(skipped_sample_ids),
    )


def dist_s1_rows_for_batch(
    batch: DisforBatch,
    *,
    model: torch.nn.Module,
    inference_parameters: DistS1InferenceParameters,
    adapter_parameters: DistS1AdapterParameters | None = None,
    no_disturbance_class_id: int,
    estimate_normal_parameters: NormalParameterEstimator | None = None,
) -> BatchDistS1Output:
    """Run DIST-S1 for each viable target and return evaluation-compatible rows."""
    inputs = dist_s1_inputs_from_batch(batch, parameters=adapter_parameters)
    rows: list[dict[str, object]] = []
    low_confidence_alerts = 0
    high_confidence_alerts = 0
    nodata_samples = 0
    for sample in inputs.samples:
        result = run_dist_s1_sample(
            sample,
            model=model,
            parameters=inference_parameters,
            estimate_normal_parameters=estimate_normal_parameters,
        )
        row = prediction_row_for_result(
            sample=sample,
            result=result,
            inference_parameters=inference_parameters,
            no_disturbance_class_id=no_disturbance_class_id,
        )
        status = int(row["dist_s1_alert_status"])
        low_confidence_alerts += int(status == FIRST_LOW_CONFIDENCE_STATUS)
        high_confidence_alerts += int(status == FIRST_HIGH_CONFIDENCE_STATUS)
        nodata_samples += int(status == NODATA_STATUS)
        rows.append(row)

    return BatchDistS1Output(
        rows=tuple(rows),
        processed_samples=inputs.processed_samples,
        skipped_samples=inputs.skipped_samples,
        low_confidence_alerts=low_confidence_alerts,
        high_confidence_alerts=high_confidence_alerts,
        nodata_samples=nodata_samples,
    )


def prediction_row_for_result(
    *,
    sample: DistS1SampleInput,
    result: DistS1Result,
    inference_parameters: DistS1InferenceParameters,
    no_disturbance_class_id: int,
) -> dict[str, object]:
    """Build one center-pixel prediction row from a spatial DIST-S1 result."""
    if result.metric.ndim != 2 or result.alert_status.shape != result.metric.shape:
        raise ValueError("DIST-S1 metric and alert status must be same-shaped 2D arrays.")
    center_y = result.metric.shape[0] // 2
    center_x = result.metric.shape[1] // 2
    metric = float(result.metric[center_y, center_x])
    status = int(result.alert_status[center_y, center_x])
    if status not in {
        0,
        FIRST_LOW_CONFIDENCE_STATUS,
        FIRST_HIGH_CONFIDENCE_STATUS,
        NODATA_STATUS,
    }:
        raise ValueError(f"Unsupported per-acquisition DIST-S1 alert status {status}.")
    detected = status in {FIRST_LOW_CONFIDENCE_STATUS, FIRST_HIGH_CONFIDENCE_STATUS}
    disturbance_score = (
        0.0
        if not isfinite(metric)
        else float(np.clip(metric / inference_parameters.high_confidence_threshold, 0.0, 1.0))
    )
    target_id, target_name = _binary_target(
        disturbance_id=sample.target_id,
        no_disturbance_class_id=no_disturbance_class_id,
    )
    return {
        "sample_id": sample.sample_id,
        "date": sample.target_date,
        "sensor": "s1",
        "target_id": target_id,
        "target": target_name,
        "target_time": sample.target_time,
        "pred_time": 0.0 if detected else float("inf"),
        "proba_no_disturbance": 1.0 - disturbance_score,
        "proba_disturbance": disturbance_score,
        "dist_s1_metric": None if not isfinite(metric) else metric,
        "dist_s1_alert_status": status,
        "dist_s1_detected": detected,
        "dist_s1_baseline_observations": len(sample.baseline_dates),
        "dist_s1_target_orbit": sample.target_orbit,
        "dist_s1_target_direction": sample.target_direction,
    }


def prediction_schema() -> dict[str, pl.DataType]:
    """Return the parquet schema for DIST-S1 prediction rows."""
    return {
        "sample_id": pl.Int64,
        "date": pl.Date,
        "sensor": pl.String,
        "target_id": pl.Int64,
        "target": pl.String,
        "target_time": pl.Float64,
        "pred_time": pl.Float64,
        "proba_no_disturbance": pl.Float64,
        "proba_disturbance": pl.Float64,
        "dist_s1_metric": pl.Float64,
        "dist_s1_alert_status": pl.Int64,
        "dist_s1_detected": pl.Boolean,
        "dist_s1_baseline_observations": pl.Int64,
        "dist_s1_target_orbit": pl.Int64,
        "dist_s1_target_direction": pl.String,
    }


def _validate_parameters(parameters: DistS1AdapterParameters) -> None:
    caps = parameters.max_pre_images_per_window
    if not caps or any(cap <= 0 for cap in caps):
        raise ValueError("max_pre_images_per_window must contain positive integers.")
    if parameters.min_pre_images <= 0:
        raise ValueError("min_pre_images must be positive.")
    if parameters.min_pre_images > sum(caps):
        raise ValueError("min_pre_images cannot exceed the total configured baseline capacity.")


def _validate_batch_metadata(batch: DisforBatch) -> None:
    samples = batch.samples
    batch_size = batch.batch_size
    metadata = {
        "target_sensors": samples.target_sensors,
        "target_orbits": samples.target_orbits,
        "target_directions": samples.target_directions,
    }
    for name, values in metadata.items():
        if len(values) != batch_size:
            raise ValueError(f"{name} has {len(values)} entries for batch size {batch_size}.")
    if any(sensor != "s1" for sensor in samples.target_sensors):
        raise ValueError("DIST-S1 requires every target frame to come from sensor 's1'.")


def _validate_series_batch(series: TimeSeriesBatch, *, batch_size: int, name: str) -> None:
    if series.values.ndim != 5:
        raise ValueError(
            f"{name} values must have shape batch/time/channel/height/width, "
            f"got {tuple(series.values.shape)}."
        )
    if series.values.shape[0] != batch_size:
        raise ValueError(
            f"{name} has batch dimension {series.values.shape[0]}, expected {batch_size}."
        )
    if series.values.shape[2] != len(S1_BANDS):
        raise ValueError(
            f"{name} must contain the {len(S1_BANDS)} DISFOR S1 bands {S1_BANDS}, "
            f"got {series.values.shape[2]} channels."
        )
    expected_temporal_shape = series.values.shape[:2]
    if series.dates.shape != expected_temporal_shape:
        raise ValueError(
            f"{name} dates shape {tuple(series.dates.shape)} does not match "
            f"values shape {tuple(expected_temporal_shape)}."
        )
    if series.valid_mask.shape != expected_temporal_shape:
        raise ValueError(
            f"{name} valid mask shape {tuple(series.valid_mask.shape)} does not match "
            f"values shape {tuple(expected_temporal_shape)}."
        )
    if not torch.is_floating_point(series.values):
        raise ValueError(f"{name} values must be floating point.")


def _target_frame(
    recent: TimeSeriesBatch,
    *,
    sample_index: int,
    target_ordinal: int,
    sample_id: int,
) -> torch.Tensor:
    matching = recent.valid_mask[sample_index] & (recent.dates[sample_index] == target_ordinal)
    matching_indices = torch.nonzero(matching, as_tuple=False).flatten()
    if matching_indices.numel() != 1:
        raise ValueError(
            f"DIST-S1 sample {sample_id} requires exactly one S1 frame on its target date, "
            f"found {matching_indices.numel()}."
        )
    return recent.values[sample_index, int(matching_indices.item())]


def _baseline_frames(
    windows: list[TimeSeriesBatch],
    *,
    sample_index: int,
    caps: tuple[int, ...],
) -> tuple[tuple[date, ...], torch.Tensor]:
    selected_dates: list[torch.Tensor] = []
    selected_values: list[torch.Tensor] = []
    for window, cap in zip(windows, caps, strict=True):
        valid = window.valid_mask[sample_index]
        dates = window.dates[sample_index, valid]
        values = window.values[sample_index, valid]
        if dates.numel() > 1 and bool(torch.any(dates[1:] < dates[:-1])):
            raise ValueError("DIST-S1 yearly window dates must be chronological.")
        selected_dates.append(dates[-cap:])
        selected_values.append(values[-cap:])

    all_dates = torch.cat(selected_dates)
    all_values = torch.cat(selected_values)
    if all_dates.numel() == 0:
        empty_dates: tuple[date, ...] = ()
        return empty_dates, all_values

    order = torch.argsort(all_dates)
    sorted_ordinals = all_dates[order].detach().cpu().tolist()
    return (
        tuple(date.fromordinal(int(ordinal)) for ordinal in sorted_ordinals),
        all_values[order],
    )


def _binary_target(*, disturbance_id: int, no_disturbance_class_id: int) -> tuple[int, str]:
    if disturbance_id == no_disturbance_class_id:
        return 0, "no_disturbance"
    if disturbance_id < 0:
        return disturbance_id, "ignore"
    return 1, "disturbance"
