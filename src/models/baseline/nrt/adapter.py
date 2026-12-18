from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from src.data.components.sample import FullTimeSeriesBatch
from src.data.components.sensors import S1_BANDS, S2_BANDS
from src.models.baseline.adapter import (
    BaselineTargetConfig,
    labels_frame,
    prediction_time,
    targets_for_observations,
)
from src.models.baseline.adapter import (
    prediction_schema as baseline_prediction_schema,
)
from src.models.baseline.nrt.engine import (
    NrtParameters,
    NrtResult,
    NrtSensor,
    NrtSignalSeries,
    run_nrt_timeline,
    validate_nrt_parameters,
)
from src.models.baseline.nrt.indices import (
    compute_nrt_signal,
    validate_nrt_signal_input,
)

SENSOR_BANDS: dict[NrtSensor, tuple[str, ...]] = {"s1": S1_BANDS, "s2": S2_BANDS}


@dataclass(frozen=True)
class BatchNrtOutput:
    """Rows and skip accounting for one processed batch."""

    rows: tuple[dict[str, object], ...]
    processed_samples: int
    skipped_samples: int
    confirmed_alerts: int

    @property
    def metrics(self) -> dict[str, int]:
        """Return counters accumulated by the shared baseline runner."""
        return {
            "processed_samples": self.processed_samples,
            "skipped_samples": self.skipped_samples,
            "confirmed_alerts": self.confirmed_alerts,
        }


def signal_series_from_batch(
    batch: FullTimeSeriesBatch,
    *,
    sample_index: int,
    sensor: NrtSensor,
    input_name: str,
) -> NrtSignalSeries:
    """Extract a center-pixel NRT signal from an S1 or S2 timeline batch."""
    if sensor not in batch.sensors:
        raise ValueError(f"FullTimeSeriesBatch does not contain sensor {sensor!r}.")
    sensor_series = batch.sensors[sensor]
    band_names = SENSOR_BANDS[sensor]
    valid_mask = sensor_series.valid_mask[sample_index].detach().cpu().bool()
    dates = [
        date.fromordinal(int(raw_date))
        for raw_date, valid in zip(
            sensor_series.dates[sample_index].detach().cpu().tolist(),
            valid_mask,
            strict=True,
        )
        if bool(valid)
    ]
    values = sensor_series.values[sample_index, valid_mask].detach().cpu()
    if values.ndim != 4:
        raise ValueError(
            f"Expected {sensor.upper()} values with shape time/channel/height/width, got {values}."
        )
    if values.shape[1] < len(band_names):
        raise ValueError(
            f"{sensor.upper()} expects at least {len(band_names)} channels, "
            f"but batch has {values.shape[1]}."
        )

    center_y = int(values.shape[2] // 2)
    center_x = int(values.shape[3] // 2)
    center_values = values[:, : len(band_names), center_y, center_x].numpy().astype(np.float64)
    signal = compute_nrt_signal(
        center_values,
        band_names=band_names,
        input_name=input_name,
    )
    return NrtSignalSeries(
        dates=tuple(dates),
        values=signal,
        input_name=input_name,
        green_values=None
        if sensor == "s1"
        else compute_nrt_signal(center_values, band_names=band_names, input_name="B03"),
        swir_values=None
        if sensor == "s1"
        else compute_nrt_signal(center_values, band_names=band_names, input_name="B11"),
    )


def nrt_rows_for_batch(
    batch: FullTimeSeriesBatch,
    *,
    parameters: NrtParameters,
    target_config: BaselineTargetConfig,
) -> BatchNrtOutput:
    """Run one NRT algorithm on a full-timeseries batch and return prediction rows."""
    validate_nrt_parameters(parameters)
    validate_nrt_signal_input(
        band_names=SENSOR_BANDS[parameters.sensor],
        input_name=parameters.input_name,
    )
    rows: list[dict[str, object]] = []
    processed_samples = 0
    skipped_samples = 0
    confirmed_alerts = 0

    sample_ids = batch.sample_ids.detach().cpu().tolist()
    for sample_index, sample_id in enumerate(sample_ids):
        try:
            series = signal_series_from_batch(
                batch,
                sample_index=sample_index,
                sensor=parameters.sensor,
                input_name=parameters.input_name,
            )
            result = run_nrt_timeline(series, parameters=parameters)
        except ValueError:
            skipped_samples += 1
            continue

        processed_samples += 1
        confirmed_alerts += int(result.detection_date is not None)
        rows.extend(
            prediction_rows_for_result(
                sample_id=int(sample_id),
                result=result,
                labels=batch.labels[sample_index],
                target_config=target_config,
                sensor=parameters.sensor,
                input_name=parameters.input_name,
            )
        )

    return BatchNrtOutput(
        rows=tuple(rows),
        processed_samples=processed_samples,
        skipped_samples=skipped_samples,
        confirmed_alerts=confirmed_alerts,
    )


def prediction_rows_for_result(
    *,
    sample_id: int,
    result: NrtResult,
    labels: list[dict[str, object]],
    target_config: BaselineTargetConfig,
    sensor: NrtSensor,
    input_name: str,
) -> list[dict[str, object]]:
    """Build visualization-compatible prediction rows for one NRT result."""
    label_rows = labels_frame(labels)

    rows: list[dict[str, object]] = []
    targets = targets_for_observations(
        label_rows,
        config=target_config,
        sample_id=sample_id,
        target_dates=[observation.date for observation in result.observations],
    )
    for observation, (target, target_id, target_name) in zip(
        result.observations, targets, strict=True
    ):
        rows.append(
            {
                "sample_id": sample_id,
                "date": observation.date,
                "sensor": sensor,
                "target_id": target_id,
                "target": target_name,
                "target_time": float(target["time_since_last_event"]),
                "pred_time": prediction_time(observation.date, result.detection_date),
                "proba_no_disturbance": 1.0 - observation.proba_disturbance,
                "proba_disturbance": observation.proba_disturbance,
                "nrt_algorithm": result.algorithm,
                "nrt_input": input_name,
                "nrt_value": observation.value,
                "nrt_process": observation.process,
                "nrt_boundary": observation.boundary,
                "nrt_mask": observation.mask,
                "nrt_detected": observation.detected,
                "nrt_detection_date": observation.detection_date,
                "nrt_monitoring_start": result.monitoring_start,
                "nrt_history_observations": result.history_observations,
            }
        )
    return rows


def prediction_schema() -> dict[str, pl.DataType]:
    """Return the parquet schema for NRT prediction rows."""
    return baseline_prediction_schema(
        {
            "nrt_algorithm": pl.String,
            "nrt_input": pl.String,
            "nrt_value": pl.Float64,
            "nrt_process": pl.Float64,
            "nrt_boundary": pl.Float64,
            "nrt_mask": pl.Int64,
            "nrt_detected": pl.Boolean,
            "nrt_detection_date": pl.Date,
            "nrt_monitoring_start": pl.Date,
            "nrt_history_observations": pl.Int64,
        }
    )
