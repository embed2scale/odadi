from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from src.data.components.sample import FullTimeSeriesBatch
from src.data.components.sensors import S2_BANDS
from src.models.baseline.adapter import (
    BaselineTargetConfig,
    labels_frame,
    prediction_time,
    targets_for_observations,
)
from src.models.baseline.adapter import (
    prediction_schema as baseline_prediction_schema,
)
from src.models.baseline.fordead.fordead import (
    FordeadParameters,
    FordeadResult,
    Sentinel2Series,
    run_fordead_timeline,
)


@dataclass(frozen=True)
class BatchFordeadOutput:
    """Rows and skip accounting for one processed batch."""

    rows: tuple[dict[str, object], ...]
    processed_samples: int
    skipped_samples: int
    flagged_alerts: int
    confirmed_alerts: int

    @property
    def metrics(self) -> dict[str, int]:
        """Return counters accumulated by the shared baseline runner."""
        return {
            "processed_samples": self.processed_samples,
            "skipped_samples": self.skipped_samples,
            "flagged_alerts": self.flagged_alerts,
            "confirmed_alerts": self.confirmed_alerts,
        }


def sentinel2_series_from_batch(
    batch: FullTimeSeriesBatch,
    *,
    sample_index: int,
) -> Sentinel2Series:
    """Extract the center-pixel Sentinel-2 series from a full timeline batch."""
    if "s2" not in batch.sensors:
        raise ValueError("FullTimeSeriesBatch does not contain sensor 's2'.")
    s2 = batch.sensors["s2"]
    valid_mask = s2.valid_mask[sample_index].detach().cpu().bool()
    dates = [
        date.fromordinal(int(raw_date))
        for raw_date, valid in zip(
            s2.dates[sample_index].detach().cpu().tolist(),
            valid_mask,
            strict=True,
        )
        if bool(valid)
    ]
    values = s2.values[sample_index, valid_mask].detach().cpu()
    if values.ndim != 4:
        raise ValueError(f"Expected S2 values with shape time/channel/height/width, got {values}.")
    if values.shape[1] < len(S2_BANDS):
        raise ValueError(
            f"S2 expects at least {len(S2_BANDS)} channels, but batch has {values.shape[1]}."
        )

    center_y = int(values.shape[2] // 2)
    center_x = int(values.shape[3] // 2)
    center_values = values[:, : len(S2_BANDS), center_y, center_x].numpy().astype(np.float64)
    return Sentinel2Series(
        dates=tuple(dates),
        values=center_values,
        band_names=S2_BANDS,
    )


def fordead_rows_for_batch(
    batch: FullTimeSeriesBatch,
    *,
    parameters: FordeadParameters,
    target_config: BaselineTargetConfig,
) -> BatchFordeadOutput:
    """Run FORDEAD on one full-timeseries batch and return prediction rows."""
    rows: list[dict[str, object]] = []
    processed_samples = 0
    skipped_samples = 0
    flagged_alerts = 0
    confirmed_alerts = 0

    sample_ids = batch.sample_ids.detach().cpu().tolist()
    for sample_index, sample_id in enumerate(sample_ids):
        try:
            series = sentinel2_series_from_batch(batch, sample_index=sample_index)
            result = run_fordead_timeline(series, parameters=parameters)
        except ValueError:
            skipped_samples += 1
            continue

        processed_samples += 1
        flagged_alerts += int(result.change_flagged is not None)
        confirmed_alerts += int(result.change_confirmed is not None)
        rows.extend(
            prediction_rows_for_result(
                sample_id=int(sample_id),
                result=result,
                labels=batch.labels[sample_index],
                target_config=target_config,
                threshold=parameters.threshold,
            )
        )

    return BatchFordeadOutput(
        rows=tuple(rows),
        processed_samples=processed_samples,
        skipped_samples=skipped_samples,
        flagged_alerts=flagged_alerts,
        confirmed_alerts=confirmed_alerts,
    )


def prediction_rows_for_result(
    *,
    sample_id: int,
    result: FordeadResult,
    labels: list[dict[str, object]],
    target_config: BaselineTargetConfig,
    threshold: float,
) -> list[dict[str, object]]:
    """Build visualization-compatible prediction rows for one FORDEAD result."""
    label_rows = labels_frame(labels)
    alert_date = result.change_flagged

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
        disturbance_probability = _instantaneous_probability(
            deviation=observation.deviation,
            threshold=threshold,
        )
        rows.append(
            {
                "sample_id": sample_id,
                "date": observation.date,
                "sensor": "s2",
                "target_id": target_id,
                "target": target_name,
                "target_time": float(target["time_since_last_event"]),
                "pred_time": prediction_time(observation.date, alert_date),
                "proba_no_disturbance": 1.0 - disturbance_probability,
                "proba_disturbance": disturbance_probability,
                "fordead_crswir": observation.crswir,
                "fordead_prediction": observation.prediction,
                "fordead_deviation": observation.deviation,
                "fordead_anomaly_flag": observation.anomaly_flag,
                "fordead_anomaly_count": observation.anomaly_count,
                "fordead_anomaly_confirmed": observation.anomaly_confirmed,
                "fordead_invalid_pixel": observation.invalid_pixel,
                "fordead_monitoring_start": result.model.monitoring_start,
                "fordead_history_observations": result.model.history_observations,
                "fordead_change_flagged_date": result.change_flagged,
                "fordead_change_confirmed_date": result.change_confirmed,
            }
        )
    return rows


def prediction_schema() -> dict[str, pl.DataType]:
    """Return the parquet schema for FORDEAD prediction rows."""
    return baseline_prediction_schema(
        {
            "fordead_crswir": pl.Float64,
            "fordead_prediction": pl.Float64,
            "fordead_deviation": pl.Float64,
            "fordead_anomaly_flag": pl.Boolean,
            "fordead_anomaly_count": pl.Int64,
            "fordead_anomaly_confirmed": pl.Boolean,
            "fordead_invalid_pixel": pl.Boolean,
            "fordead_monitoring_start": pl.Date,
            "fordead_history_observations": pl.Int64,
            "fordead_change_flagged_date": pl.Date,
            "fordead_change_confirmed_date": pl.Date,
        }
    )


def _instantaneous_probability(*, deviation: float | None, threshold: float) -> float:
    if deviation is None:
        return 0.0
    if threshold <= 0.0:
        raise ValueError(f"threshold must be positive, got {threshold}.")
    return float(np.clip(deviation / (2.0 * threshold), 0.0, 1.0))
