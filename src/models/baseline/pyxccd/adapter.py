from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from src.data.components.sample import FullTimeSeriesBatch
from src.data.components.sensors import S2_BANDS
from src.models.baseline.pyxccd.engine import (
    InsufficientPyxccdObservationsError,
    PyxccdBreak,
    PyxccdParameters,
    PyxccdResult,
    Sentinel2Series,
    run_pyxccd_timeline,
)
from src.models.baseline.pyxccd.sccd_engine import (
    SccdParameters,
    SccdResult,
    run_sccd_timeline,
)

BASE_SCHEMA = {
    "sample_id": pl.Int64,
    "date": pl.Date,
    "sensor": pl.String,
    "pred_time": pl.Float64,
    "proba_no_disturbance": pl.Float64,
    "proba_disturbance": pl.Float64,
}


@dataclass(frozen=True)
class BatchPredictionOutput:
    """Saved prediction rows and batch metrics."""

    rows: tuple[dict[str, object], ...]
    metrics: dict[str, int]


def sentinel2_series_from_batch(
    batch: FullTimeSeriesBatch,
    *,
    sample_index: int,
) -> Sentinel2Series:
    """Extract the unnormalized center-pixel Sentinel-2 timeline."""
    if "s2" not in batch.sensors:
        raise ValueError("FullTimeSeriesBatch does not contain sensor 's2'.")
    s2 = batch.sensors["s2"]
    mask = s2.valid_mask[sample_index].detach().cpu().bool()
    values = s2.values[sample_index, mask].detach().cpu()
    if values.ndim != 4 or values.shape[1] < len(S2_BANDS):
        raise ValueError(
            "Expected S2 values with time/channel/height/width and all configured bands, "
            f"got shape {tuple(values.shape)}."
        )
    dates = tuple(
        date.fromordinal(int(value))
        for value, valid in zip(
            s2.dates[sample_index].detach().cpu().tolist(),
            mask,
            strict=True,
        )
        if bool(valid)
    )
    center = values[:, : len(S2_BANDS), values.shape[2] // 2, values.shape[3] // 2]
    return Sentinel2Series(
        dates=dates,
        values=center.numpy().astype(np.float64),
        band_names=S2_BANDS,
    )


def pyxccd_rows_for_batch(
    batch: FullTimeSeriesBatch,
    *,
    parameters: PyxccdParameters,
) -> BatchPredictionOutput:
    """Run COLD for a batch and build saved prediction rows."""
    rows: list[dict[str, object]] = []
    metrics = {
        "processed_samples": 0,
        "skipped_samples": 0,
        "confirmed_breaks": 0,
        "confirmed_disturbances": 0,
    }
    for index, sample_id in enumerate(batch.sample_ids.detach().cpu().tolist()):
        series = sentinel2_series_from_batch(batch, sample_index=index)
        try:
            result = run_pyxccd_timeline(series, parameters=parameters)
        except InsufficientPyxccdObservationsError:
            metrics["skipped_samples"] += 1
            result = PyxccdResult(dates=tuple(sorted(series.dates)), breaks=())
        else:
            metrics["processed_samples"] += 1
            metrics["confirmed_breaks"] += len(result.breaks)
            metrics["confirmed_disturbances"] += sum(item.is_disturbance for item in result.breaks)
        rows.extend(_cold_rows(int(sample_id), result))
    return BatchPredictionOutput(rows=tuple(rows), metrics=metrics)


def sccd_rows_for_batch(
    batch: FullTimeSeriesBatch,
    *,
    parameters: SccdParameters,
) -> BatchPredictionOutput:
    """Run online S-CCD for a batch and build saved prediction rows."""
    rows: list[dict[str, object]] = []
    metrics = {
        "processed_samples": 0,
        "skipped_samples": 0,
        "confirmed_disturbances": 0,
    }
    for index, sample_id in enumerate(batch.sample_ids.detach().cpu().tolist()):
        series = sentinel2_series_from_batch(batch, sample_index=index)
        try:
            result = run_sccd_timeline(series, parameters=parameters)
        except InsufficientPyxccdObservationsError:
            metrics["skipped_samples"] += 1
            continue
        else:
            metrics["processed_samples"] += 1
            metrics["confirmed_disturbances"] += len(result.detections)
        rows.extend(_sccd_rows(int(sample_id), result))
    return BatchPredictionOutput(rows=tuple(rows), metrics=metrics)


def _cold_rows(
    sample_id: int,
    result: PyxccdResult,
) -> list[dict[str, object]]:
    confirmations = {item.t_confirmed: item for item in result.breaks}
    classifications: dict[date, list[PyxccdBreak]] = {}
    for item in result.breaks:
        if item.t_classified is not None:
            classifications.setdefault(item.t_classified, []).append(item)
    if (set(confirmations) | set(classifications)) - set(result.dates):
        raise RuntimeError("COLD output dates fall outside the acquisition timeline.")

    latest: date | None = None
    rows = []
    for observation_date in result.dates:
        classified = classifications.get(observation_date, [])
        selected = next((item for item in classified if item.is_disturbance), None)
        classification = selected or (classified[-1] if classified else None)
        output = classification or confirmations.get(observation_date)
        detected = selected is not None
        if detected:
            latest = selected.t_break
        rows.append(
            {
                **_base_row(sample_id, observation_date, latest, detected),
                "pyxccd_detection_confirmed": detected,
                "pyxccd_t_break": output.t_break if output else None,
                "pyxccd_t_confirmed": output.t_confirmed if output else None,
                "pyxccd_t_classified": classification.t_classified if classification else None,
                "pyxccd_break_category": classification.category if classification else None,
            }
        )
    return rows


def _sccd_rows(
    sample_id: int,
    result: SccdResult,
) -> list[dict[str, object]]:
    detections = {item.t_confirmed: item for item in result.detections}
    latest: date | None = None
    rows = []
    for observation_date in result.dates:
        detection = detections.get(observation_date)
        if detection is not None:
            latest = detection.t_break
        rows.append(
            {
                **_base_row(sample_id, observation_date, latest, detection is not None),
                "evaluation_start": result.initialization_cutoff,
                "sccd_detection_confirmed": detection is not None,
                "sccd_t_break": detection.t_break if detection else None,
                "sccd_t_confirmed": detection.t_confirmed if detection else None,
            }
        )
    return rows


def _base_row(
    sample_id: int,
    observation_date: date,
    latest_break: date | None,
    detected: bool,
) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "date": observation_date,
        "sensor": "s2",
        "pred_time": float("inf")
        if latest_break is None
        else float((observation_date - latest_break).days),
        "proba_no_disturbance": float(not detected),
        "proba_disturbance": float(detected),
    }


COLD_SCHEMA = BASE_SCHEMA | {
    "pyxccd_detection_confirmed": pl.Boolean,
    "pyxccd_t_break": pl.Date,
    "pyxccd_t_confirmed": pl.Date,
    "pyxccd_t_classified": pl.Date,
    "pyxccd_break_category": pl.Int64,
}
SCCD_SCHEMA = BASE_SCHEMA | {
    "evaluation_start": pl.Date,
    "sccd_detection_confirmed": pl.Boolean,
    "sccd_t_break": pl.Date,
    "sccd_t_confirmed": pl.Date,
}
