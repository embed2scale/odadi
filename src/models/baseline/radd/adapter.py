# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE and NOTICE in this directory.

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from src.data.components.sample import FullTimeSeriesBatch
from src.data.components.sensors import S1_BANDS
from src.models.baseline.adapter import (
    BaselineTargetConfig,
    labels_frame,
    prediction_time,
    targets_for_observations,
)
from src.models.baseline.adapter import (
    prediction_schema as baseline_prediction_schema,
)
from src.models.baseline.radd.bayts import (
    BaytsPdf,
    BaytsResult,
    RaddBandMode,
    RaddParameters,
    SensorSeries,
    run_radd_timeline,
)


@dataclass(frozen=True)
class BatchRaddOutput:
    """Rows and skip accounting for one processed batch."""

    rows: tuple[dict[str, object], ...]
    processed_samples: int
    skipped_samples: int
    flagged_alerts: int
    confirmed_alerts: int
    old_flags: int

    @property
    def metrics(self) -> dict[str, int]:
        """Return counters accumulated by the shared baseline runner."""
        return {
            "processed_samples": self.processed_samples,
            "skipped_samples": self.skipped_samples,
            "flagged_alerts": self.flagged_alerts,
            "confirmed_alerts": self.confirmed_alerts,
            "old_flags": self.old_flags,
        }


def sensor_series_from_batch(
    batch: FullTimeSeriesBatch,
    *,
    sample_index: int,
    parameters: RaddParameters,
) -> tuple[SensorSeries, ...]:
    """Extract selected center-pixel Sentinel-1 series from a full timeline batch."""
    if "s1" not in batch.sensors:
        raise ValueError("FullTimeSeriesBatch does not contain sensor 's1'.")
    s1 = batch.sensors["s1"]
    valid_mask = s1.valid_mask[sample_index].detach().cpu().bool()
    dates = [
        date.fromordinal(int(raw_date))
        for raw_date, valid in zip(
            s1.dates[sample_index].detach().cpu().tolist(),
            valid_mask,
            strict=True,
        )
        if bool(valid)
    ]
    values = s1.values[sample_index, valid_mask].detach().cpu()
    if values.ndim != 4:
        raise ValueError(f"Expected S1 values with shape time/channel/height/width, got {values}.")

    center_y = int(values.shape[2] // 2)
    center_x = int(values.shape[3] // 2)
    selected_bands = _selected_bands(parameters.band_mode)
    series: list[SensorSeries] = []
    for band_name in selected_bands:
        band_index = S1_BANDS.index(band_name)
        if band_index >= values.shape[1]:
            raise ValueError(
                f"S1 band {band_name!r} expects channel {band_index}, "
                f"but batch only has {values.shape[1]} channels."
            )
        series.append(
            SensorSeries(
                name=band_name,
                dates=tuple(dates),
                values=values[:, band_index, center_y, center_x].numpy().astype(np.float64),
            )
        )
    return tuple(series)


def radd_rows_for_batch(
    batch: FullTimeSeriesBatch,
    *,
    parameters: RaddParameters,
    target_config: BaselineTargetConfig,
) -> BatchRaddOutput:
    """Run RADD on one full-timeseries batch and return prediction rows."""
    rows: list[dict[str, object]] = []
    processed_samples = 0
    skipped_samples = 0
    flagged_alerts = 0
    confirmed_alerts = 0
    old_flags = 0

    sample_ids = batch.sample_ids.detach().cpu().tolist()
    for sample_index, sample_id in enumerate(sample_ids):
        try:
            series = sensor_series_from_batch(
                batch,
                sample_index=sample_index,
                parameters=parameters,
            )
            result = run_radd_timeline(series, parameters=parameters)
        except ValueError:
            skipped_samples += 1
            continue

        processed_samples += 1
        flagged_alerts += int(result.flag is not None or result.change_flagged is not None)
        confirmed_alerts += int(result.change_confirmed is not None)
        old_flags += len(result.oldflag)
        rows.extend(
            prediction_rows_for_result(
                sample_id=int(sample_id),
                result=result,
                labels=batch.labels[sample_index],
                target_config=target_config,
                band=parameters.band_mode.value,
            )
        )

    return BatchRaddOutput(
        rows=tuple(rows),
        processed_samples=processed_samples,
        skipped_samples=skipped_samples,
        flagged_alerts=flagged_alerts,
        confirmed_alerts=confirmed_alerts,
        old_flags=old_flags,
    )


def prediction_rows_for_result(
    *,
    sample_id: int,
    result: BaytsResult,
    labels: list[dict[str, object]],
    target_config: BaselineTargetConfig,
    band: str,
) -> list[dict[str, object]]:
    """Build visualization-compatible prediction rows for one RADD result."""
    label_rows = labels_frame(labels)
    primary_pdf = _primary_pdf(result.pdfs)
    alert_date = result.change_flagged or result.flag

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
        disturbance_probability = observation.pchange
        if disturbance_probability is None:
            disturbance_probability = observation.pnf
        disturbance_probability = float(np.clip(disturbance_probability, 0.0, 1.0))
        rows.append(
            {
                "sample_id": sample_id,
                "date": observation.date,
                "sensor": "s1",
                "target_id": target_id,
                "target": target_name,
                "target_time": float(target["time_since_last_event"]),
                "pred_time": prediction_time(observation.date, alert_date),
                "proba_no_disturbance": 1.0 - disturbance_probability,
                "proba_disturbance": disturbance_probability,
                "radd_band": band,
                "radd_monitoring_start": result.monitoring_start,
                "radd_pnf": float(observation.pnf),
                "radd_pchange": observation.pchange,
                "radd_flag": observation.flag,
                "radd_change_flagged_date": result.change_flagged,
                "radd_change_confirmed_date": result.change_confirmed,
                "radd_oldflag_date": result.oldflag[0] if result.oldflag else None,
                "radd_pdf_f_mean": primary_pdf.forest_mean,
                "radd_pdf_f_sd": primary_pdf.forest_sd,
                "radd_pdf_nf_mean": primary_pdf.nonforest_mean,
                "radd_pdf_nf_sd": primary_pdf.nonforest_sd,
            }
        )
    return rows


def prediction_schema() -> dict[str, pl.DataType]:
    """Return the parquet schema for RADD prediction rows."""
    return baseline_prediction_schema(
        {
            "radd_band": pl.String,
            "radd_monitoring_start": pl.Date,
            "radd_pnf": pl.Float64,
            "radd_pchange": pl.Float64,
            "radd_flag": pl.String,
            "radd_change_flagged_date": pl.Date,
            "radd_change_confirmed_date": pl.Date,
            "radd_oldflag_date": pl.Date,
            "radd_pdf_f_mean": pl.Float64,
            "radd_pdf_f_sd": pl.Float64,
            "radd_pdf_nf_mean": pl.Float64,
            "radd_pdf_nf_sd": pl.Float64,
        }
    )


def _selected_bands(mode: RaddBandMode) -> tuple[str, ...]:
    if mode == RaddBandMode.BOTH:
        return ("VV", "VH")
    return (mode.value,)


def _primary_pdf(pdfs: dict[str, BaytsPdf]) -> BaytsPdf:
    if "VH" in pdfs:
        return pdfs["VH"]
    if "VV" in pdfs:
        return pdfs["VV"]
    if not pdfs:
        raise ValueError("RADD result contains no PDFs.")
    return next(iter(pdfs.values()))
