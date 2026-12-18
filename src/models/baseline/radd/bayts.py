# SPDX-License-Identifier: CC-BY-4.0
# Translated from R and adapted for DISFOR from bayts by Johannes Reiche.
# https://github.com/jreiche/bayts
# The original bayts code is licensed under CC BY 4.0.
# https://creativecommons.org/licenses/by/4.0/
# See LICENSE.CC-BY-4.0 and NOTICE in this directory for the full terms.

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from math import exp, isfinite, pi, sqrt
from typing import Literal

import numpy as np
from jaxtyping import Float

from src.models.baseline.radd.features import (
    add_years,
    build_bfastpp_like_features,
    dates_to_bfastpp_trend,
    fit_linear_model,
)


class RaddBandMode(StrEnum):
    """Supported Sentinel-1 band modes."""

    VV = "VV"
    VH = "VH"
    BOTH = "both"


@dataclass(frozen=True)
class RaddParameters:
    """Configuration for the baytsDD-style RADD baseline."""

    formula: Literal["response ~ harmon", "response ~ trend + harmon"] = "response ~ harmon"
    order: int = 1
    pdfsd: tuple[float, float, float] = (2.0, -4.0, 2.0)
    dist_nf: tuple[float, float] | None = None
    bwf: tuple[float, float] = (0.1, 0.9)
    chi: float | None = None
    pnf_min: float = 0.75
    low_confidence_threshold: float = 0.85
    confirmation_threshold: float = 0.975
    confirmation_window_days: int = 90
    residuals: bool = False
    min_history_observations: int = 3
    variance_floor: float = 1e-6
    history_years: int = 2
    band_mode: RaddBandMode = RaddBandMode.VH


@dataclass(frozen=True)
class SensorSeries:
    """One irregular sensor time series."""

    name: str
    dates: tuple[date, ...]
    values: Float[np.ndarray, "time"]  # noqa: F722, F821


@dataclass(frozen=True)
class BaytsPdf:
    """Gaussian F/NF probability density parameters."""

    forest_mean: float
    forest_sd: float
    nonforest_mean: float
    nonforest_sd: float
    pdf_type_f: Literal["gaussian"] = "gaussian"
    pdf_type_nf: Literal["gaussian"] = "gaussian"


@dataclass
class BaytsObservation:
    """One row in the translated bayts table."""

    date: date
    pnf: float
    flag: str | None = None
    pchange: float | None = None
    values: dict[str, float] | None = None


@dataclass(frozen=True)
class BaytsResult:
    """Result matching the single-pixel baytsDD output shape."""

    observations: tuple[BaytsObservation, ...]
    pdfs: dict[str, BaytsPdf]
    monitoring_start: date
    flag: date | None
    change_flagged: date | None
    change_confirmed: date | None
    oldflag: tuple[date, ...]
    vchange: tuple[float, ...]
    vflag: tuple[float, ...]


@dataclass(frozen=True)
class DeseasonalizedSeries:
    """Deseasonalized observations and derived PDF for one input series."""

    series: SensorSeries
    pdf: BaytsPdf
    monitoring_start: date
    median_history: float
    sd_history: float


def calc_posterior(prior: float, likelihood: float) -> float:
    """Port of bayts ``calcPosterior``.

    Upstream: https://github.com/jreiche/bayts/blob/master/R/calcPosterior.R
    """
    denominator = (prior * likelihood) + ((1.0 - prior) * (1.0 - likelihood))
    if denominator == 0.0:
        return 0.0
    return (prior * likelihood) / denominator


def calc_pnf(
    values: Float[np.ndarray, "time"],  # noqa: F722, F821
    pdf: BaytsPdf,
    bwf: tuple[float, float] = (0.0, 1.0),
) -> Float[np.ndarray, "time"]:  # noqa: F722, F821
    """Port of bayts ``calcPNF`` for Gaussian PDFs.

    Upstream: https://github.com/jreiche/bayts/blob/master/R/calcPNF.R
    """
    if pdf.pdf_type_f != "gaussian" or pdf.pdf_type_nf != "gaussian":
        raise ValueError("Only Gaussian bayts PDFs are supported.")
    if not 0.0 <= bwf[0] <= bwf[1] <= 1.0:
        raise ValueError(f"Invalid block weighting function bounds: {bwf}.")

    forest_density = _normal_pdf(values, pdf.forest_mean, pdf.forest_sd)
    nonforest_density = _normal_pdf(values, pdf.nonforest_mean, pdf.nonforest_sd)
    denominator = forest_density + nonforest_density
    pnf = np.zeros_like(values, dtype=np.float64)
    np.divide(nonforest_density, denominator, out=pnf, where=denominator > 0.0)
    return np.clip(pnf, bwf[0], bwf[1])


def deseasonalize_ts_pdf(
    series: SensorSeries,
    *,
    parameters: RaddParameters,
    monitoring_start: date | None = None,
) -> DeseasonalizedSeries:
    """Port the baytsDD/deseasonalizeTSpdf history modeling path for one series.

    Upstream:
    https://github.com/jreiche/bayts/blob/master/R/baytsDD.R
    https://github.com/jreiche/bayts/blob/master/R/deseasonalizeTSpdf.R
    """
    dates, values = _sorted_valid_observations(series.dates, series.values)
    if len(dates) == 0:
        raise ValueError(f"Series {series.name!r} has no valid observations.")

    start = monitoring_start or add_years(dates[0], parameters.history_years)
    history_mask = np.array([item < start for item in dates], dtype=bool)
    history_count = int(history_mask.sum())
    if history_count < parameters.min_history_observations:
        raise ValueError(
            f"Series {series.name!r} needs at least {parameters.min_history_observations} "
            f"history observations in the first {parameters.history_years} years, "
            f"got {history_count}."
        )

    trend = dates_to_bfastpp_trend(dates)
    design = build_bfastpp_like_features(
        trend,
        formula=parameters.formula,
        order=parameters.order,
    )
    coefficients = fit_linear_model(design[history_mask], values[history_mask])
    prediction = design @ coefficients
    residuals = values - prediction

    # baytsDD computes these from history response values, not residuals. Keep
    # that behavior for parity with the official R implementation.
    history_values = values[history_mask]
    median_history = float(np.median(history_values))
    sd_history = max(float(np.std(history_values, ddof=1)), parameters.variance_floor)

    if parameters.residuals:
        deseasonalized_values = residuals
        forest_mean = 0.0
        forest_sd = sd_history * parameters.pdfsd[0]
        if parameters.dist_nf is None:
            nonforest_mean = sd_history * parameters.pdfsd[1]
            nonforest_sd = sd_history * parameters.pdfsd[2]
        else:
            nonforest_mean, nonforest_sd = parameters.dist_nf
    else:
        deseasonalized_values = median_history + residuals
        forest_mean = median_history
        forest_sd = sd_history * parameters.pdfsd[0]
        if parameters.dist_nf is None:
            nonforest_mean = median_history + (sd_history * parameters.pdfsd[1])
            nonforest_sd = sd_history * parameters.pdfsd[2]
        else:
            nonforest_mean, nonforest_sd = parameters.dist_nf

    pdf = BaytsPdf(
        forest_mean=forest_mean,
        forest_sd=_positive_sd(forest_sd, parameters.variance_floor),
        nonforest_mean=nonforest_mean,
        nonforest_sd=_positive_sd(nonforest_sd, parameters.variance_floor),
    )
    return DeseasonalizedSeries(
        series=SensorSeries(
            name=series.name,
            dates=tuple(dates),
            values=deseasonalized_values.astype(np.float64, copy=False),
        ),
        pdf=pdf,
        monitoring_start=start,
        median_history=median_history,
        sd_history=sd_history,
    )


def create_bayts(
    series: tuple[SensorSeries, ...],
    pdfs: dict[str, BaytsPdf],
    *,
    bwf: tuple[float, float],
) -> tuple[BaytsObservation, ...]:
    """Port of bayts ``createBayts`` for irregular Python series.

    Upstream: https://github.com/jreiche/bayts/blob/master/R/createBayts.R
    """
    grouped: dict[date, BaytsObservation] = {}
    for item in series:
        if item.name not in pdfs:
            raise KeyError(f"Missing PDF for series {item.name!r}.")
        dates, values = _sorted_valid_observations(item.dates, item.values)
        pnfs = calc_pnf(values, pdfs[item.name], bwf=bwf)
        for observation_date, value, pnf in zip(dates, values, pnfs, strict=True):
            if observation_date not in grouped:
                grouped[observation_date] = BaytsObservation(
                    date=observation_date,
                    pnf=float(pnf),
                    values={item.name: float(value)},
                )
                continue

            existing = grouped[observation_date]
            existing.pnf = calc_posterior(existing.pnf, float(pnf))
            if existing.values is None:
                existing.values = {}
            existing.values[item.name] = float(value)

    return tuple(grouped[item] for item in sorted(grouped))


def detect_bayts(
    observations: tuple[BaytsObservation, ...],
    *,
    chi: float | None = None,
    low_confidence_threshold: float = 0.85,
    confirmation_threshold: float = 0.975,
    confirmation_window_days: int = 90,
    pnf_min: float = 0.5,
    start: date | None = None,
    end: date | None = None,
) -> tuple[BaytsObservation, ...]:
    """Port of bayts ``detectBayts``.

    Upstream: https://github.com/jreiche/bayts/blob/master/R/detectBayts.R
    """
    detected = tuple(
        BaytsObservation(
            date=item.date,
            pnf=item.pnf,
            flag=item.flag,
            pchange=item.pchange,
            values=dict(item.values) if item.values is not None else None,
        )
        for item in observations
    )
    if not detected:
        return detected
    if not 0.0 <= pnf_min <= 1.0:
        raise ValueError(f"pnf_min must be in [0, 1], got {pnf_min}.")
    if chi is not None:
        confirmation_threshold = chi
    if not 0.0 <= low_confidence_threshold <= 1.0:
        raise ValueError(
            f"low_confidence_threshold must be in [0, 1], got {low_confidence_threshold}."
        )
    if not 0.0 <= confirmation_threshold <= 1.0:
        raise ValueError(f"confirmation_threshold must be in [0, 1], got {confirmation_threshold}.")
    if confirmation_window_days <= 0:
        raise ValueError(
            f"confirmation_window_days must be positive, got {confirmation_window_days}."
        )

    start_index = _first_monitoring_index(detected, start)
    end_index = _last_monitoring_index(detected, end)
    if start_index is None or end_index is None or end_index < start_index:
        return detected

    for index in range(0, start_index):
        detected[index].flag = "0"
    if start_index > 0:
        detected[start_index - 1].flag = "0"
    for index in range(start_index, end_index + 1):
        if detected[index].pnf <= pnf_min:
            detected[index].flag = "0"

    candidate_indices = [
        index for index in range(start_index, end_index + 1) if detected[index].pnf > pnf_min
    ]
    for candidate_index in candidate_indices:
        flagged_steps = 0
        trigger_index: int | None = None
        for index in range(candidate_index, end_index + 1):
            previous_flag = detected[index - 1].flag if index > 0 else "0"
            if previous_flag in {"0", "oldFlag"}:
                flagged_steps = 0
                trigger_index = index
                prior = detected[index - 1].pnf if index > 0 else 0.5
                likelihood = detected[index].pnf
                detected[index].pchange = calc_posterior(prior, likelihood)
                detected[index].flag = "Flag"
            if previous_flag in {"Flag", "LowConfidence"}:
                if trigger_index is None:
                    trigger_index = _first_active_flag_index(detected, index)
                prior = detected[index - 1].pchange
                if prior is None:
                    raise RuntimeError("Previous flagged observation is missing PChange.")
                likelihood = detected[index].pnf
                detected[index].pchange = calc_posterior(prior, likelihood)
                detected[index].flag = "Flag"
                flagged_steps += 1

            if detected[index].flag != "Flag":
                continue

            pchange = detected[index].pchange
            assert pchange is not None, "Flagged observations must have PChange."
            if flagged_steps > 0 and pchange < 0.5:
                rejection_start = index - flagged_steps
                for rejected_index in range(rejection_start, index + 1):
                    detected[rejected_index].flag = "0"
                    detected[rejected_index].pchange = None
                detected[rejection_start].flag = "oldFlag"
                break
            if pchange > low_confidence_threshold:
                detected[index].flag = "LowConfidence"

            if trigger_index is not None:
                elapsed_days = (detected[index].date - detected[trigger_index].date).days
                if elapsed_days > confirmation_window_days:
                    return detected
            if (
                trigger_index is not None
                and index > trigger_index
                and pchange > confirmation_threshold
                and detected[index].pnf >= 0.5
                and (detected[index].date - detected[trigger_index].date).days
                <= confirmation_window_days
            ):
                detected[index].flag = "Change"
                return detected
    return detected


def bayts_dd(
    series: tuple[SensorSeries, ...],
    *,
    parameters: RaddParameters,
) -> BaytsResult:
    """Run the single-pixel baytsDD workflow for one or more series."""
    if not series:
        raise ValueError("At least one series is required.")
    first_dates = [
        min(
            date_value
            for date_value, value in zip(item.dates, item.values, strict=True)
            if _valid(value)
        )
        for item in series
    ]
    monitoring_start = add_years(min(first_dates), parameters.history_years)
    deseasonalized = tuple(
        deseasonalize_ts_pdf(item, parameters=parameters, monitoring_start=monitoring_start)
        for item in series
    )
    pdfs = {item.series.name: item.pdf for item in deseasonalized}
    bayts_table = create_bayts(
        tuple(item.series for item in deseasonalized),
        pdfs,
        bwf=parameters.bwf,
    )
    detected = detect_bayts(
        bayts_table,
        chi=parameters.chi,
        low_confidence_threshold=parameters.low_confidence_threshold,
        confirmation_threshold=parameters.confirmation_threshold,
        confirmation_window_days=parameters.confirmation_window_days,
        pnf_min=parameters.pnf_min,
        start=monitoring_start,
    )
    return _build_result(detected, pdfs=pdfs, monitoring_start=monitoring_start)


def run_radd_timeline(
    series: tuple[SensorSeries, ...],
    *,
    parameters: RaddParameters | None = None,
) -> BaytsResult:
    """Run the RADD baseline on a sample timeline."""
    return bayts_dd(series, parameters=parameters or RaddParameters())


def _build_result(
    observations: tuple[BaytsObservation, ...],
    *,
    pdfs: dict[str, BaytsPdf],
    monitoring_start: date,
) -> BaytsResult:
    flags = [item for item in observations if item.flag == "Flag"]
    low_confidence = [item for item in observations if item.flag == "LowConfidence"]
    changes = [item for item in observations if item.flag == "Change"]
    oldflags = tuple(item.date for item in observations if item.flag == "oldFlag")
    first_low_confidence = low_confidence[0].date if low_confidence else None
    return BaytsResult(
        observations=observations,
        pdfs=pdfs,
        monitoring_start=monitoring_start,
        flag=flags[0].date if flags else None,
        change_flagged=first_low_confidence or (changes[0].date if changes else None),
        change_confirmed=changes[-1].date if changes else None,
        oldflag=oldflags,
        vchange=tuple(item.pchange for item in changes if item.pchange is not None),
        vflag=tuple(item.pchange for item in (*flags, *low_confidence) if item.pchange is not None),
    )


def _first_active_flag_index(observations: tuple[BaytsObservation, ...], end_index: int) -> int:
    for index in range(end_index, -1, -1):
        if observations[index].flag not in {"Flag", "LowConfidence"}:
            return index + 1
    return 0


def _first_monitoring_index(
    observations: tuple[BaytsObservation, ...],
    start: date | None,
) -> int | None:
    if start is None:
        return 0 if observations else None
    for index, item in enumerate(observations):
        if item.date >= start:
            return index
    return None


def _last_monitoring_index(
    observations: tuple[BaytsObservation, ...],
    end: date | None,
) -> int | None:
    if end is None:
        return len(observations) - 1 if observations else None
    for index in range(len(observations) - 1, -1, -1):
        if observations[index].date <= end:
            return index
    return None


def _normal_pdf(
    values: Float[np.ndarray, "time"],  # noqa: F722, F821
    mean: float,
    sd: float,
) -> Float[np.ndarray, "time"]:  # noqa: F722, F821
    sd = _positive_sd(sd, floor=1e-12)
    z = (values - mean) / sd
    return np.exp(-0.5 * z * z) / (sd * sqrt(2.0 * pi))


def _positive_sd(value: float, floor: float) -> float:
    if not isfinite(value):
        raise ValueError(f"Standard deviation must be finite, got {value}.")
    return max(abs(float(value)), floor)


def _sorted_valid_observations(
    dates: tuple[date, ...],
    values: Float[np.ndarray, "time"],  # noqa: F722, F821
) -> tuple[tuple[date, ...], Float[np.ndarray, "time"]]:  # noqa: F722, F821
    if len(dates) != len(values):
        raise ValueError(f"dates and values length mismatch: {len(dates)} != {len(values)}.")
    pairs = sorted(
        (date_value, float(value))
        for date_value, value in zip(dates, values, strict=True)
        if _valid(float(value))
    )
    return tuple(item[0] for item in pairs), np.array([item[1] for item in pairs], dtype=np.float64)


def _valid(value: object) -> bool:
    try:
        return isfinite(float(value))
    except (TypeError, ValueError):
        return False


def normal_pdf_scalar(value: float, mean: float, sd: float) -> float:
    """Scalar Gaussian PDF helper kept for tests."""
    sd = _positive_sd(sd, floor=1e-12)
    z = (value - mean) / sd
    return exp(-0.5 * z * z) / (sd * sqrt(2.0 * pi))
