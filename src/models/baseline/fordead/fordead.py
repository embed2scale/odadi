# SPDX-License-Identifier: GPL-3.0-or-later
# This detector implementation is distributed under the GNU General Public
# License, version 3 or later. See LICENSE in this directory.
# Upstream FORDEAD: https://gitlab.com/fordead/fordead_package

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import Literal

import numpy as np
from jaxtyping import Bool, Float

from src.models.baseline.radd.features import (
    add_years,
    build_bfastpp_like_features,
    dates_to_bfastpp_trend,
    fit_linear_model,
)


@dataclass(frozen=True)
class FordeadParameters:
    """Configuration for the FORDEAD-style center-pixel baseline."""

    spectral_index: Literal["CRSWIR"] = "CRSWIR"
    threshold: float = 0.28
    nmax_anomaly: int = 3
    definitive_anomaly: bool = False
    min_history_observations: int = 10
    history_years: int = 2
    harmonic_order: int = 2
    invalid_crswir_range: tuple[float, float] = (0.25, 2.0)
    cloud_shadow_b02_threshold: float = 0.07


@dataclass(frozen=True)
class Sentinel2Series:
    """One center-pixel Sentinel-2 band time series."""

    dates: tuple[date, ...]
    values: Float[np.ndarray, "time band"]  # noqa: F722, F821
    band_names: tuple[str, ...]


@dataclass(frozen=True)
class FordeadModel:
    """Fitted harmonic model coefficients and monitoring metadata."""

    coefficients: Float[np.ndarray, "feature"]  # noqa: F722, F821
    monitoring_start: date
    history_observations: int


@dataclass(frozen=True)
class FordeadObservation:
    """One FORDEAD-style prediction row for a single acquisition date."""

    date: date
    crswir: float
    prediction: float | None
    deviation: float | None
    anomaly_flag: bool
    anomaly_count: int
    anomaly_confirmed: bool
    invalid_pixel: bool


@dataclass(frozen=True)
class FordeadResult:
    """Result of running the FORDEAD-style workflow on one S2 timeline."""

    observations: tuple[FordeadObservation, ...]
    model: FordeadModel
    change_flagged: date | None
    change_confirmed: date | None


def compute_crswir(
    values: Float[np.ndarray, "time band"],  # noqa: F722, F821
    *,
    band_names: tuple[str, ...],
) -> Float[np.ndarray, "time"]:  # noqa: F722, F821
    """Compute FORDEAD's default CRSWIR index from Sentinel-2 SWIR bands.

    CRSWIR divides B11 by the reflectance continuum linearly interpolated
    between B8A and B12 at B11's central wavelength.
    """
    b8a = values[:, band_names.index("B8A")]
    b11 = values[:, band_names.index("B11")]
    b12 = values[:, band_names.index("B12")]
    continuum_weight = (1610.4 - 864.0) / (2185.7 - 864.0)
    continuum = b8a + (b12 - b8a) * continuum_weight
    crswir = np.full(values.shape[0], np.nan, dtype=np.float64)
    np.divide(b11, continuum, out=crswir, where=continuum > 0.0)
    return crswir


def invalid_pixel_mask(
    values: Float[np.ndarray, "time band"],  # noqa: F722, F821
    crswir: Float[np.ndarray, "time"],  # noqa: F722, F821
    *,
    band_names: tuple[str, ...],
    parameters: FordeadParameters,
) -> Bool[np.ndarray, "time"]:  # noqa: F722, F821
    """Return the default FORDEAD invalid-pixel mask for a center pixel."""
    b02 = values[:, band_names.index("B02")]
    b12 = values[:, band_names.index("B12")]
    low, high = parameters.invalid_crswir_range
    cloud_shadow_mask = (b02 > parameters.cloud_shadow_b02_threshold) | (b02 <= 0.0) | (b12 <= 0.0)
    invalid_index_mask = (~np.isfinite(crswir)) | (crswir < low) | (crswir > high)
    return np.asarray(cloud_shadow_mask | invalid_index_mask, dtype=bool)


def run_fordead_timeline(
    series: Sentinel2Series,
    *,
    parameters: FordeadParameters | None = None,
) -> FordeadResult:
    """Run the FORDEAD-style harmonic anomaly detector on one S2 timeline."""
    params = parameters or FordeadParameters()
    _validate_parameters(params)
    dates, values = _sorted_valid_rows(series)
    crswir = compute_crswir(values, band_names=series.band_names)
    invalid_mask = invalid_pixel_mask(
        values,
        crswir,
        band_names=series.band_names,
        parameters=params,
    )
    model = fit_fordead_model(
        dates,
        crswir,
        invalid_mask,
        parameters=params,
    )
    return predict_fordead(
        dates,
        crswir,
        invalid_mask,
        model=model,
        parameters=params,
    )


def fit_fordead_model(
    dates: tuple[date, ...],
    crswir: Float[np.ndarray, "time"],  # noqa: F722, F821
    invalid_mask: Bool[np.ndarray, "time"],  # noqa: F722, F821
    *,
    parameters: FordeadParameters,
) -> FordeadModel:
    """Fit FORDEAD's harmonic model on the configured healthy history window."""
    if not dates:
        raise ValueError("Sentinel-2 series has no valid dates.")
    monitoring_start = add_years(dates[0], parameters.history_years)
    history_mask = np.array([item < monitoring_start for item in dates], dtype=bool)
    fit_mask = history_mask & ~invalid_mask & np.isfinite(crswir)
    history_observations = int(fit_mask.sum())
    if history_observations < parameters.min_history_observations:
        raise ValueError(
            f"FORDEAD needs at least {parameters.min_history_observations} valid history "
            f"observations in the first {parameters.history_years} years, "
            f"got {history_observations}."
        )

    trend = dates_to_bfastpp_trend(dates)
    design = build_bfastpp_like_features(
        trend,
        formula="response ~ harmon",
        order=parameters.harmonic_order,
    )
    coefficients = fit_linear_model(design[fit_mask], crswir[fit_mask])
    return FordeadModel(
        coefficients=coefficients,
        monitoring_start=monitoring_start,
        history_observations=history_observations,
    )


def predict_fordead(
    dates: tuple[date, ...],
    crswir: Float[np.ndarray, "time"],  # noqa: F722, F821
    invalid_mask: Bool[np.ndarray, "time"],  # noqa: F722, F821
    *,
    model: FordeadModel,
    parameters: FordeadParameters,
) -> FordeadResult:
    """Predict CRSWIR and derive FORDEAD anomaly states."""
    if len(dates) != len(crswir) or len(dates) != len(invalid_mask):
        raise ValueError("dates, crswir, and invalid_mask must have matching lengths.")

    trend = dates_to_bfastpp_trend(dates)
    design = build_bfastpp_like_features(
        trend,
        formula="response ~ harmon",
        order=parameters.harmonic_order,
    )
    predictions = design @ model.coefficients

    observations: list[FordeadObservation] = []
    anomaly_count = 0
    anomaly_confirmed = False
    flagged_date: date | None = None
    confirmed_date: date | None = None

    for index, observation_date in enumerate(dates):
        in_monitoring = observation_date >= model.monitoring_start
        invalid = bool(invalid_mask[index] or not isfinite(float(crswir[index])))
        prediction: float | None = None
        deviation: float | None = None
        anomaly_flag = False

        if in_monitoring and not invalid:
            prediction = float(predictions[index])
            deviation = float(crswir[index] - predictions[index])
            anomaly_flag = deviation > parameters.threshold
            if anomaly_flag:
                anomaly_count = min(anomaly_count + 1, parameters.nmax_anomaly)
                flagged_date = flagged_date or observation_date
            else:
                anomaly_count = max(anomaly_count - 1, 0)

            if anomaly_count == 0 and not (
                parameters.definitive_anomaly and confirmed_date is not None
            ):
                anomaly_confirmed = False
            elif anomaly_count == parameters.nmax_anomaly:
                anomaly_confirmed = True
                confirmed_date = confirmed_date or observation_date
            elif parameters.definitive_anomaly and confirmed_date is not None:
                anomaly_confirmed = True
        elif not in_monitoring:
            anomaly_count = 0
            anomaly_confirmed = False

        observations.append(
            FordeadObservation(
                date=observation_date,
                crswir=float(crswir[index]),
                prediction=prediction,
                deviation=deviation,
                anomaly_flag=anomaly_flag,
                anomaly_count=anomaly_count,
                anomaly_confirmed=anomaly_confirmed,
                invalid_pixel=invalid,
            )
        )

    return FordeadResult(
        observations=tuple(observations),
        model=model,
        change_flagged=flagged_date,
        change_confirmed=confirmed_date,
    )


def _sorted_valid_rows(series: Sentinel2Series) -> tuple[tuple[date, ...], np.ndarray]:
    if len(series.dates) != series.values.shape[0]:
        raise ValueError(
            f"dates and values length mismatch: {len(series.dates)} != {series.values.shape[0]}."
        )
    required_bands = {"B02", "B8A", "B11", "B12"}
    if missing := required_bands.difference(series.band_names):
        raise ValueError(f"Sentinel-2 series is missing required bands: {sorted(missing)}.")

    pairs = sorted(
        (date_value, row.astype(np.float64, copy=False))
        for date_value, row in zip(series.dates, series.values, strict=True)
        if np.isfinite(row).any()
    )
    if not pairs:
        raise ValueError("Sentinel-2 series has no finite observations.")
    return tuple(item[0] for item in pairs), np.stack([item[1] for item in pairs])


def _validate_parameters(parameters: FordeadParameters) -> None:
    if parameters.spectral_index != "CRSWIR":
        raise ValueError(f"Unsupported FORDEAD spectral index: {parameters.spectral_index!r}.")
    if parameters.threshold <= 0.0:
        raise ValueError(f"threshold must be positive, got {parameters.threshold}.")
    if parameters.nmax_anomaly <= 0:
        raise ValueError(f"nmax_anomaly must be positive, got {parameters.nmax_anomaly}.")
    if parameters.min_history_observations <= 0:
        raise ValueError(
            f"min_history_observations must be positive, got {parameters.min_history_observations}."
        )
    if parameters.history_years <= 0:
        raise ValueError(f"history_years must be positive, got {parameters.history_years}.")
    if parameters.harmonic_order <= 0:
        raise ValueError(f"harmonic_order must be positive, got {parameters.harmonic_order}.")
    low, high = parameters.invalid_crswir_range
    if not low < high:
        raise ValueError(f"invalid_crswir_range must be increasing, got {(low, high)}.")
    if parameters.cloud_shadow_b02_threshold <= 0.0:
        raise ValueError(
            f"cloud_shadow_b02_threshold must be positive, got {parameters.cloud_shadow_b02_threshold}."
        )
