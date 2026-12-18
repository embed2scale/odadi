from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from src.models.baseline.pyxccd.engine import (
    MINIMUM_OBSERVATIONS,
    CommonParameters,
    InsufficientPyxccdObservationsError,
    Sentinel2Series,
    _pyxccd_function,
    prepare_series,
)


@dataclass(frozen=True)
class SccdParameters(CommonParameters):
    """Online S-CCD configuration."""

    initialization_years: int = 2
    anomaly_pcg: float = 0.90
    predictability_pcg: float = 0.90
    category_threshold: float = -200.0
    angle_threshold_degrees: int = 45
    trimodal: bool = False


@dataclass(frozen=True)
class SccdDetection:
    """One online S-CCD disturbance alert."""

    t_break: date
    t_confirmed: date


@dataclass(frozen=True)
class SccdResult:
    """S-CCD alerts aligned to the input acquisitions."""

    dates: tuple[date, ...]
    initialization_cutoff: date
    detections: tuple[SccdDetection, ...]


def run_sccd_timeline(
    series: Sentinel2Series,
    *,
    parameters: SccdParameters | None = None,
) -> SccdResult:
    """Initialize S-CCD by calendar year, then update it one acquisition at a time."""
    params = parameters or SccdParameters()
    _validate_sccd_parameters(params)
    dates, ordinals, counts, valid = prepare_series(series, parameters=params)
    cutoff = _calendar_years_after(dates[0], params.initialization_years)
    stop = int(np.searchsorted(ordinals, cutoff.toordinal(), side="left"))
    valid_initialization_observations = int(valid[:stop].sum())
    if valid_initialization_observations < MINIMUM_OBSERVATIONS:
        raise InsufficientPyxccdObservationsError(
            f"S-CCD needs at least {MINIMUM_OBSERVATIONS} radiometrically valid observations "
            f"in its first {params.initialization_years} years, "
            f"got {valid_initialization_observations}."
        )
    if stop == len(dates):
        raise InsufficientPyxccdObservationsError(
            f"S-CCD has no observations after its {params.initialization_years}-year "
            "initialization period."
        )

    shared = {
        "lam": params.lam,
        "p_cg": params.p_cg,
        "conse": params.conse,
        "b_c2": True,
        "anomaly_pcg": params.anomaly_pcg,
        "tmask_b1_index": params.tmask_b1_index,
        "tmask_b2_index": params.tmask_b2_index,
        "trimodal": params.trimodal,
    }
    # pyxccd treats any non-zero QA value as an unclear observation and
    # excludes it from fitting; flag radiometrically invalid acquisitions.
    qas = (~valid).astype(np.int64)
    detect = _pyxccd_function("sccd_detect_flex")
    update = _pyxccd_function("sccd_update_flex")
    identify = _pyxccd_function("sccd_identify")
    pack = detect(
        ordinals[:stop],
        counts[:stop],
        qas[:stop],
        output_anomaly=False,
        state_intervaldays=0.0,
        fitting_coefs=False,
        **shared,
    )

    detections: list[SccdDetection] = []
    detected_breaks: set[int] = set()
    for index in range(stop, len(dates)):
        pack = update(
            pack,
            ordinals[index : index + 1],
            counts[index : index + 1],
            qas[index : index + 1],
            predictability_pcg=params.predictability_pcg,
            **shared,
        )
        pack, raw_break = identify(
            pack,
            dist_conse=params.conse,
            p_cg=params.p_cg,
            t_cg_singleband=params.category_threshold,
            t_angle=params.angle_threshold_degrees,
            transform_mode=True,
        )
        t_break = int(raw_break)
        if t_break > int(ordinals[index]):
            raise RuntimeError("S-CCD break follows its alert date.")
        if t_break and t_break not in detected_breaks:
            detected_breaks.add(t_break)
            detections.append(
                SccdDetection(
                    t_break=date.fromordinal(t_break),
                    t_confirmed=dates[index],
                )
            )
    return SccdResult(
        dates=dates,
        initialization_cutoff=cutoff,
        detections=tuple(detections),
    )


def _validate_sccd_parameters(parameters: SccdParameters) -> None:
    if parameters.initialization_years <= 0:
        raise ValueError("initialization_years must be positive.")
    if parameters.conse != 6:
        raise ValueError("sccd_identify requires conse=6.")
    if len(parameters.bands) != 6:
        raise ValueError("sccd_identify requires exactly six bands.")
    for name in ("anomaly_pcg", "predictability_pcg"):
        probability = getattr(parameters, name)
        if not 0 < probability < 1:
            raise ValueError(f"{name} must be between zero and one, got {probability}.")
    if not 0 < parameters.angle_threshold_degrees < 180:
        raise ValueError("angle_threshold_degrees must be strictly between zero and 180.")


def _calendar_years_after(value: date, years: int) -> date:
    try:
        return value.replace(year=value.year + years)
    except ValueError:
        return value.replace(year=value.year + years, day=28)
