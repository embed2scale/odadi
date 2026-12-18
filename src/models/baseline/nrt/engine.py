from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import isfinite
from typing import ClassVar, Literal

import numpy as np
from jaxtyping import Float

from src.models.baseline.calendar import add_years

NrtAlgorithm = Literal["ewma", "cusum", "mosum", "ccdc", "iqr"]
NrtSensor = Literal["s1", "s2"]
NrtFitMethod = Literal["OLS", "RIRLS", "ROC", "CCDC-stable"]
NrtOutlierScreen = Literal["Shewhart", "CCDC_RIRLS"]
NRT_ALGORITHMS: tuple[NrtAlgorithm, ...] = ("ewma", "cusum", "mosum", "ccdc", "iqr")


@dataclass(frozen=True)
class NrtSignalSeries:
    """One scalar sensor timeline and optional CCDC auxiliary signals."""

    dates: tuple[date, ...]
    values: Float[np.ndarray, "time"]  # noqa: F722, F821
    input_name: str
    green_values: Float[np.ndarray, "time"] | None = None  # noqa: F722, F821
    swir_values: Float[np.ndarray, "time"] | None = None  # noqa: F722, F821


@dataclass(frozen=True)
class NrtBaseParameters:
    """Parameters shared by all upstream NRT monitor algorithms."""

    algorithm: ClassVar[NrtAlgorithm]
    sensor: NrtSensor = "s2"
    input_name: str = "NDVI"
    history_years: int = 2
    min_history_observations: int = 10
    trend: bool = True
    harmonic_order: int = 2
    sensitivity: float = 2.0
    fit_method: NrtFitMethod = "OLS"


@dataclass(frozen=True)
class NrtEwmaParameters(NrtBaseParameters):
    """Configuration for the NRT EWMA monitor."""

    algorithm: ClassVar[NrtAlgorithm] = "ewma"
    lambda_: float = 0.3
    threshold_outlier: float = 10.0
    screen_outliers: NrtOutlierScreen | None = "Shewhart"
    shewhart_l: float = 5.0


@dataclass(frozen=True)
class NrtCusumParameters(NrtBaseParameters):
    """Configuration for the NRT cumulative-sum monitor."""

    algorithm: ClassVar[NrtAlgorithm] = "cusum"
    sensitivity: float = 0.05
    fit_method: NrtFitMethod = "ROC"
    fit_alpha: float = 0.05


@dataclass(frozen=True)
class NrtMosumParameters(NrtBaseParameters):
    """Configuration for the NRT moving-sum monitor."""

    algorithm: ClassVar[NrtAlgorithm] = "mosum"
    sensitivity: float = 0.05
    fit_method: NrtFitMethod = "ROC"
    fit_alpha: float = 0.05
    h: Literal[0.25, 0.5, 1.0] = 0.25


@dataclass(frozen=True)
class NrtCcdcParameters(NrtBaseParameters):
    """Configuration for the NRT CCDC monitor."""

    algorithm: ClassVar[NrtAlgorithm] = "ccdc"
    sensitivity: float = 3.0
    fit_method: NrtFitMethod = "CCDC-stable"
    boundary: int = 3
    screen_outliers: NrtOutlierScreen | None = "CCDC_RIRLS"
    scaling_factor: float = 1.0


@dataclass(frozen=True)
class NrtIqrParameters(NrtBaseParameters):
    """Configuration for the NRT interquartile-range monitor."""

    algorithm: ClassVar[NrtAlgorithm] = "iqr"
    trend: bool = False
    harmonic_order: int = 3
    sensitivity: float = 1.5
    boundary: int = 3


NrtParameters = (
    NrtEwmaParameters
    | NrtCusumParameters
    | NrtMosumParameters
    | NrtCcdcParameters
    | NrtIqrParameters
)


@dataclass(frozen=True)
class NrtObservation:
    """NRT state after one acquisition date."""

    date: date
    value: float
    process: float | None
    boundary: float | None
    proba_disturbance: float
    mask: int | None
    detected: bool
    detection_date: date | None


@dataclass(frozen=True)
class NrtResult:
    """Result of running one NRT algorithm on a scalar timeline."""

    algorithm: NrtAlgorithm
    observations: tuple[NrtObservation, ...]
    monitoring_start: date
    history_observations: int
    detection_date: date | None


def run_nrt_timeline(
    series: NrtSignalSeries,
    *,
    parameters: NrtParameters,
) -> NrtResult:
    """Run one upstream NRT monitor on a scalar sensor timeline.

    Args:
        series: Chronological or unsorted scalar signal series.
        parameters: Algorithm-specific NRT configuration.

    Returns:
        Per-acquisition NRT observations and summary metadata.

    Raises:
        RuntimeError: If the optional ``baseline`` dependency group is missing.
        ValueError: If parameters or input timelines are invalid.
    """
    validate_nrt_parameters(parameters)
    dates, values, green_values, swir_values = _sorted_valid_rows(series)
    if not dates:
        raise ValueError("NRT series has no finite observations.")

    monitoring_start = add_years(dates[0], parameters.history_years)
    history_mask = np.array([item < monitoring_start for item in dates], dtype=bool)
    fit_mask = history_mask.copy()
    if isinstance(parameters, NrtCcdcParameters) and parameters.screen_outliers == "CCDC_RIRLS":
        if green_values is None or swir_values is None:
            raise ValueError("NRT CCDC_RIRLS requires aligned B03 and B11 histories.")
        fit_mask &= np.isfinite(green_values) & np.isfinite(swir_values)

    history_observations = int(fit_mask.sum())
    if history_observations < parameters.min_history_observations:
        raise ValueError(
            f"NRT {parameters.algorithm.upper()} needs at least "
            f"{parameters.min_history_observations} finite history observations in the first "
            f"{parameters.history_years} years, got {history_observations}."
        )
    if not bool((~history_mask).any()):
        raise ValueError(
            f"NRT {parameters.algorithm.upper()} needs at least one finite monitoring "
            "observation after history."
        )

    monitor = _fit_monitor(
        dates=tuple(item for item, keep in zip(dates, fit_mask, strict=True) if keep),
        values=values[fit_mask],
        green_values=None if green_values is None else green_values[fit_mask],
        swir_values=None if swir_values is None else swir_values[fit_mask],
        parameters=parameters,
    )

    observations: list[NrtObservation] = []
    detection_date: date | None = None
    for observation_date, value, in_history in zip(dates, values, history_mask, strict=True):
        if in_history:
            observations.append(
                NrtObservation(
                    date=observation_date,
                    value=float(value),
                    process=None,
                    boundary=None,
                    proba_disturbance=0.0,
                    mask=None,
                    detected=False,
                    detection_date=None,
                )
            )
            continue

        monitor.monitor(
            np.array([[value]], dtype=np.float64),
            date=datetime.combine(observation_date, time.min),
        )
        process = _finite_scalar(monitor.process)
        boundary = _finite_scalar(monitor.boundary)
        mask = _int_scalar(monitor.mask)
        detected_date = _date_from_days_since_epoch(_int_scalar(monitor.detection_date))
        detected = detected_date == observation_date
        if detected and detection_date is None:
            detection_date = observation_date
        observations.append(
            NrtObservation(
                date=observation_date,
                value=float(value),
                process=process,
                boundary=boundary,
                proba_disturbance=_disturbance_probability(process=process, boundary=boundary),
                mask=mask,
                detected=detected,
                detection_date=detected_date,
            )
        )

    return NrtResult(
        algorithm=parameters.algorithm,
        observations=tuple(observations),
        monitoring_start=monitoring_start,
        history_observations=history_observations,
        detection_date=detection_date,
    )


def _fit_monitor(
    *,
    dates: tuple[date, ...],
    values: Float[np.ndarray, "time"],  # noqa: F722, F821
    green_values: Float[np.ndarray, "time"] | None,  # noqa: F722, F821
    swir_values: Float[np.ndarray, "time"] | None,  # noqa: F722, F821
    parameters: NrtParameters,
):
    try:
        from nrt.monitor.ccdc import CCDC
        from nrt.monitor.cusum import CuSum
        from nrt.monitor.ewma import EWMA
        from nrt.monitor.iqr import IQR
        from nrt.monitor.mosum import MoSum
    except ImportError as error:
        raise RuntimeError(
            "The NRT baseline requires optional dependencies. "
            "Install them with `uv sync --group baseline` or run with "
            "`uv run --group baseline python -m src.models.baseline.nrt.run`."
        ) from error

    dataarray = _dataarray(values=values, dates=dates)
    common_kwargs = {
        "trend": parameters.trend,
        "harmonic_order": parameters.harmonic_order,
        "sensitivity": parameters.sensitivity,
        "mask": np.ones((1, 1), dtype=np.uint8),
    }
    fit_kwargs: dict[str, object] = {"method": parameters.fit_method}

    if isinstance(parameters, NrtEwmaParameters):
        monitor = EWMA(
            **common_kwargs,
            lambda_=parameters.lambda_,
            threshold_outlier=parameters.threshold_outlier,
        )
        fit_kwargs["screen_outliers"] = parameters.screen_outliers
        if parameters.screen_outliers == "Shewhart":
            fit_kwargs["L"] = parameters.shewhart_l
    elif isinstance(parameters, NrtCusumParameters):
        monitor = CuSum(**common_kwargs)
        fit_kwargs["alpha"] = parameters.fit_alpha
    elif isinstance(parameters, NrtMosumParameters):
        monitor = MoSum(**common_kwargs, h=parameters.h)
        fit_kwargs["alpha"] = parameters.fit_alpha
    elif isinstance(parameters, NrtCcdcParameters):
        monitor = CCDC(**common_kwargs, boundary=parameters.boundary)
        fit_kwargs["screen_outliers"] = parameters.screen_outliers
        if parameters.screen_outliers == "CCDC_RIRLS":
            if green_values is None or swir_values is None:
                raise ValueError("NRT CCDC_RIRLS requires aligned B03 and B11 histories.")
            fit_kwargs.update(
                green=_dataarray(values=green_values, dates=dates),
                swir=_dataarray(values=swir_values, dates=dates),
                scaling_factor=parameters.scaling_factor,
            )
    elif isinstance(parameters, NrtIqrParameters):
        monitor = IQR(**common_kwargs, boundary=parameters.boundary)
    else:
        raise TypeError(f"Unsupported NRT parameters type: {type(parameters).__name__}.")

    monitor.fit(dataarray=dataarray, **fit_kwargs)
    return monitor


def _dataarray(*, values: np.ndarray, dates: tuple[date, ...]):
    import xarray as xr

    return xr.DataArray(
        values.reshape((-1, 1, 1)).astype(np.float64),
        dims=("time", "y", "x"),
        coords={
            "time": np.array([np.datetime64(item) for item in dates], dtype="datetime64[ns]"),
            "y": np.array([0], dtype=np.int64),
            "x": np.array([0], dtype=np.int64),
        },
    )


def validate_nrt_parameters(parameters: NrtParameters) -> None:
    """Validate common and algorithm-specific NRT parameters."""
    if parameters.sensor not in {"s1", "s2"}:
        raise ValueError(f"Unsupported NRT sensor {parameters.sensor!r}; supported: ['s1', 's2'].")
    if parameters.history_years <= 0:
        raise ValueError("history_years must be positive.")
    if parameters.min_history_observations <= 0:
        raise ValueError("min_history_observations must be positive.")
    if parameters.harmonic_order < 0:
        raise ValueError("harmonic_order must be non-negative.")
    if parameters.sensitivity <= 0.0:
        raise ValueError("sensitivity must be positive.")
    if parameters.fit_method not in {"OLS", "RIRLS", "ROC", "CCDC-stable"}:
        raise ValueError(f"Unsupported NRT fit method {parameters.fit_method!r}.")
    if isinstance(parameters, NrtEwmaParameters):
        if parameters.screen_outliers not in {None, "Shewhart"}:
            raise ValueError(f"Unsupported outlier screen {parameters.screen_outliers!r}.")
        if not 0.0 <= parameters.lambda_ <= 1.0:
            raise ValueError("lambda_ must be in [0, 1].")
        if parameters.threshold_outlier <= 0.0:
            raise ValueError("threshold_outlier must be positive.")
        if parameters.shewhart_l <= 0.0:
            raise ValueError("shewhart_l must be positive.")
    if isinstance(parameters, (NrtCusumParameters, NrtMosumParameters)):
        if not 0.0 < parameters.fit_alpha < 1.0:
            raise ValueError("fit_alpha must be in (0, 1).")
    if isinstance(parameters, NrtMosumParameters):
        if not 0.001 <= parameters.sensitivity <= 0.05:
            raise ValueError("MOSUM sensitivity must be in [0.001, 0.05].")
        if parameters.h not in {0.25, 0.5, 1.0}:
            raise ValueError("MOSUM h must be one of 0.25, 0.5, or 1.0.")
    if isinstance(parameters, (NrtCcdcParameters, NrtIqrParameters)):
        if parameters.boundary <= 0:
            raise ValueError("boundary must be positive.")
    if isinstance(parameters, NrtCcdcParameters):
        if parameters.screen_outliers not in {None, "Shewhart", "CCDC_RIRLS"}:
            raise ValueError(f"Unsupported outlier screen {parameters.screen_outliers!r}.")
        if parameters.fit_method == "CCDC-stable" and not parameters.trend:
            raise ValueError("CCDC-stable fitting requires trend=true.")
        if parameters.sensor == "s1" and parameters.screen_outliers == "CCDC_RIRLS":
            raise ValueError("CCDC_RIRLS outlier screening requires Sentinel-2 B03 and B11.")
        if parameters.scaling_factor <= 0.0:
            raise ValueError("scaling_factor must be positive.")


def _sorted_valid_rows(
    series: NrtSignalSeries,
) -> tuple[tuple[date, ...], np.ndarray, np.ndarray | None, np.ndarray | None]:
    expected_length = len(series.dates)
    arrays = (series.values, series.green_values, series.swir_values)
    for name, values in zip(("values", "green_values", "swir_values"), arrays, strict=True):
        if values is not None and values.shape != (expected_length,):
            raise ValueError(
                f"dates and {name} shape mismatch: {expected_length} dates != {values.shape}."
            )
    finite = np.isfinite(series.values)
    order = np.argsort(np.array(series.dates, dtype="datetime64[D]"), kind="stable")
    valid_order = [int(index) for index in order if finite[index]]
    dates = tuple(series.dates[index] for index in valid_order)
    return (
        dates,
        series.values.astype(np.float64)[valid_order],
        None
        if series.green_values is None
        else series.green_values.astype(np.float64)[valid_order],
        None if series.swir_values is None else series.swir_values.astype(np.float64)[valid_order],
    )


def _finite_scalar(array: object) -> float | None:
    if array is None:
        return None
    value = float(np.asarray(array).reshape(-1)[0])
    return value if isfinite(value) else None


def _int_scalar(array: object) -> int | None:
    if array is None:
        return None
    return int(np.asarray(array).reshape(-1)[0])


def _date_from_days_since_epoch(days: int | None) -> date | None:
    if days is None or days <= 0:
        return None
    return date(1970, 1, 1) + timedelta(days=days)


def _disturbance_probability(*, process: float | None, boundary: float | None) -> float:
    if process is None or boundary is None or not isfinite(boundary) or boundary <= 0.0:
        return 0.0
    return float(np.clip(0.5 * abs(process) / boundary, 0.0, 1.0))
