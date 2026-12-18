from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from importlib import import_module
from typing import Any, Callable

import numpy as np
from jaxtyping import Float

PYXCCD_BANDS = ("B02", "B03", "B04", "B08", "B11", "B12")
MINIMUM_OBSERVATIONS = 12


class InsufficientPyxccdObservationsError(ValueError):
    """Raised when pyxccd cannot initialize from a timeline."""


@dataclass(frozen=True)
class CommonParameters:
    """Parameters shared by COLD and S-CCD."""

    bands: tuple[str, ...] = PYXCCD_BANDS
    dn_offset: int = 1000
    p_cg: float = 0.99
    conse: int = 6
    lam: float = 20.0
    tmask_b1_index: int = 2
    tmask_b2_index: int = 5


@dataclass(frozen=True)
class PyxccdParameters(CommonParameters):
    """COLD-specific configuration."""

    gap_days: float = 365.25
    category_threshold: float = -200.0


@dataclass(frozen=True)
class Sentinel2Series:
    """One center-pixel Sentinel-2 digital-number time series."""

    dates: tuple[date, ...]
    values: Float[np.ndarray, "time band"]  # noqa: F722, F821
    band_names: tuple[str, ...]


@dataclass(frozen=True)
class PyxccdBreak:
    """One confirmed COLD break."""

    t_break: date
    t_confirmed: date
    t_classified: date | None
    category: int | None

    @property
    def is_disturbance(self) -> bool:
        """Return whether COLD classified the break as disturbance."""
        return self.category == 1


@dataclass(frozen=True)
class PyxccdResult:
    """COLD output aligned to the input acquisitions."""

    dates: tuple[date, ...]
    breaks: tuple[PyxccdBreak, ...]


def run_pyxccd_timeline(
    series: Sentinel2Series,
    *,
    parameters: PyxccdParameters | None = None,
) -> PyxccdResult:
    """Run flexible-band COLD on one clear Sentinel-2 time series."""
    params = parameters or PyxccdParameters()
    if params.gap_days < 0:
        raise ValueError(f"gap_days must be non-negative, got {params.gap_days}.")
    dates, ordinals, counts, valid = prepare_series(series, parameters=params)
    minimum = max(params.conse, MINIMUM_OBSERVATIONS)
    valid_observations = int(valid.sum())
    if valid_observations < minimum:
        raise InsufficientPyxccdObservationsError(
            f"pyxccd needs at least {minimum} radiometrically valid observations, "
            f"got {valid_observations}."
        )

    try:
        records = np.asarray(
            _pyxccd_function("cold_detect_flex")(
                ordinals,
                counts,
                # pyxccd treats any non-zero QA value as an unclear observation
                # and excludes it from fitting.
                (~valid).astype(np.int64),
                lam=params.lam,
                p_cg=params.p_cg,
                conse=params.conse,
                gap_days=params.gap_days,
                tmask_b1_index=params.tmask_b1_index,
                tmask_b2_index=params.tmask_b2_index,
            )
        )
    except Exception as error:
        message = str(error).lower()
        if "no change records" in message and "enough clear observation" in message:
            raise InsufficientPyxccdObservationsError(str(error)) from error
        raise
    return PyxccdResult(
        dates=dates,
        breaks=_confirmed_breaks(records, threshold=params.category_threshold),
    )


def prepare_series(
    series: Sentinel2Series,
    *,
    parameters: CommonParameters,
) -> tuple[tuple[date, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Validate, sort, and convert a Sentinel-2 series for pyxccd."""
    _validate_common_parameters(parameters)
    if len(series.dates) != series.values.shape[0]:
        raise ValueError(
            "pyxccd dates and values must have matching lengths, "
            f"got {len(series.dates)} and {series.values.shape[0]}."
        )
    if not series.dates:
        raise ValueError("pyxccd requires at least one observation.")
    if len(set(series.dates)) != len(series.dates):
        raise ValueError("pyxccd requires unique acquisition dates.")
    if (parameters.bands[2:5]) != ("B04", "B08", "B11"):
        raise ValueError("pyxccd requires B04, B08, and B11 at indices 2, 3, and 4.")
    if missing := set(parameters.bands).difference(series.band_names):
        raise ValueError(f"Sentinel-2 series is missing bands: {sorted(missing)}.")
    if not np.all(np.isfinite(series.values)):
        raise ValueError("pyxccd requires finite Sentinel-2 digital numbers.")

    band_indices = [series.band_names.index(band) for band in parameters.bands]
    order = np.argsort(np.asarray(series.dates, dtype="datetime64[D]"), kind="stable")
    dates = tuple(series.dates[int(index)] for index in order)
    values = np.asarray(series.values[order][:, band_indices], dtype=np.float64)
    counts = np.ascontiguousarray(np.rint(values).astype(np.int64) - parameters.dn_offset)
    valid = np.all((counts > 0) & (counts < 10000), axis=1)
    ordinals = np.asarray([item.toordinal() for item in dates], dtype=np.int64)
    return dates, ordinals, counts, valid


def _confirmed_breaks(
    records: np.ndarray,
    *,
    threshold: float,
) -> tuple[PyxccdBreak, ...]:
    fields = set(records.dtype.names or ())
    required = {"t_end", "t_break", "t_confirmed", "change_prob"}
    if missing := required - fields:
        raise RuntimeError(f"The installed pyxccd record is missing fields: {sorted(missing)}.")

    breaks: list[PyxccdBreak] = []
    confirmations: set[int] = set()
    for index, record in enumerate(records):
        t_break, t_confirmed = int(record["t_break"]), int(record["t_confirmed"])
        if not t_break or not t_confirmed or int(record["change_prob"]) < 100:
            continue
        if t_confirmed < t_break:
            raise RuntimeError(
                f"COLD confirmation date {t_confirmed} precedes break date {t_break}."
            )
        if t_confirmed in confirmations:
            raise RuntimeError(f"COLD returned duplicate confirmation date {t_confirmed}.")
        confirmations.add(t_confirmed)

        t_classified = int(records[index + 1]["t_end"]) if index + 1 < len(records) else 0
        # Segment extent and confirmation time are separate COLD outputs.
        # Classification needs the next segment and a confirmed current break.
        if t_classified:
            t_classified = max(t_classified, t_confirmed)
        category = (
            int(_pyxccd_function("utils.getcategory_cold")(records, index, t_c=threshold))
            if t_classified
            else None
        )
        if category not in {None, 1, 2, 3}:
            raise RuntimeError(f"Unsupported COLD break category {category}.")
        breaks.append(
            PyxccdBreak(
                t_break=date.fromordinal(t_break),
                t_confirmed=date.fromordinal(t_confirmed),
                t_classified=date.fromordinal(t_classified) if t_classified else None,
                category=category,
            )
        )
    return tuple(sorted(breaks, key=lambda item: item.t_confirmed))


def _validate_common_parameters(parameters: CommonParameters) -> None:
    if parameters.dn_offset < 0:
        raise ValueError(f"dn_offset must be non-negative, got {parameters.dn_offset}.")
    if not 0 < parameters.p_cg < 1:
        raise ValueError(f"p_cg must be between zero and one, got {parameters.p_cg}.")
    if not 1 <= parameters.conse <= 12:
        raise ValueError(f"conse must be between 1 and 12, got {parameters.conse}.")
    if parameters.lam < 0:
        raise ValueError(f"lam must be non-negative, got {parameters.lam}.")
    for name in ("tmask_b1_index", "tmask_b2_index"):
        index = getattr(parameters, name)
        if not 1 <= index <= len(parameters.bands):
            raise ValueError(f"{name} must address a configured one-based band index, got {index}.")


def _pyxccd_function(name: str) -> Callable[..., Any]:
    module_name, _, attribute = name.rpartition(".")
    try:
        module = import_module(f"pyxccd.{module_name}" if module_name else "pyxccd")
    except ImportError as error:
        raise RuntimeError(
            "pyxccd is required; use the 'pyxccd-baseline' dependency group."
        ) from error
    return getattr(module, attribute)
