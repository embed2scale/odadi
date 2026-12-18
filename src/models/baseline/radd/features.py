# SPDX-License-Identifier: GPL-3.0-or-later
# Translated from R from the bfast package (bfastts, bfastpp).
# https://cran.r-project.org/package=bfast, licensed GPL (>= 2).
# See LICENSE and NOTICE in this directory.

from __future__ import annotations

from datetime import date
from math import pi
from typing import Literal

import numpy as np
from jaxtyping import Float

from src.models.baseline.calendar import add_years

__all__ = [
    "add_years",
    "build_bfastpp_like_features",
    "date_to_decimal_year",
    "dates_to_bfastpp_trend",
    "fit_linear_model",
]


def date_to_decimal_year(value: date) -> float:
    """Convert a date to the decimal-year scale used by irregular time series."""
    year_start = date(value.year, 1, 1).toordinal()
    next_year_start = date(value.year + 1, 1, 1).toordinal()
    return value.year + (value.toordinal() - year_start) / (next_year_start - year_start)


def dates_to_bfastpp_trend(dates: tuple[date, ...]) -> Float[np.ndarray, "time"]:  # noqa: F722, F821
    """Return bfastpp-style trend positions for irregular observation dates.

    ``bfastts`` indexes observations by a 365-day seasonal calendar. This means
    leap years do not shift the annual harmonic phase after February. The first
    day of the origin year is trend position 1.
    """
    if not dates:
        return np.empty(0, dtype=np.float64)
    origin_year = dates[0].year
    return np.array(
        [((value.year - origin_year) * 365) + _non_leap_day_of_year(value) for value in dates],
        dtype=np.float64,
    )


def build_bfastpp_like_features(
    trend: Float[np.ndarray, "time"],  # noqa: F722, F821
    *,
    formula: Literal["response ~ harmon", "response ~ trend + harmon"] = "response ~ harmon",
    order: int = 1,
) -> Float[np.ndarray, "time feature"]:  # noqa: F722, F821
    """Build the supported subset of bfastpp design features.

    The official baytsDD path delegates feature creation to ``bfastpp``. The
    first RADD implementation only needs the upstream Sentinel-1 example
    formula, ``response ~ harmon`` with ``order = 1``.
    """
    if order <= 0:
        raise ValueError(f"order must be positive, got {order}.")
    if formula not in {"response ~ harmon", "response ~ trend + harmon"}:
        raise ValueError(f"Unsupported RADD formula: {formula!r}.")

    columns: list[np.ndarray] = [np.ones_like(trend, dtype=np.float64)]
    if formula == "response ~ trend + harmon":
        columns.append(trend.astype(np.float64, copy=False))
    for harmonic_order in range(1, order + 1):
        angle = 2.0 * pi * harmonic_order * (trend - 1.0) / 365.0
        columns.append(np.cos(angle))
        columns.append(np.sin(angle))
    return np.column_stack(columns)


def fit_linear_model(
    design: Float[np.ndarray, "time feature"],  # noqa: F722, F821
    response: Float[np.ndarray, "time"],  # noqa: F722, F821
) -> Float[np.ndarray, "feature"]:  # noqa: F722, F821
    """Fit a least-squares linear model and return coefficients."""
    if design.shape[0] != response.shape[0]:
        raise ValueError("design and response must have matching row counts.")
    if design.shape[0] < design.shape[1]:
        raise ValueError(
            f"Need at least {design.shape[1]} history observations, got {design.shape[0]}."
        )
    coefficients, *_ = np.linalg.lstsq(design, response, rcond=None)
    return coefficients


def _non_leap_day_of_year(value: date) -> int:
    month_offsets = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
    if value.month == 2 and value.day == 29:
        return 59
    return month_offsets[value.month - 1] + value.day
