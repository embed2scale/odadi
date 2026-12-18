"""Calendar helpers shared by the baselines."""

from __future__ import annotations

from datetime import date


def add_years(value: date, years: int) -> date:
    """Add whole years, clamping leap day to February 28 when needed."""
    try:
        return value.replace(year=value.year + years)
    except ValueError:
        assert value.month == 2 and value.day == 29, "Only leap day can fail year replacement."
        return value.replace(year=value.year + years, day=28)
