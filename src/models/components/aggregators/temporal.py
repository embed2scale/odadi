"""Shared timeline preparation for pixel-wise temporal aggregators."""

import torch

from src.models.components.types import EncodedSampleBatch


def _merge_series(
    samples: EncodedSampleBatch,
    input_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    series_items = [
        (sensor_name, series)
        for sensor_name, sensor_series in samples.sensors.items()
        for series in (sensor_series.recent, *sensor_series.yearly)
    ]
    if not series_items:
        raise ValueError("Temporal aggregation requires at least one sensor time series.")

    reference = series_items[0][1].values
    dates = []
    values = []
    valid_masks = []
    current_masks = []
    for sensor_name, series in series_items:
        if series.values.shape[0] != reference.shape[0]:
            raise ValueError("All sensor series must have the same batch size.")
        if series.values.shape[2:] != reference.shape[2:]:
            msg = (
                "All sensor encoders must produce the same [embedding, height, width] shape, "
                f"got {reference.shape[2:]} and {series.values.shape[2:]}."
            )
            raise ValueError(msg)
        if series.values.shape[2] != input_dim:
            msg = f"Expected sensor embedding dimension {input_dim}, got {series.values.shape[2]}."
            raise ValueError(msg)

        sensor_matches = torch.tensor(
            [target_sensor == sensor_name for target_sensor in samples.target_sensors],
            dtype=torch.bool,
            device=series.values.device,
        )
        dates.append(series.dates)
        values.append(series.values)
        valid_masks.append(series.valid_mask)
        current_masks.append(
            series.valid_mask
            & sensor_matches[:, None]
            & (series.dates == samples.target_dates[:, None])
        )

    merged_current_mask = torch.cat(current_masks, dim=1)
    current_counts = merged_current_mask.sum(dim=1)
    torch._assert_async(
        torch.all(current_counts == 1),
        "Expected exactly one current observation matching target sensor and date per sample.",
    )
    return (
        torch.cat(dates, dim=1),
        torch.cat(values, dim=1),
        torch.cat(valid_masks, dim=1),
        merged_current_mask,
    )


def _extract_current(
    values: torch.Tensor,
    current_mask: torch.Tensor,
) -> torch.Tensor:
    current_indices = current_mask.to(dtype=torch.int64).argmax(dim=1)
    batch_indices = torch.arange(values.shape[0], device=values.device)
    return values[batch_indices, current_indices]


def _sort_by_date(
    dates: torch.Tensor,
    values: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sort_keys = dates.masked_fill(~valid_mask, torch.iinfo(dates.dtype).max)
    order = sort_keys.argsort(dim=1)
    sorted_values = values.gather(
        1,
        order[:, :, None, None, None].expand_as(values),
    )
    return dates.gather(1, order), sorted_values, valid_mask.gather(1, order)


def _time_positions(
    dates: torch.Tensor,
    target_dates: torch.Tensor,
    time_mode: str,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    if time_mode == "target_relative":
        anchors = target_dates
    else:
        anchors = _gregorian_year_end_ordinals(target_dates)
    positions = anchors[:, None] - dates
    torch._assert_async(
        ((positions >= 0) | ~valid_mask).all(),
        "Temporal observations cannot occur after their temporal anchor.",
    )
    return positions.to(dtype=torch.get_default_dtype())


def _gregorian_year_end_ordinals(ordinals: torch.Tensor) -> torch.Tensor:
    """Return the December 31 ordinal for each proleptic Gregorian ordinal."""
    days = ordinals - 1
    cycle_400 = torch.div(days, 146097, rounding_mode="floor")
    days = torch.remainder(days, 146097)
    cycle_100 = torch.div(days, 36524, rounding_mode="floor")
    days = torch.remainder(days, 36524)
    cycle_4 = torch.div(days, 1461, rounding_mode="floor")
    days = torch.remainder(days, 1461)
    cycle_1 = torch.div(days, 365, rounding_mode="floor")
    day_in_year = torch.remainder(days, 365)

    terminal_cycle = (cycle_100 == 4) | (cycle_1 == 4)
    year = cycle_400 * 400 + cycle_100 * 100 + cycle_4 * 4 + cycle_1 + 1
    year = year - terminal_cycle.to(dtype=year.dtype)
    is_leap = (torch.remainder(year, 4) == 0) & (
        (torch.remainder(year, 100) != 0) | (torch.remainder(year, 400) == 0)
    )
    days_in_year = 365 + is_leap.to(dtype=year.dtype)
    day_of_year = torch.where(terminal_cycle, days_in_year, day_in_year + 1)
    return ordinals + days_in_year - day_of_year
