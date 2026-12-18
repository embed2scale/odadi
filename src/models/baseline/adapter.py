"""Shared conversion helpers for classical baseline predictions."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Mapping, cast

import polars as pl

from src.data.components.labels import LABEL_COLUMNS, LabelTarget, targets_for_dates


@dataclass(frozen=True)
class BaselineTargetConfig:
    """Label configuration used by baseline prediction adapters."""

    disturbance_label_id_map: dict[int, int]
    revegetalisation_label_id_map: dict[int, int]
    no_disturbance_class_id: int
    ignored_label_codes: frozenset[int] = frozenset()
    filtered_label_codes: frozenset[int] = frozenset()


BASE_PREDICTION_SCHEMA = {
    "sample_id": pl.Int64,
    "date": pl.Date,
    "sensor": pl.String,
    "target_id": pl.Int64,
    "target": pl.String,
    "target_time": pl.Float64,
    "pred_time": pl.Float64,
    "proba_no_disturbance": pl.Float64,
    "proba_disturbance": pl.Float64,
}


def prediction_schema(extra: Mapping[str, pl.DataType]) -> dict[str, pl.DataType]:
    """Return the common prediction schema extended with algorithm columns."""
    return {**BASE_PREDICTION_SCHEMA, **extra}


def labels_frame(labels: list[dict[str, object]]) -> pl.DataFrame:
    """Build a consistently typed label frame, including for empty inputs."""
    if labels:
        return pl.DataFrame(labels).select(list(LABEL_COLUMNS))
    return pl.DataFrame(schema={column: _label_dtype(column) for column in LABEL_COLUMNS})


def targets_for_observations(
    labels: pl.DataFrame,
    *,
    config: BaselineTargetConfig,
    sample_id: int,
    target_dates: Sequence[date],
) -> list[tuple[LabelTarget, int, str]]:
    """Resolve targets and binary representations in observation order."""
    if not target_dates:
        return []
    queries = pl.DataFrame({"sample_id": [sample_id] * len(target_dates), "date": target_dates})
    targets = targets_for_dates(
        labels,
        queries,
        disturbance_label_id_map=config.disturbance_label_id_map,
        revegetalisation_label_id_map=config.revegetalisation_label_id_map,
        no_disturbance_class_id=config.no_disturbance_class_id,
        ignored_label_codes=config.ignored_label_codes,
        filtered_label_codes=config.filtered_label_codes,
    ).select(list(LabelTarget.__annotations__))
    resolved: list[tuple[LabelTarget, int, str]] = []
    for row in targets.iter_rows(named=True):
        target = cast(LabelTarget, row)
        disturbance_id = target["disturbance_id"]
        if disturbance_id == config.no_disturbance_class_id:
            resolved.append((target, 0, "no_disturbance"))
        elif disturbance_id < 0:
            resolved.append((target, disturbance_id, "ignore"))
        else:
            resolved.append((target, 1, "disturbance"))
    return resolved


def prediction_time(observation_date: date, detection_date: date | None) -> float:
    """Return days since detection, or infinity before a detection exists."""
    if detection_date is None or observation_date < detection_date:
        return float("inf")
    return float((observation_date - detection_date).days)


def _label_dtype(column: str) -> pl.DataType:
    if column in {"sample_id", "period_idx", "label"}:
        return pl.Int64
    if column == "is_event":
        return pl.Boolean
    return pl.Date
