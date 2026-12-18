from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, TypedDict

import polars as pl

LABEL_COLUMNS = (
    "sample_id",
    "period_idx",
    "label",
    "start",
    "end_evidence",
    "end_validity",
    "is_event",
)

IGNORE_TARGET = -100


class LabelTarget(TypedDict):
    """Model targets resolved for one sample and date."""

    disturbance_id: int
    time_since_last_event: float
    last_event_start: float
    last_event_end: float
    revegetalisation_state: int
    is_period: bool


@dataclass(frozen=True)
class LabelDateContext:
    """Label metadata matching a sample/date query."""

    closest_past_event: Mapping[str, Any] | None
    current_period: Mapping[str, Any] | None


def load_labels(path: str | Path) -> pl.DataFrame:
    """Load label metadata and keep lookup columns.

    Args:
        path: Parquet file path.

    Returns:
        Label metadata restricted to columns needed for date lookup.
    """
    labels = pl.read_parquet(path)
    return labels.select(list(LABEL_COLUMNS))


def label_context_for_date(
    labels: pl.DataFrame,
    *,
    sample_id: int,
    target_date: date | datetime | str,
    ignored_label_codes: frozenset[int] = frozenset(),
) -> LabelDateContext:
    """Find the current period and closest past event for a sample/date.

    The current period is the latest-starting non-event label period whose
    evidence range contains ``target_date``. The closest past event is the latest
    event for the sample with ``end_evidence <= target_date``.

    Args:
        labels: Cleaned or raw label metadata table.
        sample_id: Sample id to query.
        target_date: Date to resolve.
        ignored_label_codes: Semantic label codes excluded from lookup.

    Returns:
        Matching current period and closest past event rows, if present.
    """
    query_date = _to_date(target_date)
    sample_labels = labels.filter(pl.col("sample_id") == sample_id)

    current_period = (
        sample_labels.filter(
            ~pl.col("is_event")
            & ~pl.col("label").is_in(ignored_label_codes)
            & (pl.col("start") <= query_date)
            & (pl.col("end_evidence") >= query_date)
        )
        .sort(["period_idx"], descending=[True])
        .head(1)
    )
    closest_past_event = (
        sample_labels.filter(
            pl.col("is_event")
            & ~pl.col("label").is_in(ignored_label_codes)
            & (pl.col("end_evidence") <= query_date)
        )
        .sort(["period_idx"], descending=[True])
        .head(1)
    )

    return LabelDateContext(
        closest_past_event=_first_row(closest_past_event),
        current_period=_first_row(current_period),
    )


def target_for_date(
    labels: pl.DataFrame,
    *,
    disturbance_label_id_map: Mapping[int, int],
    revegetalisation_label_id_map: Mapping[int, int],
    no_disturbance_class_id: int,
    ignored_label_codes: frozenset[int] = frozenset(),
    filtered_label_codes: frozenset[int] = frozenset(),
    sample_id: int,
    target_date: date | datetime | str,
) -> LabelTarget:
    """Resolve the model target for a sample and date.

    Disturbance age is zero while a target date falls inside an event evidence
    range, and otherwise measured in days from the event's evidence end date.
    Missing disturbance history uses the configured no-disturbance class and an
    infinite event age. Ignored labels become ``IGNORE_TARGET``; filtered labels
    are removed before event lookup.

    Args:
        labels: Cleaned or raw label metadata table.
        disturbance_label_id_map: Disturbance label code to classifier ID mapping.
        revegetalisation_label_id_map: Continuous revegetalisation label code to
            configured state ID mapping.
        no_disturbance_class_id: Classifier ID for no valid disturbance.
        ignored_label_codes: Semantic label codes represented as ignored targets.
        filtered_label_codes: Semantic label codes excluded from lookup.
        sample_id: Sample id to query.
        target_date: Date to resolve.

    Returns:
        Disturbance class, event age, relative event metadata, revegetalisation
        state, and whether the target date falls inside a continuous period.
    """
    query_date = _to_date(target_date)
    sample_labels = labels.filter(pl.col("sample_id") == sample_id)
    current_period = (
        sample_labels.filter(
            ~pl.col("is_event")
            & ~pl.col("label").is_in(filtered_label_codes)
            & ~pl.col("label").is_in(ignored_label_codes)
            & (pl.col("start") <= query_date)
            & (pl.col("end_evidence") >= query_date)
        )
        .sort(["period_idx"], descending=[True])
        .head(1)
    )
    period_row = _first_row(current_period)
    revegetalisation_state = 0
    if period_row is not None:
        revegetalisation_state = revegetalisation_label_id_map.get(int(period_row["label"]), 0)

    disturbance_codes = frozenset(disturbance_label_id_map) | ignored_label_codes
    disturbance_labels = sample_labels.filter(
        ~pl.col("label").is_in(filtered_label_codes) & pl.col("label").is_in(disturbance_codes)
    )
    active_events = disturbance_labels.filter(
        (pl.col("start") <= query_date) & (pl.col("end_evidence") >= query_date)
    ).sort(["period_idx"], descending=[True])
    if active_events.height > 1:
        raise ValueError(
            f"Found {active_events.height} overlapping disturbance events for "
            f"sample_id={sample_id} at target_date={query_date}."
        )

    event_row = _first_row(active_events)
    is_active_event = event_row is not None
    if event_row is None:
        past_events = (
            disturbance_labels.filter(pl.col("end_evidence") <= query_date)
            .sort(["end_evidence", "period_idx"], descending=[True, True])
            .head(1)
        )
        event_row = _first_row(past_events)

    if event_row is None:
        return {
            "disturbance_id": no_disturbance_class_id,
            "time_since_last_event": float("inf"),
            "last_event_start": float("inf"),
            "last_event_end": float("inf"),
            "revegetalisation_state": revegetalisation_state,
            "is_period": period_row is not None,
        }

    event_label = int(event_row["label"])
    is_period_target = not bool(event_row["is_event"])
    event_start = _to_date(event_row["start"])
    event_end = _to_date(event_row["end_evidence"])
    event_id = (
        IGNORE_TARGET
        if event_label in ignored_label_codes
        else disturbance_label_id_map.get(event_label, IGNORE_TARGET)
    )
    time_since_last_event = 0.0 if is_active_event else float((query_date - event_end).days)
    if event_id == IGNORE_TARGET:
        time_since_last_event = float(IGNORE_TARGET)

    return {
        "disturbance_id": event_id,
        "time_since_last_event": time_since_last_event,
        "last_event_start": float((event_start - query_date).days),
        "last_event_end": float((event_end - query_date).days),
        "revegetalisation_state": revegetalisation_state,
        "is_period": is_period_target,
    }


def targets_for_dates(
    labels: pl.DataFrame,
    queries: pl.DataFrame,
    *,
    disturbance_label_id_map: Mapping[int, int],
    revegetalisation_label_id_map: Mapping[int, int],
    no_disturbance_class_id: int,
    ignored_label_codes: frozenset[int] = frozenset(),
    filtered_label_codes: frozenset[int] = frozenset(),
) -> pl.DataFrame:
    """Resolve model targets for many sample/date queries with Polars joins.

    Args:
        labels: Cleaned or raw label metadata table.
        queries: Query rows containing at least ``sample_id`` and ``date``.
        disturbance_label_id_map: Disturbance label code to classifier ID mapping.
        revegetalisation_label_id_map: Continuous revegetalisation label code to
            configured state ID mapping.
        no_disturbance_class_id: Classifier ID for no valid disturbance.
        ignored_label_codes: Semantic label codes represented as ignored targets.
        filtered_label_codes: Semantic label codes excluded from lookup.

    Returns:
        Query rows with the same order and appended target columns.
    """
    if "sample_id" not in queries.columns or "date" not in queries.columns:
        raise ValueError("queries must contain 'sample_id' and 'date' columns.")
    if queries.is_empty():
        return queries.with_columns(
            pl.lit(None, dtype=pl.Int64).alias("disturbance_id"),
            pl.lit(None, dtype=pl.Float64).alias("time_since_last_event"),
            pl.lit(None, dtype=pl.Float64).alias("last_event_start"),
            pl.lit(None, dtype=pl.Float64).alias("last_event_end"),
            pl.lit(None, dtype=pl.Int64).alias("revegetalisation_state"),
            pl.lit(None, dtype=pl.Boolean).alias("is_period"),
        )

    indexed_queries = queries.with_row_index("__query_id")
    base_targets = indexed_queries.select("__query_id")

    current_periods = _current_period_targets(
        indexed_queries,
        labels,
        revegetalisation_label_id_map=revegetalisation_label_id_map,
        ignored_label_codes=ignored_label_codes,
        filtered_label_codes=filtered_label_codes,
    )
    disturbance_targets = _disturbance_targets(
        indexed_queries,
        labels,
        disturbance_label_id_map=disturbance_label_id_map,
        no_disturbance_class_id=no_disturbance_class_id,
        ignored_label_codes=ignored_label_codes,
        filtered_label_codes=filtered_label_codes,
    )

    return (
        indexed_queries.join(current_periods, on="__query_id", how="left")
        .join(base_targets.join(disturbance_targets, on="__query_id", how="left"), on="__query_id")
        .with_columns(
            pl.col("revegetalisation_state").fill_null(0).cast(pl.Int64),
            pl.col("has_current_period").fill_null(False),
            pl.col("disturbance_id").fill_null(no_disturbance_class_id).cast(pl.Int64),
            pl.col("time_since_last_event").fill_null(float("inf")).cast(pl.Float64),
            pl.col("last_event_start").fill_null(float("inf")).cast(pl.Float64),
            pl.col("last_event_end").fill_null(float("inf")).cast(pl.Float64),
            pl.when(pl.col("is_period").is_null())
            .then(pl.col("has_current_period").fill_null(False))
            .otherwise(pl.col("is_period"))
            .alias("is_period"),
        )
        .sort("__query_id")
        .drop(["__query_id", "has_current_period"])
    )


def _current_period_targets(
    queries: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    revegetalisation_label_id_map: Mapping[int, int],
    ignored_label_codes: frozenset[int],
    filtered_label_codes: frozenset[int],
) -> pl.DataFrame:
    period_labels = labels.filter(
        ~pl.col("is_event")
        & ~pl.col("label").is_in(filtered_label_codes)
        & ~pl.col("label").is_in(ignored_label_codes)
    )
    if period_labels.is_empty():
        return pl.DataFrame(
            schema={
                "__query_id": pl.UInt32,
                "revegetalisation_state": pl.Int64,
                "has_current_period": pl.Boolean,
            }
        )

    return (
        queries.join(period_labels, on="sample_id", how="inner", suffix="__label")
        .filter((pl.col("start") <= pl.col("date")) & (pl.col("end_evidence") >= pl.col("date")))
        .sort(["__query_id", "period_idx"], descending=[False, True])
        .unique("__query_id", keep="first", maintain_order=True)
        .select(
            "__query_id",
            pl.col("label")
            .replace_strict(revegetalisation_label_id_map, default=0)
            .cast(pl.Int64)
            .alias("revegetalisation_state"),
            pl.lit(True).alias("has_current_period"),
        )
    )


def _disturbance_targets(
    queries: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    disturbance_label_id_map: Mapping[int, int],
    no_disturbance_class_id: int,
    ignored_label_codes: frozenset[int],
    filtered_label_codes: frozenset[int],
) -> pl.DataFrame:
    disturbance_codes = frozenset(disturbance_label_id_map) | ignored_label_codes
    disturbance_labels = labels.filter(
        ~pl.col("label").is_in(filtered_label_codes) & pl.col("label").is_in(disturbance_codes)
    )
    if disturbance_labels.is_empty():
        return pl.DataFrame(
            schema={
                "__query_id": pl.UInt32,
                "disturbance_id": pl.Int64,
                "time_since_last_event": pl.Float64,
                "last_event_start": pl.Float64,
                "last_event_end": pl.Float64,
                "is_period": pl.Boolean,
            }
        )

    joined = queries.join(disturbance_labels, on="sample_id", how="inner", suffix="__label")
    active = joined.filter(
        (pl.col("start") <= pl.col("date")) & (pl.col("end_evidence") >= pl.col("date"))
    )
    overlapping = active.group_by("__query_id").len().filter(pl.col("len") > 1)
    if not overlapping.is_empty():
        row = (
            active.join(overlapping, on="__query_id", how="inner")
            .select("__query_id", "sample_id", "date", "len")
            .sort("__query_id")
            .row(0, named=True)
        )
        raise ValueError(
            f"Found {row['len']} overlapping disturbance events for "
            f"sample_id={row['sample_id']} at target_date={row['date']}."
        )

    active_targets = (
        active.sort(["__query_id", "period_idx"], descending=[False, True])
        .unique("__query_id", keep="first", maintain_order=True)
        .with_columns(pl.lit(True).alias("__is_active_event"))
    )
    past_targets = (
        joined.filter(pl.col("end_evidence") <= pl.col("date"))
        .sort(["__query_id", "end_evidence", "period_idx"], descending=[False, True, True])
        .unique("__query_id", keep="first", maintain_order=True)
        .with_columns(pl.lit(False).alias("__is_active_event"))
    )
    selected = (
        pl.concat([active_targets, past_targets], how="vertical")
        .sort(["__query_id", "__is_active_event"], descending=[False, True])
        .unique("__query_id", keep="first", maintain_order=True)
    )

    return selected.select(
        "__query_id",
        pl.when(pl.col("label").is_in(ignored_label_codes))
        .then(pl.lit(IGNORE_TARGET))
        .otherwise(pl.col("label").replace_strict(disturbance_label_id_map, default=IGNORE_TARGET))
        .cast(pl.Int64)
        .alias("disturbance_id"),
        pl.when(pl.col("label").is_in(ignored_label_codes))
        .then(pl.lit(float(IGNORE_TARGET)))
        .when(pl.col("__is_active_event"))
        .then(pl.lit(0.0))
        .otherwise((pl.col("date") - pl.col("end_evidence")).dt.total_days().cast(pl.Float64))
        .alias("time_since_last_event"),
        (pl.col("start") - pl.col("date"))
        .dt.total_days()
        .cast(pl.Float64)
        .alias("last_event_start"),
        (pl.col("end_evidence") - pl.col("date"))
        .dt.total_days()
        .cast(pl.Float64)
        .alias("last_event_end"),
        (~pl.col("is_event")).alias("is_period"),
    ).with_columns(
        pl.when(pl.col("disturbance_id") == IGNORE_TARGET)
        .then(pl.lit(float(IGNORE_TARGET)))
        .otherwise(pl.col("time_since_last_event"))
        .alias("time_since_last_event")
    )


def _to_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def _first_row(frame: pl.DataFrame) -> Mapping[str, Any] | None:
    rows = frame.to_dicts()
    if not rows:
        return None
    return rows[0]
