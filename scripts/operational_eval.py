"""Evaluate saved predictions as an operational alert stream.

The evaluator turns dated model outputs into alerts before comparing those
alerts with official disturbance events. The central
``evaluate_operational_predictions`` function deliberately reads as a short,
linear description of that process. Each substantial step lives in a small
function below it.
"""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import polars as pl
import rootutils

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.components.layout import load_official_timeline
from src.utils.saved_prediction_eval import (
    DEFAULT_LABEL_MAPPING_CONFIG,
    LabelMappingConfig,
    load_label_mapping_config,
    load_official_labels,
    load_split_sample_ids,
)

PredictionMode = Literal["probability", "hard", "logit"]
FilterType = Literal["binary", "cusum"]
ClassValue: TypeAlias = float | Mapping[str, float]
AlertClass: TypeAlias = str | None

DEFAULT_T_BEFORE_DAYS = 14
DEFAULT_T_AFTER_DAYS = 60
DEFAULT_START_OFFSET_YEARS = 1
# Disturbances begin within the first year of S2 observations for these samples.
EXCLUDED_SAMPLE_IDS = frozenset(
    {242, 396, 397, 398, 399, 400, 418, 419, 420, 421, 425, 426, 431, 432, 729, 943}
)


@dataclass(frozen=True)
class NegativeBinaryEvaluationConfig:
    """Parameters for ``1 - p(No Disturbance)`` evaluation.

    Args:
        alpha: Probability threshold above which an observation increments +1 (in binary mode),
            or probability offset subtracted from observation (in cusum mode).
        accumulator_threshold: Accumulator value that emits an alert.
        rest_period_days: Days during which another alert cannot be emitted.
        filter_type: "binary" or "cusum".
    """

    alpha: float
    accumulator_threshold: float
    rest_period_days: int
    filter_type: FilterType = "binary"


@dataclass(frozen=True)
class OperationalEvaluationConfig:
    """Parameters that turn saved predictions into operational alerts.

    Args:
        prediction_mode: Kind of values stored in the prediction columns.
        class_columns: Mapping from class names to prediction columns. Include
            the no-disturbance column when a multiclass logit softmax needs it.
        classless_column: Prediction column for a classless binary method.
        filter_enabled: Whether to apply the one-sided CUSUM.
        alpha: CUSUM probability offset. Required for filtered probabilities
            and logits.
        accumulator_threshold: CUSUM alert threshold.
        direct_probability_threshold: Probability threshold used without CUSUM.
        rest_period_days: Days during which a class cannot emit another alert.
        t_before_days: Maximum days before event start that can match, shortened
            to the previous strictly earlier S2 observation when closer.
        t_after_days: Days after evidence end that can match the event.
        start_offset_years: Calendar years after the first official S2 observation.
        monitoring_start_column: Optional detector-produced date column overriding
            the S2 offset. Samples without initialized monitoring are excluded.
        require_full_post_event_window: Whether to censor events without their
            complete post-event observation window. Monitoring stops before
            the first censored or ignored disturbance in each sample.
        negative_binary: Optional second evaluation based on
            ``1 - p(No Disturbance)``.
        assert_no_events_during_fitting: Require event-free initial observations.
            Disable for fixed methods to retain early events in the scored cohort.
        exclude_initial_disturbance_samples: Exclude known and detected sites
            disturbed before monitoring. Disable to retain the complete cohort.
        monitoring_start_sensor: Use the first S2 observation by default; None
            uses the first observation of any sensor for the historical kNN protocol.
    """

    prediction_mode: PredictionMode
    class_columns: Mapping[str, str] | None
    classless_column: str | None
    filter_enabled: bool
    alpha: ClassValue | None
    accumulator_threshold: ClassValue | None
    direct_probability_threshold: ClassValue | None
    rest_period_days: ClassValue
    t_before_days: int = DEFAULT_T_BEFORE_DAYS
    t_after_days: int = DEFAULT_T_AFTER_DAYS
    start_offset_years: int = DEFAULT_START_OFFSET_YEARS
    require_full_post_event_window: bool = False
    filter_type: FilterType = "cusum"
    negative_binary: NegativeBinaryEvaluationConfig | None = None
    monitoring_start_column: str | None = None
    assert_no_events_during_fitting: bool = True
    exclude_initial_disturbance_samples: bool = True
    monitoring_start_sensor: Literal["s2"] | None = "s2"


@dataclass(frozen=True)
class PreparedPredictions:
    """Normalized prediction values and the class represented by each column."""

    frame: pl.DataFrame
    score_columns: tuple[str, ...]
    alert_classes: tuple[AlertClass, ...]
    values_are_continuous: bool


@dataclass(frozen=True)
class Event:
    """One official disturbance event used during alert matching."""

    event_id: str
    sample_id: int
    true_class: str
    start: date
    end_evidence: date
    window_start: date
    is_continuous: bool = False


@dataclass(frozen=True)
class Alert:
    """One class alert emitted by the prediction filter."""

    sample_id: int
    date: date
    predicted_class: AlertClass


@dataclass(frozen=True)
class MatchedAlert:
    """One emitted class alert with its optional ground-truth match."""

    sample_id: int
    date: date
    predicted_class: AlertClass
    matched_event_id: str | None
    true_class: str | None
    lag_days: int | None


@dataclass(frozen=True)
class AlertGroup:
    """All class alerts emitted for one sample on one date."""

    sample_id: int
    date: date
    alert_indices: tuple[int, ...]


@dataclass(frozen=True)
class MatchResult:
    """Alert matches and the IDs of detected events."""

    alerts: tuple[MatchedAlert, ...]
    alert_groups: tuple[AlertGroup, ...]
    matched_event_ids: frozenset[str]


def evaluate_operational_predictions(
    predictions: pl.DataFrame,
    *,
    labels: pl.DataFrame,
    timeline: pl.DataFrame,
    label_mapping: LabelMappingConfig,
    config: OperationalEvaluationConfig,
    evaluation_sample_ids: Collection[int] | None = None,
) -> dict[str, object]:
    """Run the complete operational evaluation in explicit, linear steps.

    Args:
        predictions: Dated model outputs for one evaluation run.
        labels: Official DISFOR label rows.
        timeline: Full official observation timeline with sample_id, date, and sensor.
        label_mapping: Mapping from official label codes to model classes.
        config: Filtering and matching parameters for this run.
        evaluation_sample_ids: Complete evaluation cohort. Samples without
            predictions remain in the event denominator unless detector context
            is required. Sites disturbed during fitting are excluded entirely.

    Returns:
        A JSON-compatible dictionary containing metrics and emitted alerts.
    """
    # Step 1: Validate the three input tables and resolve the evaluation cohort.
    predictions = _validate_predictions(predictions, config=config)
    labels = _validate_labels(labels)
    timeline = _validate_timeline(timeline)
    sample_ids = _resolve_evaluation_sample_ids(
        predictions,
        evaluation_sample_ids=evaluation_sample_ids,
        exclude_initial_disturbance_samples=config.exclude_initial_disturbance_samples,
    )

    # Step 2: Compute the per-sample monitoring start from the full timeline.
    evaluation_starts = _compute_evaluation_starts(
        timeline,
        sample_ids=sample_ids,
        offset_years=config.start_offset_years,
        predictions=predictions,
        start_column=config.monitoring_start_column,
        sensor=config.monitoring_start_sensor,
    )
    excluded_context_ids = tuple(
        sample_id for sample_id in sample_ids if sample_id not in evaluation_starts
    )
    excluded_sample_ids = (
        _samples_with_fitting_disturbances(
            labels, evaluation_starts=evaluation_starts, label_mapping=label_mapping
        )
        if (config.start_offset_years > 0 or config.monitoring_start_column is not None)
        and config.exclude_initial_disturbance_samples
        else ()
    )
    sample_ids = tuple(
        sample_id
        for sample_id in sample_ids
        if sample_id not in excluded_sample_ids and sample_id not in excluded_context_ids
    )
    predictions = predictions.filter(pl.col("sample_id").is_in(sample_ids))
    if config.monitoring_start_column is not None and not sample_ids:
        raise ValueError("No eligible samples after detector context and fitting exclusions.")

    # Step 3: Convert official labels into the disturbance events to score.
    events = _prepare_events(
        labels,
        timeline=timeline,
        t_before_days=config.t_before_days,
        label_mapping=label_mapping,
        sample_ids=sample_ids,
    )
    evaluation_ends = _compute_evaluation_ends(
        events,
        labels=labels,
        timeline=timeline,
        label_mapping=label_mapping,
        sample_ids=sample_ids,
        config=config,
    )
    predictions, included_events = _stop_evaluation_before_events(
        predictions, events=events, evaluation_ends=evaluation_ends
    )
    censored_event_count = len(events) - len(included_events)
    events = included_events
    if config.assert_no_events_during_fitting:
        _assert_no_events_during_fitting(events, evaluation_starts=evaluation_starts)

    # Step 4: Remove fitting-period rows, then turn logits into probabilities.
    predictions = _filter_predictions_to_evaluation_period(
        predictions,
        evaluation_starts=evaluation_starts,
    )
    prepared_predictions = _preprocess_prediction_values(
        predictions,
        label_mapping=label_mapping,
        config=config,
    )

    # Step 5: Apply CUSUM or direct thresholding to produce class alerts.
    alerts = _generate_alerts(prepared_predictions, config=config)

    # Step 6: Match binary alert groups, allowing repeats for continuous events.
    matches = _match_alerts_to_events(
        alerts,
        events=events,
        t_after_days=config.t_after_days,
    )

    # Step 7: Compute binary, class-wise, macro, and lag metrics.
    metrics = _compute_metrics(
        matches,
        alerts=alerts,
        events=events,
        disturbance_classes=_disturbance_class_names(label_mapping),
        has_class_predictions=prepared_predictions.alert_classes != (None,),
        t_after_days=config.t_after_days,
    )

    # Step 8: Optionally evaluate the pooled probability of any disturbance.
    negative_binary = _evaluate_negative_binary_predictions(
        predictions,
        events=events,
        label_mapping=label_mapping,
        config=config,
    )

    # Step 9: Assemble the exact JSON-compatible result returned by the CLI.
    result = _build_evaluation_result(
        config=config,
        metrics=metrics,
        alerts=matches.alerts,
        negative_binary=negative_binary,
        included_event_count=len(events),
        censored_event_count=censored_event_count,
    )
    result["cohort"] = {
        "included_samples": len(sample_ids),
        "excluded_fitting_sample_ids": list(excluded_sample_ids),
        "excluded_context_sample_ids": list(excluded_context_ids),
    }
    return result


def _validate_predictions(
    predictions: pl.DataFrame,
    *,
    config: OperationalEvaluationConfig,
) -> pl.DataFrame:
    """Validate prediction columns, dates, modes, and filter parameters."""
    required = {"sample_id", "date"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Predictions are missing required columns: {missing}.")

    _validate_prediction_column_selection(predictions, config=config)
    _validate_non_negative("t_before_days", config.t_before_days)
    _validate_non_negative("t_after_days", config.t_after_days)
    _validate_non_negative("start_offset_years", config.start_offset_years)

    normalized = predictions.with_columns(
        pl.col("sample_id").cast(pl.Int64),
        pl.col("date").cast(pl.Date),
    )
    if normalized.select("sample_id", "date").null_count().to_numpy().sum() > 0:
        raise ValueError("Prediction sample_id and date values must be non-null.")
    return normalized


def _validate_labels(labels: pl.DataFrame) -> pl.DataFrame:
    """Validate and normalize the official label table."""
    required = {"sample_id", "period_idx", "label", "start", "end_evidence"}
    missing = sorted(required - set(labels.columns))
    if missing:
        raise ValueError(f"Labels are missing required columns: {missing}.")

    normalized = labels.with_columns(
        pl.col("sample_id").cast(pl.Int64),
        pl.col("period_idx").cast(pl.Int64),
        pl.col("label").cast(pl.Int64),
        pl.col("start").cast(pl.Date),
        pl.col("end_evidence").cast(pl.Date),
    )
    if normalized.select(list(required)).null_count().to_numpy().sum() > 0:
        raise ValueError("Required label values must be non-null.")
    invalid_ranges = normalized.filter(pl.col("end_evidence") < pl.col("start"))
    if not invalid_ranges.is_empty():
        raise ValueError("Every label end_evidence date must be on or after its start date.")
    if normalized.select("sample_id", "period_idx").is_duplicated().any():
        raise ValueError("Label (sample_id, period_idx) identifiers must be unique.")
    return normalized


def _validate_timeline(timeline: pl.DataFrame) -> pl.DataFrame:
    """Validate and normalize the official all-sensor observation timeline."""
    required = {"sample_id", "date", "sensor"}
    missing = sorted(required - set(timeline.columns))
    if missing:
        raise ValueError(f"Timeline is missing required columns: {missing}.")

    normalized = timeline.with_columns(
        pl.col("sample_id").cast(pl.Int64),
        pl.col("date").cast(pl.Date),
    ).select("sample_id", "date", "sensor")
    if normalized.null_count().to_numpy().sum() > 0:
        raise ValueError("Timeline sample_id, date, and sensor values must be non-null.")
    return normalized.unique().sort(["sample_id", "date"])


def _resolve_evaluation_sample_ids(
    predictions: pl.DataFrame,
    *,
    evaluation_sample_ids: Collection[int] | None,
    exclude_initial_disturbance_samples: bool = True,
) -> tuple[int, ...]:
    """Validate the cohort, optionally excluding known first-year disturbance sites.

    Downstream evaluation-period filtering also drops their prediction rows.
    """
    excluded = EXCLUDED_SAMPLE_IDS if exclude_initial_disturbance_samples else frozenset()
    prediction_ids = {
        int(value) for value in predictions["sample_id"].unique().to_list()
    } - excluded
    if evaluation_sample_ids is None:
        if not prediction_ids:
            raise ValueError("Empty predictions require an explicit evaluation cohort.")
        return tuple(sorted(prediction_ids))

    sample_ids = tuple(sorted({int(value) for value in evaluation_sample_ids} - excluded))
    if not sample_ids:
        raise ValueError("The evaluation cohort must contain at least one sample.")
    unexpected = sorted(prediction_ids - set(sample_ids))
    if unexpected:
        raise ValueError(f"Predictions contain samples outside the cohort: {unexpected[:5]}.")
    return sample_ids


def _compute_evaluation_starts(
    timeline: pl.DataFrame,
    *,
    sample_ids: Sequence[int],
    offset_years: int,
    predictions: pl.DataFrame | None = None,
    start_column: str | None = None,
    sensor: Literal["s2"] | None = "s2",
) -> dict[int, date]:
    """Use detector readiness when supplied, otherwise the configured sensor offset."""
    if start_column is not None:
        if predictions is None or start_column not in predictions.columns:
            raise ValueError(f"Predictions must contain monitoring start column {start_column!r}.")
        starts = (
            predictions.filter(pl.col("sample_id").is_in(sample_ids))
            .group_by("sample_id")
            .agg(
                pl.col(start_column).n_unique().alias("start_count"),
                pl.col(start_column).first().cast(pl.Date).alias("start"),
                pl.col("date").max().alias("last_date"),
            )
        )
        if starts.filter((pl.col("start_count") != 1) | pl.col("start").is_null()).height:
            raise ValueError(f"{start_column} must be non-null and constant per sample.")
        return dict(
            starts.filter(pl.col("last_date") >= pl.col("start"))
            .select("sample_id", "start")
            .iter_rows()
        )
    if sensor is not None:
        timeline = timeline.filter(pl.col("sensor") == sensor)
    first_dates = {
        int(row["sample_id"]): row["first_date"]
        for row in (
            timeline.filter(pl.col("sample_id").is_in(sample_ids))
            .group_by("sample_id")
            .agg(pl.col("date").min().alias("first_date"))
            .iter_rows(named=True)
        )
    }
    missing = sorted(set(sample_ids) - set(first_dates))
    if missing:
        raise ValueError(
            f"The official timeline has no {sensor.upper() if sensor else 'sensor'} observations "
            f"for cohort samples: {missing[:5]}."
        )
    return {
        sample_id: _add_calendar_years(first_date, offset_years)
        for sample_id, first_date in first_dates.items()
    }


def _samples_with_fitting_disturbances(
    labels: pl.DataFrame,
    *,
    evaluation_starts: Mapping[int, date],
    label_mapping: LabelMappingConfig,
) -> tuple[int, ...]:
    """Identify entire sites disturbed before monitoring, including unscored classes."""
    disturbance_codes = (
        set(label_mapping.disturbance_label_id_map)
        | set(label_mapping.ignored_label_codes)
        | set(label_mapping.filtered_label_codes)
    )
    return tuple(
        sorted(
            {
                int(sample_id)
                for sample_id, start in labels.filter(pl.col("label").is_in(disturbance_codes))
                .select("sample_id", "start")
                .iter_rows()
                if sample_id in evaluation_starts and start < evaluation_starts[sample_id]
            }
        )
    )


def _prepare_events(
    labels: pl.DataFrame,
    *,
    timeline: pl.DataFrame,
    t_before_days: int,
    label_mapping: LabelMappingConfig,
    sample_ids: Sequence[int],
) -> tuple[Event, ...]:
    """Map official disturbance labels to typed evaluation events."""
    valid_codes = set(label_mapping.disturbance_label_id_map)
    valid_codes -= set(label_mapping.filtered_label_codes)
    valid_codes -= set(label_mapping.ignored_label_codes)
    event_rows = labels.filter(
        pl.col("sample_id").is_in(sample_ids) & pl.col("label").is_in(valid_codes)
    ).sort(["sample_id", "start", "end_evidence", "period_idx"])

    s2_dates: dict[int, list[date]] = {}
    for sample_id, observation_date in (
        timeline.filter(pl.col("sensor") == "s2")
        .select("sample_id", "date")
        .unique()
        .sort(["sample_id", "date"])
        .iter_rows()
    ):
        s2_dates.setdefault(sample_id, []).append(observation_date)

    events: list[Event] = []
    for row in event_rows.iter_rows(named=True):
        target_id = label_mapping.disturbance_label_id_map[int(row["label"])]
        true_class = label_mapping.disturbance_class_name_map[target_id]
        sample_id = int(row["sample_id"])
        period_idx = int(row["period_idx"])
        window_start = row["start"] - timedelta(days=t_before_days)
        observation_dates = s2_dates.get(sample_id, [])
        previous_index = bisect_left(observation_dates, row["start"]) - 1
        if previous_index >= 0:
            window_start = max(window_start, observation_dates[previous_index])
        events.append(
            Event(
                event_id=f"{sample_id}:{period_idx}",
                sample_id=sample_id,
                true_class=true_class,
                start=row["start"],
                end_evidence=row["end_evidence"],
                is_continuous=int(row["label"]) in {230, 231, 232},
                window_start=window_start,
            )
        )
    return tuple(events)


def _assert_no_events_during_fitting(
    events: Sequence[Event],
    *,
    evaluation_starts: Mapping[int, date],
) -> None:
    """Assert the configured fitting period contains no disturbance start."""
    fitting_events = [event for event in events if event.start < evaluation_starts[event.sample_id]]
    assert not fitting_events, (
        "The start offset overlaps a disturbance event. Calibrate start_offset_years so every "
        f"event begins during evaluation. First conflict: {fitting_events[0] if fitting_events else None}."
    )


def _compute_evaluation_ends(
    events: Sequence[Event],
    *,
    labels: pl.DataFrame,
    timeline: pl.DataFrame,
    label_mapping: LabelMappingConfig,
    sample_ids: Sequence[int],
    config: OperationalEvaluationConfig,
) -> dict[int, date]:
    """Find each sample's first censored or ignored disturbance start."""
    ends: dict[int, date] = {}
    if config.require_full_post_event_window:
        last_dates = dict(timeline.group_by("sample_id").agg(pl.col("date").max()).iter_rows())
        for event in events:
            if last_dates[event.sample_id] < event.end_evidence + timedelta(
                days=config.t_after_days
            ):
                ends[event.sample_id] = min(ends.get(event.sample_id, date.max), event.start)

    ignored_starts = (
        labels.filter(
            pl.col("sample_id").is_in(sample_ids)
            & pl.col("label").is_in(label_mapping.ignored_label_codes)
            & ~pl.col("label").is_in(label_mapping.filtered_label_codes)
        )
        .group_by("sample_id")
        .agg(pl.col("start").min())
    )
    for sample_id, start in ignored_starts.iter_rows():
        ends[sample_id] = min(ends.get(sample_id, date.max), start)
    return ends


def _stop_evaluation_before_events(
    predictions: pl.DataFrame,
    *,
    events: Sequence[Event],
    evaluation_ends: Mapping[int, date],
) -> tuple[pl.DataFrame, tuple[Event, ...]]:
    """Stop each affected sample immediately before its first excluded event."""
    if not evaluation_ends:
        return predictions, tuple(events)
    ends = pl.DataFrame(
        {"sample_id": list(evaluation_ends), "__evaluation_end": list(evaluation_ends.values())}
    )
    predictions = (
        predictions.join(ends, on="sample_id", how="left")
        .filter(
            pl.col("__evaluation_end").is_null() | (pl.col("date") < pl.col("__evaluation_end"))
        )
        .drop("__evaluation_end")
    )
    kept = tuple(
        event for event in events if event.start < evaluation_ends.get(event.sample_id, date.max)
    )
    return predictions, kept


def _filter_predictions_to_evaluation_period(
    predictions: pl.DataFrame,
    *,
    evaluation_starts: Mapping[int, date],
) -> pl.DataFrame:
    """Discard fitting-period predictions and keep missing dates as missing."""
    starts = pl.DataFrame(
        {
            "sample_id": list(evaluation_starts),
            "__evaluation_start": list(evaluation_starts.values()),
        }
    )
    return (
        predictions.join(starts, on="sample_id", how="inner")
        .filter(pl.col("date") >= pl.col("__evaluation_start"))
        .drop("__evaluation_start")
        .sort(["sample_id", "date"])
    )


def _preprocess_prediction_values(
    predictions: pl.DataFrame,
    *,
    label_mapping: LabelMappingConfig,
    config: OperationalEvaluationConfig,
) -> PreparedPredictions:
    """Convert selected probabilities, hard values, or logits to scores."""
    selected_classes, selected_columns = _selected_prediction_columns(config)
    configured_classes = set(label_mapping.disturbance_class_name_map.values())
    unknown_classes = sorted(
        class_name
        for class_name in selected_classes
        if class_name is not None and class_name not in configured_classes
    )
    if unknown_classes:
        raise ValueError(f"Prediction columns use unknown classes: {unknown_classes}.")

    values = _normalized_prediction_values(
        predictions,
        selected_columns=selected_columns,
        prediction_mode=config.prediction_mode,
    )

    no_disturbance = label_mapping.disturbance_class_name_map[label_mapping.no_disturbance_class_id]
    alert_indices = [
        index for index, class_name in enumerate(selected_classes) if class_name != no_disturbance
    ]
    if not alert_indices:
        raise ValueError("At least one selected column must represent a disturbance.")

    score_columns = tuple(f"__operational_score_{index}" for index in range(len(alert_indices)))
    alert_classes = tuple(selected_classes[index] for index in alert_indices)
    score_frame = pl.DataFrame(
        {
            column: values[:, source_index]
            for column, source_index in zip(score_columns, alert_indices, strict=True)
        }
    )
    prepared = pl.concat(
        [predictions.select("sample_id", "date"), score_frame],
        how="horizontal",
    ).sort(["sample_id", "date"])
    return PreparedPredictions(
        frame=prepared,
        score_columns=score_columns,
        alert_classes=alert_classes,
        values_are_continuous=config.prediction_mode != "hard",
    )


def _evaluate_negative_binary_predictions(
    predictions: pl.DataFrame,
    *,
    events: Sequence[Event],
    label_mapping: LabelMappingConfig,
    config: OperationalEvaluationConfig,
) -> dict[str, object] | None:
    """Evaluate an optional classless stream from ``1 - p(No Disturbance)``."""
    if config.negative_binary is None:
        return None

    prepared = _prepare_negative_binary_predictions(
        predictions,
        label_mapping=label_mapping,
        config=config,
    )
    filter_config = _negative_binary_filter_config(config)
    alerts = _generate_alerts(prepared, config=filter_config)
    matches = _match_alerts_to_events(
        alerts,
        events=events,
        t_after_days=config.t_after_days,
    )
    metrics = _compute_metrics(
        matches,
        alerts=alerts,
        events=events,
        disturbance_classes=_disturbance_class_names(label_mapping),
        has_class_predictions=False,
        t_after_days=config.t_after_days,
    )
    return {
        "parameters": asdict(config.negative_binary),
        "binary_metrics": metrics["binary_metrics"],
        "lag_metrics": metrics["lag_metrics"],
        "alerts": _serialize_alerts(matches.alerts),
    }


def _prepare_negative_binary_predictions(
    predictions: pl.DataFrame,
    *,
    label_mapping: LabelMappingConfig,
    config: OperationalEvaluationConfig,
) -> PreparedPredictions:
    """Build one classless score column containing ``1 - p(No Disturbance)``."""
    if config.prediction_mode == "hard" or not config.class_columns:
        raise ValueError(
            "Negative-binary evaluation requires class-specific probabilities or logits."
        )

    selected_classes, selected_columns = _selected_prediction_columns(config)
    no_disturbance = label_mapping.disturbance_class_name_map[label_mapping.no_disturbance_class_id]
    if no_disturbance not in selected_classes:
        raise ValueError(
            f"Negative-binary evaluation requires a class column for {no_disturbance!r}."
        )

    probabilities = _normalized_prediction_values(
        predictions,
        selected_columns=selected_columns,
        prediction_mode=config.prediction_mode,
    )
    no_disturbance_index = selected_classes.index(no_disturbance)
    score_column = "__negative_binary_score"
    score_frame = pl.DataFrame({score_column: 1.0 - probabilities[:, no_disturbance_index]})
    prepared = pl.concat(
        [predictions.select("sample_id", "date"), score_frame],
        how="horizontal",
    ).sort(["sample_id", "date"])
    return PreparedPredictions(
        frame=prepared,
        score_columns=(score_column,),
        alert_classes=(None,),
        values_are_continuous=True,
    )


def _generate_alerts(
    predictions: PreparedPredictions,
    *,
    config: OperationalEvaluationConfig,
) -> tuple[Alert, ...]:
    """Process observations chronologically and emit at most one alert per class/date."""
    parameters = _resolve_filter_parameters(predictions.alert_classes, config=config)
    accumulators: dict[tuple[int, AlertClass], float] = {}
    rest_until: dict[tuple[int, AlertClass], date] = {}
    alerts: list[Alert] = []

    # Same-date S1 and S2 rows form a batch. This prevents sensor ordering from
    # changing the accumulator clamp or choosing which sensor starts the rest period.
    for group in predictions.frame.partition_by(
        ["sample_id", "date"],
        maintain_order=True,
        include_key=True,
    ):
        sample_id = int(group["sample_id"][0])
        observation_date = group["date"][0]

        for score_column, class_name in zip(
            predictions.score_columns,
            predictions.alert_classes,
            strict=True,
        ):
            state_key = (sample_id, class_name)
            if observation_date <= rest_until.get(state_key, date.min):
                continue

            values = group[score_column].to_numpy()
            should_alert = _update_filter_state(
                values,
                state_key=state_key,
                accumulators=accumulators,
                class_name=class_name,
                values_are_continuous=predictions.values_are_continuous,
                config=config,
                parameters=parameters,
            )
            if not should_alert:
                continue

            alerts.append(
                Alert(
                    sample_id=sample_id,
                    date=observation_date,
                    predicted_class=class_name,
                )
            )
            accumulators[state_key] = 0.0
            rest_days = int(parameters["rest_period_days"][class_name])
            rest_until[state_key] = observation_date + timedelta(days=rest_days)

    return tuple(alerts)


def _match_alerts_to_events(
    alerts: Sequence[Alert],
    *,
    events: Sequence[Event],
    t_after_days: int,
) -> MatchResult:
    """Match chronologically, preferring undetected events over continuous repeats."""
    alert_groups = _group_alerts_for_binary_metrics(alerts)
    events_by_sample: dict[int, list[Event]] = {}
    for event in events:
        events_by_sample.setdefault(event.sample_id, []).append(event)

    matched_by_alert_index: dict[int, Event] = {}
    matched_event_ids: set[str] = set()
    for group in alert_groups:
        candidates = events_by_sample.get(group.sample_id, [])
        matched_event = next(
            (
                event
                for event in candidates
                if event.event_id not in matched_event_ids
                and event.window_start
                <= group.date
                <= event.end_evidence + timedelta(days=t_after_days)
            ),
            None,
        )
        if matched_event is None:
            matched_event = next(
                (
                    event
                    for event in candidates
                    if event.is_continuous
                    and event.window_start
                    <= group.date
                    <= event.end_evidence + timedelta(days=t_after_days)
                ),
                None,
            )
        if matched_event is None:
            continue
        matched_event_ids.add(matched_event.event_id)
        for alert_index in group.alert_indices:
            matched_by_alert_index[alert_index] = matched_event

    matched_alerts = tuple(
        _attach_event_to_alert(alert, matched_by_alert_index.get(index))
        for index, alert in enumerate(alerts)
    )
    return MatchResult(
        alerts=matched_alerts,
        alert_groups=alert_groups,
        matched_event_ids=frozenset(matched_event_ids),
    )


def _group_alerts_for_binary_metrics(alerts: Sequence[Alert]) -> tuple[AlertGroup, ...]:
    """Collapse same-sample, same-date class alerts into binary alert groups."""
    grouped_indices: dict[tuple[int, date], list[int]] = {}
    for index, alert in enumerate(alerts):
        grouped_indices.setdefault((alert.sample_id, alert.date), []).append(index)
    return tuple(
        AlertGroup(sample_id=sample_id, date=alert_date, alert_indices=tuple(indices))
        for (sample_id, alert_date), indices in sorted(grouped_indices.items())
    )


EFDA_CLASS_MAPPING = {
    "Wildfire": "fire",
    "Clear Cut": "harvest",
    "Thinning": "harvest",
    "Wind": "wind_barkbeetle",
    "Biotic": "wind_barkbeetle",
    "Salvage": "wind_barkbeetle",
}


def evaluate_efda_attribution(
    alerts: Sequence[Alert], *, events: Sequence[Event], t_after_days: int
) -> dict[str, object]:
    """Score existing filtered alerts and events in EFDA's three-class vocabulary.

    Same-date alerts that collapse to the same class count once. Filter parameters
    and alert dates are preserved; probabilities are not pooled or refitted.
    """
    projected_alerts = tuple(
        dict.fromkeys(
            replace(alert, predicted_class=EFDA_CLASS_MAPPING[alert.predicted_class])
            for alert in alerts
            if alert.predicted_class is not None
        )
    )
    assert all(alert.predicted_class is not None for alert in alerts), "Classless alerts."
    projected_events = tuple(
        replace(event, true_class=EFDA_CLASS_MAPPING[event.true_class]) for event in events
    )
    matches = _match_alerts_to_events(
        projected_alerts, events=projected_events, t_after_days=t_after_days
    )
    return {
        **_compute_metrics(
            matches,
            alerts=projected_alerts,
            events=projected_events,
            disturbance_classes=("fire", "harvest", "wind_barkbeetle"),
            has_class_predictions=True,
            t_after_days=t_after_days,
        ),
        "alerts": _serialize_alerts(matches.alerts),
        "attribution_vocabulary": "EFDA",
        "attribution_class_count": 3,
        "class_mapping": EFDA_CLASS_MAPPING,
    }


def _compute_metrics(
    matches: MatchResult,
    *,
    alerts: Sequence[Alert],
    events: Sequence[Event],
    disturbance_classes: Sequence[str],
    has_class_predictions: bool,
    t_after_days: int,
) -> dict[str, object]:
    """Compute independent class metrics; alert assignments and lags remain binary."""
    binary_true_positives = len(matches.matched_event_ids)
    binary_false_positives = sum(
        matches.alerts[group.alert_indices[0]].matched_event_id is None
        for group in matches.alert_groups
    )
    binary_false_negatives = len(events) - binary_true_positives
    binary_metrics = _precision_recall_f1(
        true_positives=binary_true_positives,
        false_positives=binary_false_positives,
        false_negatives=binary_false_negatives,
    )

    class_metrics: dict[str, dict[str, float | int]] = {}
    macro_metrics: dict[str, float] = {}
    if has_class_predictions:
        class_counts = _class_metric_counts(
            alerts,
            events=events,
            disturbance_classes=disturbance_classes,
            t_after_days=t_after_days,
        )
        class_metrics = {
            class_name: {
                **_precision_recall_f1(
                    true_positives=counts["tp"],
                    false_positives=counts["fp"],
                    false_negatives=counts["fn"],
                ),
                "mean_lag_days": counts["mean_lag_days"],
                "median_lag_days": counts["median_lag_days"],
            }
            for class_name, counts in class_counts.items()
        }
        macro_metrics = {
            name: float(np.mean([metrics[name] for metrics in class_metrics.values()]))
            for name in ("precision", "recall", "f1")
        }

    # Continuous matches have no point-event detection lag.
    lag_by_event: dict[str, int] = {}
    for alert in matches.alerts:
        if alert.matched_event_id is not None and alert.lag_days is not None:
            previous = lag_by_event.get(alert.matched_event_id, alert.lag_days)
            lag_by_event[alert.matched_event_id] = min(previous, alert.lag_days)
    lag_values = list(lag_by_event.values())

    return {
        "binary_metrics": binary_metrics,
        "class_metrics": class_metrics,
        "macro_metrics": macro_metrics,
        "lag_metrics": {
            "event_count": len(lag_values),
            "mean_days": float(np.mean(lag_values)) if lag_values else None,
            "median_days": float(np.median(lag_values)) if lag_values else None,
        },
    }


def _build_evaluation_result(
    *,
    config: OperationalEvaluationConfig,
    metrics: Mapping[str, object],
    alerts: Sequence[MatchedAlert],
    negative_binary: Mapping[str, object] | None,
    included_event_count: int,
    censored_event_count: int,
) -> dict[str, object]:
    """Build the JSON-compatible output.

    ``censored_events`` counts mapped disturbance events excluded by a sample's
    cutoff, including later events after an ignored disturbance.
    """
    result = {
        "parameters": asdict(config),
        **metrics,
        "counts": {
            "included_events": included_event_count,
            "censored_events": censored_event_count,
        },
        "alerts": _serialize_alerts(alerts),
    }
    if negative_binary is not None:
        result["negative_binary"] = negative_binary
    return result


def _serialize_alerts(alerts: Sequence[MatchedAlert]) -> list[dict[str, object]]:
    """Convert matched alerts to the stable JSON output schema."""
    return [
        {
            "sample_id": alert.sample_id,
            "date": alert.date.isoformat(),
            "predicted_class": alert.predicted_class,
            "matched_event_id": alert.matched_event_id,
            "true_class": alert.true_class,
            "lag_days": alert.lag_days,
        }
        for alert in alerts
    ]


def _disturbance_class_names(label_mapping: LabelMappingConfig) -> tuple[str, ...]:
    """Return configured disturbance classes in target-ID order."""
    return tuple(
        class_name
        for class_id, class_name in sorted(label_mapping.disturbance_class_name_map.items())
        if class_id != label_mapping.no_disturbance_class_id
    )


def _load_official_timeline(data_root: str | Path) -> pl.DataFrame:
    """Load the complete official S1 and S2 observation timeline."""
    return (
        load_official_timeline(data_root)
        .select(pl.col("sample_id").cast(pl.Int64), pl.col("date").cast(pl.Date), "sensor")
        .sort(["sample_id", "date"])
    )


def convert_radd_flags_to_hard_predictions(
    predictions: pl.DataFrame,
    *,
    output_column: str = "radd_detected",
) -> pl.DataFrame:
    """Convert RADD ``Change`` flags into classless hard predictions."""
    if "radd_flag" not in predictions.columns:
        raise ValueError("RADD predictions are missing the radd_flag column.")
    return predictions.with_columns(
        (pl.col("radd_flag").cast(pl.String) == "Change")
        .fill_null(False)
        .cast(pl.Int8)
        .alias(output_column)
    )


def convert_binary_probabilities_to_hard_predictions(
    predictions: pl.DataFrame,
    *,
    disturbance_column: str = "proba_disturbance",
    no_disturbance_column: str = "proba_no_disturbance",
    output_column: str = "hard_disturbance",
) -> pl.DataFrame:
    """Choose the higher binary probability and emit a classless hard value."""
    required = {disturbance_column, no_disturbance_column}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Binary predictions are missing probability columns: {missing}.")
    return predictions.with_columns(
        (pl.col(disturbance_column) > pl.col(no_disturbance_column))
        .cast(pl.Int8)
        .alias(output_column)
    )


def _write_evaluation_json(result: Mapping[str, object], output: str | Path) -> None:
    """Write an operational evaluation result as indented JSON."""
    output_path = Path(output)
    if output_path.suffix != ".json":
        raise ValueError(f"Operational evaluation output must end in .json: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def operational_evaluation_path(prediction_path: Path) -> Path:
    """Return the operational metric path for a prediction parquet."""
    return prediction_path.with_name(f"{prediction_path.stem}_operational_evaluation.json")


def main() -> None:
    """Load one saved prediction file and write its operational evaluation."""
    parser = _build_argument_parser()
    args = parser.parse_args()
    config = OperationalEvaluationConfig(
        prediction_mode=args.prediction_mode,
        class_columns=_parse_class_columns(args.class_columns),
        classless_column=args.classless_column,
        filter_enabled=args.filter_enabled,
        alpha=_parse_class_value(args.alpha),
        accumulator_threshold=_parse_class_value(args.accumulator_threshold),
        direct_probability_threshold=_parse_class_value(args.direct_probability_threshold),
        rest_period_days=_parse_class_value(args.rest_period_days),
        t_before_days=args.t_before_days,
        t_after_days=args.t_after_days,
        start_offset_years=args.start_offset_years,
        monitoring_start_column=args.monitoring_start_column,
        require_full_post_event_window=args.require_full_post_event_window,
        filter_type=args.filter_type,
        negative_binary=(
            NegativeBinaryEvaluationConfig(
                alpha=args.negative_binary_alpha,
                accumulator_threshold=args.negative_binary_accumulator_threshold,
                rest_period_days=args.negative_binary_rest_period_days,
                filter_type=args.negative_binary_filter_type,
            )
            if args.negative_binary
            else None
        ),
    )

    label_mapping = load_label_mapping_config(args.label_mapping_config)
    result = evaluate_operational_predictions(
        pl.read_parquet(args.predictions),
        labels=load_official_labels(args.data_root),
        timeline=_load_official_timeline(args.data_root),
        label_mapping=label_mapping,
        config=config,
        evaluation_sample_ids=load_split_sample_ids(
            args.data_root,
            split=args.split,
            fold_id=args.fold_id,
        ),
    )
    _write_evaluation_json(
        {**result, "path": str(args.predictions)},
        args.output or operational_evaluation_path(args.predictions),
    )


def _validate_prediction_column_selection(
    predictions: pl.DataFrame,
    *,
    config: OperationalEvaluationConfig,
) -> None:
    """Validate the mutually exclusive class and classless column options."""
    if config.prediction_mode not in {"probability", "hard", "logit"}:
        raise ValueError(f"Unsupported prediction mode: {config.prediction_mode!r}.")
    has_class_columns = bool(config.class_columns)
    has_classless_column = config.classless_column is not None
    if has_class_columns == has_classless_column:
        raise ValueError("Set exactly one of class_columns or classless_column.")

    _, selected_columns = _selected_prediction_columns(config)
    missing = sorted(set(selected_columns) - set(predictions.columns))
    if missing:
        raise ValueError(f"Predictions are missing selected score columns: {missing}.")
    if len(set(selected_columns)) != len(selected_columns):
        raise ValueError("Each selected prediction column may represent only one class.")


def _selected_prediction_columns(
    config: OperationalEvaluationConfig,
) -> tuple[tuple[AlertClass, ...], tuple[str, ...]]:
    """Return selected classes and columns in their configured order."""
    if config.class_columns:
        return tuple(config.class_columns), tuple(config.class_columns.values())
    assert config.classless_column is not None
    return (None,), (config.classless_column,)


def _normalized_prediction_values(
    predictions: pl.DataFrame,
    *,
    selected_columns: Sequence[str],
    prediction_mode: PredictionMode,
) -> np.ndarray:
    """Load selected values and convert logits to probabilities."""
    values = predictions.select(list(selected_columns)).to_numpy().astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Selected prediction values must all be finite.")

    if prediction_mode == "logit":
        return _sigmoid(values) if values.shape[1] == 1 else _softmax(values)
    if prediction_mode == "probability":
        if ((values < 0.0) | (values > 1.0)).any():
            raise ValueError("Probability values must lie between zero and one.")
        return values
    if not np.isin(values, (0.0, 1.0)).all():
        raise ValueError("Hard prediction values must be zero or one.")
    return values


def _negative_binary_filter_config(
    config: OperationalEvaluationConfig,
) -> OperationalEvaluationConfig:
    """Build the classless configuration for negative-binary scores."""
    negative_binary = config.negative_binary
    assert negative_binary is not None
    return OperationalEvaluationConfig(
        prediction_mode="probability",
        class_columns=None,
        classless_column="__negative_binary_score",
        filter_enabled=True,
        filter_type=negative_binary.filter_type,
        alpha=negative_binary.alpha,
        accumulator_threshold=negative_binary.accumulator_threshold,
        direct_probability_threshold=None,
        rest_period_days=negative_binary.rest_period_days,
        t_before_days=config.t_before_days,
        t_after_days=config.t_after_days,
        start_offset_years=config.start_offset_years,
        require_full_post_event_window=config.require_full_post_event_window,
    )


def _resolve_filter_parameters(
    alert_classes: Sequence[AlertClass],
    *,
    config: OperationalEvaluationConfig,
) -> dict[str, dict[AlertClass, float]]:
    """Expand scalar filter parameters to one explicit value per alert class."""
    if config.filter_type not in {"binary", "cusum"}:
        raise ValueError(f"Unsupported filter type: {config.filter_type!r}.")

    resolved = {
        "rest_period_days": _expand_class_value(
            "rest_period_days",
            config.rest_period_days,
            alert_classes,
        )
    }
    for value in resolved["rest_period_days"].values():
        if value < 0 or not value.is_integer():
            raise ValueError("rest_period_days values must be non-negative integers.")

    if config.filter_enabled:
        resolved["accumulator_threshold"] = _expand_required_class_value(
            "accumulator_threshold",
            config.accumulator_threshold,
            alert_classes,
        )
        if any(value <= 0 for value in resolved["accumulator_threshold"].values()):
            raise ValueError("accumulator_threshold values must be positive.")
        if config.prediction_mode != "hard":
            resolved["alpha"] = _expand_required_class_value("alpha", config.alpha, alert_classes)
            if any(not 0.0 <= value <= 1.0 for value in resolved["alpha"].values()):
                raise ValueError("alpha values must lie in [0, 1].")
    elif config.prediction_mode != "hard":
        resolved["direct_probability_threshold"] = _expand_required_class_value(
            "direct_probability_threshold",
            config.direct_probability_threshold,
            alert_classes,
        )
        if any(
            not 0.0 <= value <= 1.0 for value in resolved["direct_probability_threshold"].values()
        ):
            raise ValueError("direct_probability_threshold values must lie in [0, 1].")
    return resolved


def _update_filter_state(
    values: np.ndarray,
    *,
    state_key: tuple[int, AlertClass],
    accumulators: dict[tuple[int, AlertClass], float],
    class_name: AlertClass,
    values_are_continuous: bool,
    config: OperationalEvaluationConfig,
    parameters: Mapping[str, Mapping[AlertClass, float]],
) -> bool:
    """Update one class state and report whether it crosses its alert rule."""
    if not config.filter_enabled:
        if values_are_continuous:
            threshold = parameters["direct_probability_threshold"][class_name]
            return bool(np.any(values > threshold))
        return bool(np.any(values == 1.0))

    if values_are_continuous:
        if config.filter_type == "binary":
            threshold = parameters["alpha"][class_name]
            increment = float(np.sum(np.where(values > threshold, 1.0, -1.0)))
        else:
            alpha = parameters["alpha"][class_name]
            increment = float(np.sum(values - alpha))
    else:
        increment = float(np.sum(np.where(values == 1.0, 1.0, -1.0)))
    accumulators[state_key] = max(0.0, accumulators.get(state_key, 0.0) + increment)
    return accumulators[state_key] >= parameters["accumulator_threshold"][class_name]


def _class_metric_counts(
    alerts: Sequence[Alert],
    *,
    events: Sequence[Event],
    disturbance_classes: Sequence[str],
    t_after_days: int,
) -> dict[str, dict[str, Any]]:
    """Match each class independently of binary assignments and other classes."""
    counts: dict[str, dict[str, Any]] = {}
    for class_name in disturbance_classes:
        class_events = [event for event in events if event.true_class == class_name]
        class_alerts = [alert for alert in alerts if alert.predicted_class == class_name]
        class_matches = _match_alerts_to_events(
            class_alerts,
            events=class_events,
            t_after_days=t_after_days,
        )
        true_positives = len(class_matches.matched_event_ids)
        lag_by_event: dict[str, int] = {}
        for alert in class_matches.alerts:
            if alert.matched_event_id is not None and alert.lag_days is not None:
                previous = lag_by_event.get(alert.matched_event_id, alert.lag_days)
                lag_by_event[alert.matched_event_id] = min(previous, alert.lag_days)
        lag_values = list(lag_by_event.values())
        counts[class_name] = {
            "tp": true_positives,
            "fp": sum(alert.matched_event_id is None for alert in class_matches.alerts),
            "fn": len(class_events) - true_positives,
            "mean_lag_days": float(np.mean(lag_values)) if lag_values else None,
            "median_lag_days": float(np.median(lag_values)) if lag_values else None,
        }
    return counts


def _precision_recall_f1(
    *,
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> dict[str, float | int]:
    """Compute precision, recall, and F1 with zero for empty denominators."""
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    precision = true_positives / precision_denominator if precision_denominator else 0.0
    recall = true_positives / recall_denominator if recall_denominator else 0.0
    f1_denominator = 2 * true_positives + false_positives + false_negatives
    f1 = 2 * true_positives / f1_denominator if f1_denominator else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
    }


def _attach_event_to_alert(alert: Alert, event: Event | None) -> MatchedAlert:
    """Attach one binary group match to one of its class alerts."""
    if event is None:
        return MatchedAlert(
            sample_id=alert.sample_id,
            date=alert.date,
            predicted_class=alert.predicted_class,
            matched_event_id=None,
            true_class=None,
            lag_days=None,
        )
    return MatchedAlert(
        sample_id=alert.sample_id,
        date=alert.date,
        predicted_class=alert.predicted_class,
        matched_event_id=event.event_id,
        true_class=event.true_class,
        lag_days=None if event.is_continuous else (alert.date - event.start).days,
    )


def _expand_required_class_value(
    name: str,
    value: ClassValue | None,
    classes: Sequence[AlertClass],
) -> dict[AlertClass, float]:
    """Reject a missing parameter, then expand it across classes."""
    if value is None:
        raise ValueError(f"{name} is required for this filter configuration.")
    return _expand_class_value(name, value, classes)


def _expand_class_value(
    name: str,
    value: ClassValue,
    classes: Sequence[AlertClass],
) -> dict[AlertClass, float]:
    """Expand a scalar or validate a complete class-name mapping."""
    if isinstance(value, Mapping):
        if classes == (None,):
            raise ValueError(f"{name} must be a scalar for classless predictions.")
        expected = {class_name for class_name in classes if class_name is not None}
        if set(value) != expected:
            raise ValueError(
                f"{name} mapping keys must equal the alert classes: {sorted(expected)}."
            )
        expanded = {class_name: float(value[class_name]) for class_name in classes}
    else:
        expanded = {class_name: float(value) for class_name in classes}
    if not all(math.isfinite(item) for item in expanded.values()):
        raise ValueError(f"{name} values must be finite.")
    return expanded


def _validate_non_negative(name: str, value: int) -> None:
    """Reject a negative time-window configuration value."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")


def _add_calendar_years(value: date, years: int) -> date:
    """Add calendar years, mapping leap day to February 28 when needed."""
    try:
        return value.replace(year=value.year + years)
    except ValueError:
        return value.replace(month=2, day=28, year=value.year + years)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Convert one logit column to probabilities with a stable sigmoid."""
    positive = values >= 0
    negative = ~positive
    result = np.empty_like(values)
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[negative])
    result[negative] = exp_values / (1.0 + exp_values)
    return result


def _softmax(values: np.ndarray) -> np.ndarray:
    """Convert mutually exclusive logits to row-wise probabilities."""
    shifted = values - np.max(values, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _parse_class_columns(raw_value: str | None) -> dict[str, str] | None:
    """Parse a JSON class-to-column mapping from the CLI."""
    if raw_value is None:
        return None
    value = json.loads(raw_value)
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    ):
        raise ValueError("--class-columns must be a JSON object mapping classes to columns.")
    return value


def _parse_class_value(raw_value: str | None) -> ClassValue | None:
    """Parse one scalar or class-keyed JSON parameter from the CLI."""
    if raw_value is None:
        return None
    try:
        return float(raw_value)
    except ValueError:
        value = json.loads(raw_value)
        if not isinstance(value, dict) or not all(
            isinstance(key, str) and isinstance(item, int | float) for key, item in value.items()
        ):
            raise ValueError("Expected a number or a JSON object of class values.") from None
        return {key: float(item) for key, item in value.items()}


def _build_argument_parser() -> argparse.ArgumentParser:
    """Build the standalone operational-evaluation command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Output JSON path. Defaults to <prediction_stem>_operational_evaluation.json "
            "beside the prediction parquet."
        ),
    )
    parser.add_argument(
        "--prediction-mode", choices=("probability", "hard", "logit"), required=True
    )
    parser.add_argument("--class-columns", help='JSON map such as {"Wildfire":"proba_wildfire"}.')
    parser.add_argument("--classless-column")
    parser.add_argument("--filter-enabled", action="store_true")
    parser.add_argument(
        "--filter-type",
        choices=("cusum", "binary"),
        default="cusum",
        help="Type of temporal accumulator filter: 'cusum' or 'binary'.",
    )
    parser.add_argument("--alpha")
    parser.add_argument("--accumulator-threshold")
    parser.add_argument("--direct-probability-threshold")
    parser.add_argument("--rest-period-days", required=True)
    parser.add_argument("--t-before-days", type=int, default=DEFAULT_T_BEFORE_DAYS)
    parser.add_argument("--t-after-days", type=int, default=DEFAULT_T_AFTER_DAYS)
    parser.add_argument("--start-offset-years", type=int, default=DEFAULT_START_OFFSET_YEARS)
    parser.add_argument(
        "--monitoring-start-column", help="Detector-produced per-sample readiness date."
    )
    parser.add_argument("--require-full-post-event-window", action="store_true")
    parser.add_argument(
        "--negative-binary",
        action="store_true",
        help="Also evaluate 1 - p(No Disturbance) as a classless stream.",
    )
    parser.add_argument(
        "--negative-binary-filter-type",
        choices=("binary", "cusum"),
        default="binary",
        help="Filter algorithm for negative-binary stream.",
    )
    parser.add_argument("--negative-binary-alpha", type=float, default=0.38)
    parser.add_argument(
        "--negative-binary-accumulator-threshold",
        type=float,
        default=9.0,
    )
    parser.add_argument("--negative-binary-rest-period-days", type=int, default=365)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "odadi")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--fold-id", type=int, default=0)
    parser.add_argument(
        "--label-mapping-config",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_LABEL_MAPPING_CONFIG,
    )
    return parser


if __name__ == "__main__":
    main()
