from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from src.data.components.labels import load_labels
from src.data.components.layout import load_official_timeline, load_splits

DEFAULT_HORIZONS_DAYS = (14, 30, 60, 365)
ALERT_EVALUATION_DAYS = 365
DETERMINISTIC_DETECTION_FLAG_COLUMNS = (
    "pyxccd_detection_confirmed",
    "sccd_detection_confirmed",
    "radd_flag",
    "fordead_anomaly_confirmed",
)
PR_CURVE_POINT_COUNT = 101
DEFAULT_LABEL_MAPPING_CONFIG = Path("configs/data/label_mapping/default.yaml")

MetricValue = float | int | list[float | None] | list[int] | list[list[int]] | None


@dataclass(frozen=True)
class LabelMappingConfig:
    """Label mapping needed to resolve official DISFOR targets."""

    disturbance_label_id_map: dict[int, int]
    revegetalisation_label_id_map: dict[int, int]
    no_disturbance_class_id: int
    disturbance_class_name_map: dict[int, str]
    ignored_label_codes: frozenset[int]
    filtered_label_codes: frozenset[int]


@dataclass(frozen=True)
class SavedPredictionEvaluation:
    """Summary metrics for one saved prediction parquet."""

    rows: int
    prediction_kind: str
    no_disturbance_target_id: int
    event_count: int
    positive_alert_count: int
    detected_event_count: int
    detection_rate: float | None
    average_detection_delay_days: float | None
    horizon_metrics: dict[int, dict[str, MetricValue]]

    def to_row(self, *, path: str | Path | None = None) -> dict[str, object]:
        """Return the evaluation as a flat row suitable for a Polars DataFrame."""
        row: dict[str, object] = {
            "path": None if path is None else str(path),
            "rows": self.rows,
            "prediction_kind": self.prediction_kind,
            "no_disturbance_target_id": self.no_disturbance_target_id,
            "event_count": self.event_count,
            "positive_alert_count": self.positive_alert_count,
            "detected_event_count": self.detected_event_count,
            "detection_rate_1y": self.detection_rate,
            "average_detection_delay_days_1y": self.average_detection_delay_days,
        }
        for horizon, metrics in self.horizon_metrics.items():
            suffix = f"{horizon}d"
            for name, value in metrics.items():
                row[f"{name}_{suffix}"] = value
        return row


@dataclass(frozen=True)
class _PredictionColumns:
    score_columns: tuple[str, ...]
    score_labels: tuple[str, ...]
    score_prefix: str
    is_binary: bool


@dataclass(frozen=True)
class _ScoreTable:
    predictions: pl.DataFrame
    scores: np.ndarray
    disturbance_scores: np.ndarray
    pr_auc_scores: np.ndarray | None
    target_ids: tuple[int, ...]
    no_disturbance_target_id: int
    has_full_agent_predictions: bool


@dataclass(frozen=True)
class _EventTimingSummary:
    event_count: int
    detected_event_count: int
    average_detection_delay_days: float | None


@dataclass(frozen=True)
class _FalseAlertSummary:
    positive_alert_count: int
    matched_alert_count: int
    ignored_alert_count: int
    pre_event_ignored_alert_count: int
    label_ignored_alert_count: int
    post_horizon_ignored_alert_count: int
    false_alert_count: int
    alert_precision: float | None


@dataclass(frozen=True)
class _HorizonMasks:
    """Prediction-row membership for one positive-plus-ignore horizon."""

    positive: np.ndarray
    pre_event_ignored: np.ndarray
    label_ignored: np.ndarray
    post_horizon_ignored: np.ndarray

    @property
    def ignored(self) -> np.ndarray:
        """Return rows excluded by any ignore interval."""
        return self.pre_event_ignored | self.label_ignored | self.post_horizon_ignored


def evaluate_prediction_file(
    path: str | Path,
    *,
    labels: pl.DataFrame,
    s2_frames: pl.DataFrame,
    label_mapping: LabelMappingConfig,
    horizons_days: tuple[int, ...] = DEFAULT_HORIZONS_DAYS,
    binary_probability_threshold: float = 0.5,
    prefer_detection_flag: bool = True,
    evaluation_sample_ids: Collection[int] | None = None,
) -> SavedPredictionEvaluation:
    """Evaluate one saved prediction parquet file.

    Args:
        path: Parquet file containing saved validation/RADD predictions.
        labels: Official dataset labels loaded from ``labels.parquet``.
        s2_frames: Canonical usable Sentinel-2 acquisition dates.
        label_mapping: Label mapping used to turn official labels into task
            target IDs.
        horizons_days: Detection horizons, in days, for event-level scores and
            alert matching metrics.
        binary_probability_threshold: Threshold used for binary
            ``proba_disturbance`` predictions when no detection flag is used.
        prefer_detection_flag: If true, known baseline detection flag columns
            override binary score thresholding.
        evaluation_sample_ids: Optional complete evaluation cohort. Samples with
            no saved rows remain in event denominators as no-disturbance predictions.

    Returns:
        Summary metrics for the parquet.
    """
    return evaluate_prediction_frame(
        pl.read_parquet(path),
        labels=labels,
        s2_frames=s2_frames,
        label_mapping=label_mapping,
        horizons_days=horizons_days,
        binary_probability_threshold=binary_probability_threshold,
        prefer_detection_flag=prefer_detection_flag,
        evaluation_sample_ids=evaluation_sample_ids,
    )


def evaluate_prediction_frame(
    predictions: pl.DataFrame,
    *,
    labels: pl.DataFrame,
    s2_frames: pl.DataFrame,
    label_mapping: LabelMappingConfig,
    horizons_days: tuple[int, ...] = DEFAULT_HORIZONS_DAYS,
    binary_probability_threshold: float = 0.5,
    prefer_detection_flag: bool = True,
    evaluation_sample_ids: Collection[int] | None = None,
) -> SavedPredictionEvaluation:
    """Evaluate saved predictions from a Polars frame.

    The horizon scores are event-level "detected within N days" scores.
    Event windows run from the official event start through
    ``end_evidence + horizon``, ending before the next event starts. Each row
    can therefore detect only the most recent event. Ignored disturbance evidence
    intervals are excluded from scoring. An optional per-sample ``evaluation_start``
    column excludes initialization rows and earlier events. When
    ``evaluation_sample_ids`` defines a complete cohort, samples without saved
    rows remain in the metric denominators as no-disturbance predictions.
    """
    assert horizons_days, "horizons_days must contain at least one horizon."
    assert len(set(horizons_days)) == len(horizons_days), (
        "horizons_days must not contain duplicates."
    )
    assert all(0 <= horizon <= ALERT_EVALUATION_DAYS for horizon in horizons_days), (
        f"horizons_days must contain values between 0 and {ALERT_EVALUATION_DAYS}."
    )
    if not np.isfinite(binary_probability_threshold) or not 0 <= binary_probability_threshold <= 1:
        raise ValueError("binary_probability_threshold must be finite and lie in [0, 1].")
    predictions = _prepare_predictions(predictions)
    prediction_sample_ids = {int(value) for value in predictions["sample_id"].unique().to_list()}
    explicit_evaluation_cohort = evaluation_sample_ids is not None
    if evaluation_sample_ids is None:
        cohort_sample_ids = sorted(prediction_sample_ids)
    else:
        cohort_sample_ids = sorted({int(value) for value in evaluation_sample_ids})
        unexpected_sample_ids = sorted(prediction_sample_ids - set(cohort_sample_ids))
        if unexpected_sample_ids:
            raise ValueError(
                "Saved predictions contain samples outside the evaluation cohort: "
                f"{unexpected_sample_ids[:5]}."
            )
    labels = labels.filter(pl.col("sample_id").is_in(cohort_sample_ids))
    ignored_labels = labels.filter(
        pl.col("label").is_in(label_mapping.ignored_label_codes)
        & ~pl.col("label").is_in(label_mapping.filtered_label_codes)
    )
    predictions, labels = _restrict_to_evaluation_window(
        predictions,
        labels,
        preserve_labels_without_predictions=explicit_evaluation_cohort,
    )
    columns = _prediction_columns(predictions)
    events = _ground_truth_events(
        labels,
        label_mapping=label_mapping,
        sample_ids=cohort_sample_ids,
    )
    score_table = _score_table(
        predictions,
        columns=columns,
        label_mapping=label_mapping,
        binary_probability_threshold=binary_probability_threshold,
        prefer_detection_flag=prefer_detection_flag,
    )
    pre_event_ignored = _pre_event_ignore_mask(
        score_table.predictions,
        events,
        s2_frames=s2_frames,
    )
    label_ignored = _ignored_label_mask(score_table.predictions, ignored_labels)
    # Count overlapping ignore intervals as ignored labels, not pre-event uncertainty.
    pre_event_ignored &= ~label_ignored
    score_table = replace(
        score_table,
        predictions=score_table.predictions.with_columns(
            pl.Series("__ignored", pre_event_ignored | label_ignored, dtype=pl.Boolean)
        ),
    )
    timing_summary = _event_timing_summary(
        score_table,
        events,
    )
    horizon_masks = _horizon_masks_for_horizons(
        score_table,
        events,
        horizons_days=horizons_days,
        pre_event_ignored=pre_event_ignored,
        label_ignored=label_ignored,
    )
    forgiving_horizon_masks = _horizon_masks_for_horizons(
        score_table,
        events,
        horizons_days=horizons_days,
        pre_event_ignored=pre_event_ignored,
        label_ignored=label_ignored,
        post_ignore_days=None,
    )
    false_alert_summaries = _false_alert_summaries(
        score_table,
        horizon_masks=horizon_masks,
    )
    forgiving_false_alert_summaries = _false_alert_summaries(
        score_table,
        horizon_masks=forgiving_horizon_masks,
    )
    horizon_metrics: dict[int, dict[str, MetricValue]] = {}
    for horizon in horizons_days:
        false_alert_summary = false_alert_summaries[horizon]
        forgiving_false_alert_summary = forgiving_false_alert_summaries[horizon]
        horizon_metrics[horizon] = {
            **_event_horizon_metrics(
                score_table,
                events,
                horizon_days=horizon,
            ),
            **_window_agent_classification_metrics(
                score_table,
                events,
                horizon_days=horizon,
            ),
            **_temporal_consistency_metrics(
                score_table,
                events,
                horizon_days=horizon,
            ),
            **_horizon_pr_metrics(
                score_table,
                events,
                horizon_days=horizon,
                masks=horizon_masks[horizon],
            ),
            **{
                f"forgiving_{name}": value
                for name, value in _horizon_pr_metrics(
                    score_table,
                    events,
                    horizon_days=horizon,
                    masks=forgiving_horizon_masks[horizon],
                ).items()
            },
            "matched_alert_count": false_alert_summary.matched_alert_count,
            "ignored_alert_count": false_alert_summary.ignored_alert_count,
            "pre_event_ignored_alert_count": (false_alert_summary.pre_event_ignored_alert_count),
            "label_ignored_alert_count": false_alert_summary.label_ignored_alert_count,
            "post_horizon_ignored_alert_count": (
                false_alert_summary.post_horizon_ignored_alert_count
            ),
            "false_alert_count": false_alert_summary.false_alert_count,
            "alert_precision": false_alert_summary.alert_precision,
            "forgiving_ignored_alert_count": forgiving_false_alert_summary.ignored_alert_count,
            "forgiving_post_horizon_ignored_alert_count": (
                forgiving_false_alert_summary.post_horizon_ignored_alert_count
            ),
            "forgiving_false_alert_count": forgiving_false_alert_summary.false_alert_count,
            "forgiving_alert_precision": forgiving_false_alert_summary.alert_precision,
        }
    detection_rate = (
        None
        if timing_summary.event_count == 0
        else timing_summary.detected_event_count / timing_summary.event_count
    )
    return SavedPredictionEvaluation(
        rows=predictions.height,
        prediction_kind=f"{columns.score_prefix.rstrip('_')}_{'binary' if columns.is_binary else 'multiclass'}",
        no_disturbance_target_id=label_mapping.no_disturbance_class_id,
        event_count=timing_summary.event_count,
        positive_alert_count=int(score_table.predictions["__predicted_is_disturbance"].sum()),
        detected_event_count=timing_summary.detected_event_count,
        detection_rate=detection_rate,
        average_detection_delay_days=timing_summary.average_detection_delay_days,
        horizon_metrics=horizon_metrics,
    )


def evaluation_rows_for_files(
    paths: tuple[str | Path, ...],
    *,
    labels: pl.DataFrame,
    s2_frames: pl.DataFrame,
    label_mapping: LabelMappingConfig,
    horizons_days: tuple[int, ...] = DEFAULT_HORIZONS_DAYS,
    binary_probability_threshold: float = 0.5,
    prefer_detection_flag: bool = True,
    evaluation_sample_ids: Collection[int] | None = None,
) -> pl.DataFrame:
    """Evaluate several parquet files and return one flat row per file.

    Args:
        paths: Saved prediction parquet files.
        labels: Official DISFOR labels.
        s2_frames: Canonical usable Sentinel-2 dates.
        label_mapping: Label mapping used by the predictions.
        horizons_days: Event detection horizons.
        binary_probability_threshold: Binary probability decision threshold.
        prefer_detection_flag: Whether deterministic baseline flags take precedence.
        evaluation_sample_ids: Optional complete evaluation cohort. Missing samples
            are evaluated as no-disturbance predictions.

    Returns:
        One flattened evaluation row per prediction file.
    """
    rows = [
        evaluate_prediction_file(
            path,
            labels=labels,
            s2_frames=s2_frames,
            label_mapping=label_mapping,
            horizons_days=horizons_days,
            binary_probability_threshold=binary_probability_threshold,
            prefer_detection_flag=prefer_detection_flag,
            evaluation_sample_ids=evaluation_sample_ids,
        ).to_row(path=path)
        for path in paths
    ]
    return pl.DataFrame(rows)


def load_label_mapping_config(
    path: str | Path = DEFAULT_LABEL_MAPPING_CONFIG,
) -> LabelMappingConfig:
    """Load the DISFOR label mapping config used to resolve official targets."""
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    assert isinstance(config, dict), f"Expected mapping config at {path}."
    return LabelMappingConfig(
        disturbance_label_id_map={
            int(label): int(label_id)
            for label, label_id in dict(config["disturbance_label_id_map"]).items()
        },
        revegetalisation_label_id_map={
            int(label): int(label_id)
            for label, label_id in dict(config.get("revegetalisation_label_id_map", {})).items()
        },
        no_disturbance_class_id=int(config["no_disturbance_class_id"]),
        disturbance_class_name_map={
            int(label_id): str(name)
            for label_id, name in dict(config.get("disturbance_class_name_map", {})).items()
        },
        ignored_label_codes=frozenset(
            int(label) for label in config.get("ignored_label_codes", ())
        ),
        filtered_label_codes=frozenset(
            int(label) for label in config.get("filtered_label_codes", ())
        ),
    )


def load_official_labels(data_root: str | Path) -> pl.DataFrame:
    """Load official DISFOR labels from a dataset root."""
    return load_labels(Path(data_root) / "labels.parquet")


def load_official_s2_frames(data_root: str | Path) -> pl.DataFrame:
    """Load canonical usable Sentinel-2 acquisition dates from a dataset root."""
    return (
        load_official_timeline(data_root)
        .filter(pl.col("sensor") == "s2")
        .select(pl.col("sample_id").cast(pl.Int64), "date")
        .unique()
        .sort(["sample_id", "date"])
    )


def load_split_sample_ids(
    data_root: str | Path,
    *,
    split: str,
    fold_id: int = 0,
    splits_path: str | Path | None = None,
) -> tuple[int, ...]:
    """Load the complete sample cohort assigned to one DISFOR split."""
    normalized_split = _normalize_split(split)
    splits = load_splits(
        Path(splits_path) if splits_path is not None else Path(data_root) / "splits.parquet"
    )
    sample_ids = (
        splits.filter((pl.col("fold_id") == fold_id) & (pl.col("split") == normalized_split))
        .select(pl.col("sample_id").cast(pl.Int64))
        .unique()
        .sort("sample_id")["sample_id"]
        .to_list()
    )
    if not sample_ids:
        raise ValueError(f"Fold {fold_id} split {normalized_split!r} contains no samples.")
    return tuple(int(value) for value in sample_ids)


def _prepare_predictions(predictions: pl.DataFrame) -> pl.DataFrame:
    required = {"sample_id", "date"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Saved predictions are missing required columns: {missing}.")
    predictions = predictions.with_columns(
        pl.col("sample_id").cast(pl.Int64), pl.col("date").cast(pl.Date)
    )
    if predictions.select("sample_id", "date").null_count().to_numpy().sum():
        raise ValueError("Prediction sample_id and date values must be non-null.")
    return predictions


def _ignored_label_mask(predictions: pl.DataFrame, labels: pl.DataFrame) -> np.ndarray:
    """Mask ignored annotations over their inclusive evidence intervals."""
    ignored = np.zeros(predictions.height, dtype=bool)
    sample_ids = predictions["sample_id"].to_numpy()
    dates = predictions["date"].to_numpy().astype("datetime64[D]")
    for (sample_id,), intervals in labels.group_by("sample_id"):
        indices = np.flatnonzero(sample_ids == sample_id)
        for interval in intervals.iter_rows(named=True):
            start = np.datetime64(_as_date(interval["start"]), "D")
            end = np.datetime64(_as_date(interval["end_evidence"]), "D")
            ignored[indices[(dates[indices] >= start) & (dates[indices] <= end)]] = True
    return ignored


def _restrict_to_evaluation_window(
    predictions: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    preserve_labels_without_predictions: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Apply optional per-sample monitoring start dates to rows and events."""
    if "evaluation_start" not in predictions.columns:
        return predictions, labels
    if predictions["evaluation_start"].null_count() > 0:
        raise ValueError("evaluation_start must be non-null on every prediction row.")

    starts = predictions.group_by("sample_id").agg(
        pl.col("evaluation_start").n_unique().alias("__start_count"),
        pl.col("evaluation_start").first().alias("__evaluation_start"),
    )
    conflicting = starts.filter(pl.col("__start_count") != 1)
    if not conflicting.is_empty():
        sample_ids = conflicting["sample_id"].head(5).to_list()
        raise ValueError(f"evaluation_start must be constant per sample; conflicts: {sample_ids}.")

    monitored_predictions = predictions.filter(pl.col("date") >= pl.col("evaluation_start"))
    join_kind = "left" if preserve_labels_without_predictions else "inner"
    monitored_labels = labels.join(
        starts.select("sample_id", "__evaluation_start"),
        on="sample_id",
        how=join_kind,
    )
    if preserve_labels_without_predictions:
        monitored_labels = monitored_labels.filter(
            pl.col("__evaluation_start").is_null()
            | (pl.col("start") >= pl.col("__evaluation_start"))
        )
    else:
        monitored_labels = monitored_labels.filter(pl.col("start") >= pl.col("__evaluation_start"))
    monitored_labels = monitored_labels.drop("__evaluation_start")
    return monitored_predictions, monitored_labels


def _normalize_split(split: str) -> str:
    normalized = split.strip().lower()
    if normalized in {"val", "validate", "validation"}:
        return "val"
    if normalized in {"train", "test"}:
        return normalized
    raise ValueError(f"Unsupported evaluation split {split!r}.")


def _prediction_columns(predictions: pl.DataFrame) -> _PredictionColumns:
    proba_columns = tuple(column for column in predictions.columns if column.startswith("proba_"))
    logit_columns = tuple(column for column in predictions.columns if column.startswith("logit_"))
    if proba_columns:
        columns = proba_columns
        prefix = "proba_"
    elif logit_columns:
        columns = logit_columns
        prefix = "logit_"
    else:
        raise ValueError("Saved predictions must contain proba_* or logit_* score columns.")

    assert prefix != "logit_" or len(columns) >= 2, (
        "Logit predictions require at least two class columns; "
        "a single logit cannot be evaluated with softmax."
    )
    labels = tuple(column.removeprefix(prefix) for column in columns)
    normalized = {_normalize_label(label) for label in labels}
    is_binary = normalized <= {"no_disturbance", "disturbance"} and "disturbance" in normalized
    return _PredictionColumns(
        score_columns=columns,
        score_labels=labels,
        score_prefix=prefix,
        is_binary=is_binary,
    )


def _ground_truth_events(
    labels: pl.DataFrame,
    *,
    label_mapping: LabelMappingConfig,
    sample_ids: list[int],
) -> pl.DataFrame:
    disturbance_codes = frozenset(label_mapping.disturbance_label_id_map)
    events = labels.filter(
        pl.col("sample_id").is_in(sample_ids)
        & pl.col("label").is_in(disturbance_codes)
        & ~pl.col("label").is_in(label_mapping.filtered_label_codes)
        & ~pl.col("label").is_in(label_mapping.ignored_label_codes)
    )
    if events.select("sample_id", "period_idx").is_duplicated().any():
        raise ValueError("Event (sample_id, period_idx) identifiers must be unique.")
    if events.select("sample_id", "start", "end_evidence").null_count().to_numpy().sum():
        raise ValueError("Event sample_id, start and end_evidence values must be non-null.")
    if events.filter(pl.col("end_evidence") < pl.col("start")).height:
        raise ValueError("Event end_evidence must be on or after start.")
    if events.is_empty():
        return pl.DataFrame(
            schema={
                "sample_id": pl.Int64,
                "period_idx": pl.Int64,
                "label": pl.Int64,
                "target_id": pl.Int64,
                "target": pl.String,
                "start": pl.Date,
                "end_evidence": pl.Date,
                "__next_event_start": pl.Date,
            }
        )

    return (
        events.with_columns(
            pl.col("label")
            .replace_strict(label_mapping.disturbance_label_id_map)
            .cast(pl.Int64)
            .alias("target_id")
        )
        .with_columns(
            pl.col("target_id")
            .replace_strict(
                label_mapping.disturbance_class_name_map,
                default=pl.col("target_id").cast(pl.String),
            )
            .alias("target")
        )
        .select("sample_id", "period_idx", "label", "target_id", "target", "start", "end_evidence")
        .sort(["sample_id", "start", "end_evidence", "period_idx"])
        .with_columns(pl.col("start").shift(-1).over("sample_id").alias("__next_event_start"))
    )


def _score_table(
    predictions: pl.DataFrame,
    *,
    columns: _PredictionColumns,
    label_mapping: LabelMappingConfig,
    binary_probability_threshold: float,
    prefer_detection_flag: bool,
) -> _ScoreTable:
    raw_scores = predictions.select(list(columns.score_columns)).to_numpy().astype(np.float64)
    valid = np.isfinite(raw_scores)
    if columns.score_prefix == "proba_":
        valid &= (raw_scores >= 0) & (raw_scores <= 1)
    invalid_rows = np.flatnonzero(~np.all(valid, axis=1))
    if invalid_rows.size:
        row_id = int(invalid_rows[0])
        row = predictions.row(row_id, named=True)
        raise ValueError(
            f"Invalid score at prediction row {row_id} "
            f"(sample_id={row['sample_id']}, date={row['date']}); "
            "scores must be finite and probabilities must lie in [0, 1]."
        )
    scores = _softmax(raw_scores) if columns.score_prefix == "logit_" else raw_scores
    target_ids = _score_target_ids(columns.score_labels, label_mapping=label_mapping)
    class_ids_by_score_column = np.array(target_ids, dtype=np.int64)
    disturbance_scores = scores[
        :, class_ids_by_score_column != label_mapping.no_disturbance_class_id
    ]

    detection_flags = (
        _preferred_detection_flags(predictions)
        if prefer_detection_flag and columns.is_binary
        else None
    )
    if detection_flags is not None:
        # Binary baselines may provide an authoritative detection flag that
        # takes precedence over their saved score.
        predicted_ids = np.where(
            detection_flags,
            _generic_disturbance_target_id(label_mapping),
            label_mapping.no_disturbance_class_id,
        )
    elif disturbance_scores.shape[1] > 0:
        # Hierarchical thresholding:
        # 1. Detection step: total disturbance probability across all disturbance classes
        #    must meet the decision threshold.
        # 2. Attribution step: for detected events, attribute to the disturbance class
        #    with the highest probability.
        total_disturbance_probability = np.sum(disturbance_scores, axis=1)
        disturbance_class_ids = class_ids_by_score_column[
            class_ids_by_score_column != label_mapping.no_disturbance_class_id
        ]
        best_disturbance_indices = np.argmax(disturbance_scores, axis=1)
        best_disturbance_ids = disturbance_class_ids[best_disturbance_indices]
        predicted_ids = np.where(
            total_disturbance_probability >= binary_probability_threshold,
            best_disturbance_ids,
            label_mapping.no_disturbance_class_id,
        )
    else:
        predicted_ids = np.full(
            predictions.height, label_mapping.no_disturbance_class_id, dtype=np.int64
        )
    available_class_ids = set(class_ids_by_score_column.tolist())
    missing_class_ids = {int(predicted_id) for predicted_id in predicted_ids} - available_class_ids
    if missing_class_ids:
        raise ValueError(
            "Predicted classes have no matching score column: "
            f"{sorted(missing_class_ids)}; score columns cover class IDs "
            f"{sorted(available_class_ids)}."
        )
    predicted_class_indices = np.array(
        [
            np.flatnonzero(class_ids_by_score_column == int(predicted_id))[0]
            for predicted_id in predicted_ids
        ],
        dtype=np.int64,
    )
    predicted_scores = scores[np.arange(scores.shape[0]), predicted_class_indices]
    predicted_is_disturbance = [
        int(target_id) != label_mapping.no_disturbance_class_id for target_id in predicted_ids
    ]
    scored_predictions = predictions.with_row_index("__prediction_row_index").with_columns(
        pl.Series("__predicted_target_id", predicted_ids.tolist(), dtype=pl.Int64),
        pl.Series("__predicted_is_disturbance", predicted_is_disturbance, dtype=pl.Boolean),
        pl.Series("__predicted_score", predicted_scores, dtype=pl.Float64),
    )
    return _ScoreTable(
        predictions=scored_predictions,
        scores=scores,
        disturbance_scores=disturbance_scores,
        pr_auc_scores=_pr_auc_scores(
            predictions,
            default_scores=np.sum(disturbance_scores, axis=1),
            prefer_detection_flag=prefer_detection_flag,
        ),
        target_ids=target_ids,
        no_disturbance_target_id=label_mapping.no_disturbance_class_id,
        has_full_agent_predictions=not columns.is_binary,
    )


def _pr_auc_scores(
    predictions: pl.DataFrame,
    *,
    default_scores: np.ndarray,
    prefer_detection_flag: bool = True,
) -> np.ndarray | None:
    """Return a threshold-independent disturbance score when one is available."""
    columns = set(predictions.columns)
    if prefer_detection_flag and columns.intersection(DETERMINISTIC_DETECTION_FLAG_COLUMNS):
        return None
    if "dist_s1_metric" in columns:
        return predictions["dist_s1_metric"].to_numpy().astype(np.float64)
    if {"nrt_process", "nrt_boundary"} <= columns:
        process = predictions["nrt_process"].to_numpy().astype(np.float64)
        boundary = predictions["nrt_boundary"].to_numpy().astype(np.float64)
        valid = np.isfinite(process) & np.isfinite(boundary) & (boundary > 0.0)
        scores = np.full(predictions.height, np.nan, dtype=np.float64)
        scores[valid] = np.abs(process[valid]) / boundary[valid]
        return scores
    return default_scores


def _preferred_detection_flags(predictions: pl.DataFrame) -> np.ndarray | None:
    for column in _detection_flag_column_candidates():
        if column in predictions.columns:
            return np.array(
                [
                    _as_confirmed_detection_flag(value, column=column)
                    for value in predictions[column].to_list()
                ],
                dtype=bool,
            )
    return None


def _detection_flag_column_candidates() -> tuple[str, ...]:
    return (
        "detection_confirmed",
        "confirmed_detection",
        "is_detection_confirmed",
        "nrt_detection_confirmed",
        *DETERMINISTIC_DETECTION_FLAG_COLUMNS,
        "detection_flag",
        "detected",
        "is_detected",
        "nrt_detected",
        "nrt_flag",
        "dist_s1_detected",
    )


def _as_confirmed_detection_flag(value: object, *, column: str) -> bool:
    if column == "radd_flag":
        return isinstance(value, str) and _normalize_label(value) == "change"
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value) and np.isfinite(float(value))
    if isinstance(value, str):
        normalized = _normalize_label(value)
        if normalized in {"", "0", "false", "none", "null", "oldflag", "no_detection"}:
            return False
        if normalized in {
            "1",
            "true",
            "yes",
            "change",
            "detected",
            "detection",
            "confirmed",
            "confirmed_detection",
            "detection_confirmed",
        }:
            return True
    return False


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def _score_target_ids(
    score_labels: tuple[str, ...],
    *,
    label_mapping: LabelMappingConfig,
) -> tuple[int, ...]:
    label_to_target_id = {
        _normalize_label(name): int(target_id)
        for target_id, name in label_mapping.disturbance_class_name_map.items()
    }
    label_to_target_id["no_disturbance"] = label_mapping.no_disturbance_class_id
    label_to_target_id["disturbance"] = _generic_disturbance_target_id(label_mapping)
    label_to_target_id.update(
        {str(target_id): target_id for target_id in label_mapping.disturbance_class_name_map}
    )

    target_ids: list[int] = []
    for label in score_labels:
        normalized = _normalize_label(label)
        if normalized not in label_to_target_id:
            raise ValueError(f"Could not map score column label {label!r} to a target_id.")
        target_ids.append(label_to_target_id[normalized])
    return tuple(target_ids)


def _generic_disturbance_target_id(label_mapping: LabelMappingConfig) -> int:
    disturbance_ids = sorted(set(label_mapping.disturbance_label_id_map.values()))
    if not disturbance_ids:
        raise ValueError("disturbance_label_id_map must contain at least one disturbance class.")
    return disturbance_ids[0]


def _pre_event_ignore_mask(
    predictions: pl.DataFrame,
    events: pl.DataFrame,
    *,
    s2_frames: pl.DataFrame,
) -> np.ndarray:
    """Mark interval-censored rows strictly between consecutive S2 observations."""
    required = {"sample_id", "date"}
    assert required <= set(s2_frames.columns)

    row_count = predictions.height
    ignored = np.zeros(row_count, dtype=bool)
    if events.is_empty() or row_count == 0:
        return ignored

    event_starts = (
        events.select(
            pl.col("sample_id").cast(pl.Int64),
            pl.col("start").alias("event_start"),
        )
        .unique()
        .sort(["sample_id", "event_start"])
    )
    sample_ids = event_starts["sample_id"].unique().to_list()
    usable_s2_frames = s2_frames
    if "sensor" in usable_s2_frames.columns:
        usable_s2_frames = usable_s2_frames.filter(pl.col("sensor") == "s2")
    usable_s2_frames = (
        usable_s2_frames.filter(pl.col("sample_id").is_in(sample_ids))
        .select(pl.col("sample_id").cast(pl.Int64), pl.col("date").alias("s2_date"))
        .unique()
        .sort(["sample_id", "s2_date"])
    )
    event_intervals = event_starts.join_asof(
        usable_s2_frames,
        left_on="event_start",
        right_on="s2_date",
        by="sample_id",
        strategy="backward",
        allow_exact_matches=False,
        check_sortedness=False,
    ).rename({"s2_date": "previous_s2_date"})
    missing_previous = event_intervals.filter(pl.col("previous_s2_date").is_null())
    if not missing_previous.is_empty():
        examples = missing_previous.select("sample_id", "event_start").head(5).to_dicts()
        raise ValueError(
            "Every evaluated event must have a strictly earlier usable Sentinel-2 frame; "
            f"missing previous frames for {missing_previous.height} event(s), examples: {examples}."
        )

    prediction_sample_ids = predictions["sample_id"].to_numpy()
    prediction_dates = predictions["date"].to_numpy().astype("datetime64[D]")
    for (sample_id,), sample_intervals in event_intervals.group_by(
        "sample_id", maintain_order=True
    ):
        indices = np.flatnonzero(prediction_sample_ids == sample_id)
        if indices.size == 0:
            continue
        sample_dates = prediction_dates[indices]
        for interval in sample_intervals.iter_rows(named=True):
            previous_s2_date = np.datetime64(_as_date(interval["previous_s2_date"]), "D")
            event_start = np.datetime64(_as_date(interval["event_start"]), "D")
            interval_indices = indices[
                (sample_dates > previous_s2_date) & (sample_dates < event_start)
            ]
            ignored[interval_indices] = True
    return ignored


def _event_timing_summary(
    score_table: _ScoreTable,
    events: pl.DataFrame,
) -> _EventTimingSummary:
    detection_delays: list[float] = []

    for event in events.iter_rows(named=True):
        window_rows = _event_window_rows(
            score_table, event=event, horizon_days=ALERT_EVALUATION_DAYS
        )
        detection_row = (
            window_rows.filter(pl.col("__predicted_is_disturbance")).sort("date").head(1)
        )
        if not detection_row.is_empty():
            detection_delays.append(_delay_days(detection_row["date"][0], event["start"]))

    return _EventTimingSummary(
        event_count=events.height,
        detected_event_count=len(detection_delays),
        average_detection_delay_days=float(np.mean(detection_delays)) if detection_delays else None,
    )


def _false_alert_summaries(
    score_table: _ScoreTable,
    *,
    horizon_masks: dict[int, _HorizonMasks],
) -> dict[int, _FalseAlertSummary]:
    alert_mask = score_table.predictions["__predicted_is_disturbance"].to_numpy()
    positive_alert_count = int(alert_mask.sum())
    summaries: dict[int, _FalseAlertSummary] = {}
    for horizon, masks in horizon_masks.items():
        matched_alert_count = int(np.count_nonzero(alert_mask & masks.positive))
        pre_event_ignored_alert_count = int(np.count_nonzero(alert_mask & masks.pre_event_ignored))
        post_horizon_ignored_alert_count = int(
            np.count_nonzero(alert_mask & masks.post_horizon_ignored)
        )
        label_ignored_alert_count = int(np.count_nonzero(alert_mask & masks.label_ignored))
        ignored_alert_count = (
            pre_event_ignored_alert_count
            + label_ignored_alert_count
            + post_horizon_ignored_alert_count
        )
        false_alert_count = positive_alert_count - matched_alert_count - ignored_alert_count
        evaluable_alert_count = matched_alert_count + false_alert_count
        summaries[horizon] = _FalseAlertSummary(
            positive_alert_count=positive_alert_count,
            matched_alert_count=matched_alert_count,
            ignored_alert_count=ignored_alert_count,
            pre_event_ignored_alert_count=pre_event_ignored_alert_count,
            label_ignored_alert_count=label_ignored_alert_count,
            post_horizon_ignored_alert_count=post_horizon_ignored_alert_count,
            false_alert_count=false_alert_count,
            alert_precision=(
                matched_alert_count / evaluable_alert_count if evaluable_alert_count else None
            ),
        )
    return summaries


def _horizon_masks_for_horizons(
    score_table: _ScoreTable,
    events: pl.DataFrame,
    *,
    horizons_days: tuple[int, ...],
    pre_event_ignored: np.ndarray,
    label_ignored: np.ndarray,
    post_ignore_days: int | None = ALERT_EVALUATION_DAYS,
) -> dict[int, _HorizonMasks]:
    """Assign rows to positive or ignored periods for every requested horizon.

    Args:
        score_table: Scored prediction rows.
        events: Ground-truth disturbance events.
        horizons_days: Positive-window extensions after each event's evidence.
        pre_event_ignored: Annotation-uncertainty mask shared by all horizons.
        label_ignored: Ignored-label evidence intervals shared by all horizons.
        post_ignore_days: Maximum post-evidence day to ignore. If ``None``,
            ignore through the end of each sample's prediction time series.

    Returns:
        Per-horizon positive and ignore masks.
    """
    row_count = score_table.predictions.height
    masks = {
        horizon: _HorizonMasks(
            positive=np.zeros(row_count, dtype=bool),
            pre_event_ignored=pre_event_ignored,
            label_ignored=label_ignored,
            post_horizon_ignored=np.zeros(row_count, dtype=bool),
        )
        for horizon in horizons_days
    }
    if events.is_empty() or row_count == 0:
        return masks

    sample_ids = score_table.predictions["sample_id"].to_numpy()
    dates = score_table.predictions["date"].to_numpy().astype("datetime64[D]")
    sample_row_indices = {
        int(sample_id): np.flatnonzero(sample_ids == sample_id)
        for sample_id in np.unique(sample_ids)
    }
    for event in events.iter_rows(named=True):
        indices = sample_row_indices.get(int(event["sample_id"]))
        if indices is None:
            continue
        window_end = np.datetime64(_event_window_end(event, horizon_days=post_ignore_days), "D")
        indices = indices[dates[indices] <= window_end]
        event_start = np.datetime64(_as_date(event["start"]), "D")
        event_end = np.datetime64(_as_date(event["end_evidence"]), "D")
        days_from_end = (dates[indices] - event_end).astype(np.int64)
        for horizon, horizon_mask in masks.items():
            positive_indices = indices[(dates[indices] >= event_start) & (days_from_end <= horizon)]
            post_horizon_ignored = days_from_end > horizon
            post_horizon_ignored_indices = indices[post_horizon_ignored]
            horizon_mask.positive[positive_indices] = True
            horizon_mask.post_horizon_ignored[post_horizon_ignored_indices] = True

    excluded = pre_event_ignored | label_ignored
    for horizon_mask in masks.values():
        horizon_mask.positive[:] &= ~excluded
        horizon_mask.post_horizon_ignored[:] &= ~(excluded | horizon_mask.positive)
    return masks


def _temporal_consistency_metrics(
    score_table: _ScoreTable,
    events: pl.DataFrame,
    *,
    horizon_days: int,
) -> dict[str, float | None]:
    """Compute event-mean absolute consecutive probability changes.

    ``TV`` sums changes across disturbance classes for each transition, while
    ``TV_bin`` measures the change in their summed disturbance probability.
    """
    binary_variations: list[float] = []
    multiclass_variations: list[float] = []
    binary_scores = np.sum(score_table.disturbance_scores, axis=1)

    for event in events.iter_rows(named=True):
        rows = _event_window_rows(
            score_table,
            event=event,
            horizon_days=horizon_days,
        ).sort(["date", "__prediction_row_index"])
        if rows.height < 2:
            continue
        indices = rows["__prediction_row_index"].to_numpy()
        event_binary_scores = binary_scores[indices]
        event_multiclass_scores = score_table.disturbance_scores[indices]
        binary_variations.append(float(np.mean(np.abs(np.diff(event_binary_scores)))))
        class_changes = np.abs(np.diff(event_multiclass_scores, axis=0))
        multiclass_variations.append(float(np.mean(np.sum(class_changes, axis=1))))

    return {
        "TV_bin": float(np.mean(binary_variations)) if binary_variations else None,
        "TV": float(np.mean(multiclass_variations)) if multiclass_variations else None,
    }


def _horizon_pr_metrics(
    score_table: _ScoreTable,
    events: pl.DataFrame,
    *,
    horizon_days: int,
    masks: _HorizonMasks,
) -> dict[str, MetricValue]:
    """Compute event-recall/row-precision AP and a thresholded fixed-grid PR curve."""
    if score_table.pr_auc_scores is None:
        return {
            "PR_AUC": None,
            "PR_curve_recall": None,
            "PR_curve_precision": None,
            "PR_curve_threshold": None,
        }
    valid = ~masks.ignored & np.isfinite(score_table.pr_auc_scores)
    targets = masks.positive[valid]
    scores = score_table.pr_auc_scores[valid]
    if not np.any(targets) or np.all(targets):
        return {
            "PR_AUC": None,
            "PR_curve_recall": None,
            "PR_curve_precision": None,
            "PR_curve_threshold": None,
        }
    event_max_scores = _event_max_scores(
        score_table,
        events,
        horizon_days=horizon_days,
        valid_rows=valid,
    )
    average_precision, recall, precision, thresholds = _event_recall_row_precision_metrics(
        row_targets=targets,
        scores=scores,
        event_max_scores=event_max_scores,
        event_count=events.height,
    )
    recall_grid = np.linspace(0.0, 1.0, PR_CURVE_POINT_COUNT)
    precision_envelope = np.maximum.accumulate(precision[::-1])[::-1]
    envelope_indices = np.empty(len(precision), dtype=np.int64)
    best_index = len(precision) - 1
    for index in range(len(precision) - 1, -1, -1):
        if precision[index] >= precision[best_index]:
            best_index = index
        envelope_indices[index] = best_index
    grid_indices = np.searchsorted(recall, recall_grid, side="left")
    reachable = grid_indices < len(precision_envelope)
    clipped_grid_indices = np.minimum(grid_indices, len(precision_envelope) - 1)
    grid_precision = np.where(
        reachable,
        precision_envelope[clipped_grid_indices],
        0.0,
    )
    grid_thresholds: list[float | None] = [
        float(thresholds[envelope_indices[grid_index]]) if is_reachable else None
        for grid_index, is_reachable in zip(clipped_grid_indices, reachable, strict=True)
    ]
    grid_precision[0] = 1.0
    grid_thresholds[0] = float(thresholds[0])
    return {
        "PR_AUC": average_precision,
        "PR_curve_recall": recall_grid.tolist(),
        "PR_curve_precision": grid_precision.tolist(),
        "PR_curve_threshold": grid_thresholds,
    }


def _event_max_scores(
    score_table: _ScoreTable,
    events: pl.DataFrame,
    *,
    horizon_days: int,
    valid_rows: np.ndarray,
) -> np.ndarray:
    """Return each event's maximum evaluable score within its horizon."""
    assert score_table.pr_auc_scores is not None
    max_scores = np.full(events.height, -np.inf, dtype=np.float64)
    sample_ids = score_table.predictions["sample_id"].to_numpy()
    dates = score_table.predictions["date"].to_numpy().astype("datetime64[D]")
    sample_row_indices = {
        int(sample_id): np.flatnonzero(sample_ids == sample_id)
        for sample_id in np.unique(sample_ids)
    }
    for event_index, event in enumerate(events.iter_rows(named=True)):
        sample_indices = sample_row_indices.get(int(event["sample_id"]))
        if sample_indices is None:
            continue
        start = np.datetime64(_as_date(event["start"]), "D")
        end = np.datetime64(_event_window_end(event, horizon_days=horizon_days), "D")
        row_indices = sample_indices[
            valid_rows[sample_indices]
            & (dates[sample_indices] >= start)
            & (dates[sample_indices] <= end)
        ]
        if row_indices.size:
            max_scores[event_index] = float(np.max(score_table.pr_auc_scores[row_indices]))
    return max_scores


def _event_recall_row_precision_metrics(
    *,
    row_targets: np.ndarray,
    scores: np.ndarray,
    event_max_scores: np.ndarray,
    event_count: int,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return AP and threshold-level event recall, row precision, and thresholds."""
    assert event_count > 0, "PR metrics require at least one ground-truth event."
    # Row-wise precision.
    order = np.argsort(-scores, kind="stable")  # Sweep thresholds from high to low.
    sorted_targets = row_targets[order].astype(np.int64)
    sorted_scores = scores[order]
    true_positives = np.cumsum(sorted_targets)
    false_positives = np.cumsum(1 - sorted_targets)
    threshold_ends = np.flatnonzero(  # Evaluate each distinct score once.
        np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    )
    true_positives = true_positives[threshold_ends]
    false_positives = false_positives[threshold_ends]
    thresholds = sorted_scores[threshold_ends]
    precision = true_positives / (true_positives + false_positives)  # Row precision.

    # Event-wise recall.
    finite_event_max_scores = np.sort(  # Drop events without an evaluable score.
        event_max_scores[np.isfinite(event_max_scores)]
    )
    detected_event_count = finite_event_max_scores.size - np.searchsorted(
        finite_event_max_scores,
        thresholds,
        side="left",
    )
    recall = detected_event_count / event_count  # Event recall.

    previous_recall = np.r_[0.0, recall[:-1]]
    average_precision = float(  # Stepwise area under the hybrid PR curve.
        np.sum((recall - previous_recall) * precision)
    )
    return average_precision, recall, precision, thresholds


def _event_horizon_metrics(
    score_table: _ScoreTable,
    events: pl.DataFrame,
    *,
    horizon_days: int,
) -> dict[str, float | int | None]:
    binary_targets: list[int] = []
    binary_predictions: list[int] = []
    agent_targets: list[int] = []
    agent_predictions: list[int] = []
    first_alert_agent_predictions: list[int] = []

    for event in events.iter_rows(named=True):
        first_alert_target_id = _first_alert_prediction(
            score_table,
            event=event,
            horizon_days=horizon_days,
        )
        max_window_target_id = _max_window_prediction(
            score_table,
            event=event,
            horizon_days=horizon_days,
        )
        binary_targets.append(1)
        binary_predictions.append(
            int(
                max_window_target_id is not None
                and max_window_target_id != score_table.no_disturbance_target_id
            )
        )
        if score_table.has_full_agent_predictions:
            agent_targets.append(int(event["target_id"]))
            agent_predictions.append(
                score_table.no_disturbance_target_id
                if max_window_target_id is None
                else max_window_target_id
            )
            first_alert_agent_predictions.append(
                score_table.no_disturbance_target_id
                if first_alert_target_id is None
                else first_alert_target_id
            )

    binary_recall = _positive_recall(
        targets=binary_targets,
        predictions=binary_predictions,
    )
    binary_accuracy = _accuracy(targets=binary_targets, predictions=binary_predictions)
    first_alert_agent_accuracy = (
        _accuracy(
            targets=agent_targets,
            predictions=first_alert_agent_predictions,
        )
        if score_table.has_full_agent_predictions
        else None
    )
    max_window_agent_accuracy = (
        _accuracy(
            targets=agent_targets,
            predictions=agent_predictions,
        )
        if score_table.has_full_agent_predictions
        else None
    )
    first_alert_agent_f1_macro = (
        _macro_f1(targets=agent_targets, predictions=first_alert_agent_predictions)
        if score_table.has_full_agent_predictions
        else None
    )
    max_window_agent_f1_macro = (
        _macro_f1(targets=agent_targets, predictions=agent_predictions)
        if score_table.has_full_agent_predictions
        else None
    )
    return {
        "binary_recall": binary_recall,
        "binary_accuracy": binary_accuracy,
        "binary_support": int(sum(binary_targets)),
        "binary_evaluable_events": len(binary_targets),
        "first_alert_agent_accuracy": first_alert_agent_accuracy,
        "max_window_agent_accuracy": max_window_agent_accuracy,
        "first_alert_agent_f1_macro": first_alert_agent_f1_macro,
        "max_window_agent_f1_macro": max_window_agent_f1_macro,
        "agent_support": len(agent_targets) if score_table.has_full_agent_predictions else None,
    }


def _window_agent_classification_metrics(
    score_table: _ScoreTable,
    events: pl.DataFrame,
    *,
    horizon_days: int,
) -> dict[str, MetricValue]:
    """Evaluate agent classification independently of disturbance detection."""
    metric_names = (
        "window_agent_accuracy",
        "window_agent_precision_macro",
        "window_agent_recall_macro",
        "window_agent_f1_macro",
        "window_agent_class_ids",
        "window_agent_confusion_matrix",
        "window_agent_precision_per_class",
        "window_agent_recall_per_class",
        "window_agent_f1_per_class",
        "window_agent_support_per_class",
        "window_agent_evaluable_events",
    )
    if not score_table.has_full_agent_predictions:
        return dict.fromkeys(metric_names)

    class_ids = tuple(
        target_id
        for target_id in score_table.target_ids
        if target_id != score_table.no_disturbance_target_id
    )
    assert len(class_ids) == len(set(class_ids)), "Disturbance score classes must be unique."
    assert len(class_ids) == score_table.disturbance_scores.shape[1]
    class_indices = {class_id: index for index, class_id in enumerate(class_ids)}

    targets: list[int] = []
    predictions: list[int] = []
    for event_row_id, event in enumerate(events.iter_rows(named=True)):
        window_predictions = _event_window_rows(
            score_table,
            event=event,
            horizon_days=horizon_days,
        )
        indices = window_predictions["__prediction_row_index"].to_numpy()
        event_scores = score_table.disturbance_scores[indices]
        valid_rows = np.all(np.isfinite(event_scores), axis=1)
        if not np.any(valid_rows):
            continue
        mean_scores = np.mean(event_scores[valid_rows], axis=0)
        target_id = int(event["target_id"])
        if target_id not in class_indices:
            raise ValueError(
                f"Event row {event_row_id} (sample_id={event['sample_id']}, "
                f"period_idx={event['period_idx']}) has target_id={target_id}, which has no "
                f"prediction score column. Scored disturbance target IDs: {list(class_ids)}."
            )
        targets.append(target_id)
        predictions.append(class_ids[int(np.argmax(mean_scores))])

    confusion_matrix = np.zeros((len(class_ids), len(class_ids)), dtype=np.int64)
    for target, prediction in zip(targets, predictions, strict=True):
        confusion_matrix[class_indices[target], class_indices[prediction]] += 1

    true_positives = np.diag(confusion_matrix)
    support = np.sum(confusion_matrix, axis=1)
    predicted_count = np.sum(confusion_matrix, axis=0)
    precision = np.divide(
        true_positives,
        predicted_count,
        out=np.zeros(len(class_ids), dtype=np.float64),
        where=predicted_count > 0,
    )
    recall = np.divide(
        true_positives,
        support,
        out=np.zeros(len(class_ids), dtype=np.float64),
        where=support > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(class_ids), dtype=np.float64),
        where=(precision + recall) > 0,
    )
    supported_classes = support > 0
    return {
        "window_agent_accuracy": (
            float(np.mean(np.array(targets) == np.array(predictions))) if targets else None
        ),
        "window_agent_precision_macro": (
            float(np.mean(precision[supported_classes])) if np.any(supported_classes) else None
        ),
        "window_agent_recall_macro": (
            float(np.mean(recall[supported_classes])) if np.any(supported_classes) else None
        ),
        "window_agent_f1_macro": (
            float(np.mean(f1[supported_classes])) if np.any(supported_classes) else None
        ),
        "window_agent_class_ids": list(class_ids),
        "window_agent_confusion_matrix": confusion_matrix.tolist(),
        "window_agent_precision_per_class": precision.tolist(),
        "window_agent_recall_per_class": recall.tolist(),
        "window_agent_f1_per_class": f1.tolist(),
        "window_agent_support_per_class": support.tolist(),
        "window_agent_evaluable_events": len(targets),
    }


def _event_window_end(event: dict[str, object], *, horizon_days: int | None) -> date:
    """Return the inclusive window end, capped before the next event starts.

    A None horizon extends through the rest of the sample's time series.
    """
    end = (
        date.max
        if horizon_days is None
        else _as_date(event["end_evidence"]) + timedelta(days=horizon_days)
    )
    if event["__next_event_start"] is not None:
        end = min(end, _as_date(event["__next_event_start"]) - timedelta(days=1))
    return end


def _event_window_rows(
    score_table: _ScoreTable,
    *,
    event: dict[str, object],
    horizon_days: int,
) -> pl.DataFrame:
    start = _as_date(event["start"])
    end = _event_window_end(event, horizon_days=horizon_days)
    return score_table.predictions.filter(
        (pl.col("sample_id") == int(event["sample_id"]))
        & (pl.col("date") >= start)
        & (pl.col("date") <= end)
        & ~pl.col("__ignored")
    )


def _first_alert_prediction(
    score_table: _ScoreTable,
    *,
    event: dict[str, object],
    horizon_days: int,
) -> int | None:
    window_rows = _event_window_rows(score_table, event=event, horizon_days=horizon_days)
    positive_rows = window_rows.filter(pl.col("__predicted_is_disturbance"))
    if positive_rows.is_empty():
        return None
    return int(positive_rows.sort(["date", "__prediction_row_index"])["__predicted_target_id"][0])


def _max_window_prediction(
    score_table: _ScoreTable,
    *,
    event: dict[str, object],
    horizon_days: int,
) -> int | None:
    window_rows = _event_window_rows(score_table, event=event, horizon_days=horizon_days)
    if window_rows.is_empty():
        return None
    positive_rows = window_rows.filter(pl.col("__predicted_is_disturbance"))
    if positive_rows.is_empty():
        return score_table.no_disturbance_target_id
    return int(positive_rows.sort("__predicted_score", descending=True)["__predicted_target_id"][0])


def _delay_days(prediction_date: object, event_start: object) -> float:
    return float(max(0, (_as_date(prediction_date) - _as_date(event_start)).days))


def _as_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise TypeError(f"Expected date-like value, got {type(value).__name__}.")


def _positive_recall(*, targets: list[int], predictions: list[int]) -> float:
    true_positive = sum(
        1
        for target, prediction in zip(targets, predictions, strict=True)
        if target == 1 and prediction == 1
    )
    false_negative = sum(
        1
        for target, prediction in zip(targets, predictions, strict=True)
        if target == 1 and prediction == 0
    )
    return _safe_divide(true_positive, true_positive + false_negative)


def _macro_f1(*, targets: list[int], predictions: list[int]) -> float:
    """Macro F1 over the agent classes present in ``targets``."""
    if not targets:
        return 0.0
    class_ids = sorted(set(targets) | set(predictions))
    index = {class_id: position for position, class_id in enumerate(class_ids)}
    matrix = np.zeros((len(class_ids), len(class_ids)), dtype=np.int64)
    for target, prediction in zip(targets, predictions, strict=True):
        matrix[index[target], index[prediction]] += 1
    true_positives = np.diag(matrix)
    support = np.sum(matrix, axis=1)
    predicted_count = np.sum(matrix, axis=0)
    precision = np.divide(
        true_positives,
        predicted_count,
        out=np.zeros(len(class_ids), dtype=np.float64),
        where=predicted_count > 0,
    )
    recall = np.divide(
        true_positives,
        support,
        out=np.zeros(len(class_ids), dtype=np.float64),
        where=support > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(len(class_ids), dtype=np.float64),
        where=(precision + recall) > 0,
    )
    supported_classes = support > 0
    return float(np.mean(f1[supported_classes]))


def _accuracy(*, targets: list[int], predictions: list[int]) -> float:
    if not targets:
        return 0.0
    correct = sum(
        1 for target, prediction in zip(targets, predictions, strict=True) if target == prediction
    )
    return _safe_divide(correct, len(targets))


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def _normalize_label(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", value.strip().lower()).strip("_")
