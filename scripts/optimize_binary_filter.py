"""Optimize the operational binary filter for one trained model."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import polars as pl
import rootutils
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.operational_eval import (  # noqa: E402
    Alert,
    Event,
    NegativeBinaryEvaluationConfig,
    OperationalEvaluationConfig,
    PreparedPredictions,
    _assert_no_events_during_fitting,
    _compute_evaluation_ends,
    _compute_evaluation_starts,
    _compute_metrics,
    _filter_predictions_to_evaluation_period,
    _load_official_timeline,
    _match_alerts_to_events,
    _prepare_events,
    _prepare_negative_binary_predictions,
    _preprocess_prediction_values,
    _resolve_evaluation_sample_ids,
    _samples_with_fitting_disturbances,
    _stop_evaluation_before_events,
    _validate_labels,
    _validate_predictions,
    _validate_timeline,
    evaluate_operational_predictions,
)

from src.utils.saved_prediction_eval import (  # noqa: E402
    LabelMappingConfig,
    load_label_mapping_config,
    load_official_labels,
    load_split_sample_ids,
)

CLASS_COLUMNS = {
    "Clear Cut": "proba_clear_cut",
    "Thinning": "proba_thinning",
    "Salvage": "proba_salvage",
    "Wildfire": "proba_wildfire",
    "Wind": "proba_wind",
    "Biotic": "proba_biotic",
    "No Disturbance": "proba_no_disturbance",
}
_SAVED_FILTER_KEYS = (
    "start_offset_years",
    "t_before_days",
    "t_after_days",
    "rest_period_days",
    "best_binary",
    "best_per_class",
)


def binary_filter_config(
    binary_filter: Mapping[str, Any], *, require_full_post_event_window: bool = False
) -> OperationalEvaluationConfig:
    """Rebuild the fitted operational settings from a saved binary filter.

    Args:
        binary_filter: Contents of an ``optimized_binary_filter.json`` written by
            ``optimize``, or of the ``binary_filter.json`` shipped with
            pretrained weights.
        require_full_post_event_window: Protocol setting not stored in the file.

    Returns:
        The configuration that ``fit_binary_filters`` returned for that model.
    """
    missing = [key for key in _SAVED_FILTER_KEYS if key not in binary_filter]
    assert not missing, f"Saved binary filter is missing {missing}."
    per_class = binary_filter["best_per_class"]
    expected = set(CLASS_COLUMNS) - {"No Disturbance"}
    assert set(per_class) == expected, (
        f"Saved binary filter classes {sorted(per_class)} differ from {sorted(expected)}."
    )
    rest_days = int(binary_filter["rest_period_days"])
    return OperationalEvaluationConfig(
        prediction_mode="probability",
        class_columns=CLASS_COLUMNS,
        classless_column=None,
        filter_enabled=True,
        filter_type="binary",
        alpha={name: float(item["alpha"]) for name, item in per_class.items()},
        accumulator_threshold={
            name: float(item["accumulator_threshold"]) for name, item in per_class.items()
        },
        direct_probability_threshold=None,
        rest_period_days=rest_days,
        t_before_days=int(binary_filter["t_before_days"]),
        t_after_days=int(binary_filter["t_after_days"]),
        start_offset_years=int(binary_filter["start_offset_years"]),
        require_full_post_event_window=require_full_post_event_window,
        negative_binary=NegativeBinaryEvaluationConfig(
            alpha=float(binary_filter["best_binary"]["alpha"]),
            accumulator_threshold=float(binary_filter["best_binary"]["accumulator_threshold"]),
            rest_period_days=rest_days,
            filter_type="binary",
        ),
    )


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats with null for standards-compliant JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _candidate_record(*, alpha: float, threshold: float, result: dict[str, Any]) -> dict[str, Any]:
    negative_binary = result["negative_binary"]
    binary_metrics = negative_binary["binary_metrics"]
    lag_metrics = negative_binary["lag_metrics"]
    return {
        "alpha": alpha,
        "accumulator_threshold": threshold,
        "binary_metrics": binary_metrics,
        "lag_metrics": lag_metrics,
        "class_metrics": result["class_metrics"],
    }


def _cached_inputs(
    predictions: pl.DataFrame,
    *,
    labels: pl.DataFrame,
    timeline: pl.DataFrame,
    label_mapping: Any,
    config: OperationalEvaluationConfig,
    evaluation_sample_ids: tuple[int, ...],
) -> tuple[Any, Any, tuple[Any, ...]]:
    """Prepare invariant prediction streams and events once per model."""
    predictions = _validate_predictions(predictions, config=config)
    labels = _validate_labels(labels)
    timeline = _validate_timeline(timeline)
    sample_ids = _resolve_evaluation_sample_ids(
        predictions, evaluation_sample_ids=evaluation_sample_ids
    )
    evaluation_starts = _compute_evaluation_starts(
        timeline, sample_ids=sample_ids, offset_years=config.start_offset_years
    )
    if config.start_offset_years > 0:
        excluded = _samples_with_fitting_disturbances(
            labels, evaluation_starts=evaluation_starts, label_mapping=label_mapping
        )
        sample_ids = tuple(sample_id for sample_id in sample_ids if sample_id not in excluded)
        predictions = predictions.filter(~pl.col("sample_id").is_in(excluded))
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
    predictions, events = _stop_evaluation_before_events(
        predictions, events=events, evaluation_ends=evaluation_ends
    )
    _assert_no_events_during_fitting(events, evaluation_starts=evaluation_starts)
    predictions = _filter_predictions_to_evaluation_period(
        predictions, evaluation_starts=evaluation_starts
    )
    return (
        _preprocess_prediction_values(predictions, label_mapping=label_mapping, config=config),
        _prepare_negative_binary_predictions(
            predictions, label_mapping=label_mapping, config=config
        ),
        events,
    )


def _filter_grid(
    sample_ids: np.ndarray,
    dates: np.ndarray,
    group_starts: np.ndarray,
    group_ends: np.ndarray,
    scores: np.ndarray,
    alphas: np.ndarray,
    thresholds: np.ndarray,
    rest_days: int,
) -> np.ndarray:
    """Update all filter candidates together for each chronological date group."""
    group_count = len(group_starts)
    flags = np.zeros((group_count, len(alphas), len(thresholds)), dtype=np.bool_)
    if not group_count:
        return flags.reshape(0, len(alphas) * len(thresholds)).T

    group_lengths = group_ends - group_starts
    increments = np.stack(
        [2 * np.add.reduceat(scores > alpha, group_starts) - group_lengths for alpha in alphas],
        axis=1,
    )
    if rest_days >= int(dates.max() - dates.min()):
        # No sample can leave its rest period before its final observation.
        # Before the first alert, CUSUM is the prefix sum minus its running minimum.
        sample_starts = np.concatenate(
            (np.array([0]), np.flatnonzero(sample_ids[1:] != sample_ids[:-1]) + 1)
        )
        sample_ends = np.concatenate((sample_starts[1:], np.array([group_count])))
        for start, end in zip(sample_starts, sample_ends, strict=True):
            for alpha_index in range(len(alphas)):
                cumulative = np.cumsum(increments[start:end, alpha_index])
                accumulator = cumulative - np.minimum.accumulate(np.minimum(cumulative, 0))
                crossed = accumulator[:, None] >= thresholds[None, :]
                reached = np.flatnonzero(crossed.any(axis=0))
                first = crossed[:, reached].argmax(axis=0)
                flags[start + first, alpha_index, reached] = True
        return flags.reshape(group_count, len(alphas) * len(thresholds)).T

    accumulators = np.zeros((len(alphas), len(thresholds)), dtype=np.int64)
    rest_until = np.full_like(accumulators, -(2**62))
    for group_index, (sample_id, day) in enumerate(zip(sample_ids, dates, strict=True)):
        if group_index == 0 or sample_id != sample_ids[group_index - 1]:
            accumulators.fill(0)
            rest_until.fill(-(2**62))
        active = day > rest_until
        np.add(accumulators, increments[group_index, :, None], out=accumulators, where=active)
        np.maximum(accumulators, 0, out=accumulators)
        fired = active & (accumulators >= thresholds[None, :])
        flags[group_index] = fired
        accumulators[fired] = 0
        rest_until[fired] = day + rest_days
    return flags.reshape(group_count, len(alphas) * len(thresholds)).T


def _grid_alerts(
    prepared: PreparedPredictions,
    *,
    score_column: str,
    class_name: str | None,
    alphas: np.ndarray,
    thresholds: np.ndarray,
    rest_days: int,
) -> Iterator[tuple[Alert, ...]]:
    """Generate alerts for all filter settings from one prepared score column."""
    frame = prepared.frame
    sample_ids = frame["sample_id"].to_numpy().astype(np.int64)
    dates = frame["date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    score_values = frame[score_column].to_numpy()
    changes = np.flatnonzero((sample_ids[1:] != sample_ids[:-1]) | (dates[1:] != dates[:-1])) + 1
    group_starts = (
        np.concatenate((np.array([0], dtype=np.int64), changes))
        if len(frame)
        else np.empty(0, dtype=np.int64)
    )
    group_ends = (
        np.concatenate((changes, np.array([len(frame)], dtype=np.int64)))
        if len(frame)
        else np.empty(0, dtype=np.int64)
    )
    group_samples = sample_ids[group_starts]
    group_dates = dates[group_starts]
    flags = _filter_grid(
        group_samples,
        group_dates,
        group_starts,
        group_ends,
        score_values,
        alphas,
        thresholds,
        rest_days,
    )
    python_dates = frame["date"].to_list()
    return (
        tuple(
            Alert(int(group_samples[index]), python_dates[group_starts[index]], class_name)
            for index in np.flatnonzero(candidate_flags)
        )
        for candidate_flags in flags
    )


def _grid_candidates(
    prepared_classes: PreparedPredictions,
    prepared_binary: PreparedPredictions,
    *,
    events: tuple[Event, ...],
    alphas: list[float],
    thresholds: list[float],
    rest_days: int,
    t_after_days: int,
) -> list[dict[str, Any]]:
    """Score the grid using the reference event matcher and metric formulas."""
    if rest_days < 0:
        raise ValueError("rest_period_days must be non-negative.")
    if any(not 0.0 <= alpha <= 1.0 for alpha in alphas):
        raise ValueError("alpha values must lie in [0, 1].")
    if any(not math.isfinite(threshold) for threshold in thresholds):
        raise ValueError("accumulator_threshold values must be finite.")
    if any(threshold <= 0 for threshold in thresholds):
        raise ValueError("accumulator_threshold values must be positive.")
    alpha_array = np.asarray(alphas, dtype=np.float64)
    threshold_array = np.asarray(thresholds, dtype=np.float64)
    candidate_pairs = [(alpha, threshold) for alpha in alphas for threshold in thresholds]
    class_metrics: list[dict[str, Any]] = [dict() for _ in candidate_pairs]
    for score_column, class_name in zip(
        prepared_classes.score_columns, prepared_classes.alert_classes, strict=True
    ):
        assert class_name is not None
        class_events = tuple(event for event in events if event.true_class == class_name)
        for candidate_index, alerts in enumerate(
            _grid_alerts(
                prepared_classes,
                score_column=score_column,
                class_name=class_name,
                alphas=alpha_array,
                thresholds=threshold_array,
                rest_days=rest_days,
            )
        ):
            matches = _match_alerts_to_events(
                alerts, events=class_events, t_after_days=t_after_days
            )
            metrics = _compute_metrics(
                matches,
                alerts=alerts,
                events=class_events,
                disturbance_classes=(),
                has_class_predictions=False,
                t_after_days=t_after_days,
            )
            class_metrics[candidate_index][class_name] = {
                **metrics["binary_metrics"],
                "mean_lag_days": metrics["lag_metrics"]["mean_days"],
                "median_lag_days": metrics["lag_metrics"]["median_days"],
            }

    binary_alerts = _grid_alerts(
        prepared_binary,
        score_column=prepared_binary.score_columns[0],
        class_name=None,
        alphas=alpha_array,
        thresholds=threshold_array,
        rest_days=rest_days,
    )
    candidates = []
    for (alpha, threshold), alerts, metrics_by_class in zip(
        candidate_pairs, binary_alerts, class_metrics, strict=True
    ):
        matches = _match_alerts_to_events(alerts, events=events, t_after_days=t_after_days)
        metrics = _compute_metrics(
            matches,
            alerts=alerts,
            events=events,
            disturbance_classes=(),
            has_class_predictions=False,
            t_after_days=t_after_days,
        )
        candidates.append(
            _candidate_record(
                alpha=alpha,
                threshold=threshold,
                result={
                    "class_metrics": metrics_by_class,
                    "negative_binary": {
                        "binary_metrics": metrics["binary_metrics"],
                        "lag_metrics": metrics["lag_metrics"],
                    },
                },
            )
        )
    return candidates


def fit_binary_filters(
    predictions: pl.DataFrame,
    *,
    labels: pl.DataFrame,
    timeline: pl.DataFrame,
    label_mapping: LabelMappingConfig,
    config: OperationalEvaluationConfig,
    evaluation_sample_ids: tuple[int, ...],
    alphas: list[float],
    thresholds: list[float],
) -> tuple[dict[str, Any], OperationalEvaluationConfig]:
    """Fit binary and independent classwise filters by F1 on the supplied cohort.

    Returns:
        Search results and the fitted configuration. Scores use the fitting data.
    """
    assert config.filter_type == "binary", "Filter fitting requires a binary filter."
    assert config.negative_binary is not None, "Binary detection must be configured."
    assert alphas and thresholds, "Filter fitting requires a non-empty parameter grid."
    rest_days = config.negative_binary.rest_period_days
    assert config.rest_period_days == rest_days, "All filters must use the same rest period."
    prepared_classes, prepared_binary, events = _cached_inputs(
        predictions,
        labels=labels,
        timeline=timeline,
        label_mapping=label_mapping,
        config=config,
        evaluation_sample_ids=evaluation_sample_ids,
    )
    candidates = _grid_candidates(
        prepared_classes,
        prepared_binary,
        events=events,
        alphas=alphas,
        thresholds=thresholds,
        rest_days=rest_days,
        t_after_days=config.t_after_days,
    )
    best_binary = max(
        candidates,
        key=lambda item: (
            float(item["binary_metrics"]["f1"]),
            -float(item["accumulator_threshold"]),
            -float(item["alpha"]),
        ),
    )
    best_per_class = {
        name: max(
            candidates,
            key=lambda item: (
                float(item["class_metrics"][name]["f1"]),
                -float(item["accumulator_threshold"]),
                -float(item["alpha"]),
            ),
        )
        for name in prepared_classes.alert_classes
    }
    final_config = replace(
        config,
        alpha={name: float(item["alpha"]) for name, item in best_per_class.items()},
        accumulator_threshold={
            name: float(item["accumulator_threshold"]) for name, item in best_per_class.items()
        },
        negative_binary=replace(
            config.negative_binary,
            alpha=float(best_binary["alpha"]),
            accumulator_threshold=float(best_binary["accumulator_threshold"]),
        ),
    )
    final_result = evaluate_operational_predictions(
        predictions,
        labels=labels,
        timeline=timeline,
        label_mapping=label_mapping,
        config=final_config,
        evaluation_sample_ids=evaluation_sample_ids,
    )
    return {
        "objective": "binary_f1",
        "filter_type": "binary",
        "start_offset_years": config.start_offset_years,
        "t_before_days": config.t_before_days,
        "t_after_days": config.t_after_days,
        "rest_period_days": rest_days,
        "best_binary": best_binary,
        "best_per_class": {
            name: {
                "alpha": item["alpha"],
                "accumulator_threshold": item["accumulator_threshold"],
                **item["class_metrics"][name],
            }
            for name, item in best_per_class.items()
        },
        "final_class_evaluation": final_result,
        "candidates": candidates,
    }, final_config


def optimize(cfg: DictConfig) -> Path:
    """Fit the binary filter on one split and evaluate it on requested splits.

    When ``cfg.binary_filter_path`` is set, reuse that saved filter instead of
    fitting one, and only score ``cfg.evaluation_predictions``.
    """
    data_root = Path(cfg.data_root).expanduser().resolve(strict=True)
    protocol = OmegaConf.load(PROJECT_ROOT / "configs/evaluation/operational.yaml")
    require_full_window = bool(protocol.evaluation_window.require_full_post_event_window)
    labels = load_official_labels(data_root)
    timeline = _load_official_timeline(data_root)
    label_mapping = load_label_mapping_config(
        PROJECT_ROOT / "configs/data/label_mapping/default.yaml"
    )
    if cfg.get("binary_filter_path"):
        filter_path = Path(cfg.binary_filter_path).expanduser().resolve(strict=True)
        saved = json.loads(filter_path.read_text(encoding="utf-8"))
        final_config = binary_filter_config(
            saved, require_full_post_event_window=require_full_window
        )
        assert cfg.output_path, "output_path is required when reusing a saved binary filter."
        output_path = Path(cfg.output_path).expanduser().resolve()
        output = {
            "binary_filter_source": str(filter_path),
            **{key: saved[key] for key in _SAVED_FILTER_KEYS},
        }
    else:
        final_config, output = _fit_on_split(
            cfg,
            data_root=data_root,
            protocol=protocol,
            labels=labels,
            timeline=timeline,
            label_mapping=label_mapping,
        )
        prediction_path = Path(output["prediction_path"])
        output_path = (
            Path(cfg.output_path).expanduser().resolve()
            if cfg.output_path
            else prediction_path.with_name(f"{prediction_path.stem}_optimized_binary_filter.json")
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for split, path in cfg.get("evaluation_predictions", {}).items():
        split_predictions = pl.read_parquet(path)
        split_sample_ids = load_split_sample_ids(
            data_root,
            split=split,
            fold_id=int(cfg.fold_id),
            splits_path=cfg.splits_path,
        )
        output[f"{split}_evaluation"] = evaluate_operational_predictions(
            split_predictions,
            labels=labels,
            timeline=timeline,
            label_mapping=label_mapping,
            config=final_config,
            evaluation_sample_ids=split_sample_ids,
        )
        if split == "val":
            one_year = evaluate_operational_predictions(
                split_predictions,
                labels=labels,
                timeline=timeline,
                label_mapping=label_mapping,
                config=replace(final_config, t_after_days=365),
                evaluation_sample_ids=split_sample_ids,
            )
            output["val_evaluation_1y"] = one_year
            (output_path.parent / "val_evaluation_1y.json").write_text(
                json.dumps(_json_safe(one_year), indent=2), encoding="utf-8"
            )
    output_path.write_text(json.dumps(_json_safe(output), indent=2), encoding="utf-8")
    print(
        json.dumps(
            _json_safe(
                {
                    "output": str(output_path),
                    "best_binary": output["best_binary"],
                    "best_per_class": output["best_per_class"],
                }
            ),
            indent=2,
        )
    )
    return output_path


def _fit_on_split(
    cfg: DictConfig,
    *,
    data_root: Path,
    protocol: DictConfig,
    labels: pl.DataFrame,
    timeline: pl.DataFrame,
    label_mapping: LabelMappingConfig,
) -> tuple[OperationalEvaluationConfig, dict[str, Any]]:
    """Fit the filter grid on ``cfg.prediction_path`` for ``cfg.split``."""
    prediction_path = Path(cfg.prediction_path).expanduser().resolve(strict=True)
    predictions = pl.read_parquet(prediction_path)
    required = {"sample_id", "date", *CLASS_COLUMNS.values()}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Predictions are missing required columns: {sorted(missing)}.")
    start_offset_years = (
        int(cfg.start_offset_years)
        if cfg.get("start_offset_years") is not None
        else int(protocol.evaluation_window.start_offset_years)
    )
    t_after_days = (
        int(cfg.t_after_days)
        if cfg.get("t_after_days") is not None
        else int(protocol.evaluation_window.t_after_days)
    )
    sample_ids = load_split_sample_ids(
        data_root,
        split=str(cfg.split),
        fold_id=int(cfg.fold_id),
        splits_path=cfg.splits_path,
    )
    initial_alpha = float(cfg.alphas[0])
    initial_threshold = float(cfg.accumulator_thresholds[0])
    template_config = OperationalEvaluationConfig(
        prediction_mode="probability",
        class_columns=CLASS_COLUMNS,
        classless_column=None,
        filter_enabled=True,
        filter_type="binary",
        alpha=initial_alpha,
        accumulator_threshold=initial_threshold,
        direct_probability_threshold=None,
        rest_period_days=int(cfg.rest_period_days),
        t_before_days=int(protocol.evaluation_window.t_before_days),
        t_after_days=t_after_days,
        start_offset_years=start_offset_years,
        require_full_post_event_window=bool(
            protocol.evaluation_window.require_full_post_event_window
        ),
        negative_binary=NegativeBinaryEvaluationConfig(
            alpha=initial_alpha,
            accumulator_threshold=initial_threshold,
            rest_period_days=int(cfg.rest_period_days),
            filter_type="binary",
        ),
    )
    fitted, final_config = fit_binary_filters(
        predictions,
        labels=labels,
        timeline=timeline,
        label_mapping=label_mapping,
        config=template_config,
        evaluation_sample_ids=sample_ids,
        alphas=list(map(float, cfg.alphas)),
        thresholds=list(map(float, cfg.accumulator_thresholds)),
    )
    output = {
        "prediction_path": str(prediction_path),
        "start_offset_years": start_offset_years,
        "t_after_days": t_after_days,
        **fitted,
    }
    return final_config, output


@hydra.main(version_base="1.3", config_path="../configs", config_name="optimize_binary_filter")
def main(cfg: DictConfig) -> None:
    """Search the configured binary-filter grid and persist the best result."""
    optimize(cfg)


if __name__ == "__main__":
    main()
