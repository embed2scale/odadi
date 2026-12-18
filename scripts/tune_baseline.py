"""Tune one baseline on a fold's train split, then evaluate its val split."""

from __future__ import annotations

import json
from dataclasses import replace
from importlib import import_module
from itertools import product
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import polars as pl
import rootutils
import torch
from lightning.fabric.utilities.apply_func import move_data_to_device
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.operational_eval import (  # noqa: E402
    OperationalEvaluationConfig,
    _assert_no_events_during_fitting,
    _build_evaluation_result,
    _compute_evaluation_ends,
    _compute_evaluation_starts,
    _compute_metrics,
    _filter_predictions_to_evaluation_period,
    _load_official_timeline,
    _match_alerts_to_events,
    _prepare_events,
    _preprocess_prediction_values,
    _resolve_evaluation_sample_ids,
    _samples_with_fitting_disturbances,
    _stop_evaluation_before_events,
    _validate_labels,
    _validate_predictions,
    _validate_timeline,
    convert_binary_probabilities_to_hard_predictions,
    convert_radd_flags_to_hard_predictions,
    evaluate_operational_predictions,
)
from scripts.optimize_binary_filter import _grid_alerts  # noqa: E402

from src.models.disfor_module import _validation_prediction_rows, _validation_prediction_schema
from src.utils import register_resolvers
from src.utils.saved_prediction_eval import (
    LabelMappingConfig,
    load_label_mapping_config,
    load_official_labels,
    load_split_sample_ids,
)

register_resolvers()


def _hard_predictions(
    predictions: pl.DataFrame, method: str, *, dist_threshold: float
) -> pl.DataFrame:
    if method == "radd":
        return convert_radd_flags_to_hard_predictions(predictions)
    if method == "sits_bert":
        return convert_binary_probabilities_to_hard_predictions(predictions)
    if method == "dist_s1":
        return predictions.with_columns(
            (pl.col("dist_s1_metric").is_finite() & (pl.col("dist_s1_metric") >= dist_threshold))
            .fill_null(False)
            .alias("dist_s1_detected")
        )
    return predictions


def _predict_sitsbert(config: DictConfig, output: Path, *, split: str, device: str = "cpu") -> None:
    """Write one fold's train or val predictions from the published checkpoint."""
    assert split in {"train", "val"}, split
    config.data.importance_sampling_alpha = 0.0
    config.model.validation_predictions_dir = None
    datamodule = hydra.utils.instantiate(config.data)
    datamodule.prepare_data()
    datamodule.setup(None)
    model = hydra.utils.instantiate(config.model)
    model.to(device).eval()
    schema = _validation_prediction_schema(model.disturbance_class_names)
    output.parent.mkdir(parents=True, exist_ok=True)
    part_paths: list[Path] = []
    rows: list[dict[str, object]] = []
    with torch.inference_mode():
        loader = datamodule.train_dataloader() if split == "train" else datamodule.val_dataloader()
        for batch in loader:
            batch = move_data_to_device(batch, device)
            rows.extend(
                _validation_prediction_rows(
                    batch=batch,
                    prediction=model(batch),
                    class_names=model.disturbance_class_names,
                )
            )
            if len(rows) >= 50_000:
                part = output.with_name(f".{output.stem}_{len(part_paths):03d}.parquet")
                pl.DataFrame(rows, schema=schema).write_parquet(part)
                part_paths.append(part)
                rows.clear()
    if rows:
        part = output.with_name(f".{output.stem}_{len(part_paths):03d}.parquet")
        pl.DataFrame(rows, schema=schema).write_parquet(part)
        part_paths.append(part)
    assert part_paths, "SITS-BERT produced no predictions for the requested split."
    pl.scan_parquet(part_paths).sink_parquet(output)
    for part in part_paths:
        part.unlink()


def _evaluate_validation(
    predictions: pl.DataFrame,
    *,
    labels: pl.DataFrame,
    timeline: pl.DataFrame,
    label_mapping: LabelMappingConfig,
    config: OperationalEvaluationConfig,
    evaluation_sample_ids: tuple[int, ...],
) -> dict[str, object]:
    """Evaluate classless hard evidence using the existing batched filter."""
    assert config.prediction_mode == "hard" and config.class_columns is None
    assert config.filter_enabled and config.negative_binary is None
    predictions = _validate_predictions(predictions, config=config)
    labels = _validate_labels(labels)
    timeline = _validate_timeline(timeline.filter(pl.col("sample_id").is_in(evaluation_sample_ids)))
    sample_ids = _resolve_evaluation_sample_ids(
        predictions, evaluation_sample_ids=evaluation_sample_ids
    )
    starts = _compute_evaluation_starts(
        timeline,
        sample_ids=sample_ids,
        offset_years=config.start_offset_years,
        predictions=predictions,
        start_column=config.monitoring_start_column,
    )
    excluded_context_ids = tuple(sample_id for sample_id in sample_ids if sample_id not in starts)
    excluded_sample_ids = (
        _samples_with_fitting_disturbances(
            labels, evaluation_starts=starts, label_mapping=label_mapping
        )
        if config.start_offset_years > 0 or config.monitoring_start_column is not None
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
    events = _prepare_events(
        labels,
        timeline=timeline,
        t_before_days=config.t_before_days,
        label_mapping=label_mapping,
        sample_ids=sample_ids,
    )
    ends = _compute_evaluation_ends(
        events,
        labels=labels,
        timeline=timeline,
        label_mapping=label_mapping,
        sample_ids=sample_ids,
        config=config,
    )
    predictions, included = _stop_evaluation_before_events(
        predictions, events=events, evaluation_ends=ends
    )
    _assert_no_events_during_fitting(included, evaluation_starts=starts)
    predictions = _filter_predictions_to_evaluation_period(predictions, evaluation_starts=starts)
    prepared = _preprocess_prediction_values(
        predictions, label_mapping=label_mapping, config=config
    )
    alerts = next(
        _grid_alerts(
            prepared,
            score_column=prepared.score_columns[0],
            class_name=None,
            alphas=np.array([0.5]),
            thresholds=np.array([config.accumulator_threshold]),
            rest_days=config.rest_period_days,
        )
    )
    matches = _match_alerts_to_events(alerts, events=included, t_after_days=config.t_after_days)
    metrics = _compute_metrics(
        matches,
        alerts=alerts,
        events=included,
        disturbance_classes=(),
        has_class_predictions=False,
        t_after_days=config.t_after_days,
    )
    result = _build_evaluation_result(
        config=config,
        metrics=metrics,
        alerts=matches.alerts,
        negative_binary=None,
        included_event_count=len(included),
        censored_event_count=len(events) - len(included),
    )
    result["cohort"] = {
        "included_samples": len(sample_ids),
        "excluded_fitting_sample_ids": list(excluded_sample_ids),
        "excluded_context_sample_ids": list(excluded_context_ids),
    }
    return result


def _method(cfg: DictConfig) -> str:
    if cfg.task_name == "nrt":
        assert len(cfg.nrt.algorithms) == 1, "Tune one NRT algorithm per fold job."
        return str(cfg.nrt.algorithms[0])
    if cfg.task_name in {"pyxccd", "pyxccd_sccd"}:
        return str(cfg.baseline.algorithm)
    if cfg.task_name == "sits_bert":
        assert cfg.model.network.get("reference_checkpoint_path"), (
            "SITS-BERT requires its published reference_checkpoint_path."
        )
        assert cfg.get("ckpt_path") is None, "This entrypoint uses the published SITS-BERT weights."
        return "sits_bert"
    return str(cfg.task_name)


def _predict(cfg: DictConfig, *, split: str, output: Path, method: str) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    if method == "sits_bert":
        path = output / f"{split}.parquet"
        _predict_sitsbert(
            cfg,
            path,
            split=split,
            device="cuda" if cfg.trainer.accelerator == "gpu" else "cpu",
        )
        return path
    module = "pyxccd" if method in {"cold", "sccd"} else str(cfg.task_name)
    section = cfg.baseline if module == "pyxccd" else cfg[module]
    section.splits = [split]
    section.output_dir = str(output)
    import_module(f"src.models.baseline.{module}.run").run_baseline(cfg)
    if module == "nrt":
        return output / method / f"{split}_{cfg.nrt.input}.parquet"
    return output / f"{split}.parquet"


def _selection_key(result: dict[str, Any]) -> tuple[float, float]:
    lag = result["lag_metrics"]["mean_days"]
    return float(result["binary_metrics"]["f1"]), -float(lag if lag is not None else float("inf"))


def tune_and_evaluate(cfg: DictConfig) -> Path:
    """Select detector parameters by train binary F1 and score only the winner on val.

    Args:
        cfg: Existing baseline Hydra config with the desired data.fold_id.

    Returns:
        Path to the search results and selected validation metrics.
    """
    method = _method(cfg)
    profiles = OmegaConf.load(PROJECT_ROOT / "configs/baseline/search.yaml")
    assert method in profiles, f"No search grid for {method!r}."
    profile = profiles[method]
    fixed = OmegaConf.create(profile.get("fixed", {}))
    if cfg.task_name == "nrt" and not cfg.nrt.get("use_search_profile_input", True):
        fixed["nrt.sensor"] = cfg.nrt.sensor
        fixed["nrt.input"] = cfg.nrt.input
    for key, value in fixed.items():
        OmegaConf.update(cfg, key, value)
    output = Path(cfg.paths.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fold = int(cfg.data.fold_id)
    train_ids = load_split_sample_ids(
        cfg.data.data_root, split="train", fold_id=fold, splits_path=cfg.data.get("splits_path")
    )
    val_ids = load_split_sample_ids(
        cfg.data.data_root, split="val", fold_id=fold, splits_path=cfg.data.get("splits_path")
    )
    assert train_ids and val_ids, f"Fold {fold} must have train and val samples."
    assert not set(train_ids) & set(val_ids), f"Fold {fold} has overlapping train and val samples."
    labels = load_official_labels(cfg.data.data_root)
    timeline = _load_official_timeline(cfg.data.data_root)
    protocol = OmegaConf.load(PROJECT_ROOT / "configs/evaluation/operational.yaml")
    mapping = load_label_mapping_config(PROJECT_ROOT / protocol.paths.label_mapping_config)
    rule = protocol.baselines.nrt if cfg.task_name == "nrt" else protocol.baselines[method]
    if cfg.task_name == "nrt" or method in {"radd", "fordead"}:
        section = "nrt" if cfg.task_name == "nrt" else method
        offset_years = int(cfg[section].history_years)
        start_column = f"{section}_monitoring_start"
    elif method == "sccd":
        offset_years = int(cfg.baseline.initialization_years)
        start_column = "evaluation_start"
    else:
        offset_years = int(profiles.start_offset_years)
        start_column = None
    config = OperationalEvaluationConfig(
        prediction_mode="hard",
        class_columns=None,
        classless_column=str(rule.prediction_column),
        filter_enabled=bool(rule.filter_enabled),
        alpha=None,
        accumulator_threshold=float(rule.accumulator_threshold) if rule.filter_enabled else None,
        direct_probability_threshold=None,
        rest_period_days=int(rule.rest_period_days),
        t_before_days=int(protocol.evaluation_window.t_before_days),
        t_after_days=int(protocol.evaluation_window.t_after_days),
        start_offset_years=offset_years,
        monitoring_start_column=start_column,
        require_full_post_event_window=bool(
            protocol.evaluation_window.require_full_post_event_window
        ),
    )

    def score(
        predictions: pl.DataFrame,
        trial_cfg: DictConfig,
        *,
        sample_ids: tuple[int, ...],
        horizon: int,
    ) -> dict[str, Any]:
        predictions = predictions.filter(pl.col("sample_id").is_in(sample_ids))
        predictions = _hard_predictions(
            predictions,
            method,
            dist_threshold=float(trial_cfg.dist_s1.low_confidence_threshold)
            if method == "dist_s1"
            else 0.0,
        )
        evaluation = replace(
            config,
            t_after_days=horizon,
            accumulator_threshold=float(trial_cfg.operational_accumulator_threshold)
            if config.filter_enabled
            else None,
        )
        evaluator = (
            _evaluate_validation if evaluation.filter_enabled else evaluate_operational_predictions
        )
        result = evaluator(
            predictions,
            labels=labels,
            timeline=timeline,
            label_mapping=mapping,
            config=evaluation,
            evaluation_sample_ids=sample_ids,
        )
        if not result["cohort"]["included_samples"]:
            raise ValueError("No eligible samples after context and fitting exclusions.")
        return result

    parameter_grid = cfg.get("parameter_grid", profile.grid)
    keys = list(parameter_grid)
    candidates = list(product(*(parameter_grid[key] for key in keys)))
    trials: list[dict[str, Any]] = []
    best_key: tuple[float, float] | None = None
    best_cfg: DictConfig | None = None
    best_trial: dict[str, Any] | None = None
    # DIST-S1 metrics and published SITS-BERT probabilities do not depend on
    # their searched thresholds. Generate them once per split.
    cached_train: pl.DataFrame | None = None
    for index, values in enumerate(candidates):
        trial_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        parameters = dict(zip(keys, values, strict=True))
        for key, value in parameters.items():
            OmegaConf.update(trial_cfg, key, value, force_add=True)
        if cached_train is None:
            prediction_path = _predict(
                trial_cfg,
                split="train",
                output=output / "trials" / f"{index:03d}",
                method=method,
            )
            predictions = pl.read_parquet(prediction_path)
            if method in {"dist_s1", "sits_bert"}:
                column = "dist_s1_metric" if method == "dist_s1" else "proba_disturbance"
                columns = ["sample_id", "date", column]
                if method == "sits_bert":
                    columns.append("proba_no_disturbance")
                cached_train = predictions.select(columns)
        else:
            predictions = cached_train
        result = score(predictions, trial_cfg, sample_ids=train_ids, horizon=config.t_after_days)
        trial = {
            "index": index,
            "parameters": parameters,
            "binary_metrics": result["binary_metrics"],
            "lag_metrics": result["lag_metrics"],
            "cohort": result["cohort"],
        }
        trials.append(trial)
        key = _selection_key(result)
        if best_key is None or key > best_key:
            best_key, best_cfg, best_trial = key, trial_cfg, trial
        (output / "train_search.json").write_text(json.dumps(trials, indent=2))
        print(
            f"{method} fold={fold} trial={index + 1}/{len(candidates)} train_F1={key[0]:.4f}",
            flush=True,
        )

    assert best_cfg is not None and best_trial is not None
    OmegaConf.save(best_cfg, output / "selected_config.yaml")
    # Validation inference starts only after the training search is complete.
    val_path = _predict(best_cfg, split="val", output=output / "selected", method=method)
    OmegaConf.save(best_cfg, output / "selected_config.yaml")
    val_predictions = pl.read_parquet(val_path)
    validations = {}
    for horizon in (60, 365):
        result = score(val_predictions, best_cfg, sample_ids=val_ids, horizon=horizon)
        validations[f"val_{horizon}d"] = result
    result_path = output / "search_results.json"
    result_path.write_text(
        json.dumps(
            {
                "method": method,
                "fold_id": fold,
                "data_root": str(cfg.data.data_root),
                "splits_path": str(
                    cfg.data.get("splits_path") or Path(cfg.data.data_root) / "splits.parquet"
                ),
                "objective": "train_binary_f1",
                "fit_t_after_days": config.t_after_days,
                "start_offset_years": config.start_offset_years,
                "train_sample_ids": list(train_ids),
                "val_sample_ids": list(val_ids),
                "excluded_train_sample_ids": sorted(
                    best_trial["cohort"]["excluded_fitting_sample_ids"]
                    + best_trial["cohort"]["excluded_context_sample_ids"]
                ),
                "excluded_val_sample_ids": sorted(
                    validations["val_60d"]["cohort"]["excluded_fitting_sample_ids"]
                    + validations["val_60d"]["cohort"]["excluded_context_sample_ids"]
                ),
                "fixed": OmegaConf.to_container(fixed),
                "selected": best_trial,
                "trials": trials,
                "validation_predictions": str(val_path),
                **validations,
            },
            indent=2,
        )
    )
    print(f"Completed {method} fold={fold}: {result_path}", flush=True)
    return result_path


@hydra.main(version_base="1.3", config_path="../configs", config_name="baseline/radd")
def main(cfg: DictConfig) -> None:
    """Run one baseline's complete train search and val evaluation for one fold."""
    tune_and_evaluate(cfg)


if __name__ == "__main__":
    main()
