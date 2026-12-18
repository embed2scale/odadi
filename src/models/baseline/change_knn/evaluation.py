"""Fit filters at 60 days and report in-sample operational scores at 60/365 days."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import polars as pl
import rootutils
from omegaconf import DictConfig, OmegaConf

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.operational_eval import (
    NegativeBinaryEvaluationConfig,
    OperationalEvaluationConfig,
    _load_official_timeline,
    evaluate_operational_predictions,
)
from scripts.optimize_binary_filter import _json_safe, fit_binary_filters

from src.data.disfor_datamodule import DISFORDataModule
from src.utils import register_resolvers
from src.utils.saved_prediction_eval import (
    LabelMappingConfig,
    load_official_labels,
    load_split_sample_ids,
)

register_resolvers()


def fit_and_evaluate_operational(
    path: Path,
    *,
    datamodule: DISFORDataModule,
    split: str,
    config_path: Path,
    search_config_path: Path,
    output_dir: Path,
) -> dict[str, float | int]:
    """Fit classwise/pooled filters on this split at 60 days; report at 60/365 days.

    Both reported horizons reuse identical fitted parameters. Scores are in-sample
    because filter selection and reporting use the same prediction cohort.
    """
    assert split == "val", "This protocol fits and reports on validation only."
    protocol, label_mapping, timeline, sample_ids = _evaluation_inputs(
        datamodule,
        split=split,
        config_path=config_path,
    )
    search = OmegaConf.load(search_config_path)
    assert int(search.t_after_days) == 60, "Fit filters using the 60-day operational objective."
    window = protocol.evaluation_window
    alpha, threshold = float(search.alphas[0]), float(search.accumulator_thresholds[0])
    config = OperationalEvaluationConfig(
        prediction_mode="probability",
        class_columns=dict(protocol.trained_models.class_columns),
        classless_column=None,
        filter_enabled=True,
        filter_type="binary",
        alpha=alpha,
        accumulator_threshold=threshold,
        direct_probability_threshold=None,
        rest_period_days=int(search.rest_period_days),
        t_before_days=int(window.t_before_days),
        t_after_days=60,
        start_offset_years=int(window.start_offset_years),
        require_full_post_event_window=bool(window.require_full_post_event_window),
        negative_binary=NegativeBinaryEvaluationConfig(
            alpha=alpha,
            accumulator_threshold=threshold,
            rest_period_days=int(search.rest_period_days),
            filter_type="binary",
        ),
    )
    predictions = pl.read_parquet(path)
    assert set(predictions["sample_id"]).issubset(sample_ids), (
        "Predictions include sites outside the selected split."
    )
    fitted, fitted_config = fit_binary_filters(
        predictions,
        labels=datamodule.labels,
        timeline=timeline,
        label_mapping=label_mapping,
        config=config,
        evaluation_sample_ids=sample_ids,
        alphas=list(map(float, search.alphas)),
        thresholds=list(map(float, search.accumulator_thresholds)),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    filter_path = output_dir / f"{path.stem}_optimized_binary_filter.json"
    filter_path.write_text(
        json.dumps(
            _json_safe(
                {
                    "prediction_path": str(path),
                    "fitting_split": split,
                    "fold_id": datamodule.fold_id,
                    "sample_count": len(sample_ids),
                    "in_sample": True,
                    "fitted_config": asdict(fitted_config),
                    **fitted,
                }
            ),
            indent=2,
        )
        + "\n"
    )
    metrics: dict[str, float | int] = {}
    for horizon in (60, 365):
        result = evaluate_operational_predictions(
            predictions,
            labels=datamodule.labels,
            timeline=timeline,
            label_mapping=label_mapping,
            config=replace(fitted_config, t_after_days=horizon),
            evaluation_sample_ids=sample_ids,
        )
        result.update(
            {
                "path": str(path),
                "sample_count": len(sample_ids),
                "filter_path": str(filter_path),
                "fitting_split": split,
                "fitting_horizon_days": 60,
                "fold_id": datamodule.fold_id,
                "in_sample": True,
            }
        )
        output = output_dir / f"{path.stem}_operational_{horizon}d.json"
        output.write_text(json.dumps(_json_safe(result), indent=2) + "\n")
        metrics.update(
            {
                f"{horizon}d/{key}": value
                for key, value in _scalar_metrics(result, sample_count=len(sample_ids)).items()
            }
        )
    return metrics


def _evaluation_inputs(
    datamodule: DISFORDataModule,
    *,
    split: str,
    config_path: Path,
) -> tuple[DictConfig, LabelMappingConfig, pl.DataFrame, tuple[int, ...]]:
    protocol = OmegaConf.load(config_path)
    assert isinstance(protocol, DictConfig)
    assert datamodule.labels is not None, "Operational scoring requires official labels."
    assert datamodule.disturbance_label_id_map is not None
    label_mapping = LabelMappingConfig(
        disturbance_label_id_map=datamodule.disturbance_label_id_map,
        revegetalisation_label_id_map=datamodule.revegetalisation_label_id_map,
        no_disturbance_class_id=datamodule.no_disturbance_class_id,
        disturbance_class_name_map=datamodule.disturbance_class_name_map,
        ignored_label_codes=datamodule.ignored_label_codes,
        filtered_label_codes=datamodule.filtered_label_codes,
    )
    return (
        protocol,
        label_mapping,
        _load_official_timeline(datamodule.data_root),
        load_split_sample_ids(
            datamodule.data_root,
            split=split,
            fold_id=datamodule.fold_id,
            splits_path=datamodule.splits_path,
        ),
    )


def evaluate_argmax_operational(
    path: Path,
    *,
    datamodule: DISFORDataModule,
    split: str,
    config_path: Path,
    output_dir: Path,
    accumulator_threshold: int = 3,
) -> dict[str, float | int]:
    """Score class argmax and p(no disturbance) < 0.5 with fixed accumulators.

    Class streams use one-hot multiclass winners. The independent binary stream
    sums disturbance probabilities before thresholding. Both streams increment
    +1 on positives and -1 otherwise, floor at zero, and alert at the threshold.
    """
    assert accumulator_threshold > 0, "The accumulator threshold must be positive."
    protocol, label_mapping, timeline, sample_ids = _evaluation_inputs(
        datamodule,
        split=split,
        config_path=config_path,
    )
    window = protocol.evaluation_window
    columns = dict(protocol.trained_models.class_columns)
    predictions = pl.read_parquet(path)
    assert set(predictions["sample_id"]).issubset(sample_ids)
    scores = predictions.select(list(columns.values())).to_numpy()
    assert np.isfinite(scores).all(), "Class probabilities must be finite."
    # Column order follows the configured class IDs; argmax ties select the first.
    winners = scores.argmax(axis=1)
    hard_classes = predictions.with_columns(
        [
            pl.Series(column, (winners == index).astype(np.float64))
            for index, column in enumerate(columns.values())
        ]
    )
    no_disturbance = label_mapping.disturbance_class_name_map[label_mapping.no_disturbance_class_id]
    hard_binary = predictions.select("sample_id", "date", "sensor").with_columns(
        (predictions[columns[no_disturbance]] < 0.5).cast(pl.Int8).alias("__binary_argmax")
    )
    config = OperationalEvaluationConfig(
        prediction_mode="hard",
        class_columns=columns,
        classless_column=None,
        filter_enabled=True,
        filter_type="binary",
        alpha=None,
        accumulator_threshold=float(accumulator_threshold),
        direct_probability_threshold=None,
        rest_period_days=int(protocol.trained_models.rest_period_days),
        t_before_days=int(window.t_before_days),
        t_after_days=60,
        start_offset_years=int(window.start_offset_years),
        require_full_post_event_window=bool(window.require_full_post_event_window),
        # Preserve the complete cohort and monitoring origin used by the kNN runs.
        assert_no_events_during_fitting=False,
        exclude_initial_disturbance_samples=False,
        monitoring_start_sensor=None,
    )
    binary_config = replace(config, class_columns=None, classless_column="__binary_argmax")
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{path.stem}_argmax_acc{accumulator_threshold}"
    filter_path = output_dir / f"{stem}_filter.json"
    filter_path.write_text(
        json.dumps(
            {
                "classwise_config": asdict(config),
                "binary_config": asdict(binary_config),
                "binary_rule": "p(No Disturbance) < 0.5",
                "filter_fitted": False,
            },
            indent=2,
        )
        + "\n"
    )

    def evaluate(
        frame: pl.DataFrame,
        settings: OperationalEvaluationConfig,
        *,
        horizon: int,
    ) -> dict[str, Any]:
        return evaluate_operational_predictions(
            frame,
            labels=datamodule.labels,
            timeline=timeline,
            label_mapping=label_mapping,
            config=replace(settings, t_after_days=horizon),
            evaluation_sample_ids=sample_ids,
        )

    metrics: dict[str, float | int] = {}
    for horizon in (60, 365):
        result = evaluate(hard_classes, config, horizon=horizon)
        binary = evaluate(hard_binary, binary_config, horizon=horizon)
        result["negative_binary"] = {
            key: binary[key] for key in ("parameters", "binary_metrics", "lag_metrics", "alerts")
        }
        result.update(
            {
                "path": str(path),
                "sample_count": len(sample_ids),
                "filter_path": str(filter_path),
                "fold_id": datamodule.fold_id,
                "filter_fitted": False,
                "binary_rule": "p(No Disturbance) < 0.5",
            }
        )
        (output_dir / f"{stem}_operational_{horizon}d.json").write_text(
            json.dumps(_json_safe(result), indent=2) + "\n"
        )
        metrics.update(
            {
                f"{horizon}d/{key}": value
                for key, value in _scalar_metrics(result, sample_count=len(sample_ids)).items()
            }
        )
    return metrics


def _scalar_metrics(result: dict[str, Any], *, sample_count: int) -> dict[str, float | int]:
    groups = {
        "classwise_binary": result["binary_metrics"],
        "classwise_macro": result["macro_metrics"],
        "classwise_lag": result["lag_metrics"],
        "pooled_binary": result["negative_binary"]["binary_metrics"],
        "pooled_binary_lag": result["negative_binary"]["lag_metrics"],
        "counts": {**result["counts"], "samples": sample_count},
        **{f"class/{name}": values for name, values in result["class_metrics"].items()},
    }
    return {
        f"{group}/{key}": value
        for group, values in groups.items()
        for key, value in values.items()
        if isinstance(value, int | float)
    }


@hydra.main(
    version_base="1.3", config_path="../../../../configs", config_name="baseline/change_knn_filters"
)
def main(cfg: DictConfig) -> None:
    """Fit and rescore saved fold-validation predictions without rerunning k-NN."""
    datamodule: DISFORDataModule = hydra.utils.instantiate(cfg.data)
    datamodule.labels = load_official_labels(datamodule.data_root)
    output_dir = Path(cfg.filter_output_dir)
    path = Path(cfg.prediction_path).resolve(strict=True)
    if cfg.argmax_accumulator is None:
        metrics = fit_and_evaluate_operational(
            path,
            datamodule=datamodule,
            split="val",
            config_path=Path(cfg.change_knn.operational_config),
            search_config_path=Path(cfg.change_knn.filter_search_config),
            output_dir=output_dir,
        )
    else:
        thresholds = (
            list(cfg.argmax_accumulator)
            if OmegaConf.is_list(cfg.argmax_accumulator)
            else [cfg.argmax_accumulator]
        )
        assert thresholds and all(isinstance(value, int) and value > 0 for value in thresholds), (
            "Accumulator thresholds must be positive integers."
        )
        assert len(thresholds) == len(set(thresholds)), "Accumulator thresholds must be unique."
        metrics = {}
        for threshold in thresholds:
            scores = evaluate_argmax_operational(
                path,
                datamodule=datamodule,
                split="val",
                config_path=Path(cfg.change_knn.operational_config),
                output_dir=output_dir,
                accumulator_threshold=threshold,
            )
            metrics.update(
                {
                    f"acc{threshold}/{key}" if len(thresholds) > 1 else key: value
                    for key, value in scores.items()
                }
            )
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
