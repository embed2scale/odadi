from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from src.data.disfor_datamodule import DISFORDataModule
from src.utils import RankedLogger
from src.utils.saved_prediction_eval import (
    LabelMappingConfig,
    evaluation_rows_for_files,
    load_official_s2_frames,
    load_split_sample_ids,
)

log = RankedLogger(__name__, rank_zero_only=True)

EVALUATION_FILENAME = "evaluation.json"


def evaluate_baseline_predictions(
    paths: tuple[Path, ...],
    *,
    splits: tuple[str, ...],
    datamodule: DISFORDataModule,
    output_dir: Path,
) -> dict[str, Any]:
    """Evaluate baseline predictions and persist a consolidated summary.

    Args:
        paths: Prediction parquet files produced by one baseline run.
        splits: Dataset split corresponding to each prediction file.
        datamodule: Configured DISFOR datamodule containing official labels and
            the label mapping used to build the predictions.
        output_dir: Baseline output directory receiving the evaluation summary.

    Returns:
        Flat evaluation metrics keyed by prediction path and metric name.
    """
    if not paths:
        raise ValueError("At least one baseline prediction file is required for evaluation.")
    if len(paths) != len(splits):
        raise ValueError("Each baseline prediction file must have a corresponding split.")
    if datamodule.labels is None:
        raise RuntimeError("DISFOR labels must be loaded before evaluating predictions.")
    if datamodule.disturbance_label_id_map is None:
        raise RuntimeError("The disturbance label mapping must be configured before evaluation.")

    label_mapping = LabelMappingConfig(
        disturbance_label_id_map=datamodule.disturbance_label_id_map,
        revegetalisation_label_id_map=datamodule.revegetalisation_label_id_map,
        no_disturbance_class_id=datamodule.no_disturbance_class_id,
        disturbance_class_name_map=datamodule.disturbance_class_name_map,
        ignored_label_codes=datamodule.ignored_label_codes,
        filtered_label_codes=datamodule.filtered_label_codes,
    )
    s2_frames = load_official_s2_frames(datamodule.data_root)
    rows = []
    for path, split in zip(paths, splits, strict=True):
        rows.extend(
            evaluation_rows_for_files(
                (path,),
                labels=datamodule.labels,
                s2_frames=s2_frames,
                label_mapping=label_mapping,
                evaluation_sample_ids=load_split_sample_ids(
                    datamodule.data_root,
                    split=split,
                    fold_id=datamodule.fold_id,
                ),
            ).to_dicts()
        )
    summary = pl.DataFrame(rows)
    output_path = output_dir / EVALUATION_FILENAME
    output_path.write_text(
        json.dumps(summary.to_dicts(), indent=2),
        encoding="utf-8",
    )
    log.info(f"Wrote evaluation for {len(paths)} prediction files to {output_path}")
    return _flatten_evaluation_metrics(summary, output_dir=output_dir)


def _flatten_evaluation_metrics(
    summary: pl.DataFrame,
    *,
    output_dir: Path,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for row in summary.iter_rows(named=True):
        path = Path(str(row["path"]))
        try:
            prediction_name = path.relative_to(output_dir).with_suffix("").as_posix()
        except ValueError:
            prediction_name = path.with_suffix("").as_posix()
        for name, value in row.items():
            if name not in {"path", "prediction_kind"}:
                metrics[f"evaluation/{prediction_name}/{name}"] = value
    return metrics
