"""Final-checkpoint operational evaluation on full train and validation timelines."""

import json
from pathlib import Path
from typing import Any

from lightning import LightningDataModule, LightningModule, Trainer
from omegaconf import DictConfig, OmegaConf
from scripts.optimize_binary_filter import optimize

from src.data.disfor_datamodule import DISFORDataModule
from src.models.disfor_module import DisforLitModule
from src.utils.pylogger import RankedLogger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
log = RankedLogger(__name__, rank_zero_only=True)


def evaluate_operational_checkpoint(
    trainer: Trainer,
    model: LightningModule,
    datamodule: LightningDataModule,
    cfg: DictConfig,
    *,
    ckpt_path: str | None,
    binary_filter_path: str | Path | None = None,
) -> None:
    """Predict train/validation timelines and score a train-fitted operational filter.

    Args:
        trainer: Trainer used for prediction.
        model: DISFOR model, with weights loaded unless ``ckpt_path`` is given.
        datamodule: DISFOR datamodule for the evaluated fold.
        cfg: Run configuration; results go under ``cfg.paths.output_dir``.
        ckpt_path: Lightning checkpoint to restore before each prediction pass.
        binary_filter_path: Saved filter thresholds. When given, skip train
            prediction and filter fitting, and score with these thresholds.
    """
    if not isinstance(model, DisforLitModule) or not isinstance(datamodule, DISFORDataModule):
        raise TypeError("Binary filter optimization requires a DISFOR model and datamodule.")
    if datamodule.frames is None:
        datamodule.prepare_data()
        trainer.strategy.barrier()
    datamodule.setup("fit")
    output_dir = Path(cfg.paths.output_dir) / "binary_filter"
    original_val = datamodule.data_val
    original_predictions_dir = model.validation_predictions_dir
    predictions: dict[str, str] = {}
    try:
        evaluation_splits = [("val", original_val)]
        if binary_filter_path is None:
            train_evaluation = (
                datamodule._make_dataset("train")
                if datamodule.dataset_kind == "dense_timeseries"
                else datamodule.data_train
            )
            evaluation_splits.insert(0, ("train", train_evaluation))
        if (
            datamodule.test_split == "test"
            and datamodule.data_test is not None
            and len(datamodule.data_test)
        ):
            evaluation_splits.append(("test", datamodule.data_test))
        for split, dataset in evaluation_splits:
            assert dataset is not None, f"{split} dataset must be initialized."
            datamodule.data_val = dataset
            split_dir = output_dir / split
            model.validation_predictions_dir = split_dir
            trainer.validate(
                model=model,
                datamodule=datamodule,
                ckpt_path=ckpt_path,
                weights_only=cfg.get("checkpoint_weights_only", False),
            )
            prediction_path = split_dir / f"epoch_{model.current_epoch:03d}.parquet"
            assert prediction_path.is_file(), f"Missing {split} predictions: {prediction_path}."
            predictions[split] = str(prediction_path)
    finally:
        datamodule.data_val = original_val
        model.validation_predictions_dir = original_predictions_dir

    if trainer.is_global_zero:
        optimization_cfg = OmegaConf.load(PROJECT_ROOT / "configs/optimize_binary_filter.yaml")
        if binary_filter_path is None:
            optimization_cfg.prediction_path = predictions["train"]
        else:
            optimization_cfg.binary_filter_path = str(binary_filter_path)
        optimization_cfg.output_path = str(output_dir / "optimized_binary_filter.json")

        optimization_cfg.data_root = str(datamodule.data_root)
        optimization_cfg.splits_path = str(datamodule.splits_path)
        optimization_cfg.fold_id = datamodule.fold_id
        optimization_cfg.split = "train"
        optimization_cfg.t_after_days = 60
        optimization_cfg.evaluation_predictions = {
            split: path for split, path in predictions.items() if split != "train"
        }
        optimize(optimization_cfg)
        output_path = Path(optimization_cfg.output_path)
        if output_path.is_file():
            result = json.loads(output_path.read_text())
            log.info(validation_summary(result, binary_filter_path))
            log.info(f"Full results: {output_path}")
    trainer.strategy.barrier()


def validation_summary(result: dict[str, Any], binary_filter_path: str | Path | None) -> str:
    """Describe the validation score of the selected alert filter, the result of a run.

    The validation tables Lightning prints during the prediction passes use filters
    fitted on the predicted split itself and only monitor training.

    Detection F1 is the score of the separate detection stream (alerts on
    1 - p(no disturbance)) when the evaluation has one, as in the paper's results
    table; otherwise it is computed from the class alerts.
    """
    source = (
        "fitted on the training split"
        if binary_filter_path is None
        else f"loaded from {Path(binary_filter_path).name}"
    )
    lines = [f"Validation score with alert thresholds {source}:"]
    for key, horizon in (("val_evaluation", result["t_after_days"]), ("val_evaluation_1y", 365)):
        if key not in result:
            continue
        evaluation = result[key]
        binary = evaluation["binary_metrics"]
        macro = evaluation["macro_metrics"]
        counts = [binary.get(name) for name in ("tp", "fp", "fn")]
        if counts == [0, 0, 0]:
            lines.append(f"  {horizon:>3} d: nothing to score (no disturbance and no alert)")
            continue
        negative = evaluation.get("negative_binary")
        detection = negative["binary_metrics"] if negative else binary
        lines.append(
            f"  {horizon:>3} d: detection F1 {detection['f1']:.3f} "
            f"(precision {detection['precision']:.3f}, recall {detection['recall']:.3f}), "
            f"macro class F1 {macro['f1']:.3f}, "
            f"events scored: {evaluation['counts']['included_events']}"
        )
    return "\n".join(lines)
