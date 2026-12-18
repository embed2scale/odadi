import json
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import torch
from lightning import LightningModule
from omegaconf import OmegaConf
from scripts.operational_eval import (
    NegativeBinaryEvaluationConfig,
    OperationalEvaluationConfig,
    _load_official_timeline,
)
from scripts.optimize_binary_filter import _json_safe, fit_binary_filters

from src.data.components.sample import DenseTimeSeriesBatch, DisforBatch
from src.data.disfor_datamodule import DISFORDataModule
from src.models.components.disfor_model import DisforModel
from src.models.components.heads.losses import (
    DenseRecentEventClassificationLoss,
    DisforLoss,
    HardSwitchClassificationLoss,
)
from src.models.components.rnn_dense import RnnDenseModel
from src.models.components.types import DisforPrediction
from src.models.metrics import DisforMetrics
from src.utils.saved_prediction_eval import (
    LabelMappingConfig,
    evaluate_prediction_file,
    load_official_s2_frames,
)
from src.utils.wandb_utils import log_confusion_matrix_image


class DisforLitModule(LightningModule):
    """Lightning module for hierarchical DISFOR learning."""

    def __init__(
        self,
        network: DisforModel | RnnDenseModel,
        loss: DisforLoss,
        optimizer: Any | None = None,
        scheduler: Any | None = None,
        compile: bool = False,
        disturbance_classes: int = 7,
        no_disturbance_class_id: int | None = None,
        disturbance_class_name_map: Mapping[int | str, str] | None = None,
        forget_period: float | None = None,
        disturbance_negative_after_days: float | None = None,
        validation_predictions_dir: str | Path | None = None,
    ) -> None:
        """Initialize the DISFOR Lightning module.

        Args:
            network: Hierarchical prediction network.
            loss: Scalar training objective.
            optimizer: Optional Hydra-instantiated optimizer factory.
            scheduler: Optional Hydra-instantiated scheduler factory.
            compile: Whether to compile the model before training.
            disturbance_classes: Number of disturbance classes.
            no_disturbance_class_id: Disturbance class used for no event. When
                omitted, the value is read from ``loss.no_disturbance_class_id``.
            disturbance_class_name_map: Optional compact disturbance class ID to
                display name mapping for confusion matrix axes.
            forget_period: Maximum event age counted as recent. When omitted,
                the value is read from ``loss.forget_period``.
            disturbance_negative_after_days: Event age counted as negative for
                recent-event detection. Intermediate ages are ignored.
            validation_predictions_dir: Optional directory where per-epoch
                validation prediction parquet files are written.
        """
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=("network", "loss"))
        self.network = network
        self.loss = loss
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.compile_model = compile
        self.validation_predictions_dir = (
            None if validation_predictions_dir is None else Path(validation_predictions_dir)
        )
        self._validation_prediction_rows: list[dict[str, object]] = []
        self.disturbance_class_names = _class_names_from_mapping(
            num_classes=disturbance_classes,
            class_name_map=disturbance_class_name_map,
        )
        metric_no_disturbance_class_id = (
            int(loss.no_disturbance_class_id)
            if no_disturbance_class_id is None
            else no_disturbance_class_id
        )
        metric_forget_period = float(loss.forget_period) if forget_period is None else forget_period
        self.val_metrics = DisforMetrics(
            disturbance_classes=disturbance_classes,
            no_disturbance_class_id=metric_no_disturbance_class_id,
            forget_period=metric_forget_period,
            disturbance_negative_after_days=disturbance_negative_after_days,
        )
        self.test_metrics = DisforMetrics(
            disturbance_classes=disturbance_classes,
            no_disturbance_class_id=metric_no_disturbance_class_id,
            forget_period=metric_forget_period,
            disturbance_negative_after_days=disturbance_negative_after_days,
        )

    def forward(self, batch: DisforBatch | DenseTimeSeriesBatch) -> DisforPrediction:
        """Predict DISFOR targets for a complete batch."""
        assert isinstance(batch, DisforBatch | DenseTimeSeriesBatch), (
            f"DisforLitModule requires a DISFOR batch, got {type(batch).__name__}."
        )
        return self.network(batch if isinstance(batch, DenseTimeSeriesBatch) else batch.samples)

    def _step(
        self,
        batch: DisforBatch | DenseTimeSeriesBatch,
        stage: str,
        *,
        on_step: bool,
    ) -> tuple[DisforPrediction, dict[str, torch.Tensor]]:
        prediction = self(batch)
        if isinstance(batch, DenseTimeSeriesBatch):
            assert isinstance(
                self.loss, DenseRecentEventClassificationLoss | HardSwitchClassificationLoss
            ), "Dense batches require a loss supporting per-sequence averaging."
            loss_output = self.loss(prediction, batch.targets, batch.supervision_mask)
            # Empty evaluation sequences have no mean loss and must not dilute
            # the loss aggregated across batches over an epoch.
            loss_batch_size = (
                batch.batch_size
                if stage == "train"
                else int(batch.supervision_mask.any(dim=1).sum())
            )
        else:
            loss_output = self.loss(prediction, batch.targets)
            loss_batch_size = batch.batch_size
        assert "loss" in loss_output, "Loss output must include a 'loss' key for optimization."
        for name, value in loss_output.items():
            self.log(
                f"{stage}/{name}",
                value,
                on_step=on_step,
                on_epoch=True,
                prog_bar=name == "loss",
                batch_size=loss_batch_size,
                sync_dist=stage != "train",
            )
        return prediction, loss_output

    def training_step(
        self, batch: DisforBatch | DenseTimeSeriesBatch, batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Run one training step."""
        _, loss_output = self._step(batch, stage="train", on_step=True)
        return loss_output

    def validation_step(self, batch: DisforBatch | DenseTimeSeriesBatch, batch_idx: int) -> None:
        """Run one validation step."""
        prediction, _ = self._step(batch, stage="val", on_step=False)
        self.val_metrics.update(prediction, batch.targets)
        if self.validation_predictions_dir is not None and not self.trainer.sanity_checking:
            self._validation_prediction_rows.extend(
                _validation_prediction_rows(
                    batch=batch,
                    prediction=prediction,
                    class_names=self.disturbance_class_names,
                )
            )

    def test_step(self, batch: DisforBatch | DenseTimeSeriesBatch, batch_idx: int) -> None:
        """Run one test step."""
        prediction, _ = self._step(batch, stage="test", on_step=False)
        self.test_metrics.update(prediction, batch.targets)

    def on_validation_epoch_end(self) -> None:
        """Log validation metrics accumulated over the full epoch."""
        prediction_path = self._write_validation_predictions()
        if prediction_path is not None:
            self.log_dict(
                self._evaluate_validation_predictions(prediction_path),
                on_step=False,
                on_epoch=True,
                logger=True,
                rank_zero_only=True,
            )
        self._log_validation_confusion_matrices()
        self.log_dict(
            self.val_metrics.compute(prefix="val", sync_dist=True),
            on_step=False,
            on_epoch=True,
        )
        self.val_metrics.reset()

    def on_test_epoch_end(self) -> None:
        """Log test metrics accumulated over the full epoch."""
        self.log_dict(
            self.test_metrics.compute(prefix="test", sync_dist=True),
            on_step=False,
            on_epoch=True,
        )
        self.test_metrics.reset()

    def _log_validation_confusion_matrices(self) -> None:
        disturbance_confusion = _sync_sum(self.val_metrics.disturbance_confusion.confmat)
        binary_disturbance_confusion = _sync_sum(
            self.val_metrics.binary_disturbance_confusion.confmat
        )

        log_confusion_matrix_image(
            self.loggers,
            key="val/disturbance_confusion",
            confusion=disturbance_confusion,
            class_names=self.disturbance_class_names,
            title="Validation Disturbance Confusion",
            epoch=self.current_epoch,
        )
        log_confusion_matrix_image(
            self.loggers,
            key="val/binary_disturbance_confusion",
            confusion=binary_disturbance_confusion,
            class_names=["no disturbance", "disturbance"],
            title="Validation Binary Disturbance Confusion",
            epoch=self.current_epoch,
        )

    def predict_step(
        self,
        batch: DisforBatch | DenseTimeSeriesBatch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> DisforPrediction:
        """Return predictions for a prediction batch."""
        return self(batch)

    def configure_optimizers(self) -> Any:
        """Configure optimizer and optional scheduler."""
        if self.optimizer is None:
            return None

        optimizer = self.optimizer(params=self.parameters())
        if self.scheduler is None:
            return optimizer

        scheduler = self.scheduler(optimizer=optimizer)
        return {
            "optimizer": optimizer,
            "lr_scheduler": scheduler,
        }

    def setup(self, stage: str) -> None:
        """Optionally compile the model before fitting."""
        if stage == "fit" and self.compile_model:
            self.network = torch.compile(self.network)

    def _write_validation_predictions(self) -> Path | None:
        if self.validation_predictions_dir is None:
            return None
        if self.trainer.sanity_checking:
            self._validation_prediction_rows.clear()
            return None

        schema = _validation_prediction_schema(self.disturbance_class_names)
        self.validation_predictions_dir.mkdir(parents=True, exist_ok=True)
        shard_path = (
            self.validation_predictions_dir
            / f".epoch_{self.current_epoch:03d}_rank_{self.trainer.global_rank:05d}.parquet"
        )
        pl.DataFrame(self._validation_prediction_rows, schema=schema).write_parquet(shard_path)
        self._validation_prediction_rows.clear()
        shard_paths = _gather_object_list([str(shard_path)])
        if not self.trainer.is_global_zero:
            return None

        output_path = self.validation_predictions_dir / f"epoch_{self.current_epoch:03d}.parquet"
        frames = [pl.read_parquet(path) for path in shard_paths]
        if frames:
            pl.concat(frames, how="vertical").write_parquet(output_path)
        else:
            pl.DataFrame(schema=schema).write_parquet(output_path)

        for path in shard_paths:
            Path(path).unlink(missing_ok=True)
        return output_path

    def _evaluate_validation_predictions(self, prediction_path: Path) -> dict[str, int | float]:
        """Evaluate one validation epoch and persist its scalar metrics."""
        datamodule = self.trainer.datamodule
        if not isinstance(datamodule, DISFORDataModule):
            raise RuntimeError(
                "Saved validation prediction evaluation requires a DISFOR datamodule, "
                f"got {type(datamodule).__name__}."
            )
        if datamodule.labels is None:
            raise RuntimeError("DISFOR labels must be loaded before validation evaluation.")
        if datamodule.disturbance_label_id_map is None:
            raise RuntimeError(
                "The disturbance label mapping must be configured before validation evaluation."
            )
        if datamodule.no_disturbance_class_id is None:
            raise RuntimeError(
                "The no-disturbance class ID must be configured before validation evaluation."
            )

        label_mapping = LabelMappingConfig(
            disturbance_label_id_map=datamodule.disturbance_label_id_map,
            revegetalisation_label_id_map=datamodule.revegetalisation_label_id_map,
            no_disturbance_class_id=datamodule.no_disturbance_class_id,
            disturbance_class_name_map=datamodule.disturbance_class_name_map,
            ignored_label_codes=datamodule.ignored_label_codes,
            filtered_label_codes=datamodule.filtered_label_codes,
        )
        evaluation = evaluate_prediction_file(
            prediction_path,
            labels=datamodule.labels,
            s2_frames=_evaluation_s2_frames(datamodule),
            label_mapping=label_mapping,
            horizons_days=(60, 365),
        )
        evaluation_row = evaluation.to_row(path=prediction_path)
        evaluation_path = prediction_path.with_name(f"{prediction_path.stem}_evaluation.json")
        evaluation_path.write_text(
            json.dumps(evaluation_row, indent=2),
            encoding="utf-8",
        )
        logged_metrics = {
            "detection_rate_1y",
            "average_detection_delay_days_1y",
            "binary_recall",
            "binary_accuracy",
            "first_alert_agent_accuracy",
            "max_window_agent_accuracy",
            "first_alert_agent_f1_macro",
            "max_window_agent_f1_macro",
            "window_agent_accuracy",
            "window_agent_precision_macro",
            "window_agent_recall_macro",
            "window_agent_f1_macro",
            "TV",
            "TV_bin",
            "PR_AUC",
            "forgiving_PR_AUC",
        }
        metrics = {
            f"prediction_eval/{name}": value
            for name, value in evaluation_row.items()
            if name.removesuffix("_60d").removesuffix("_365d") in logged_metrics
            and isinstance(value, int | float)
            and not isinstance(value, bool)
        }
        metrics.update(self._evaluate_operational_filters(prediction_path, label_mapping))
        return metrics

    def _evaluate_operational_filters(
        self, prediction_path: Path, label_mapping: LabelMappingConfig
    ) -> dict[str, float]:
        """Fit binary and classwise filters on this epoch's validation predictions."""
        datamodule = self.trainer.datamodule
        assert datamodule.labels is not None, "Operational evaluation requires official labels."
        if isinstance(datamodule, DISFORDataModule):
            timeline = _load_official_timeline(datamodule.data_root)
        else:
            timeline = _evaluation_s2_frames(datamodule).with_columns(pl.lit("s2").alias("sensor"))
        predictions = pl.read_parquet(prediction_path)
        sample_ids = tuple(sorted(predictions["sample_id"].unique().to_list()))
        search = OmegaConf.load(
            Path(__file__).resolve().parents[2] / "configs/optimize_binary_filter.yaml"
        )
        class_columns = dict(
            zip(
                self.disturbance_class_names,
                _probability_columns(self.disturbance_class_names),
                strict=True,
            )
        )
        config = OperationalEvaluationConfig(
            prediction_mode="probability",
            class_columns=class_columns,
            classless_column=None,
            filter_enabled=True,
            filter_type="binary",
            alpha=float(search.alphas[0]),
            accumulator_threshold=float(search.accumulator_thresholds[0]),
            direct_probability_threshold=None,
            rest_period_days=int(search.rest_period_days),
            start_offset_years=int(search.start_offset_years),
            t_after_days=int(search.t_after_days),
            negative_binary=NegativeBinaryEvaluationConfig(
                alpha=float(search.alphas[0]),
                accumulator_threshold=float(search.accumulator_thresholds[0]),
                rest_period_days=int(search.rest_period_days),
                filter_type="binary",
            ),
        )
        fitted, _ = fit_binary_filters(
            predictions,
            labels=datamodule.labels,
            timeline=timeline,
            label_mapping=label_mapping,
            config=config,
            evaluation_sample_ids=sample_ids,
            alphas=list(map(float, search.alphas)),
            thresholds=list(map(float, search.accumulator_thresholds)),
        )
        output_path = prediction_path.with_name(f"{prediction_path.stem}_operational_filters.json")
        output_path.write_text(
            json.dumps(_json_safe({"prediction_path": str(prediction_path), **fitted}), indent=2),
            encoding="utf-8",
        )
        best_binary = fitted["best_binary"]
        final_result = fitted["final_class_evaluation"]
        groups = {
            "binary": {
                **best_binary["binary_metrics"],
                "mean_lag_days": best_binary["lag_metrics"]["mean_days"],
                "median_lag_days": best_binary["lag_metrics"]["median_days"],
                "alpha": best_binary["alpha"],
                "accumulator_threshold": best_binary["accumulator_threshold"],
            },
            "classwise_macro": final_result["macro_metrics"],
            "classwise_binary": {
                **final_result["binary_metrics"],
                "mean_lag_days": final_result["lag_metrics"]["mean_days"],
                "median_lag_days": final_result["lag_metrics"]["median_days"],
            },
            **{
                f"classwise/{_sanitize_column_name(name)}": result
                for name, result in fitted["best_per_class"].items()
            },
        }
        logged_metrics = {
            "precision",
            "recall",
            "f1",
            "mean_lag_days",
            "median_lag_days",
            "alpha",
            "accumulator_threshold",
        }
        return {
            f"operational_eval/{group}/{name}": float(value)
            for group, values in groups.items()
            for name, value in values.items()
            if name in logged_metrics and value is not None
        }


def _evaluation_s2_frames(
    datamodule: DISFORDataModule,
) -> pl.DataFrame:
    """Load the canonical S2 timeline needed for interval-censored evaluation."""
    if datamodule.frames is not None:
        s2_frames = datamodule.frames.filter(pl.col("sensor") == "s2")
        if not s2_frames.is_empty():
            return s2_frames.select("sample_id", "date").unique().sort(["sample_id", "date"])
    return load_official_s2_frames(datamodule.data_root)


def _sync_sum(tensor: torch.Tensor) -> torch.Tensor:
    output = tensor.clone()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(output, op=torch.distributed.ReduceOp.SUM)
    return output


def _gather_object_list(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    local_rows = list(rows)
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return local_rows

    gathered: list[list[dict[str, object]] | None] = [
        None for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather_object(gathered, local_rows)
    return [row for rank_rows in gathered if rank_rows is not None for row in rank_rows]


def _validation_prediction_rows(
    *,
    batch: DisforBatch | DenseTimeSeriesBatch,
    prediction: DisforPrediction,
    class_names: Sequence[str],
) -> list[dict[str, object]]:
    """Build serializable validation prediction rows for one batch."""
    probabilities = prediction.disturbance_logits.detach().softmax(dim=1).cpu()
    if isinstance(batch, DenseTimeSeriesBatch):
        sequences, times = batch.supervision_mask.detach().cpu().nonzero(as_tuple=True)
        sample_ids = batch.sample_ids.detach().cpu()[sequences].tolist()
        target_dates = batch.dates.detach().cpu()[sequences, times].tolist()
        sensor_names = list(batch.sensors)
        sensors = [
            sensor_names[index]
            for index in batch.sensor_ids.detach().cpu()[sequences, times].tolist()
        ]
    else:
        sample_ids = batch.samples.sample_ids.detach().cpu().tolist()
        target_dates = batch.samples.target_dates.detach().cpu().tolist()
        sensors = batch.samples.target_sensors
    target_ids = batch.targets.disturbance_ids.detach().cpu().tolist()
    target_times = batch.targets.time_since_last_event.detach().cpu().tolist()
    probability_columns = _probability_columns(class_names)

    rows: list[dict[str, object]] = []
    for index, sample_id in enumerate(sample_ids):
        target_id = int(target_ids[index])
        row: dict[str, object] = {
            "sample_id": int(sample_id),
            "date": date.fromordinal(int(target_dates[index])),
            "sensor": sensors[index],
            "target_id": target_id,
            "target": class_names[target_id]
            if 0 <= target_id < len(class_names)
            else str(target_id),
            "target_time": float(target_times[index]),
        }
        row.update(
            {
                column_name: float(probability)
                for column_name, probability in zip(
                    probability_columns, probabilities[index].tolist(), strict=True
                )
            }
        )
        rows.append(row)
    return rows


def _validation_prediction_schema(class_names: Sequence[str]) -> dict[str, pl.DataType]:
    schema: dict[str, pl.DataType] = {
        "sample_id": pl.Int64,
        "date": pl.Date,
        "sensor": pl.String,
        "target_id": pl.Int64,
        "target": pl.String,
        "target_time": pl.Float64,
    }
    schema.update({column_name: pl.Float64 for column_name in _probability_columns(class_names)})
    return schema


def _probability_columns(class_names: Sequence[str]) -> list[str]:
    columns = [f"proba_{_sanitize_column_name(class_name)}" for class_name in class_names]
    duplicate_columns = sorted({column for column in columns if columns.count(column) > 1})
    if duplicate_columns:
        duplicates = ", ".join(duplicate_columns)
        raise ValueError(
            "Sanitized disturbance class names must produce unique probability columns, "
            f"but found duplicate columns: {duplicates}."
        )
    return columns


def _sanitize_column_name(value: str) -> str:
    sanitized = re.sub(r"[^0-9a-zA-Z]+", "_", value.strip().lower()).strip("_")
    return sanitized or "class"


def _class_names_from_mapping(
    *,
    num_classes: int,
    class_name_map: Mapping[int | str, str] | None,
) -> list[str]:
    class_names = [str(label) for label in range(num_classes)]
    if class_name_map is None:
        return class_names

    for raw_label, name in class_name_map.items():
        label = int(raw_label)
        if not 0 <= label < num_classes:
            raise ValueError(
                f"disturbance_class_name_map contains class {label}, "
                f"but disturbance_classes={num_classes}."
            )
        class_names[label] = str(name)
    return class_names
