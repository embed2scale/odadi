import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import torch
from lightning import Trainer
from torch import nn
from torch.utils.data import DataLoader

from src.data.components.sample import DisforBatch, SampleBatch
from src.data.components.target import TargetBatch
from src.data.disfor_datamodule import DISFORDataModule
from src.models.components.heads.losses import RecentEventClassificationLoss
from src.models.components.types import DisforPrediction
from src.models.disfor_module import (
    DisforLitModule,
    _validation_prediction_rows,
)


def test_validation_prediction_rows_include_metadata_and_named_probabilities(tmp_path) -> None:
    batch = DisforBatch(
        samples=SampleBatch(
            sample_ids=torch.tensor([42]),
            target_dates=torch.tensor([date(2021, 3, 4).toordinal()]),
            target_sensors=["s2"],
            target_orbits=[None],
            target_directions=[None],
            sensors={},
        ),
        targets=TargetBatch(
            disturbance_ids=torch.tensor([1]),
            time_since_last_event=torch.tensor([12.5]),
            last_event_starts=torch.tensor([-15.0]),
            last_event_ends=torch.tensor([-12.5]),
            revegetalisation_states=torch.tensor([0]),
            is_period=torch.tensor([False]),
        ),
    )
    prediction = DisforPrediction(
        disturbance_logits=torch.tensor([[0.1, 0.2, 0.3]]),
    )

    rows = _validation_prediction_rows(
        batch=batch,
        prediction=prediction,
        class_names=["Clear Cut", "No Disturbance", "Class/Other"],
    )

    expected_rows = [
        {
            "sample_id": 42,
            "date": date(2021, 3, 4),
            "sensor": "s2",
            "target_id": 1,
            "target": "No Disturbance",
            "target_time": 12.5,
            "proba_clear_cut": 0.3006095886230469,
            "proba_no_disturbance": 0.3322249948978424,
            "proba_class_other": 0.36716538667678833,
        }
    ]
    assert rows == expected_rows

    module = DisforLitModule(
        network=nn.Identity(),
        loss=RecentEventClassificationLoss(no_disturbance_class_id=1),
        disturbance_classes=3,
        disturbance_class_name_map={
            0: "Clear Cut",
            1: "No Disturbance",
            2: "Class/Other",
        },
        validation_predictions_dir=tmp_path,
    )
    module._trainer = SimpleNamespace(  # type: ignore[assignment]
        sanity_checking=False,
        global_rank=0,
        is_global_zero=True,
        current_epoch=0,
    )
    module._validation_prediction_rows = rows

    written_path = module._write_validation_predictions()

    output_path = tmp_path / "epoch_000.parquet"
    assert written_path == output_path
    assert output_path.exists()
    assert list(tmp_path.glob(".epoch_000_rank_*.parquet")) == []
    assert module._validation_prediction_rows == []
    assert pl.read_parquet(output_path).to_dicts() == expected_rows


def test_evaluate_validation_predictions_persists_and_returns_logger_metrics(
    tmp_path: Path,
) -> None:
    prediction_path = tmp_path / "epoch_000.parquet"
    pl.DataFrame(
        {
            "sample_id": [1],
            "date": [date(2022, 1, 10)],
            "proba_no_disturbance": [0.1],
            "proba_disturbance": [0.9],
        }
    ).write_parquet(prediction_path)
    datamodule = DISFORDataModule(
        data_root=tmp_path,
        sensors=["s1"],
        disturbance_label_id_map={10: 1},
        disturbance_class_name_map={0: "No Disturbance", 1: "Disturbance"},
        no_disturbance_class_id=0,
    )
    datamodule.labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [10],
            "start": [date(2022, 1, 1)],
            "end_evidence": [date(2022, 1, 2)],
            "end_validity": [date(2022, 1, 2)],
            "is_event": [True],
        }
    )
    pl.DataFrame(
        {
            "sample_id": [1],
            "sensor": ["s2"],
            "date": [date(2020, 12, 31)],
        }
    ).write_parquet(tmp_path / "zarr_frames.parquet")
    # S1-only training must still score against the official S2 observation timeline.
    datamodule.frames = pl.DataFrame(
        {"sample_id": [1], "sensor": ["s1"], "date": [date(2020, 12, 31)]}
    )
    module = DisforLitModule(
        network=nn.Identity(),
        loss=RecentEventClassificationLoss(no_disturbance_class_id=0),
        disturbance_classes=2,
        disturbance_class_name_map={0: "No Disturbance", 1: "Disturbance"},
        validation_predictions_dir=tmp_path,
    )
    module._trainer = SimpleNamespace(datamodule=datamodule)  # type: ignore[assignment]

    metrics = module._evaluate_validation_predictions(prediction_path)

    evaluation_path = tmp_path / "epoch_000_evaluation.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    assert evaluation["path"] == str(prediction_path)
    assert evaluation["detected_event_count"] == 1
    assert "prediction_eval/detected_event_count" not in metrics
    assert metrics["prediction_eval/detection_rate_1y"] == 1.0
    assert metrics["prediction_eval/binary_recall_60d"] == 1.0
    assert metrics["prediction_eval/binary_recall_365d"] == 1.0
    assert not any(name.endswith(("_14d", "_30d")) for name in evaluation)
    assert "alert_precision_60d" in evaluation
    assert "forgiving_alert_precision_365d" in evaluation
    assert {name for name in metrics if name.startswith("prediction_eval/")} == {
        "prediction_eval/detection_rate_1y",
        "prediction_eval/average_detection_delay_days_1y",
        "prediction_eval/binary_recall_60d",
        "prediction_eval/binary_accuracy_60d",
        "prediction_eval/binary_recall_365d",
        "prediction_eval/binary_accuracy_365d",
    }
    assert metrics["operational_eval/binary/f1"] == 1.0
    assert metrics["operational_eval/binary/alpha"] == 0.1
    assert metrics["operational_eval/binary/accumulator_threshold"] == 1.0
    assert metrics["operational_eval/classwise/disturbance/f1"] == 1.0
    assert metrics["operational_eval/classwise_macro/f1"] == 1.0
    assert metrics["operational_eval/classwise_binary/f1"] == 1.0
    assert not any(name.split("/")[-1] in {"tp", "fp", "fn"} for name in metrics)
    fitted = json.loads(prediction_path.with_name("epoch_000_operational_filters.json").read_text())
    assert len(fitted["candidates"]) == 25
    assert fitted["best_binary"]["binary_metrics"]["f1"] == 1.0
    assert fitted["best_per_class"]["Disturbance"]["f1"] == 1.0
    assert all(isinstance(value, int | float) for value in metrics.values())


def test_validation_loss_is_aggregated_over_epoch(monkeypatch) -> None:
    batches = [
        DisforBatch(
            samples=SampleBatch(
                sample_ids=torch.tensor(sample_ids),
                target_dates=torch.zeros(len(sample_ids), dtype=torch.long),
                target_sensors=["s2"] * len(sample_ids),
                target_orbits=[None] * len(sample_ids),
                target_directions=[None] * len(sample_ids),
                sensors={},
            ),
            targets=TargetBatch(
                disturbance_ids=torch.zeros(len(sample_ids), dtype=torch.long),
                time_since_last_event=torch.full((len(sample_ids),), float("inf")),
                last_event_starts=torch.zeros(len(sample_ids)),
                last_event_ends=torch.zeros(len(sample_ids)),
                revegetalisation_states=torch.zeros(len(sample_ids), dtype=torch.long),
                is_period=torch.zeros(len(sample_ids), dtype=torch.bool),
            ),
        )
        for sample_ids in ([1], [2, 3])
    ]
    module = DisforLitModule(
        network=nn.Identity(),
        loss=RecentEventClassificationLoss(no_disturbance_class_id=0),
        disturbance_classes=2,
    )

    def predict(batch: DisforBatch) -> DisforPrediction:
        scores = batch.samples.sample_ids.float()
        return DisforPrediction(disturbance_logits=torch.stack((scores, -scores), dim=1))

    monkeypatch.setattr(module, "forward", predict)
    trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
    trainer.validate(module, dataloaders=DataLoader(batches, batch_size=None))

    logits = torch.cat([predict(batch).disturbance_logits for batch in batches])
    expected = torch.nn.functional.cross_entropy(logits, torch.zeros(3, dtype=torch.long))
    torch.testing.assert_close(trainer.callback_metrics["val/loss"], expected)
    torch.testing.assert_close(trainer.callback_metrics["val/disturbance_ce"], expected)
