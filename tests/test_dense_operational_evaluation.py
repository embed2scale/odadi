"""Check full-timeline prediction and train-only operational filter fitting."""

import json
from datetime import date
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import polars as pl
import pytest
import scripts.optimize_binary_filter as filtering
import torch
from omegaconf import OmegaConf

import src.utils.operational_evaluation as evaluation
from src.data.components.labels import LABEL_COLUMNS
from src.data.disfor_datamodule import DISFORDataModule
from src.models.disfor_module import DisforLitModule


@pytest.mark.parametrize("weights_config", [{}, {"checkpoint_weights_only": True}])
def test_dense_operational_prediction_uses_full_train_and_val(
    tmp_path, monkeypatch, weights_config
) -> None:
    dm = MagicMock(spec=DISFORDataModule)
    dm.dataset_kind = "dense_timeseries"
    dm.frames = object()
    dm.data_train = object()
    dm.data_val = object()
    dm.test_split = "val"
    dm.data_root = tmp_path
    dm.splits_path = tmp_path / "splits.parquet"
    dm.fold_id = 0
    full_train = object()
    dm._make_dataset.return_value = full_train
    original_val = dm.data_val
    model = MagicMock(spec=DisforLitModule)
    model.current_epoch = 29
    model.validation_predictions_dir = tmp_path / "original"
    trainer = MagicMock()
    trainer.is_global_zero = True
    visited = []

    def validate(**kwargs):
        assert kwargs["ckpt_path"] == "last.ckpt"
        assert kwargs["weights_only"] is weights_config.get("checkpoint_weights_only", False)
        visited.append(dm.data_val)
        directory = model.validation_predictions_dir
        directory.mkdir(parents=True)
        (directory / "epoch_029.parquet").touch()

    trainer.validate.side_effect = validate
    optimize = MagicMock()
    monkeypatch.setattr(evaluation, "optimize", optimize)
    evaluation.evaluate_operational_checkpoint(
        trainer,
        model,
        dm,
        OmegaConf.create({"paths": {"output_dir": str(tmp_path)}, **weights_config}),
        ckpt_path="last.ckpt",
    )
    assert visited == [full_train, original_val]
    dm._make_dataset.assert_called_once_with("train")
    assert dm.data_val is original_val
    assert model.validation_predictions_dir == tmp_path / "original"
    cfg = optimize.call_args.args[0]
    assert cfg.split == "train" and cfg.t_after_days == 60
    assert Path(cfg.prediction_path).parent.name == "train"
    assert list(cfg.evaluation_predictions) == ["val"]
    assert Path(cfg.evaluation_predictions.val).parent.name == "val"
    optimize.assert_called_once()


@pytest.mark.parametrize("rebuild_frames", [False, True])
def test_standalone_operational_evaluation_prepares_frame_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rebuild_frames: bool
) -> None:
    frames = pl.DataFrame(
        {"sample_id": [1], "sensor": ["s2"], "date": [date(2020, 1, 1)], "t": [0]}
    )
    if rebuild_frames:
        frames.with_columns(pl.lit(date(2019, 1, 1)).alias("date")).rename(
            {"t": "zarr_id"}
        ).write_parquet(tmp_path / "zarr_frames.parquet")
    pl.DataFrame(schema={name: pl.Null for name in LABEL_COLUMNS}).write_parquet(
        tmp_path / "labels.parquet"
    )
    pl.DataFrame({"sample_id": [1], "fold_id": [0], "split": ["train"]}).write_parquet(
        tmp_path / "splits.parquet"
    )
    monkeypatch.setattr(
        "src.data.components.legacy_zarr.load_frames_from_zarr", lambda *args: frames
    )
    dm = DISFORDataModule(
        data_root=tmp_path,
        dataset_kind="dense_timeseries",
        rebuild_frames=rebuild_frames,
        disturbance_label_id_map={},
        no_disturbance_class_id=0,
    )
    monkeypatch.setattr(dm, "_make_dataset", lambda *args, **kwargs: object())
    model = MagicMock(spec=DisforLitModule)
    model.validation_predictions_dir = None
    trainer = MagicMock()
    trainer.validate.side_effect = RuntimeError("Stop before prediction")

    with pytest.raises(RuntimeError, match="Stop before prediction"):
        evaluation.evaluate_operational_checkpoint(
            trainer,
            model,
            dm,
            OmegaConf.create({"paths": {"output_dir": str(tmp_path)}}),
            ckpt_path="last.ckpt",
        )

    assert dm.frames is not None
    assert dm.frames["date"].to_list() == [date(2020, 1, 1)]


def test_filter_fits_train_once_and_reuses_parameters_at_both_horizons(tmp_path, monkeypatch):
    columns = ["clear_cut", "thinning", "salvage", "wildfire", "wind", "biotic", "no_disturbance"]
    frame = pl.DataFrame(
        {
            "sample_id": [1],
            "date": [date(2020, 1, 1)],
            **{f"proba_{name}": [1 / 7] for name in columns},
        }
    )
    train_path, val_path = tmp_path / "train.parquet", tmp_path / "val.parquet"
    frame.write_parquet(train_path)
    frame.with_columns(pl.lit(2).alias("sample_id")).write_parquet(val_path)
    monkeypatch.setattr(filtering, "load_official_labels", lambda _: None)
    monkeypatch.setattr(filtering, "_load_official_timeline", lambda _: None)
    monkeypatch.setattr(filtering, "load_label_mapping_config", lambda _: None)
    monkeypatch.setattr(
        filtering,
        "load_split_sample_ids",
        lambda _, *, split, **kwargs: (1,) if split == "train" else (2,),
    )
    fitted = []
    scored = []

    def fit(predictions, **kwargs):
        assert predictions["sample_id"].to_list() == [1]
        assert kwargs["evaluation_sample_ids"] == (1,)
        config = kwargs["config"]
        assert config.t_after_days == 60
        fitted.append(config)
        return {"best_binary": {}, "best_per_class": {}}, config

    def score(predictions, **kwargs):
        assert predictions["sample_id"].to_list() == [2]
        assert kwargs["evaluation_sample_ids"] == (2,)
        config = kwargs["config"]
        assert config.alpha == fitted[0].alpha
        assert config.accumulator_threshold == fitted[0].accumulator_threshold
        assert config.negative_binary == fitted[0].negative_binary
        scored.append(config.t_after_days)
        return {"horizon": config.t_after_days}

    monkeypatch.setattr(filtering, "fit_binary_filters", fit)
    monkeypatch.setattr(filtering, "evaluate_operational_predictions", score)
    cfg = OmegaConf.create(
        {
            "prediction_path": str(train_path),
            "data_root": str(tmp_path),
            "output_path": str(tmp_path / "optimized_binary_filter.json"),
            "split": "train",
            "fold_id": 0,
            "splits_path": None,
            "t_after_days": 60,
            "start_offset_years": 0,
            "rest_period_days": 365,
            "alphas": [0.5],
            "accumulator_thresholds": [2],
            "evaluation_predictions": {"val": str(val_path)},
        }
    )
    output = json.loads(filtering.optimize(cfg).read_text())
    assert len(fitted) == 1
    assert scored == [60, 365]
    assert output["val_evaluation"]["horizon"] == 60
    assert output["val_evaluation_1y"]["horizon"] == 365
    assert json.loads((tmp_path / "val_evaluation_1y.json").read_text())["horizon"] == 365


def test_saved_filter_skips_train_prediction(tmp_path, monkeypatch) -> None:
    dm = MagicMock(spec=DISFORDataModule)
    dm.dataset_kind = "dense_timeseries"
    dm.frames = object()
    dm.data_val = object()
    dm.test_split = "val"
    dm.data_root = tmp_path
    dm.splits_path = tmp_path / "splits.parquet"
    dm.fold_id = 3
    model = MagicMock(spec=DisforLitModule)
    model.current_epoch = 0
    model.validation_predictions_dir = None
    trainer = MagicMock()
    trainer.is_global_zero = True

    def validate(**kwargs):
        assert kwargs["ckpt_path"] is None
        model.validation_predictions_dir.mkdir(parents=True)
        (model.validation_predictions_dir / "epoch_000.parquet").touch()

    trainer.validate.side_effect = validate
    optimize = MagicMock()
    monkeypatch.setattr(evaluation, "optimize", optimize)
    evaluation.evaluate_operational_checkpoint(
        trainer,
        model,
        dm,
        OmegaConf.create({"paths": {"output_dir": str(tmp_path)}}),
        ckpt_path=None,
        binary_filter_path=tmp_path / "binary_filter.json",
    )
    dm._make_dataset.assert_not_called()
    trainer.validate.assert_called_once()
    cfg = optimize.call_args.args[0]
    assert cfg.binary_filter_path == str(tmp_path / "binary_filter.json")
    assert OmegaConf.is_missing(cfg, "prediction_path")
    assert list(cfg.evaluation_predictions) == ["val"]


def _entrypoint_setup(tmp_path, monkeypatch, **overrides):
    import src.eval as entrypoint

    dm = MagicMock(spec=DISFORDataModule)
    dm.dataset_kind = "dense_timeseries"
    model = MagicMock(spec=DisforLitModule)
    trainer = MagicMock()
    defaults = OmegaConf.load(evaluation.PROJECT_ROOT / "configs/eval.yaml")
    cfg = OmegaConf.create(
        {
            "data": {"_target_": "data", "fold_id": 1},
            "model": {"_target_": "model"},
            "trainer": {"_target_": "trainer"},
            "paths": {"output_dir": str(tmp_path)},
            "evaluation_stage": "test",
            "ckpt_path": None,
            "checkpoint_weights_only": defaults.checkpoint_weights_only,
            "pretrained": defaults.pretrained,
            "binary_filter": defaults.binary_filter,
            "logger": None,
            **overrides,
        }
    )
    monkeypatch.setattr(
        entrypoint.hydra.utils,
        "instantiate",
        lambda config, **kwargs: {"data": dm, "model": model, "trainer": trainer}[config._target_],
    )
    operational = MagicMock()
    monkeypatch.setattr(entrypoint, "evaluate_operational_checkpoint", operational)
    return entrypoint, cfg, dm, model, trainer, operational


@pytest.mark.parametrize("checkpoint", ["safetensors", "untrusted_ckpt", "trusted_ckpt"])
def test_standalone_dense_test_loads_weights_safely(tmp_path, monkeypatch, checkpoint):
    from safetensors.torch import save_file

    entrypoint, cfg, dm, model, trainer, operational = _entrypoint_setup(tmp_path, monkeypatch)
    if checkpoint == "safetensors":
        cfg.ckpt_path = str(tmp_path / "model.safetensors")
        save_file({"network._orig_mod.weight": torch.ones(1)}, cfg.ckpt_path)
    else:
        cfg.ckpt_path = str(tmp_path / "last.ckpt")
        cfg.checkpoint_weights_only = checkpoint == "untrusted_ckpt"
        torch.save(
            {
                "state_dict": {"network._orig_mod.weight": torch.ones(1)},
                "hyper_parameters": {"optimizer": partial(torch.optim.AdamW, lr=1e-4)},
            },
            cfg.ckpt_path,
        )
    if checkpoint == "untrusted_ckpt":
        with pytest.raises(ValueError, match="pickled Python objects"):
            entrypoint.evaluate(cfg)
        operational.assert_not_called()
        return
    entrypoint.evaluate(cfg)
    model.load_state_dict.assert_called_once()
    state = model.load_state_dict.call_args.args[0]
    assert list(state) == ["network.weight"]
    torch.testing.assert_close(state["network.weight"], torch.ones(1))
    operational.assert_called_once_with(
        trainer, model, dm, cfg, ckpt_path=None, binary_filter_path=None
    )
    trainer.test.assert_not_called()


@pytest.mark.parametrize("choice", [None, "auto", "pretrained"])
def test_standalone_pretrained_test_reuses_the_shipped_filter(tmp_path, monkeypatch, choice):
    from src.models.pretrained import PretrainedModel

    overrides = {} if choice is None else {"binary_filter": choice}
    entrypoint, cfg, dm, _, trainer, operational = _entrypoint_setup(
        tmp_path, monkeypatch, **overrides
    )
    cfg.pretrained.name = "gru-s2-bands"
    pretrained_model = MagicMock(spec=DisforLitModule)
    shipped_filter = {"best_binary": {"alpha": 0.9, "accumulator_threshold": 1.0}}
    calls = []

    def load(name, fold, revision, *, repo_id):
        calls.append((name, fold, revision, repo_id))
        return PretrainedModel(
            pretrained_model, shipped_filter, OmegaConf.create({"model": {"_target_": "hub"}})
        )

    monkeypatch.setattr(entrypoint, "load_pretrained", load)
    entrypoint.evaluate(cfg)
    assert calls == [("gru-s2-bands", 1, None, "embed2scale/odadi")]
    assert cfg.model._target_ == "hub"
    filter_path = tmp_path / "binary_filter" / "pretrained_binary_filter.json"
    assert json.loads(filter_path.read_text()) == shipped_filter
    operational.assert_called_once_with(
        trainer, pretrained_model, dm, cfg, ckpt_path=None, binary_filter_path=filter_path
    )


def test_validation_summary_reports_the_selected_filter_score() -> None:
    def scores(f1: float) -> dict:
        return {
            "binary_metrics": {
                "f1": f1,
                "precision": 0.5,
                "recall": 1.0,
                "tp": 2,
                "fp": 2,
                "fn": 0,
            },
            "macro_metrics": {"f1": 0.25},
            "counts": {"included_events": 7},
        }

    result = {"t_after_days": 60, "val_evaluation": scores(2 / 3), "val_evaluation_1y": scores(0.8)}
    text = evaluation.validation_summary(
        result, "/runs/x/binary_filter/pretrained_binary_filter.json"
    )
    assert "loaded from pretrained_binary_filter.json" in text
    assert " 60 d: detection F1 0.667 (precision 0.500, recall 1.000), macro class F1 0.250" in text
    assert "365 d: detection F1 0.800" in text and "events scored: 7" in text
    assert "fitted on the training split" in evaluation.validation_summary(result, None)


def test_validation_summary_reports_the_detection_stream_when_present() -> None:
    def metrics(f1: float, precision: float, recall: float) -> dict:
        return {"f1": f1, "precision": precision, "recall": recall, "tp": 3, "fp": 1, "fn": 2}

    scores = {
        "binary_metrics": metrics(0.505, 0.6, 0.4),
        "negative_binary": {"binary_metrics": metrics(0.479, 0.7, 0.3)},
        "macro_metrics": {"f1": 0.25},
        "counts": {"included_events": 5},
    }
    text = evaluation.validation_summary({"t_after_days": 60, "val_evaluation": scores}, None)
    assert " 60 d: detection F1 0.479 (precision 0.700, recall 0.300)" in text
    assert "0.505" not in text


def test_validation_summary_says_when_a_split_has_nothing_to_score() -> None:
    empty = {
        "binary_metrics": {"f1": 0.0, "precision": 0.0, "recall": 0.0, "tp": 0, "fp": 0, "fn": 0},
        "macro_metrics": {"f1": 0.0},
        "counts": {"included_events": 0},
    }
    text = evaluation.validation_summary({"t_after_days": 60, "val_evaluation": empty}, None)
    assert " 60 d: nothing to score (no disturbance and no alert)" in text
    assert "detection F1" not in text
