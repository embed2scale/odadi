import pytest

pytest.importorskip("safetensors")

from scripts.export_release_weights import release_config, release_filter  # noqa: E402


def _wandb_config() -> dict:
    data = {
        "data_root": "/private/embeddings",
        "fold_id": 0,
        "sensors": ["s2"],
        "disturbance_label_id_map": {"211": 0, "243": 4},
        "revegetalisation_label_id_map": {"120": 1},
        "disturbance_class_name_map": {"0": "Clear Cut"},
    }
    model = {
        "_target_": "src.models.disfor_module.DisforLitModule",
        "disturbance_class_name_map": {"0": "Clear Cut"},
        "validation_predictions_dir": "/private/run/validation_predictions",
    }
    values = {
        "task_name": "train",
        "tags": ["dev"],
        "seed": 0,
        "ckpt_path": None,
        "data": data,
        "model": model,
        "trainer": {"max_epochs": 20, "default_root_dir": "/private/run"},
        "callbacks": {},
    }
    return {
        "_wandb": {"value": {"e": {"run": {"host": "node", "email": "user@example.org"}}}},
        "batch_size": {"value": 16},
        "model/params/total": {"value": 10},
        **{key: {"value": value} for key, value in values.items()},
    }


def test_release_config_drops_machine_values_and_restores_integer_keys() -> None:
    config = release_config(_wandb_config())

    assert set(config) == {
        "task_name",
        "tags",
        "seed",
        "ckpt_path",
        "data",
        "model",
        "trainer",
        "callbacks",
    }
    assert config["data"]["data_root"] is None
    assert config["model"]["validation_predictions_dir"] is None
    assert config["trainer"] == {"max_epochs": 20}
    assert config["data"]["disturbance_label_id_map"] == {211: 0, 243: 4}
    assert config["data"]["revegetalisation_label_id_map"] == {120: 1}
    assert config["model"]["disturbance_class_name_map"] == {0: "Clear Cut"}


def test_release_config_rejects_leftover_paths() -> None:
    wandb_config = _wandb_config()
    wandb_config["trainer"]["value"]["log_dir"] = "/private/logs"

    with pytest.raises(AssertionError, match="path-like"):
        release_config(wandb_config)


def test_release_filter_keeps_only_fitted_parameters() -> None:
    parameters = {
        "alpha": {"Wind": 0.7},
        "accumulator_threshold": {"Wind": 2.0},
        "negative_binary": {"alpha": 0.9, "accumulator_threshold": 1.0, "filter_type": "binary"},
        "rest_period_days": 365,
    }
    fitted = {
        "prediction_path": "/private/train.parquet",
        "objective": "binary_f1",
        "filter_type": "binary",
        "start_offset_years": 1,
        "t_before_days": 14,
        "t_after_days": 60,
        "rest_period_days": 365,
        "best_binary": {"alpha": 0.9, "accumulator_threshold": 1.0, "binary_metrics": {"f1": 0.5}},
        "best_per_class": {"Wind": {"alpha": 0.7, "accumulator_threshold": 2.0, "f1": 0.4}},
        "final_class_evaluation": {"parameters": parameters, "alerts": [{"sample_id": 1}]},
        "candidates": [],
        "val_evaluation": {"alerts": [{"sample_id": 2}]},
    }

    released = release_filter(fitted)

    assert released == {
        "objective": "binary_f1",
        "filter_type": "binary",
        "start_offset_years": 1,
        "t_before_days": 14,
        "t_after_days": 60,
        "rest_period_days": 365,
        "best_binary": {"alpha": 0.9, "accumulator_threshold": 1.0},
        "best_per_class": {"Wind": {"alpha": 0.7, "accumulator_threshold": 2.0}},
        "final_class_evaluation": {"parameters": parameters},
    }
