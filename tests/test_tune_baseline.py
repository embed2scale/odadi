"""Protect train-only selection and reuse of threshold-independent inference."""

import json
import shutil
from datetime import date
from pathlib import Path

import polars as pl
import pytest
import torch
from omegaconf import OmegaConf
from scripts import tune_baseline as tuning

from src.utils.saved_prediction_eval import LabelMappingConfig


@pytest.mark.parametrize("method", ["radd", "fordead", "ewma", "sccd", "dist_s1"])
@pytest.mark.parametrize("start_offset_years", [1, 2])
@pytest.mark.parametrize("use_search_profile_input", [True, False])
def test_fold_search_selects_on_train_before_predicting_val(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    start_offset_years: int,
    use_search_profile_input: bool,
) -> None:
    project = tuning.PROJECT_ROOT
    (tmp_path / "configs/evaluation").mkdir(parents=True)
    (tmp_path / "configs/baseline").mkdir()
    shutil.copy(project / "configs/evaluation/operational.yaml", tmp_path / "configs/evaluation")
    detector_parameter = {
        "radd": "radd.pnf_min",
        "fordead": "fordead.threshold",
        "ewma": "nrt.ewma.sensitivity",
        "sccd": "baseline.p_cg",
    }.get(method)
    grid = (
        {detector_parameter: [0.7, 0.75]}
        if detector_parameter is not None
        else {
            "dist_s1.low_confidence_threshold": [2.0, 4.0],
            "operational_accumulator_threshold": [1, 2],
        }
    )
    OmegaConf.save(
        OmegaConf.create(
            {
                "start_offset_years": 1 if detector_parameter else start_offset_years,
                method: {
                    "grid": grid,
                    "fixed": {"nrt.sensor": "s1", "nrt.input": "VH"} if method == "ewma" else {},
                },
            }
        ),
        tmp_path / "configs/baseline/search.yaml",
    )
    monkeypatch.setattr(tuning, "PROJECT_ROOT", tmp_path)
    # A custom split path must be used by both inference and evaluation.
    splits = tmp_path / "custom_splits.parquet"
    pl.DataFrame(
        {
            "sample_id": [1, 2, 3, 2, 1, 3],
            "fold_id": [3, 3, 3, 0, 0, 0],
            "split": ["train", "val", "train", "train", "val", "val"],
        }
    ).write_parquet(splits)
    boundary = date(2018 + start_offset_years, 1, 1)
    prediction_day = date(2018 + start_offset_years, 1, 3)
    early_day = date(2017 + start_offset_years, 12, 31)
    labels = pl.DataFrame(
        {
            "sample_id": [1, 2, 3],
            "period_idx": [0, 0, 0],
            "label": [211, 211, 211],
            "start": [boundary, prediction_day, early_day],
            "end_evidence": [boundary, prediction_day, early_day],
        }
    )
    timeline = pl.DataFrame(
        {
            "sample_id": [1, 1, 2, 2, 3, 3],
            "sensor": ["s2"] * 6,
            "date": [date(2017 if detector_parameter else 2018, 1, 1), prediction_day] * 3,
        }
    )
    mapping = LabelMappingConfig(
        disturbance_label_id_map={211: 0},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=1,
        disturbance_class_name_map={0: "Clear Cut", 1: "No Disturbance"},
        ignored_label_codes=frozenset(),
        filtered_label_codes=frozenset(),
    )
    monkeypatch.setattr(tuning, "load_official_labels", lambda _: labels)
    monkeypatch.setattr(tuning, "_load_official_timeline", lambda _: timeline)
    monkeypatch.setattr(tuning, "load_label_mapping_config", lambda _: mapping)
    calls = []

    def predict(cfg, *, split, output, method):
        if method == "ewma":
            assert cfg.nrt.sensor == ("s1" if use_search_profile_input else "s2")
            assert cfg.nrt.input == ("VH" if use_search_profile_input else "NDVI")
        calls.append((split, OmegaConf.to_container(cfg)))
        output.mkdir(parents=True, exist_ok=True)
        if split == "val":
            assert (tmp_path / "output/selected_config.yaml").exists()
        # Include both cohorts deliberately. The evaluator must filter them.
        frame = {"sample_id": [1, 2, 3], "date": [prediction_day] * 3}
        if detector_parameter is not None:
            low = OmegaConf.select(cfg, detector_parameter) == 0.7
            column, start_column = {
                "radd": ("radd_flag", "radd_monitoring_start"),
                "fordead": ("fordead_anomaly_confirmed", "fordead_monitoring_start"),
                "ewma": ("nrt_detected", "nrt_monitoring_start"),
                "sccd": ("sccd_detection_confirmed", "evaluation_start"),
            }[method]
            frame[column] = (
                ["Change" if low else "NoChange", "NoChange" if low else "Change", "Change"]
                if method == "radd"
                else [low, not low, True]
            )
            frame[start_column] = [boundary] * 3
        else:
            frame["dist_s1_metric"] = [3.0, 5.0, 5.0]
        path = output / f"{split}.parquet"
        pl.DataFrame(frame).write_parquet(path)
        return path

    monkeypatch.setattr(tuning, "_predict", predict)
    cfg = OmegaConf.create(
        {
            "task_name": {"sccd": "pyxccd_sccd", "ewma": "nrt"}.get(method, method),
            "paths": {"output_dir": str(tmp_path / "output")},
            "data": {"data_root": str(tmp_path), "splits_path": str(splits), "fold_id": 3},
            "radd": {"pnf_min": 0.75, "history_years": start_offset_years},
            "fordead": {"threshold": 0.75, "history_years": start_offset_years},
            "nrt": {
                "sensor": "s2",
                "input": "NDVI",
                "use_search_profile_input": use_search_profile_input,
                "algorithms": ["ewma"],
                "history_years": start_offset_years,
                "ewma": {"sensitivity": 0.75},
            },
            "baseline": {
                "algorithm": "sccd",
                "p_cg": 0.75,
                "initialization_years": start_offset_years,
            },
            "dist_s1": {"low_confidence_threshold": 2.0},
        }
    )
    custom_grid = method == "dist_s1" and not use_search_profile_input
    if custom_grid:
        cfg.parameter_grid = {
            "dist_s1.low_confidence_threshold": [2.0, 4.0],
            "operational_accumulator_threshold": [1],
        }
    result = json.loads(tuning.tune_and_evaluate(cfg).read_text())
    assert "alerts" in result["val_60d"] and "alerts" in result["val_365d"]
    assert result["train_sample_ids"] == [1, 3]
    assert result["excluded_train_sample_ids"] == [3]
    assert result["excluded_val_sample_ids"] == []
    assert result["start_offset_years"] == start_offset_years
    assert result["val_sample_ids"] == [2]
    assert result["fold_id"] == 3
    assert result["selected"]["binary_metrics"]["f1"] == 1.0
    assert calls[-1][0] == "val"
    if detector_parameter is not None:
        assert [split for split, _ in calls] == ["train", "train", "val"]
        assert result["selected"]["parameters"] == {detector_parameter: 0.7}
        assert result["val_60d"]["binary_metrics"]["f1"] == 0.0
        assert (
            result["val_60d"]["parameters"]["monitoring_start_column"]
            == {
                "radd": "radd_monitoring_start",
                "fordead": "fordead_monitoring_start",
                "ewma": "nrt_monitoring_start",
                "sccd": "evaluation_start",
            }[method]
        )
    else:
        assert [split for split, _ in calls] == ["train", "val"]
        assert len(result["trials"]) == (2 if custom_grid else 4)
        assert result["selected"]["parameters"] == {
            "dist_s1.low_confidence_threshold": 2.0,
            "operational_accumulator_threshold": 1,
        }


def test_published_sitsbert_predicts_requested_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class DataModule:
        def prepare_data(self):
            pass

        def setup(self, stage):
            pass

        def train_dataloader(self):
            pytest.fail("Validation inference must not iterate train.")

        def val_dataloader(self):
            return [torch.tensor([[2.0]])]

    model = torch.nn.Linear(1, 1)
    model.disturbance_class_names = ["Clear Cut", "No Disturbance"]
    monkeypatch.setattr(
        tuning.hydra.utils,
        "instantiate",
        lambda cfg: DataModule() if cfg.kind == "data" else model,
    )
    monkeypatch.setattr(tuning, "_validation_prediction_schema", lambda _: {"value": pl.Float64})
    monkeypatch.setattr(
        tuning,
        "_validation_prediction_rows",
        lambda *, batch, prediction, class_names: [{"value": float(batch.item())}],
    )
    cfg = OmegaConf.create(
        {
            "data": {"kind": "data", "importance_sampling_alpha": 0.5},
            "model": {"kind": "model", "validation_predictions_dir": "unused"},
        }
    )
    output = tmp_path / "val.parquet"
    tuning._predict_sitsbert(cfg, output, split="val")
    assert pl.read_parquet(output)["value"].to_list() == [2.0]
    assert not model.training
