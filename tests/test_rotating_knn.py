"""Rotating nested fold selection and aggregation of held-out predictions."""

import json
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from scripts.aggregate_fold_results import main as aggregate_main

from src.models.baseline.change_knn import rotating


@pytest.mark.parametrize("selection_horizon", [60, 365])
def test_rotation_excludes_evaluation_fold_then_refits_and_pools(
    tmp_path: Path, monkeypatch, selection_horizon: int
) -> None:
    calls = []
    candidates = [1, 3, 5, 10, 25, 50]

    def run_fold(cfg, fold, k_values, output, *, reference_excluded_fold=None):
        calls.append((fold, list(k_values), reference_excluded_fold))
        if reference_excluded_fold is not None:
            best = candidates[fold]
            return {
                k: {
                    str(horizon): {
                        "macro_metrics": {
                            "f1": float(k in (best, 50))
                            if horizon == selection_horizon
                            else float(k == 50)
                        }
                    }
                    for horizon in (60, 365)
                }
                for k in k_values
            }
        result = {}
        for horizon, factor in [("60", 1), ("365", 2)]:
            counts = {"tp": factor * (fold + 1), "fp": 1, "fn": 2}
            result[horizon] = {
                "class_metrics": {str(i): counts for i in range(6)},
                "binary_metrics": {**counts, "fp": 2, "fn": 3},
                "alerts": [],
                "lag_metrics": {"event_count": 0},
                "negative_binary": {
                    "binary_metrics": {"tp": factor * (fold + 2), "fp": 3, "fn": 4},
                    "alerts": [],
                    "lag_metrics": {"event_count": 0},
                },
            }
        return {k_values[0]: result}

    monkeypatch.setattr(rotating, "_run_fold", run_fold)
    cfg = OmegaConf.create(
        {
            "change_knn_cv": {
                "folds": [0, 1, 2, 3, 4],
                "k_values": candidates,
                "output_dir": str(tmp_path),
                "selection_horizon_days": selection_horizon,
            },
            "change_knn": {"disturbance_days": 180.0},
            "data": {"fold_id": 0, "data_root": "/same/dataset", "splits_path": None},
        }
    )
    rotating.main.__wrapped__(cfg)
    expected_k = [3, 5, 10, 25, 1]
    for fold, selected_k in enumerate(expected_k):
        assert calls[2 * fold] == ((fold + 1) % 5, candidates, fold)
        assert calls[2 * fold + 1] == (fold, [selected_k], None)
    saved = json.loads((tmp_path / "pooled_operational.json").read_text())
    assert saved["fold_ids"] == [0, 1, 2, 3, 4]
    assert [s["selected_k"] for s in saved["selections"]] == expected_k
    assert saved["selections"][4]["tuning_fold"] == 0
    assert all(s["selection_horizon_days"] == selection_horizon for s in saved["selections"])
    for fold, selection in enumerate(saved["selections"]):
        assert set(selection["tuning_reference_folds"]) == set(range(5)) - {fold, (fold + 1) % 5}
        assert set(selection["evaluation_reference_folds"]) == set(range(5)) - {fold}
    metrics = saved["horizons_days"]["60"]
    assert metrics["class_metrics"]["0"]["tp"] == 15
    assert metrics["class_metrics"]["0"]["fp"] == 5
    assert metrics["class_metrics"]["0"]["fn"] == 10
    assert metrics["macro_f1"] == pytest.approx(30 / 45)
    assert metrics["negative_binary"]["f1"] == pytest.approx(40 / 75)
    assert saved["horizons_days"]["365"]["class_metrics"]["0"]["tp"] == 30
    # The native aggregation CLI must consume the emitted fold files directly.
    monkeypatch.setattr(
        sys,
        "argv",
        ["aggregate_fold_results.py", str(tmp_path), "--output", str(tmp_path / "cli.json")],
    )
    aggregate_main()
    rerun = json.loads((tmp_path / "cli.json").read_text())
    assert rerun["horizons_days"] == saved["horizons_days"]


def test_raw_reference_loader_excludes_held_out_site_in_every_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import polars as pl
    from torch.utils.data import Subset

    from src.models.baseline.change_knn import folds

    dataset = object.__new__(folds.DisforDataset)
    dataset.target_metadata = pl.DataFrame({"sample_id": [1, 2, 1, 3]})
    dataset.num_views = 2

    def build_loader(subset: Subset, *, shuffle: bool) -> list:
        assert shuffle
        assert subset.dataset is dataset
        assert list(subset.indices) == [1, 3, 5, 7]
        return []

    datamodule = SimpleNamespace(
        dataset_kind="windowed",
        sensors=["s2"],
        image_size=1,
        data_root=tmp_path,
        splits_path=None,
        data_train=dataset,
        num_disturbance_classes=2,
        disturbance_class_name_map={0: "Disturbance", 1: "No Disturbance"},
        prepare_data=lambda: None,
        setup=lambda stage: None,
        _build_dataloader=build_loader,
    )
    monkeypatch.setattr(folds.hydra.utils, "instantiate", lambda *a, **kw: datamodule)
    monkeypatch.setattr(folds, "load_split_sample_ids", lambda *a, split, fold_id, **kw: (1,))
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "data": {},
            "change_knn": {},
            "change_knn_cv": {
                "window_embedding_root": None,
                "raw_s2_indices": False,
            },
        }
    )
    with pytest.raises(AssertionError, match="Empty training split"):
        folds._run_fold(cfg, 1, [1], tmp_path, reference_excluded_fold=0)
