"""Protect native temporal inputs, calendar windows, and cached kNN queries."""

from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from src.data.embeddings.olmoearth import OlmoEarthEmbeddingExtractor
from src.data.embeddings.universat import UniverSatEmbeddingExtractor
from src.models.baseline.change_knn.temporal import encode_site, window_indices


def test_olmoearth_joint_encoder_receives_all_timestamps() -> None:
    class Encoder(nn.Module):
        def forward(self, sample, **kwargs):
            self.sample = sample
            b, _, _, t, _ = sample.sentinel2_l2a.shape
            tokens = (
                torch.arange(t).float()[None, None, None, :, None, None].expand(b, 2, 2, t, 1, 4)
            )
            return {"tokens_and_masks": SimpleNamespace(sentinel2_l2a=tokens)}

    model = nn.Module()
    model.encoder = Encoder()
    extractor = OlmoEarthEmbeddingExtractor(
        input_size=8, model=model, sample_factory=SimpleNamespace
    )
    dates = torch.tensor(
        [
            [
                date(2020, 2, 28).toordinal(),
                date(2020, 2, 29).toordinal(),
                date(2020, 3, 1).toordinal(),
            ]
        ]
    )
    result = extractor.forward_series(torch.zeros(1, 3, 12, 8, 8), sensor="s2", dates=dates)
    assert model.encoder.sample.sentinel2_l2a.shape == (1, 8, 8, 3, 12)
    assert model.encoder.sample.timestamps.tolist() == [
        [[28, 1, 2020], [29, 1, 2020], [1, 2, 2020]]
    ]
    assert model.encoder.sample.sentinel2_l2a_mask.shape == (1, 8, 8, 3, 1)
    torch.testing.assert_close(result, torch.ones(1, 4, 2, 2))


def test_universat_joint_encoder_uses_training_day_of_year_convention() -> None:
    class Backbone(nn.Module):
        def encode(self, inputs, **kwargs):
            self.inputs = inputs
            return torch.ones(len(inputs["s2"]), 64, 3), {}

    backbone = Backbone()
    extractor = UniverSatEmbeddingExtractor(input_size=8, sensors=["s2"], backbone=backbone)
    dates = torch.tensor([[date(2020, 12, 31).toordinal(), date(2021, 1, 1).toordinal()]])
    result = extractor.forward_series(torch.zeros(1, 2, 12, 8, 8), sensor="s2", dates=dates)
    assert backbone.inputs["s2"].shape == (1, 2, 10, 8, 8)
    assert backbone.inputs["s2_dates"].tolist() == [[366, 1]]
    assert result.shape == (1, 3, 8, 8)


def test_window_indices_follow_calendar_years_and_exclude_future_observations() -> None:
    dates = [
        date(2019, 2, 12),
        date(2019, 2, 13),
        date(2019, 3, 15),
        date(2019, 3, 16),
        date(2020, 1, 29),
        date(2020, 1, 30),
        date(2020, 2, 29),
        date(2020, 3, 1),
    ]
    recent, context = window_indices(
        [value.toordinal() for value in dates], date(2020, 2, 29), days_before=30, days_context=15
    )
    assert recent == (5, 6)
    assert context == (1, 2)


def test_encode_site_deduplicates_windows_and_preserves_period_labels() -> None:
    class Extractor:
        calls = 0

        def forward_series(self, images, *, sensor, dates):
            self.calls += 1
            assert images.shape[:2] == (2, 2)
            assert dates.tolist() == [
                [date(2020, 1, 1).toordinal(), date(2020, 1, 10).toordinal()],
                [date(2019, 1, 1).toordinal(), date(2019, 1, 10).toordinal()],
            ]
            return images.mean(dim=1)

    extractor = Extractor()
    site = {
        "sample_id": 1,
        "dates": [
            date(2019, 1, 1).toordinal(),
            date(2019, 1, 10).toordinal(),
            date(2020, 1, 1).toordinal(),
            date(2020, 1, 10).toordinal(),
        ],
        "values": torch.tensor([1, 3, 5, 9]).float()[:, None, None, None].expand(4, 2, 1, 1),
        "targets": pl.DataFrame(
            {
                "date": [date(2020, 1, 10), date(2020, 1, 11)],
                "disturbance_id": [5, 5],
                "time_since_last_event": [0.0, 0.0],
                "last_event_start": [1.0, 1.0],
                "last_event_end": [2.0, 2.0],
                "revegetalisation_state": [0, 0],
                "is_period": [True, True],
            }
        ),
    }
    cfg = OmegaConf.create(
        {
            "data": {"days_before": 30, "days_context": 15},
            "temporal_embeddings": {"batch_size": 4},
            "change_knn": {"device": "cpu", "disturbance_days": 180},
        }
    )
    frame, count = encode_site(
        site, extractor, cfg=cfg, class_names=[str(i) for i in range(7)], no_disturbance_class_id=6
    )
    assert count == 2 and extractor.calls == 1
    assert frame["target_id"].to_list() == [5, 5]
    np.testing.assert_array_equal(frame["recent_embedding"].to_numpy(), [[7, 7], [7, 7]])
    np.testing.assert_array_equal(frame["context_embedding"].to_numpy(), [[2, 2], [2, 2]])


@pytest.mark.parametrize("excluded_fold", [None, 1])
def test_cached_fold_uses_training_sites_and_subtracts_window_features(
    tmp_path: Path,
    monkeypatch,
    excluded_fold: int | None,
) -> None:
    import json

    from src.models.baseline.change_knn import folds

    (tmp_path / "sites").mkdir()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"complete": True, "provenance": {"disturbance_days": 180.0}})
    )
    frame = pl.DataFrame(
        {
            "sample_id": [1, 1, 2, 3],
            "date": [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 1), date(2020, 1, 1)],
            "sensor": ["s2"] * 4,
            "target_id": [5, -100, 6, 0],
            "target": ["Biotic", "-100", "No Disturbance", "Clear Cut"],
            "target_time": [0.0, -100.0, 999.0, 0.0],
        }
    )
    frame = frame.with_columns(
        pl.Series(
            "recent_embedding",
            np.array([[1.0, 0.1], [-1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        ),
        pl.Series("context_embedding", np.zeros((4, 2), dtype=np.float32)),
    )
    frame.write_parquet(tmp_path / "sites/1.parquet")
    monkeypatch.setattr(folds, "load_official_labels", lambda _: pl.DataFrame())
    monkeypatch.setattr(
        folds,
        "load_split_sample_ids",
        lambda *args, split, fold_id, **kwargs: (
            (1, 3) if split == "train" else ((2,) if fold_id == 0 else (3,))
        ),
    )
    monkeypatch.setattr(folds, "_evaluate_fold", lambda *args: {1: "scored"})
    datamodule = SimpleNamespace(
        data_root=tmp_path,
        num_disturbance_classes=7,
        disturbance_class_name_map={i: str(i) for i in range(7)},
        splits_path=tmp_path / "splits.parquet",
    )
    cfg = OmegaConf.create(
        {
            "change_knn_cv": {"context_std_floor": None, "window_embedding_root": str(tmp_path)},
            "change_knn": {
                "disturbance_days": 180.0,
                "reference_chunk_size": 4,
                "device": "cpu",
                "operational_config": "configs/evaluation/operational.yaml",
            },
            "data": {"batch_size": 2},
        }
    )
    output = tmp_path / "output"
    assert folds._run_cached_fold(
        cfg, datamodule, 0, [1], output, reference_excluded_fold=excluded_fold
    ) == {1: "scored"}
    predictions = pl.read_parquet(output / "val_cosine_k1.parquet")
    assert predictions["sample_id"].to_list() == [2]
    assert predictions["proba_5" if excluded_fold is not None else "proba_0"].to_list() == [1.0]
    assert json.loads((output / "reference_bank.json").read_text())["entries"] == (
        1 if excluded_fold is not None else 2
    )


def test_cached_window_relabeling_extends_age_limit_and_preserves_biotic_and_ignored() -> None:
    from src.models.baseline.change_knn.folds import _relabel_cached_windows

    start = date(2020, 1, 1)
    labels = pl.DataFrame(
        {
            "sample_id": [1, 2, 3],
            "period_idx": [0, 0, 0],
            "label": [10, 15, 99],
            "start": [start] * 3,
            "end_evidence": [start, date(2022, 1, 1), start],
            "end_validity": [date(2023, 1, 1)] * 3,
            "is_event": [True, False, True],
        }
    )
    frame = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 2, 3, 4],
            "date": [start + timedelta(days=d) for d in (180, 364, 365, 400, 1, 1)],
            "sensor": ["s2"] * 6,
            "target_id": [6] * 6,
            "target": ["No Disturbance"] * 6,
            "target_time": [0.0] * 6,
            "recent_embedding": [[1.0, 2.0]] * 6,
            "context_embedding": [[0.0, 1.0]] * 6,
        }
    )
    datamodule = SimpleNamespace(
        labels=labels,
        disturbance_label_id_map={10: 0, 15: 5},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=6,
        ignored_label_codes=frozenset({99}),
        filtered_label_codes=frozenset(),
    )
    names = [str(i) for i in range(7)]
    for days, expected in ((180.0, [6, 6, 6, 5, -100, 6]), (365.0, [0, 0, 6, 5, -100, 6])):
        result = _relabel_cached_windows(frame.lazy(), datamodule, names, days).collect()
        result = result.sort("sample_id", "date")
        assert result["target_id"].to_list() == expected
        assert result["target"].to_list() == [str(i) for i in expected]
        assert result["recent_embedding"].to_list() == frame["recent_embedding"].to_list()
        assert result["context_embedding"].to_list() == frame["context_embedding"].to_list()
