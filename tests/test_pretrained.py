"""Check safe weight loading and the pretrained loader on a local fake weights repository."""

import json
from datetime import date, timedelta
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import scripts.optimize_binary_filter as filtering
import torch
from hydra import compose, initialize
from hydra.utils import instantiate
from omegaconf import OmegaConf
from safetensors.torch import save_file

from src.data.components.collate import collate_dense_timeseries
from src.data.components.sample import DenseTimeSeriesBatch, DenseTimeSeriesSample, TimeSeries
from src.models.disfor_module import DisforLitModule
from src.models.pretrained import load_pretrained, read_state_dict
from src.utils.saved_prediction_eval import load_label_mapping_config

MODEL_NAME = "gru-s2-bands"
FOLD = 2
CLASSES = ("Clear Cut", "Thinning", "Salvage", "Wildfire", "Wind", "Biotic")
BINARY_FILTER = {
    "objective": "binary_f1",
    "filter_type": "binary",
    "start_offset_years": 1,
    "t_before_days": 14,
    "t_after_days": 60,
    "rest_period_days": 365,
    "best_binary": {"alpha": 0.9, "accumulator_threshold": 1.0},
    "best_per_class": {
        name: {"alpha": 0.7 if name == "Thinning" else 0.9, "accumulator_threshold": 4.0}
        for name in CLASSES
    },
}


def _batch() -> DenseTimeSeriesBatch:
    dates = [date(2016, 1, 1), date(2017, 1, 1), date(2018, 1, 1), date(2018, 2, 1)]
    sample = DenseTimeSeriesSample(
        sample_id=1,
        sensors={"s2": TimeSeries(dates=dates, values=torch.rand(4, 12, 1, 1))},
        dates=torch.tensor([value.toordinal() for value in dates]),
        sensor_ids=torch.zeros(4, dtype=torch.long),
        sensor_indices=torch.arange(4),
        prior_year_indices=torch.tensor([-1, 0, 1, 1]),
        supervision_mask=torch.tensor([False, False, True, True]),
        targets=[
            {
                "disturbance_id": 0,
                "time_since_last_event": 1.0,
                "last_event_start": -1.0,
                "last_event_end": -1.0,
                "revegetalisation_state": 0,
                "is_period": False,
            }
        ]
        * 2,
    )
    return collate_dense_timeseries([sample])


def _write_fake_repository(root: Path) -> DisforLitModule:
    """Write one model folder with the layout of the released weights repository."""
    with initialize(version_base="1.3", config_path="../configs"):
        config = compose(
            config_name="train",
            overrides=[
                "data=rnn_dense",
                "model=rnn_dense",
                f"paths.output_dir={root}",
                f"paths.data_dir={root}",
            ],
        )
    model_config = OmegaConf.to_container(config.model, resolve=True)
    model_config["validation_predictions_dir"] = None
    module = instantiate(OmegaConf.create(model_config))
    module(_batch())  # Materialize lazy layers before saving their weights.
    folder = root / MODEL_NAME / f"fold_{FOLD}"
    folder.mkdir(parents=True)
    save_file(module.state_dict(), folder / "model.safetensors")
    OmegaConf.save(OmegaConf.create({"model": model_config}), folder / "config.yaml")
    (folder / "binary_filter.json").write_text(json.dumps(BINARY_FILTER), encoding="utf-8")
    return module.eval()


def test_load_pretrained_restores_weights_and_filter_from_local_repository(tmp_path) -> None:
    reference = _write_fake_repository(tmp_path)

    loaded = load_pretrained(MODEL_NAME, FOLD, repo_id=str(tmp_path))

    assert isinstance(loaded.model, DisforLitModule) and not loaded.model.training
    assert loaded.model.validation_predictions_dir is None
    expected = reference.state_dict()
    actual = loaded.model.state_dict()
    assert list(actual) == list(expected)
    for key, value in expected.items():
        torch.testing.assert_close(actual[key], value)
    batch = _batch()
    with torch.no_grad():
        torch.testing.assert_close(
            loaded.model(batch).disturbance_logits, reference(batch).disturbance_logits
        )
    assert loaded.binary_filter == BINARY_FILTER
    assert loaded.config.model.network.rnn.hidden_size == 256

    config = filtering.binary_filter_config(loaded.binary_filter)
    assert config.alpha == {name: 0.7 if name == "Thinning" else 0.9 for name in CLASSES}
    assert config.accumulator_threshold == dict.fromkeys(CLASSES, 4.0)
    assert config.negative_binary.alpha == 0.9
    assert config.negative_binary.accumulator_threshold == 1.0
    assert (config.rest_period_days, config.t_after_days, config.start_offset_years) == (
        365,
        60,
        1,
    )


def test_load_pretrained_downloads_each_file_at_the_requested_revision(
    tmp_path, monkeypatch
) -> None:
    _write_fake_repository(tmp_path)
    requests = []

    def download(*, repo_id: str, filename: str, revision: str | None) -> str:
        requests.append((repo_id, filename, revision))
        return str(tmp_path / filename)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.chdir(tmp_path)

    load_pretrained(MODEL_NAME, FOLD, "0123abc")

    folder = f"{MODEL_NAME}/fold_{FOLD}"
    assert requests == [
        ("embed2scale/odadi", f"{folder}/{name}", "0123abc")
        for name in ("model.safetensors", "config.yaml", "binary_filter.json")
    ]


def test_local_repository_rejects_a_revision(tmp_path) -> None:
    _write_fake_repository(tmp_path)
    with pytest.raises(AssertionError, match="revision"):
        load_pretrained(MODEL_NAME, FOLD, "main", repo_id=str(tmp_path))


def test_read_state_dict_refuses_pickled_objects_unless_trusted(tmp_path) -> None:
    lightning_checkpoint = tmp_path / "last.ckpt"
    torch.save(
        {
            "state_dict": {"network._orig_mod.weight": torch.ones(1)},
            "hyper_parameters": {"optimizer": partial(torch.optim.AdamW, lr=1e-4)},
        },
        lightning_checkpoint,
    )
    tensors_only = tmp_path / "weights.pt"
    torch.save({"state_dict": {"network.weight": torch.ones(1)}}, tensors_only)

    with pytest.raises(ValueError, match="pickled Python objects"):
        read_state_dict(lightning_checkpoint)
    for path, weights_only in ((lightning_checkpoint, False), (tensors_only, True)):
        state = read_state_dict(path, weights_only=weights_only)
        assert list(state) == ["network.weight"]
        torch.testing.assert_close(state["network.weight"], torch.ones(1))


def test_saved_filter_scores_validation_exactly_like_the_refit(tmp_path, monkeypatch) -> None:
    """Reusing optimized_binary_filter.json reproduces the scores of the run that fitted it."""
    rng = np.random.default_rng(0)
    start = date(2022, 1, 1)
    days = [start + timedelta(days=10 * step) for step in range(36)]
    event_codes = {1: 211, 2: 243, 3: 212, 7: 211, 8: 242, 9: 243, 10: 230}
    labels = pl.DataFrame(
        {
            "sample_id": list(event_codes),
            "period_idx": [0] * len(event_codes),
            "label": list(event_codes.values()),
            "start": [date(2022, 6, 1)] * len(event_codes),
            "end_evidence": [date(2022, 6, 20)] * len(event_codes),
        }
    )
    sample_ids = {"train": tuple(range(1, 7)), "val": tuple(range(7, 13))}
    timeline = pl.DataFrame(
        {
            "sample_id": [sample for split in sample_ids.values() for sample in split],
            "date": [date(2020, 6, 1)] * 12,
            "sensor": ["s2"] * 12,
        }
    )
    columns = list(filtering.CLASS_COLUMNS.values())

    def predictions(split: str) -> Path:
        rows = []
        for sample in sample_ids[split]:
            for day in days:
                scores = rng.uniform(0.0, 0.3, len(columns))
                if sample in event_codes and day >= date(2022, 6, 1):
                    scores[rng.integers(0, len(columns) - 1)] += 1.5
                scores /= scores.sum()
                rows.append(
                    {"sample_id": sample, "date": day, **dict(zip(columns, scores, strict=True))}
                )
        path = tmp_path / f"{split}.parquet"
        pl.DataFrame(rows).write_parquet(path)
        return path

    monkeypatch.setattr(filtering, "load_official_labels", lambda _: labels)
    monkeypatch.setattr(filtering, "_load_official_timeline", lambda _: timeline)
    monkeypatch.setattr(
        filtering, "load_split_sample_ids", lambda _, *, split, **kwargs: sample_ids[split]
    )
    label_mapping = load_label_mapping_config(
        filtering.PROJECT_ROOT / "configs/data/label_mapping/default.yaml"
    )
    monkeypatch.setattr(filtering, "load_label_mapping_config", lambda _: label_mapping)
    base = OmegaConf.load(filtering.PROJECT_ROOT / "configs/optimize_binary_filter.yaml")
    base.data_root = str(tmp_path)
    base.evaluation_predictions = {"val": str(predictions("val"))}
    fit_cfg = OmegaConf.merge(
        base,
        {"prediction_path": str(predictions("train")), "output_path": str(tmp_path / "fit.json")},
    )
    fitted = json.loads(filtering.optimize(fit_cfg).read_text())
    reuse_cfg = OmegaConf.merge(
        base,
        {
            "binary_filter_path": str(tmp_path / "fit.json"),
            "output_path": str(tmp_path / "re.json"),
        },
    )
    reused = json.loads(filtering.optimize(reuse_cfg).read_text())

    assert reused["binary_filter_source"] == str(tmp_path / "fit.json")
    assert reused["best_per_class"] == fitted["best_per_class"]
    assert fitted["val_evaluation"]["binary_metrics"]["tp"] > 0
    for key in ("val_evaluation", "val_evaluation_1y"):
        assert reused[key] == fitted[key]
