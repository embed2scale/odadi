from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import zarr
from hydra import compose, initialize
from torch.utils.data import WeightedRandomSampler

from src.data.components.collate import collate_dense_timeseries
from src.data.components.dense_dataset import DenseTimeSeriesDataset, _prior_year_indices
from src.data.components.sample import DenseTimeSeriesBatch
from src.data.components.sensors import SensorType
from src.data.disfor_datamodule import DISFORDataModule


def _frames(sample_id: int = 1, *, count: int = 120, step: int = 15) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "sample_id": sample_id,
                "date": date(2016, 1, 1) + timedelta(days=index * step),
                "sensor": sensor,
                "t": index,
            }
            for index in range(count)
            for sensor in ("s1", "s2")
        ]
    )


def _labels(sample_ids: tuple[int, ...] = (1,)) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "sample_id": sample_ids,
            "period_idx": [0] * len(sample_ids),
            "label": [10] * len(sample_ids),
            "start": [date(2016, 1, 1)] * len(sample_ids),
            "end_evidence": [date(2025, 1, 1)] * len(sample_ids),
            "end_validity": [date(2025, 1, 1)] * len(sample_ids),
            "is_event": [False] * len(sample_ids),
        }
    )


def _write_patch(root: Path, sample_id: int = 1, count: int = 120) -> None:
    patch = zarr.open_group(root / "patches" / f"{sample_id}.zarr", mode="w")
    for name, channels in (("s1", 2), ("s2_10m", 4), ("s2_20m", 6), ("s2_60m", 2)):
        values = np.arange(count, dtype=np.float32).reshape(count, 1, 1, 1)
        patch.create_array(name, data=np.repeat(values, channels, axis=1))


def _dataset(root: Path, frames: pl.DataFrame | None = None, **kwargs) -> DenseTimeSeriesDataset:
    return DenseTimeSeriesDataset(
        data_root=root,
        frames=_frames() if frames is None else frames,
        labels=kwargs.pop("labels", _labels()),
        sensors=[SensorType.S2, SensorType.S1],
        disturbance_label_id_map={211: 0, 212: 1},
        no_disturbance_class_id=2,
        t_end=kwargs.pop("t_end", 20),
        **kwargs,
    )


def test_training_combines_sensors_preserves_start_and_only_reads_retained_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_patch(tmp_path)
    dataset = _dataset(tmp_path)
    start_index = int(dataset.valid_starts[1][-1])
    monkeypatch.setattr(
        torch, "randint", lambda *args: torch.tensor(len(dataset.valid_starts[1]) - 1)
    )
    torch.manual_seed(8)
    sample = dataset[0]

    assert len(dataset) == 10
    assert sample.dates.numel() == 20
    assert sum(len(series.dates) for series in sample.sensors.values()) == 20
    assert sample.dates.tolist() == sorted(sample.dates.tolist())
    assert list(sample.sensors) == ["s1", "s2"]
    assert sample.dates[-1] - sample.dates[0] <= dataset.window_days
    start = sample.dates[0].item()
    assert start == dataset.dates_by_sample[1][start_index]
    assert sample.sensor_ids[0] == (start_index % 2)
    assert start + dataset.window_days <= dataset.dates_by_sample[1][-1]
    assert sample.supervision_mask.any()
    assert not sample.supervision_mask[0]
    assert (sample.dates[sample.supervision_mask] - start >= dataset.warmup_days).all()
    assert torch.equal(sample.supervision_mask, sample.dates - start >= dataset.warmup_days)
    assert len(sample.targets) == int(sample.supervision_mask.sum())
    for position in range(20):
        name = list(sample.sensors)[sample.sensor_ids[position]]
        series = sample.sensors[name]
        local_index = sample.sensor_indices[position]
        assert series.dates[local_index].toordinal() == sample.dates[position]
        expected_t = (sample.dates[position].item() - date(2016, 1, 1).toordinal()) // 15
        assert series.values[local_index, 0, 0, 0].item() == expected_t


def test_thinning_retries_without_changing_start_and_handles_an_absent_sensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1] * 5,
            "sensor": ["s1", "s2", "s2", "s1", "s2"],
            "date": [date(2016, 1, 1) + timedelta(days=d) for d in (0, 100, 200, 600, 731)],
            "t": [0, 0, 1, 1, 2],
        }
    )
    _write_patch(tmp_path, count=3)
    dataset = _dataset(tmp_path, frames, window_years=2, warmup_years=1, t_end=2)
    draws = iter([torch.tensor([0, 1, 2]), torch.tensor([2, 0, 1])])
    monkeypatch.setattr(torch, "randperm", lambda n: next(draws))
    with pytest.warns(UserWarning, match="Prior-year matches exceed 30 days"):
        sample = dataset[0]

    assert sample.dates.tolist() == [frames["date"][0].toordinal(), frames["date"][3].toordinal()]
    assert sample.supervision_mask.tolist() == [False, True]
    assert sample.prior_year_indices.tolist() == [-1, 0]
    assert sample.sensors["s2"].values.shape[0] == 0
    assert collate_dense_timeseries([sample]).sensors["s2"].values.shape[:2] == (1, 0)


def test_excludes_short_training_windows_but_keeps_complete_evaluation_timelines(
    tmp_path: Path,
) -> None:
    frames = pl.concat([_frames(), _frames(2, count=3), _frames(3, count=6, step=300)])
    with pytest.warns(UserWarning, match="Excluded 2 sites"):
        training = _dataset(tmp_path, frames, labels=_labels((1, 2, 3)))
    evaluation = _dataset(tmp_path, frames, labels=_labels((1, 2, 3)), training=False)
    assert training.sample_ids == [1]
    assert evaluation.sample_ids == [1, 2, 3]
    assert len(evaluation) == 3
    _write_patch(tmp_path)
    _write_patch(tmp_path, 2, count=3)
    first = evaluation[0]
    second = evaluation[1]
    assert first.dates.numel() == 240
    assert torch.equal(first.dates, evaluation[0].dates)
    assert second.dates.numel() == 6
    assert not second.supervision_mask.any()
    batch = collate_dense_timeseries([first, second])
    assert batch.dates.shape == (2, 240)
    assert batch.valid_mask.sum(dim=1).tolist() == [240, 6]
    assert not batch.supervision_mask[1].any()
    assert batch.prior_year_indices[1, 6:].eq(-1).all()
    assert batch.targets.disturbance_ids.numel() == int(batch.supervision_mask.sum())


def test_site_weights_use_rarest_of_multiple_classes_counted_once_per_site(tmp_path: Path) -> None:
    labels = pl.concat(
        [
            _labels((1, 2, 3)),
            pl.DataFrame(
                {
                    "sample_id": [1, 1, 1, 2],
                    "period_idx": [1, 2, 3, 1],
                    "label": [211, 212, 211, 211],
                    "start": [
                        date(2016, 2, 1),
                        date(2016, 3, 1),
                        date(2016, 4, 1),
                        date(2016, 2, 1),
                    ],
                    "end_evidence": [
                        date(2016, 2, 2),
                        date(2016, 3, 2),
                        date(2016, 4, 2),
                        date(2016, 2, 2),
                    ],
                    "end_validity": [
                        date(2016, 2, 2),
                        date(2016, 3, 2),
                        date(2016, 4, 2),
                        date(2016, 2, 2),
                    ],
                    "is_event": [True] * 4,
                }
            ),
        ]
    )
    dataset = _dataset(
        tmp_path, pl.concat([_frames(1), _frames(2), _frames(3)]), labels=labels, epoch_multiplier=2
    )
    assert dataset.site_classes == {1: {0, 1}, 2: {0}, 3: {2}}
    assert dataset.sampling_weights(1).tolist() == [1, 0.5, 1, 1, 0.5, 1]
    assert dataset.sampling_weights(0).tolist() == [1] * 6


def test_prior_year_matches_are_causal_cross_sensor_and_handle_leap_days() -> None:
    dates = [date(2018, 2, 28), date(2018, 2, 28), date(2019, 2, 28), date(2020, 2, 29)]
    indices = _prior_year_indices(np.array([d.toordinal() for d in dates]))
    assert indices.tolist() == [-1, -1, 0, 2]


def test_supervision_respects_annotation_bounds_and_ignored_disturbances(tmp_path: Path) -> None:
    labels = _labels().with_columns(
        pl.lit(date(2017, 1, 1)).alias("start"),
        pl.lit(date(2019, 1, 1)).alias("end_evidence"),
    )
    ignored = labels.with_columns(
        pl.lit(1).cast(pl.Int64).alias("period_idx"),
        pl.lit(200).cast(pl.Int64).alias("label"),
        pl.lit(date(2018, 1, 1)).alias("start"),
        pl.lit(date(2018, 2, 1)).alias("end_evidence"),
        pl.lit(True).alias("is_event"),
    )
    _write_patch(tmp_path)
    dataset = _dataset(
        tmp_path, labels=pl.concat([labels, ignored]), ignored_label_codes=[200], training=False
    )
    sample = dataset[0]
    expected = (
        (sample.dates >= sample.dates[0] + dataset.warmup_days)
        & (sample.dates >= date(2017, 1, 1).toordinal())
        & (sample.dates <= date(2019, 1, 1).toordinal())
        & (sample.dates < date(2018, 1, 1).toordinal())
    )
    assert torch.equal(sample.supervision_mask, expected)
    assert all(target["disturbance_id"] == 2 for target in sample.targets)


@pytest.mark.parametrize("alpha", [0.0, 0.5])
def test_datamodule_epoch_multiplier_sampling_and_full_train_split_evaluation(
    tmp_path: Path, alpha: float
) -> None:
    _labels().write_parquet(tmp_path / "labels.parquet")
    _frames().rename({"t": "zarr_id"}).write_parquet(tmp_path / "zarr_frames.parquet")
    pl.DataFrame({"sample_id": [1], "fold_id": [0], "split": ["train"]}).write_parquet(
        tmp_path / "splits.parquet"
    )
    _write_patch(tmp_path)
    module = DISFORDataModule(
        data_root=tmp_path,
        dataset_kind="dense_timeseries",
        test_split="train",
        no_disturbance_class_id=2,
        disturbance_label_id_map={},
        t_end=20,
        epoch_multiplier=3,
        importance_sampling_alpha=alpha,
        batch_size=1,
        num_workers=0,
        pin_memory=False,
    )
    module.setup()
    loader = module.train_dataloader()
    assert len(loader.dataset) == 3
    assert isinstance(loader.sampler, WeightedRandomSampler) == (alpha > 0)
    if alpha > 0:
        assert loader.sampler.num_samples == 3
    batch = next(iter(loader))
    assert isinstance(batch, DenseTimeSeriesBatch)
    assert batch.dates.shape == (1, 20)
    evaluation = next(iter(module.test_dataloader()))
    assert evaluation.dates.shape == (1, 240)
    assert len(module.test_dataloader().dataset) == 1


def test_dense_hydra_config() -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        config = compose(config_name="train", overrides=["data=rnn_dense"])
    assert config.data.dataset_kind == "dense_timeseries"
    assert config.data.window_years == 2.5
    assert config.data.warmup_years == 1.5
    assert config.data.t_end == 200
    assert config.data.epoch_multiplier == 10
    assert config.data.batch_size == 16
