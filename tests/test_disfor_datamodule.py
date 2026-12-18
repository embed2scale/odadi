from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import zarr
from pytest import MonkeyPatch

from src.data.components.sample import FullTimeSeriesBatch, SingleImageBatch
from src.data.disfor_datamodule import DISFORDataModule


def _write_metadata(root: Path, sample_ids: list[int] | None = None) -> None:
    ids = sample_ids or []
    pl.DataFrame(
        {
            "sample_id": ids,
            "fold_id": [0] * len(ids),
            "split": ["train"] * len(ids),
        },
        schema={"sample_id": pl.Int64, "fold_id": pl.Int64, "split": pl.String},
    ).write_parquet(root / "splits.parquet")
    pl.DataFrame(
        {
            "sample_id": ids,
            "period_idx": [0] * len(ids),
            "label": [10] * len(ids),
            "start": [date(2019, 1, 1)] * len(ids),
            "end_evidence": [date(2021, 12, 31)] * len(ids),
            "end_validity": [date(2021, 12, 31)] * len(ids),
            "is_event": [False] * len(ids),
        },
        schema={
            "sample_id": pl.Int64,
            "period_idx": pl.Int64,
            "label": pl.Int64,
            "start": pl.Date,
            "end_evidence": pl.Date,
            "end_validity": pl.Date,
            "is_event": pl.Boolean,
        },
    ).write_parquet(root / "labels.parquet")


def _write_patch(root: Path, sample_id: int, s1_dates: list[str], s2_dates: list[str]) -> None:
    group = zarr.open_group(root / "patches" / f"{sample_id}.zarr", mode="w")
    for name, dates in (("s1", s1_dates), ("s2_scl", s2_dates)):
        array = group.create_array(name, shape=(len(dates), 1), dtype="u1")
        array.attrs["dates"] = dates
    s2_60m = group.create_array("s2_60m", shape=(len(s2_dates), 1), dtype="u1")
    s2_60m[:] = 1


def _write_frame_index(root: Path, sample_ids: list[int], sensor: str = "s1") -> None:
    pl.DataFrame(
        {
            "sample_id": sample_ids,
            "sensor": [sensor] * len(sample_ids),
            "date": [date(2020, 1, 1)] * len(sample_ids),
            "zarr_id": [0] * len(sample_ids),
        }
    ).write_parquet(root / "zarr_frames.parquet")


def test_prepare_data_reuses_or_rebuilds_existing_file(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    _write_metadata(tmp_path, [1])
    _write_patch(tmp_path, 1, ["2020-01-01"], [])
    module = DISFORDataModule(data_root=tmp_path, no_disturbance_class_id=10)
    module.prepare_data()
    original = pl.read_parquet(tmp_path / "zarr_frames.parquet")
    zarr.open_group(tmp_path / "patches" / "1.zarr", mode="r+")["s1"].attrs["dates"] = [
        "2020-01-02"
    ]

    with monkeypatch.context() as patch:
        patch.setattr(
            "src.data.components.legacy_zarr.load_frames_from_zarr",
            lambda *args, **kwargs: pytest.fail("existing frame index was recomputed"),
        )
        module.prepare_data()
    assert pl.read_parquet(tmp_path / "zarr_frames.parquet").equals(original)

    DISFORDataModule(
        data_root=tmp_path, rebuild_frames=True, no_disturbance_class_id=10
    ).prepare_data()
    assert pl.read_parquet(tmp_path / "zarr_frames.parquet")["date"].to_list()[0] == date(
        2020, 1, 2
    )


def test_setup_filters_physical_timelines_without_scanning_zarr(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    _write_metadata(tmp_path, [1])
    pl.DataFrame(
        {
            "sample_id": [1, 1],
            "sensor": ["s1", "s2"],
            "date": [date(2020, 1, 1), date(2020, 1, 2)],
            "zarr_id": [3, 7],
        }
    ).write_parquet(tmp_path / "zarr_frames.parquet")

    monkeypatch.setattr(
        "src.data.components.legacy_zarr.load_frames_from_zarr",
        lambda *args, **kwargs: pytest.fail("setup scanned Zarr metadata"),
    )
    module = DISFORDataModule(
        data_root=tmp_path,
        sensors=["s2"],
        days_before=0,
        years_context=0,
        days_context=0,
        image_size=8,
        s2_interpolation_mode="bicubic",
        no_disturbance_class_id=10,
        disturbance_label_id_map={},
    )
    module.setup("fit")

    assert module.frames is not None
    assert module.frames.to_dicts() == [
        {
            "sample_id": 1,
            "sensor": "s2",
            "date": date(2020, 1, 2),
            "t": 7,
            "orbit": None,
            "direction": None,
        }
    ]
    assert module.data_train is not None
    assert [str(sensor) for sensor in module.data_train.sensors] == ["s2"]
    assert module.data_train.image_size == 8
    assert module.data_train.s2_interpolation_mode == "bicubic"


def test_setup_uses_explicit_splits_path(tmp_path: Path) -> None:
    _write_metadata(tmp_path, [1, 2])
    _write_frame_index(tmp_path, [1, 2])
    alternate_splits = tmp_path / "splits_legacy.parquet"
    pl.DataFrame(
        {
            "sample_id": [1, 2],
            "fold_id": [0, 0],
            "split": ["val", "train"],
        }
    ).write_parquet(alternate_splits)
    module = DISFORDataModule(
        data_root=tmp_path,
        splits_path=alternate_splits,
        no_disturbance_class_id=10,
        disturbance_label_id_map={},
        days_before=0,
        years_context=0,
        days_context=0,
    )

    module.setup("validate")

    assert module.splits is not None
    assert module.splits.filter(pl.col("split") == "val")["sample_id"].to_list() == [1]
    assert module.data_val is not None
    assert module.data_val.frames["sample_id"].unique().to_list() == [1]


def test_non_windowed_dataloaders_use_expected_collate(tmp_path: Path) -> None:
    _write_metadata(tmp_path, [1])
    _write_frame_index(tmp_path, [1])
    group = zarr.open_group(tmp_path / "patches" / "1.zarr", mode="w")
    group.create_array("s1", data=np.array([1], dtype=np.int16).reshape(1, 1, 1, 1))
    full_timeseries_module = DISFORDataModule(
        data_root=tmp_path,
        sensors=["s1"],
        dataset_kind="full_timeseries",
        s2_interpolation_mode="bicubic",
        no_disturbance_class_id=10,
        disturbance_label_id_map={},
        batch_size=1,
        num_workers=0,
        importance_sampling_alpha=0.0,
    )
    full_timeseries_module.setup("fit")

    full_timeseries_batch = next(iter(full_timeseries_module.train_dataloader()))

    assert isinstance(full_timeseries_batch, FullTimeSeriesBatch)
    assert full_timeseries_module.data_train.s2_interpolation_mode == "bicubic"
    assert full_timeseries_batch.sample_ids.tolist() == [1]
    assert full_timeseries_batch.sensors["s1"].values[:, :, 0, 0, 0].tolist() == [[1.0]]

    single_image_module = DISFORDataModule(
        data_root=tmp_path,
        sensors=["s1"],
        dataset_kind="single_image",
        s2_interpolation_mode="bicubic",
        no_disturbance_class_id=10,
        disturbance_label_id_map={},
        batch_size=1,
        num_workers=0,
        importance_sampling_alpha=0.0,
    )
    single_image_module.setup("fit")

    single_image_batch = next(iter(single_image_module.train_dataloader()))

    assert isinstance(single_image_batch, SingleImageBatch)
    assert single_image_module.data_train.s2_interpolation_mode == "bicubic"
    assert single_image_batch.sample_ids.tolist() == [1]
    assert single_image_batch.sensors == ["s1"]
    assert single_image_batch.values[:, 0, 0, 0].tolist() == [1.0]
    assert single_image_batch.targets.disturbance_ids.tolist() == [10]


@pytest.mark.parametrize("enabled", [False, True])
def test_legacy_cloud_filter_preserves_s1_and_original_s2_indices(
    tmp_path: Path, monkeypatch: MonkeyPatch, enabled: bool
) -> None:
    _write_metadata(tmp_path, [1])
    dates = [date(2020, 1, day) for day in range(1, 5)]
    pl.DataFrame(
        {
            "sample_id": [1] * 5,
            "sensor": ["s1", "s2", "s2", "s2", "s2"],
            "date": [dates[0], *dates],
            "zarr_id": [0, 0, 1, 2, 3],
        }
    ).write_parquet(tmp_path / "zarr_frames.parquet")
    pl.DataFrame(
        {
            "sample_id": [1] * 4,
            "sensor": ["s2_10m"] * 4,
            "date": dates,
            "cloud_frac": [49.0, 50.0, 80.0, 90.0],
            "is_clear": [False, False, True, False],
        }
    ).write_parquet(tmp_path / "frames.parquet")
    module = DISFORDataModule(
        data_root=tmp_path,
        no_disturbance_class_id=10,
        disturbance_label_id_map={211: 0},
        s2_legacy_cloud_filter=enabled,
    )
    monkeypatch.setattr(module, "_make_dataset", lambda split, *, training=False: None)
    module.setup("fit")

    assert module.frames is not None
    assert module.frames.filter(pl.col("sensor") == "s1")["t"].to_list() == [0]
    assert module.frames.filter(pl.col("sensor") == "s2")["t"].to_list() == (
        [0, 2] if enabled else [0, 1, 2, 3]
    )

    if enabled:
        pl.read_parquet(tmp_path / "frames.parquet").head(3).write_parquet(
            tmp_path / "frames.parquet"
        )
        module.frames = None
        with pytest.raises(ValueError, match="quality metadata for every S2 frame"):
            module.setup("fit")
