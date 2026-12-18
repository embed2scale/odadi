from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import torch
import zarr

import src.data.components.disfor_dataset as disfor_dataset_module
from src.data.components.collate import collate_disfor
from src.data.components.disfor_dataset import DisforDataset
from src.data.components.sample import Sample
from src.data.components.sensors import SensorType
from src.data.components.timeline_dataset import FullTimeSeriesDataset
from src.data.embeddings.metadata import EMBEDDING_DATASET_FORMAT


def _empty_labels() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "sample_id": pl.Int64,
            "period_idx": pl.Int64,
            "label": pl.Int64,
            "start": pl.Date,
            "end_evidence": pl.Date,
            "end_validity": pl.Date,
            "is_event": pl.Boolean,
        }
    )


def _modify_shared_embedding(dataset: DisforDataset) -> None:
    assert dataset._shared_embeddings is not None
    assert dataset._shared_embeddings.is_shared()
    dataset._shared_embeddings[0] = 42


@pytest.mark.parametrize("storage_dtype", [np.float16, np.float32])
def test_shared_embedding_cache_preserves_windows_and_shares_spawned_storage(
    tmp_path: Path,
    storage_dtype: type[np.floating],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1, 1, 2, 2] * 2,
            "sensor": ["s2"] * 4 + ["s1"] * 4,
            "date": [date(2020, 1, 1), date(2020, 1, 2)] * 4,
            "t": [0, 1] * 4,
        }
    )
    for sample_id in (1, 2):
        group = zarr.open_group(tmp_path / "patches" / f"{sample_id}.zarr", mode="w")
        group.attrs["data_kind"] = EMBEDDING_DATASET_FORMAT
        for sensor, channels in (("s1", 2), ("s2", 3)):
            values = (np.arange(2 * 2 * channels * 9) / 7 * sample_id).astype(storage_dtype)
            group.create_array(sensor, data=values.reshape(2, 2, channels, 3, 3))
    dataset = DisforDataset(
        data_root=tmp_path,
        frames=frames,
        labels=_empty_labels(),
        no_disturbance_class_id=10,
        sensors=[SensorType.S1, SensorType.S2],
        days_before=1,
        years_context=0,
        num_views=2,
        image_size=1,
    )
    baseline = [
        dataset.load_sample_for_date(
            sample_id=sample_id, target_date=target_date, view_index=view_index
        )
        for sample_id in (1, 2)
        for target_date in ("2020-01-02", "2020-02-01")
        for view_index in (0, 1)
    ]
    dataset.prepare_shared_embedding_cache()
    assert dataset._shared_embeddings is not None
    assert (
        dataset._shared_embeddings.dtype == torch.from_numpy(np.empty(0, dtype=storage_dtype)).dtype
    )
    assert dataset._shared_embeddings.is_shared()

    def unexpected_store_open(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Shared-cache reads must not open patch stores.")

    monkeypatch.setattr(disfor_dataset_module, "open_patch_group", unexpected_store_open)
    cached = [
        dataset.load_sample_for_date(
            sample_id=sample_id, target_date=target_date, view_index=view_index
        )
        for sample_id in (1, 2)
        for target_date in ("2020-01-02", "2020-02-01")
        for view_index in (0, 1)
    ]
    for expected, actual in zip(baseline, cached, strict=True):
        for sensor in ("s1", "s2"):
            assert actual.sensors[sensor].recent.values.dtype == torch.float32
            torch.testing.assert_close(
                actual.sensors[sensor].recent.values,
                expected.sensors[sensor].recent.values,
                rtol=0,
                atol=0,
            )
    worker = torch.multiprocessing.get_context("spawn").Process(
        target=_modify_shared_embedding, args=(dataset,)
    )
    worker.start()
    worker.join(timeout=30)
    assert worker.exitcode == 0
    assert dataset._shared_embeddings[0] == 42


@pytest.mark.parametrize("image_size", [1, 251, 252])
def test_disfor_dataset_keeps_label_pixel_at_center_across_image_sizes(
    tmp_path: Path,
    image_size: int,
) -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1],
            "sensor": ["s1"],
            "date": [date(2020, 2, 1)],
            "t": [0],
        }
    )
    patch_store = zarr.open_group(tmp_path / "patches" / "1.zarr", mode="w")
    image = np.zeros((1, 1, 252, 252), dtype=np.int16)
    image[0, 0, 126, 126] = 1
    patch_store.create_array(
        "s1",
        data=image,
    )
    dataset = DisforDataset(
        data_root=tmp_path,
        frames=frames,
        labels=_empty_labels(),
        no_disturbance_class_id=10,
        sensors=[SensorType.S1],
        days_before=0,
        years_context=0,
        days_context=0,
        image_size=image_size,
    )

    sample = dataset.load_sample_for_date(sample_id=1, target_date="2020-02-01")
    empty_sample = dataset.load_sample_for_date(sample_id=1, target_date="2030-02-01")

    values = sample.sensors["s1"].recent.values
    label_row = image_size // 2
    label_column = image_size // 2
    assert values.shape == (1, 1, image_size, image_size)
    assert values[0, 0, label_row, label_column] == 1.0
    assert values.sum() == 1.0
    assert empty_sample.sensors["s1"].recent.values.shape == (
        0,
        1,
        image_size,
        image_size,
    )


def test_disfor_dataset_can_cache_complete_cropped_timeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1, 1, 1],
            "sensor": ["s1", "s1", "s1"],
            "date": [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)],
            "t": [0, 1, 2],
        }
    )
    patch_store = zarr.open_group(tmp_path / "patches" / "1.zarr", mode="w")
    patch_store.create_array(
        "s1",
        data=np.array([10, 20, 30], dtype=np.int16).reshape(3, 1, 1, 1),
    )
    loaded_id_lists: list[list[int]] = []
    original_loader = disfor_dataset_module.load_sensor_arrays

    def recording_loader(**kwargs: Any) -> torch.Tensor:
        loaded_id_lists.append(list(kwargs["time_indices"]))
        return original_loader(**kwargs)

    monkeypatch.setattr(disfor_dataset_module, "load_sensor_arrays", recording_loader)
    dataset = DisforDataset(
        data_root=tmp_path,
        frames=frames,
        labels=_empty_labels(),
        no_disturbance_class_id=10,
        sensors=[SensorType.S1],
        days_before=1,
        years_context=0,
        days_context=0,
        image_size=1,
        cache_sensor_timelines=True,
    )

    first = dataset.load_sample_for_date(sample_id=1, target_date="2020-01-02")
    second = dataset.load_sample_for_date(sample_id=1, target_date="2020-01-03")

    assert loaded_id_lists == [[0, 1, 2]]
    assert first.sensors["s1"].recent.values[:, 0, 0, 0].tolist() == [10.0, 20.0]
    assert second.sensors["s1"].recent.values[:, 0, 0, 0].tolist() == [20.0, 30.0]


def test_load_sample_for_date_returns_sensor_timeseries_with_dates(tmp_path: Path) -> None:
    transformed_samples: list[Sample] = []

    def transform(sample: Sample) -> Sample:
        transformed_samples.append(sample)
        return sample

    frames = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 1, 1, 1, 1, 1],
            "sensor": ["s1", "s1", "s1", "s1", "s1", "s2", "s2", "s2"],
            "date": [
                date(2021, 6, 1),
                date(2021, 6, 10),
                date(2020, 6, 9),
                date(2020, 6, 11),
                date(2019, 6, 10),
                date(2021, 6, 5),
                date(2020, 6, 10),
                date(2019, 6, 10),
            ],
            "t": [3, 4, 1, 2, 0, 2, 1, 0],
        }
    ).reverse()
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [10],
            "start": [date(2019, 1, 1)],
            "end_evidence": [date(2021, 12, 31)],
            "end_validity": [date(2021, 12, 31)],
            "is_event": [False],
        }
    )
    patch_store = zarr.open_group(tmp_path / "patches" / "1.zarr", mode="w")
    patch_store.create_array(
        "s1",
        data=np.array([10, 9, 11, 1, 10], dtype=np.int16).reshape(5, 1, 1, 1),
    )
    patch_store.create_array(
        "s2_10m",
        data=np.tile(np.array([3, 4, 5], dtype=np.uint16).reshape(3, 1, 1, 1), (1, 4, 1, 1)),
    )
    patch_store.create_array(
        "s2_20m",
        data=np.tile(np.array([3, 4, 5], dtype=np.uint16).reshape(3, 1, 1, 1), (1, 6, 1, 1)),
    )
    patch_store.create_array(
        "s2_60m",
        data=np.tile(np.array([3, 4, 5], dtype=np.uint16).reshape(3, 1, 1, 1), (1, 2, 1, 1)),
    )

    dataset = DisforDataset(
        data_root=tmp_path,
        frames=frames,
        labels=labels,
        no_disturbance_class_id=10,
        sensors=[SensorType.S1, SensorType.S2],
        days_before=10,
        years_context=2,
        days_context=2,
        transform=transform,
    )

    selectable_rows = dataset.selectable_frames.select("sample_id", "date", "sensor", "t").rows()
    assert selectable_rows == sorted(selectable_rows)
    assert set(dataset.frames_by_sample) == {1}

    sample = dataset.load_sample_for_date(sample_id=1, target_date="2021-06-10")

    assert sample.sample_id == 1
    assert len(transformed_samples) == 1
    assert transformed_samples[0] is sample
    assert sample.target_date == date(2021, 6, 10)
    assert sorted(sample.sensors) == ["s1", "s2"]
    assert sample.sensors["s1"].recent.dates == [date(2021, 6, 1), date(2021, 6, 10)]
    assert sample.sensors["s1"].recent.values.shape == (2, 1, 1, 1)
    assert sample.sensors["s1"].recent.values.dtype == torch.float32
    assert sample.sensors["s1"].recent.values[:, 0, 0, 0].tolist() == [1.0, 10.0]
    assert sample.sensors["s1"].yearly[0].dates == [date(2020, 6, 9), date(2020, 6, 11)]
    assert sample.sensors["s1"].yearly[0].values[:, 0, 0, 0].tolist() == [9.0, 11.0]
    assert sample.sensors["s1"].yearly[1].dates == [date(2019, 6, 10)]
    assert sample.sensors["s2"].recent.dates == [date(2021, 6, 5)]
    assert sample.sensors["s2"].recent.values.shape == (1, 12, 1, 1)
    assert sample.sensors["s2"].yearly[0].dates == [date(2020, 6, 10)]
    assert sample.sensors["s2"].yearly[1].dates == [date(2019, 6, 10)]

    dataset.years_context = 3
    sample_with_empty_year = dataset.load_sample_for_date(sample_id=1, target_date="2021-06-10")
    assert sample_with_empty_year.sensors["s1"].yearly[2].dates == []
    assert sample_with_empty_year.sensors["s1"].yearly[2].values.shape == (0, 1, 1, 1)
    dataset.years_context = 2

    empty_sample = dataset.load_sample_for_date(sample_id=1, target_date="2030-06-10")
    assert empty_sample.sensors["s1"].recent.dates == []
    assert empty_sample.sensors["s1"].recent.values.shape == (0, 1, 1, 1)
    assert [series.dates for series in empty_sample.sensors["s1"].yearly] == [[], []]


def test_windowed_dataset_supports_asymmetric_yearly_context_and_target_sensors(
    tmp_path: Path,
) -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1] * 7,
            "sensor": ["s1", "s1", "s1", "s1", "s1", "s2", "s2"],
            "date": [
                date(2021, 6, 10),
                date(2020, 4, 10),
                date(2020, 4, 11),
                date(2020, 6, 10),
                date(2020, 6, 11),
                date(2021, 6, 9),
                date(2021, 6, 10),
            ],
            "t": [4, 0, 1, 2, 3, 0, 1],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [10],
            "start": [date(2019, 1, 1)],
            "end_evidence": [date(2021, 12, 31)],
            "end_validity": [date(2021, 12, 31)],
            "is_event": [False],
        }
    )
    patch_store = zarr.open_group(tmp_path / "patches" / "1.zarr", mode="w")
    patch_store.create_array(
        "s1",
        data=np.arange(5, dtype=np.int16).reshape(5, 1, 1, 1),
    )
    patch_store.create_array(
        "s2_10m",
        data=np.ones((2, 4, 1, 1), dtype=np.uint16),
    )
    patch_store.create_array(
        "s2_20m",
        data=np.ones((2, 6, 1, 1), dtype=np.uint16),
    )
    patch_store.create_array(
        "s2_60m",
        data=np.ones((2, 2, 1, 1), dtype=np.uint16),
    )
    dataset = DisforDataset(
        data_root=tmp_path,
        frames=frames,
        labels=labels,
        no_disturbance_class_id=10,
        sensors=[SensorType.S1, SensorType.S2],
        target_sensors=[SensorType.S1],
        days_before=0,
        years_context=1,
        days_context=15,
        days_context_before=60,
        days_context_after=0,
        yearly_window_closed="left",
    )

    assert set(dataset.selectable_frames["sensor"].to_list()) == {"s1"}
    sample = dataset.load_sample_for_date(
        sample_id=1,
        target_date=date(2021, 6, 10),
        target_sensor="s1",
    )
    assert sample.sensors["s1"].recent.dates == [date(2021, 6, 10)]
    assert sample.sensors["s1"].yearly[0].dates == [
        date(2020, 4, 11),
    ]


def test_windowed_dataset_matches_s1_context_to_target_orbit_and_direction(
    tmp_path: Path,
) -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1] * 5,
            "sensor": ["s1"] * 5,
            "date": [
                date(2021, 6, 10),
                date(2020, 6, 9),
                date(2020, 6, 8),
                date(2020, 6, 7),
                date(2020, 4, 10),
            ],
            "t": [0, 1, 2, 3, 4],
            "orbit": [12, 12, 34, 12, 12],
            "direction": [
                "ASCENDING",
                "ASCENDING",
                "ASCENDING",
                "DESCENDING",
                "ASCENDING",
            ],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [10],
            "start": [date(2019, 1, 1)],
            "end_evidence": [date(2021, 12, 31)],
            "end_validity": [date(2021, 12, 31)],
            "is_event": [False],
        }
    )
    patch_store = zarr.open_group(tmp_path / "patches" / "1.zarr", mode="w")
    patch_store.create_array(
        "s1",
        data=np.array([100, 10, 20, 30, 5], dtype=np.int16).reshape(5, 1, 1, 1),
    )
    dataset = DisforDataset(
        data_root=tmp_path,
        frames=frames,
        labels=labels,
        no_disturbance_class_id=10,
        sensors=[SensorType.S1],
        target_sensors=[SensorType.S1],
        match_target_orbit=True,
        days_before=0,
        years_context=1,
        days_context=60,
        days_context_before=60,
        days_context_after=0,
        yearly_window_closed="left",
    )

    item = dataset[0]
    sample = item["sample"]
    batch = collate_disfor([item])

    assert sample.target_orbit == 12
    assert sample.target_direction == "ASCENDING"
    assert sample.sensors["s1"].recent.dates == [date(2021, 6, 10)]
    assert sample.sensors["s1"].yearly[0].dates == [date(2020, 6, 9)]
    assert sample.sensors["s1"].yearly[0].values[:, 0, 0, 0].tolist() == [10.0]
    assert batch.samples.target_orbits == [12]
    assert batch.samples.target_directions == ["ASCENDING"]


def test_load_sample_reconstructs_and_normalizes_s2_at_10m(tmp_path: Path) -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1],
            "sensor": ["s2"],
            "date": [date(2021, 1, 1)],
            "t": [0],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [10],
            "start": [date(2020, 1, 1)],
            "end_evidence": [date(2021, 12, 31)],
            "end_validity": [date(2021, 12, 31)],
            "is_event": [False],
        }
    )
    patch_store = zarr.open_group(tmp_path / "patches" / "1.zarr", mode="w")
    patch_store.create_array(
        "s2_10m",
        data=np.full((1, 4, 4, 4), 10, dtype=np.uint16),
    )
    s2_20m = np.zeros((1, 6, 2, 2), dtype=np.uint16)
    s2_20m[:, 0] = np.array([[10, 14], [18, 22]], dtype=np.uint16)
    patch_store.create_array(
        "s2_20m",
        data=s2_20m,
    )
    patch_store.create_array(
        "s2_60m",
        data=np.full((1, 2, 1, 1), 14, dtype=np.uint16),
    )
    dataset = DisforDataset(
        data_root=tmp_path,
        frames=frames,
        labels=labels,
        no_disturbance_class_id=10,
        sensors=[SensorType.S2],
        days_before=0,
        years_context=0,
        days_context=0,
        normalization_stats={"s2": {"mean": 10.0, "std": 2.0}},
    )

    sample = dataset.load_sample_for_date(sample_id=1, target_date="2021-01-01")

    values = sample.sensors["s2"].recent.values
    assert values.shape == (1, 12, 4, 4)
    assert torch.all(values[:, [1, 2, 3, 7]] == 0)
    assert values[0, 4].tolist() == [
        [0.0, 0.5, 1.5, 2.0],
        [1.0, 1.5, 2.5, 3.0],
        [3.0, 3.5, 4.5, 5.0],
        [4.0, 4.5, 5.5, 6.0],
    ]
    assert torch.all(values[:, [0, 9]] == 2)

    empty_sample = dataset.load_sample_for_date(sample_id=1, target_date="2030-01-01")
    assert empty_sample.sensors["s2"].recent.dates == []
    assert empty_sample.sensors["s2"].recent.values.shape == (0, 12, 4, 4)


def test_full_timeseries_dataset_loads_complete_chronological_sensor_series(
    tmp_path: Path,
) -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1, 1, 1],
            "sensor": ["s1", "s1", "s2"],
            "date": [date(2021, 1, 5), date(2021, 1, 1), date(2021, 1, 3)],
            "t": [1, 0, 0],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [10],
            "start": [date(2021, 1, 1)],
            "end_evidence": [date(2021, 1, 5)],
            "end_validity": [date(2021, 1, 5)],
            "is_event": [False],
        }
    )
    patch_store = zarr.open_group(tmp_path / "patches" / "1.zarr", mode="w")
    patch_store.create_array(
        "s1",
        data=np.array([100, 200], dtype=np.int16).reshape(2, 1, 1, 1),
    )
    patch_store.create_array(
        "s2_10m",
        data=np.full((1, 4, 1, 1), 10, dtype=np.uint16),
    )
    patch_store.create_array(
        "s2_20m",
        data=np.full((1, 6, 1, 1), 20, dtype=np.uint16),
    )
    patch_store.create_array(
        "s2_60m",
        data=np.full((1, 2, 1, 1), 60, dtype=np.uint16),
    )

    dataset = FullTimeSeriesDataset(
        data_root=tmp_path,
        frames=frames,
        labels=labels,
        sensors=[SensorType.S1, SensorType.S2],
        normalization_stats={
            "s1": {"mean": 100.0, "std": 100.0},
            "s2": {"mean": 0.0, "std": 10.0},
        },
    )

    item = dataset[0]["sample"]

    assert item.sample_id == 1
    assert item.sensors["s1"].dates == [date(2021, 1, 1), date(2021, 1, 5)]
    assert item.sensors["s1"].values[:, 0, 0, 0].tolist() == [0.0, 1.0]
    assert item.sensors["s2"].dates == [date(2021, 1, 3)]
    assert item.sensors["s2"].values.shape == (1, 12, 1, 1)
    assert item.labels[0]["label"] == 10


def test_load_sample_loads_scaled_center_patch_for_s2(tmp_path: Path) -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1],
            "sensor": ["s2"],
            "date": [date(2021, 1, 1)],
            "t": [0],
        }
    )
    labels = _empty_labels()
    patch_store = zarr.open_group(tmp_path / "patches" / "1.zarr", mode="w")
    patch_store.create_array(
        "s2_10m",
        data=np.tile(np.arange(16, dtype=np.uint16).reshape(1, 1, 4, 4), (1, 4, 1, 1)),
    )
    patch_store.create_array(
        "s2_20m",
        data=np.tile(np.arange(100, 109, dtype=np.uint16).reshape(1, 1, 3, 3), (1, 6, 1, 1)),
    )
    patch_store.create_array(
        "s2_60m",
        data=np.full((1, 2, 1, 1), 200, dtype=np.uint16),
    )
    dataset = DisforDataset(
        data_root=tmp_path,
        frames=frames,
        labels=labels,
        no_disturbance_class_id=10,
        sensors=[SensorType.S2],
        days_before=0,
        years_context=0,
        days_context=0,
        image_size=2,
    )

    sample = dataset.load_sample_for_date(sample_id=1, target_date="2021-01-01")

    values = sample.sensors["s2"].recent.values
    assert values.shape == (1, 12, 2, 2)
    assert values[0, 1].tolist() == [[5.0, 6.0], [9.0, 10.0]]
    assert values[0, 4].tolist() == [[104.0, 104.0], [104.0, 104.0]]
    assert torch.all(values[:, [0, 9]] == 200)
