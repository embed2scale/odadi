from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import rumi
import torch
from conftest import SyntheticRelease

from src.data.components.dense_dataset import DenseTimeSeriesDataset
from src.data.components.disfor_dataset import DisforDataset
from src.data.components.layout import load_frame_index, patch_dir
from src.data.components.legacy_frames import load_legacy_frame_index
from src.data.components.release_convert import ConvertConfig
from src.data.components.rumi_store import RUMI_HEADERS_FILENAME, is_rumi_dataset
from src.data.components.sensors import SensorType
from src.data.disfor_datamodule import DISFORDataModule


def _roots(synthetic_release: SyntheticRelease) -> tuple[Path, Path]:
    """Return the legacy Zarr root and the size-252 patch store of the release root."""
    return synthetic_release.zarr_root, synthetic_release.release_root


def _zarr_frames(zarr_root: Path) -> pl.DataFrame:
    return load_legacy_frame_index(zarr_root)


def _rumi_frames(release_root: Path) -> pl.DataFrame:
    return load_frame_index(release_root)


def _store(release_root: Path, size: int = 252) -> Path:
    return patch_dir(release_root, size)


def test_converter_writes_valid_georeferenced_cubes(synthetic_release: SyntheticRelease) -> None:
    zarr_root, release_root = _roots(synthetic_release)

    assert is_rumi_dataset(_store(release_root))
    assert not is_rumi_dataset(zarr_root)
    assert (_store(release_root) / RUMI_HEADERS_FILENAME).is_file()

    info = rumi.info(source=_store(release_root) / "101" / "s2_20m.rumi")
    assert info.shape == (30, 6, 126, 126)
    assert info.crs == 32632
    assert info.transform == (20.0, 0.0, 500000.0, 0.0, -20.0, 5600000.0)
    info = rumi.info(source=_store(release_root, 12) / "101" / "s2_20m.rumi")
    assert info.shape == (30, 6, 6, 6)
    assert info.transform == (20.0, 0.0, 501200.0, 0.0, -20.0, 5598800.0)


@pytest.mark.parametrize("image_size", [None, 6, 1])
@pytest.mark.parametrize("cache_sensor_timelines", [False, True])
def test_windowed_dataset_exact_parity(
    synthetic_release: SyntheticRelease,
    image_size: int | None,
    cache_sensor_timelines: bool,
) -> None:
    zarr_root, rumi_root = _roots(synthetic_release)

    common = {
        "sensors": [SensorType.S1, SensorType.S2],
        "days_before": 30,
        "years_context": 1,
        "days_context": 20,
        "disturbance_label_id_map": {211: 0},
        "no_disturbance_class_id": 1,
        "image_size": image_size,
        "cache_sensor_timelines": cache_sensor_timelines,
        "normalization_stats": {
            "s1": {"mean": [0.0, 10.0], "std": [100.0, 200.0]},
            "s2": {"mean": 1000.0, "std": 500.0},
        },
    }

    zarr_ds = DisforDataset(
        data_root=zarr_root,
        frames=_zarr_frames(zarr_root),
        labels=pl.read_parquet(zarr_root / "labels.parquet"),
        **common,
    )
    rumi_ds = DisforDataset(
        data_root=_store(rumi_root),
        frames=_rumi_frames(rumi_root),
        labels=pl.read_parquet(rumi_root / "labels.parquet"),
        **common,
    )

    assert len(zarr_ds) == len(rumi_ds) > 0
    for idx in [0, len(zarr_ds) // 2, len(zarr_ds) - 1]:
        z_item = zarr_ds[idx]
        r_item = rumi_ds[idx]
        z_sample, r_sample = z_item["sample"], r_item["sample"]
        assert z_item["target"] == r_item["target"]
        assert z_sample.sample_id == r_sample.sample_id
        assert z_sample.target_date == r_sample.target_date
        for sensor in ("s1", "s2"):
            z_series = z_sample.sensors[sensor]
            r_series = r_sample.sensors[sensor]
            assert z_series.recent.dates == r_series.recent.dates
            assert torch.equal(z_series.recent.values, r_series.recent.values)
            assert len(z_series.yearly) == len(r_series.yearly)
            for zy, ry in zip(z_series.yearly, r_series.yearly, strict=True):
                assert zy.dates == ry.dates
                assert torch.equal(zy.values, ry.values)


@pytest.mark.parametrize("image_size", [None, 1])
@pytest.mark.parametrize("training", [True, False])
def test_dense_dataset_exact_parity(
    synthetic_release: SyntheticRelease,
    image_size: int | None,
    training: bool,
) -> None:
    zarr_root, rumi_root = _roots(synthetic_release)

    common = {
        "sensors": [SensorType.S1, SensorType.S2],
        "disturbance_label_id_map": {211: 0},
        "no_disturbance_class_id": 1,
        "window_years": 2.0,
        "warmup_years": 1.0,
        "t_end": 30,
        "training": training,
        "image_size": image_size,
    }

    zarr_ds = DenseTimeSeriesDataset(
        data_root=zarr_root,
        frames=_zarr_frames(zarr_root),
        labels=pl.read_parquet(zarr_root / "labels.parquet"),
        **common,
    )
    rumi_ds = DenseTimeSeriesDataset(
        data_root=_store(rumi_root),
        frames=_rumi_frames(rumi_root),
        labels=pl.read_parquet(rumi_root / "labels.parquet"),
        **common,
    )

    assert len(zarr_ds) == len(rumi_ds) > 0
    for idx in range(len(zarr_ds)):
        torch.manual_seed(1234 + idx)
        z_sample = zarr_ds[idx]
        torch.manual_seed(1234 + idx)
        r_sample = rumi_ds[idx]

        assert z_sample.sample_id == r_sample.sample_id
        assert torch.equal(z_sample.dates, r_sample.dates)
        assert torch.equal(z_sample.sensor_ids, r_sample.sensor_ids)
        assert torch.equal(z_sample.sensor_indices, r_sample.sensor_indices)
        assert torch.equal(z_sample.supervision_mask, r_sample.supervision_mask)
        for sensor in ("s1", "s2"):
            assert z_sample.sensors[sensor].dates == r_sample.sensors[sensor].dates
            assert torch.equal(z_sample.sensors[sensor].values, r_sample.sensors[sensor].values)


@pytest.mark.parametrize("dataset_kind", ["windowed", "dense_timeseries"])
def test_datamodule_works_with_rumi_and_spawn_workers(
    synthetic_release: SyntheticRelease,
    dataset_kind: str,
) -> None:
    zarr_root, rumi_root = _roots(synthetic_release)

    dm = DISFORDataModule(
        data_root=rumi_root,
        patch_size=252,
        sensors=["s1", "s2"],
        dataset_kind=dataset_kind,
        days_before=30,
        years_context=1,
        days_context=20,
        window_years=2.0,
        warmup_years=1.0,
        t_end=25,
        epoch_multiplier=1,
        batch_size=32,
        num_workers=2,
        pin_memory=False,
        persistent_workers=False,
        disturbance_label_id_map={211: 0},
        no_disturbance_class_id=1,
        normalization_stats={
            "s1": {"mean": [0.0, 10.0], "std": [100.0, 200.0]},
            "s2": {"mean": 1000.0, "std": 500.0},
        },
        rumi_device="cpu",
    )
    dm.prepare_data()
    dm.setup("fit")

    train_batches = list(dm.train_dataloader())
    val_batches = list(dm.val_dataloader())
    assert len(train_batches) > 0
    assert len(val_batches) > 0


def test_datamodule_rejects_rebuild_frames_on_rumi(synthetic_release: SyntheticRelease) -> None:
    zarr_root, rumi_root = _roots(synthetic_release)

    dm = DISFORDataModule(
        data_root=rumi_root,
        patch_size=252,
        sensors=["s1", "s2"],
        rebuild_frames=True,
        disturbance_label_id_map={211: 0},
        no_disturbance_class_id=1,
    )
    with pytest.raises(ValueError, match="rebuild"):
        dm.prepare_data()


def test_single_image_and_full_timeseries_exact_parity(
    synthetic_release: SyntheticRelease,
) -> None:
    from src.data.components.timeline_dataset import FullTimeSeriesDataset, SingleImageDataset

    zarr_root, rumi_root = _roots(synthetic_release)

    z_frames = _zarr_frames(zarr_root)
    r_frames = _rumi_frames(rumi_root)
    labels = pl.read_parquet(zarr_root / "labels.parquet")

    z_single = SingleImageDataset(
        data_root=zarr_root,
        frames=z_frames,
        labels=labels,
        disturbance_label_id_map={211: 0},
        no_disturbance_class_id=1,
        sensors=[SensorType.S2],
        image_size=6,
    )
    r_single = SingleImageDataset(
        data_root=_store(rumi_root),
        frames=r_frames,
        labels=labels,
        disturbance_label_id_map={211: 0},
        no_disturbance_class_id=1,
        sensors=[SensorType.S2],
        image_size=6,
    )
    assert len(z_single) == len(r_single) > 0
    z_item, r_item = z_single[0], r_single[0]
    assert z_item["target"] == r_item["target"]
    zs, rs = z_item["sample"], r_item["sample"]
    assert zs.sample_id == rs.sample_id and zs.date == rs.date
    assert torch.equal(zs.values, rs.values)

    z_full = FullTimeSeriesDataset(
        data_root=zarr_root,
        frames=z_frames,
        labels=labels,
        sensors=[SensorType.S1, SensorType.S2],
        image_size=1,
    )
    r_full = FullTimeSeriesDataset(
        data_root=_store(rumi_root),
        frames=r_frames,
        labels=labels,
        sensors=[SensorType.S1, SensorType.S2],
        image_size=1,
    )
    assert len(z_full) == len(r_full) == 2
    zf, rf = z_full[0]["sample"], r_full[0]["sample"]
    for sensor in ("s1", "s2"):
        assert zf.sensors[sensor].dates == rf.sensors[sensor].dates
        assert torch.equal(zf.sensors[sensor].values, rf.sensors[sensor].values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU stream prefetch")
@pytest.mark.parametrize("dataset_kind", ["windowed", "dense_timeseries"])
def test_datamodule_cuda_stream_prefetch_parity(
    synthetic_release: SyntheticRelease, dataset_kind: str
) -> None:
    from src.data.components.rumi_store import CudaStreamPrefetchLoader

    zarr_root, rumi_root = _roots(synthetic_release)

    common = {
        "data_root": rumi_root,
        "patch_size": 252,
        "sensors": ["s1", "s2"],
        "dataset_kind": dataset_kind,
        "days_before": 30,
        "years_context": 1,
        "days_context": 20,
        "window_years": 2.0,
        "warmup_years": 1.0,
        "t_end": 25,
        "epoch_multiplier": 1,
        "batch_size": 2,
        "num_workers": 0,
        "pin_memory": False,
        "persistent_workers": False,
        "disturbance_label_id_map": {211: 0},
        "no_disturbance_class_id": 1,
        "normalization_stats": {
            "s1": {"mean": [0.0, 10.0], "std": [100.0, 200.0]},
            "s2": {"mean": 1000.0, "std": 500.0},
        },
    }
    dm_cpu = DISFORDataModule(**common, rumi_device="cpu")
    dm_gpu = DISFORDataModule(**common)  # default rumi_device="auto" selects GPU when available
    dm_cpu.prepare_data()
    dm_cpu.setup("fit")
    dm_gpu.prepare_data()
    dm_gpu.setup("fit")

    val_loader_gpu = dm_gpu.val_dataloader()
    assert isinstance(val_loader_gpu, CudaStreamPrefetchLoader)

    cpu_batches = list(dm_cpu.val_dataloader())
    gpu_batches = list(val_loader_gpu)
    torch.cuda.synchronize()
    assert len(cpu_batches) == len(gpu_batches) > 0

    for cb, gb in zip(cpu_batches, gpu_batches, strict=True):
        if dataset_kind == "windowed":
            assert gb.samples.sample_ids.is_cuda
            assert gb.targets.disturbance_ids.is_cuda
            for sensor in ("s1", "s2"):
                g_val = gb.samples.sensors[sensor].recent.values
                assert g_val.is_cuda
                assert torch.allclose(
                    cb.samples.sensors[sensor].recent.values, g_val.cpu(), atol=1e-5
                )
        else:
            assert gb.dates.is_cuda
            assert gb.valid_mask.is_cuda
            assert gb.targets.disturbance_ids.is_cuda
            for sensor in ("s1", "s2"):
                g_val = gb.sensors[sensor].values
                assert g_val.is_cuda
                assert torch.allclose(cb.sensors[sensor].values, g_val.cpu(), atol=1e-5)

    # Verify early break shuts down producer thread cleanly without hanging
    for _ in dm_gpu.train_dataloader():
        break

    # Verify num_workers > 4 emits a contention warning on dataloader creation and wires through
    dm_warn = DISFORDataModule(**{**common, "num_workers": 8, "prefetch_factor": 3})
    dm_warn.prepare_data()
    dm_warn.setup("fit")
    with pytest.warns(UserWarning, match="more than 4 threads"):
        warn_loader = dm_warn.val_dataloader()
    assert isinstance(warn_loader, CudaStreamPrefetchLoader)
    assert warn_loader.fetch_workers == 8
    assert warn_loader.prefetch_batches == 3


def test_missing_sensor_frames_load_as_empty_series(synthetic_release: SyntheticRelease) -> None:
    zarr_root, rumi_root = _roots(synthetic_release)
    no_s2_101 = ~((pl.col("sample_id") == 101) & (pl.col("sensor") == "s2"))
    common = {
        "labels": pl.read_parquet(zarr_root / "labels.parquet"),
        "sensors": [SensorType.S1, SensorType.S2],
        "days_before": 30,
        "years_context": 1,
        "days_context": 20,
        "disturbance_label_id_map": {211: 0},
        "no_disturbance_class_id": 1,
    }
    z_ds = DisforDataset(
        data_root=zarr_root, frames=_zarr_frames(zarr_root).filter(no_s2_101), **common
    )
    r_ds = DisforDataset(
        data_root=_store(rumi_root), frames=_rumi_frames(rumi_root).filter(no_s2_101), **common
    )
    z_sample = z_ds[0]["sample"]
    r_sample = r_ds[0]["sample"]
    assert z_sample.sample_id == r_sample.sample_id == 101
    assert r_sample.sensors["s2"].recent.values.shape == z_sample.sensors["s2"].recent.values.shape
    assert r_sample.sensors["s2"].recent.values.shape == (0, 12, 252, 252)


def test_convert_rejects_identical_source_and_output(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must differ"):
        ConvertConfig(source_root=tmp_path, output_root=tmp_path, work_dir=tmp_path / "work")


def test_datamodule_cpu_mode_ignores_rumi_device_env(
    synthetic_release: SyntheticRelease, monkeypatch: pytest.MonkeyPatch
) -> None:
    zarr_root, rumi_root = _roots(synthetic_release)
    monkeypatch.setenv("RUMI_DEVICE", "cuda:0")

    dm = DISFORDataModule(
        data_root=rumi_root,
        patch_size=252,
        sensors=["s1", "s2"],
        dataset_kind="windowed",
        days_before=30,
        years_context=1,
        days_context=20,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        disturbance_label_id_map={211: 0},
        no_disturbance_class_id=1,
        normalization_stats={
            "s1": {"mean": [0.0, 10.0], "std": [100.0, 200.0]},
            "s2": {"mean": 1000.0, "std": 500.0},
        },
        rumi_device="cpu",
    )
    dm.prepare_data()
    dm.setup("fit")
    batch = next(iter(dm.val_dataloader()))
    assert not batch.samples.sensors["s1"].recent.values.is_cuda


def test_datamodule_auto_respects_cpu_trainer_device(
    synthetic_release: SyntheticRelease,
) -> None:
    from types import SimpleNamespace

    from src.data.components.rumi_store import CpuRumiDataLoader

    zarr_root, rumi_root = _roots(synthetic_release)
    dm = DISFORDataModule(
        data_root=rumi_root,
        patch_size=252,
        sensors=["s1", "s2"],
        dataset_kind="windowed",
        days_before=30,
        years_context=1,
        days_context=20,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        disturbance_label_id_map={211: 0},
        no_disturbance_class_id=1,
        rumi_device="auto",
    )
    dm.trainer = SimpleNamespace(
        world_size=1,
        strategy=SimpleNamespace(root_device=torch.device("cpu")),
    )  # type: ignore[assignment]
    dm.prepare_data()
    dm.setup("fit")
    loader = dm.val_dataloader()
    assert isinstance(loader, CpuRumiDataLoader)


def test_orbit_minus_one_does_not_match_null_orbits(synthetic_release: SyntheticRelease) -> None:
    zarr_root = synthetic_release.zarr_root
    frames = _zarr_frames(zarr_root)
    # Put orbit=None on a context-only S1 row (before years_context) and orbit=-1 on a target row
    s1_rows = frames.filter((pl.col("sample_id") == 101) & (pl.col("sensor") == "s1")).sort("date")
    target_date = s1_rows["date"][-1]
    context_date = s1_rows["date"][0]
    frames = frames.with_columns(
        pl.when(
            (pl.col("sample_id") == 101)
            & (pl.col("sensor") == "s1")
            & (pl.col("date") == target_date)
        )
        .then(pl.lit(-1))
        .when(
            (pl.col("sample_id") == 101)
            & (pl.col("sensor") == "s1")
            & (pl.col("date") == context_date)
        )
        .then(pl.lit(None))
        .otherwise(pl.col("orbit"))
        .alias("orbit")
    )
    ds = DisforDataset(
        data_root=zarr_root,
        frames=frames,
        labels=pl.read_parquet(zarr_root / "labels.parquet"),
        sensors=[SensorType.S1],
        days_before=900,
        years_context=1,
        days_context=20,
        match_target_orbit=True,
        disturbance_label_id_map={211: 0},
        no_disturbance_class_id=1,
    )
    sample = ds.load_sample_for_date(
        sample_id=101, target_date=target_date, target_sensor="s1", target_orbit=-1
    )
    assert context_date not in sample.sensors["s1"].recent.dates
    assert target_date in sample.sensors["s1"].recent.dates


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_prefetch_loader_lightning_ddp_and_deterministic_dense(
    synthetic_release: SyntheticRelease,
) -> None:
    from lightning.pytorch.utilities.data import _update_dataloader
    from torch.utils.data.distributed import DistributedSampler

    from src.data.components.rumi_store import CudaStreamPrefetchLoader

    zarr_root, rumi_root = _roots(synthetic_release)

    dm = DISFORDataModule(
        data_root=rumi_root,
        patch_size=252,
        sensors=["s1", "s2"],
        dataset_kind="dense_timeseries",
        window_years=2.0,
        warmup_years=1.0,
        t_end=25,
        epoch_multiplier=4,
        batch_size=2,
        num_workers=4,
        prefetch_factor=2,
        pin_memory=False,
        persistent_workers=False,
        disturbance_label_id_map={211: 0},
        no_disturbance_class_id=1,
    )
    dm.prepare_data()
    dm.setup("fit")
    loader = dm.train_dataloader()
    assert isinstance(loader, CudaStreamPrefetchLoader)

    # 1. Verify Lightning _update_dataloader reconstructs CudaStreamPrefetchLoader with DistributedSampler
    rank0_sampler = DistributedSampler(loader.dataset, num_replicas=2, rank=0, shuffle=False)
    rank1_sampler = DistributedSampler(loader.dataset, num_replicas=2, rank=1, shuffle=False)
    rank0_loader = _update_dataloader(loader, rank0_sampler)
    rank1_loader = _update_dataloader(loader, rank1_sampler)
    assert isinstance(rank0_loader, CudaStreamPrefetchLoader)
    assert rank0_loader.device == loader.device
    assert rank0_loader.prefetch_batches == 2
    assert rank0_loader.fetch_workers == 4
    assert len(list(rank0_loader)) + len(list(rank1_loader)) == len(loader)

    # 2. Verify seeded dense sampling is deterministic under multi-threaded fetch_workers=4
    torch.manual_seed(12345)
    run_a = [b.dates.cpu() for b in rank0_loader]
    torch.manual_seed(12345)
    run_b = [b.dates.cpu() for b in rank0_loader]
    assert len(run_a) == len(run_b) > 0
    for da, db in zip(run_a, run_b, strict=True):
        assert torch.equal(da, db)


def test_cpu_rumi_dataloader_does_not_leak_device_override_across_yield(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.data.components.rumi_store import CpuRumiDataLoader, _resolve_rumi_device

    monkeypatch.setenv("RUMI_DEVICE", "cuda:0")
    seen_during_getitem: list[str | None] = []

    class _ProbeDataset(torch.utils.data.Dataset[int]):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> int:
            seen_during_getitem.append(_resolve_rumi_device(None))
            return idx

    loader = CpuRumiDataLoader(_ProbeDataset(), batch_size=1, num_workers=0)
    it = iter(loader)
    assert _resolve_rumi_device(None) == "cuda:0"
    assert next(it).tolist() == [0]
    assert _resolve_rumi_device(None) == "cuda:0"
    assert seen_during_getitem == [None]
    it.close()
    assert _resolve_rumi_device(None) == "cuda:0"
