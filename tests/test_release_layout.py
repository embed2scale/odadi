from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import textwrap
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import rumi
import torch
import yaml
import zarr
from conftest import SYNTHETIC_SAMPLES, SYNTHETIC_TRANSFORM, SyntheticRelease
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.data.components.layout import (
    SOURCE_PATCH_SIZE,
    TIMELINE_SCHEMA,
    array_scale,
    compact_splits,
    crop_offset_10m,
    crop_transform,
    crop_window,
    load_frame_index,
    load_splits,
    load_timeline,
    patch_dir,
    resolve_patch_root,
    select_model_frames,
    validate_patch_size,
)
from src.data.components.legacy_frames import load_legacy_frame_index
from src.data.components.patch_store import open_patch_group
from src.data.components.release_convert import (
    ConvertConfig,
    check_input_ids,
    convert,
    done_sizes,
    shard_sample_ids,
    verify_sample,
)
from src.data.components.rumi_store import clear_rumi_store_cache, load_rumi_array
from src.data.components.sensors import SensorType, SensorWithGSD
from src.data.components.timeline_dataset import FullTimeSeriesDataset
from src.data.disfor_datamodule import DISFORDataModule

ARRAYS = list(SensorWithGSD)
FULL_CENTER = {10: 126, 20: 63, 60: 21}
FIXTURES = Path(__file__).parent / "fixtures" / "release_configs"


# --- crop rule -------------------------------------------------------------------------


@pytest.mark.parametrize("size", [1, 12, 120, 132, 240, 252])
@pytest.mark.parametrize("array_name", ARRAYS)
def test_crop_keeps_annotation_at_half_the_size(size: int, array_name: SensorWithGSD) -> None:
    scale = array_scale(array_name)
    offset, length = crop_window(size, array_name)
    assert length == (1 if size == 1 else size // scale)
    assert 0 <= offset and offset + length <= SOURCE_PATCH_SIZE // scale
    # The pixel at index length // 2 is the full-patch pixel holding the annotation.
    assert offset + length // 2 == FULL_CENTER[scale * 10]
    # The crop starts on a 60 m pixel edge (except the single-pixel version).
    if size != 1:
        assert crop_offset_10m(size, array_name) % 6 == 0
    # Every resolution crops the same 10 m footprint.
    if size != 1:
        assert offset * scale == (SOURCE_PATCH_SIZE - size) // 2


@pytest.mark.parametrize(
    ("size", "expected"),
    [(252, (126, 63, 21)), (132, (66, 33, 11)), (1, (0, 0, 0))],
)
def test_contract_centre_indices(size: int, expected: tuple[int, int, int]) -> None:
    lengths = [crop_window(size, name)[1] for name in ("s2_10m", "s2_20m", "s2_60m")]
    assert tuple(length // 2 for length in lengths) == expected
    assert crop_window(132, "s2_10m") == (60, 132)
    assert crop_window(132, "s2_20m") == (30, 66)
    assert crop_window(132, "s2_60m") == (10, 22)
    assert crop_window(132, "s2_scl") == (30, 66)


@pytest.mark.parametrize("size", [0, 6, 126, 130, 253, 264, -12])
def test_invalid_patch_sizes_are_rejected(size: int) -> None:
    with pytest.raises(ValueError, match="multiple of 12"):
        validate_patch_size(size)
    with pytest.raises(TypeError):
        validate_patch_size(True)


@pytest.mark.parametrize("size", [1, 12, 120, 132, 252])
@pytest.mark.parametrize("array_name", ARRAYS)
def test_crop_transform_places_annotation_in_centre_pixel(
    size: int, array_name: SensorWithGSD
) -> None:
    transform = crop_transform(SYNTHETIC_TRANSFORM, size, array_name)
    a, b, c, d, e, f = transform
    scale = array_scale(array_name)
    assert (a, b, d, e) == (10.0 * scale, 0.0, 0.0, -10.0 * scale)
    # Centre of the annotated 10 m pixel [126, 126] of the source patch.
    x = SYNTHETIC_TRANSFORM[2] + 126.5 * 10
    y = SYNTHETIC_TRANSFORM[5] - 126.5 * 10
    col = math.floor((x - c) / a)
    row = math.floor((y - f) / e)
    _, length = crop_window(size, array_name)
    assert (row, col) == (length // 2, length // 2)


def test_crop_transform_values() -> None:
    x0, y0 = SYNTHETIC_TRANSFORM[2], SYNTHETIC_TRANSFORM[5]
    assert crop_transform(SYNTHETIC_TRANSFORM, 252, "s2_60m") == (60, 0, x0, 0, -60, y0)
    assert crop_transform(SYNTHETIC_TRANSFORM, 120, "s2_20m") == (
        20,
        0,
        x0 + 660,
        0,
        -20,
        y0 - 660,
    )
    assert crop_transform(SYNTHETIC_TRANSFORM, 1, "s2_60m") == (
        60,
        0,
        x0 + 1260,
        0,
        -60,
        y0 - 1260,
    )


# --- frame selection and splits ---------------------------------------------------------


def _timeline(rows: list[dict[str, object]]) -> pl.DataFrame:
    frame = pl.DataFrame(rows)
    missing = [name for name in TIMELINE_SCHEMA if name not in frame.columns]
    return (
        frame.with_columns(pl.lit(None, dtype=TIMELINE_SCHEMA[n]).alias(n) for n in missing)
        .select(list(TIMELINE_SCHEMA))
        .cast(TIMELINE_SCHEMA)
    )


def test_select_model_frames_rules() -> None:
    d1, d2 = date(2020, 1, 1), date(2020, 1, 2)
    timeline = _timeline(
        [
            {"sample_id": 1, "sensor": "s1", "t": 0, "date": d1, "orbit": 88},
            {"sample_id": 1, "sensor": "s1", "t": 1, "date": d1, "orbit": 15},
            {"sample_id": 1, "sensor": "s1", "t": 2, "date": d2, "orbit": 15},
            {"sample_id": 1, "sensor": "s1", "t": 3, "date": d2, "orbit": 15},
            {"sample_id": 1, "sensor": "s2", "t": 0, "date": d1, "has_spectral": True,
             "cloud_frac": 60.0, "is_clear": False},
            {"sample_id": 1, "sensor": "s2", "t": 1, "date": d2, "has_spectral": False,
             "cloud_frac": 0.0, "is_clear": True},
            {"sample_id": 2, "sensor": "s2", "t": 0, "date": d1, "has_spectral": True,
             "cloud_frac": 10.0, "is_clear": True},
        ]
    )  # fmt: skip
    frames = select_model_frames(timeline)
    assert frames.select("sample_id", "sensor", "t").rows() == [
        (1, "s1", 1),
        (1, "s1", 2),
        (1, "s2", 0),
        (2, "s2", 0),
    ]
    legacy = select_model_frames(timeline, legacy_cloud_filter=True)
    assert legacy.select("sample_id", "sensor", "t").rows() == [
        (1, "s1", 1),
        (1, "s1", 2),
        (2, "s2", 0),
    ]


def test_compact_splits_round_trip(synthetic_release: SyntheticRelease) -> None:
    long = pl.read_parquet(synthetic_release.zarr_root / "splits.parquet")
    compact = compact_splits(long)
    assert compact.rows() == [(101, 1), (102, 0)]
    path = synthetic_release.release_root / "splits.parquet"
    assert pl.read_parquet(path).equals(compact)
    assert load_splits(path).equals(
        long.cast({"sample_id": pl.Int64, "fold_id": pl.Int64}).sort(["sample_id", "fold_id"])
    )
    with pytest.raises(ValueError, match="exactly one fold"):
        compact_splits(long.filter(~((pl.col("sample_id") == 101) & (pl.col("split") == "val"))))


# --- converter --------------------------------------------------------------------------


def test_release_root_tables(synthetic_release: SyntheticRelease) -> None:
    root = synthetic_release.release_root
    timeline = load_timeline(root)
    for _, rows in timeline.group_by(["sample_id", "sensor"]):
        rows = rows.sort("t")
        assert rows["t"].to_list() == list(range(rows.height))
        assert rows["date"].is_sorted()
    s2 = timeline.filter(pl.col("sensor") == "s2")
    assert s2.filter(~pl.col("has_spectral")).height == 3 * len(SYNTHETIC_SAMPLES)
    assert timeline.filter(pl.col("sensor") == "s1").height == 40 * len(SYNTHETIC_SAMPLES)
    geometry = pl.read_parquet(root / "patch_geometry.parquet")
    # No annotation-derived column: the window comes from the user's labels.
    assert geometry.columns == ["sample_id", "crs", "transform", "mgrs_tile"]
    assert geometry["sample_id"].to_list() == sorted(SYNTHETIC_SAMPLES)
    assert geometry["transform"].to_list()[0] == SYNTHETIC_TRANSFORM
    assert not (root / "labels.parquet").samefile(synthetic_release.zarr_root / "labels.parquet")
    for size in (252, 12, 1):
        headers = pl.read_parquet(patch_dir(root, size) / "rumi_headers.parquet")
        assert headers.height == 5 * len(SYNTHETIC_SAMPLES)
        assert set(headers["array_name"]) == {"s1", "s2_10m", "s2_20m", "s2_60m", "s2_scl"}
    # Nothing but the contract files lands in the release root.
    assert sorted(path.name for path in root.iterdir()) == [
        "labels.parquet",  # written by the test, as prepare_labels would
        "patch_geometry.parquet",
        "patches",
        "samples.parquet",  # idem
        "splits.parquet",
        "timeline.parquet",
    ]


def test_release_frame_index_matches_legacy_index(synthetic_release: SyntheticRelease) -> None:
    release = load_frame_index(synthetic_release.release_root)
    legacy = load_legacy_frame_index(synthetic_release.zarr_root)
    columns = ["sample_id", "sensor", "date", "orbit", "direction"]
    assert (
        release.select(columns).sort(columns[:3]).equals(legacy.select(columns).sort(columns[:3]))
    )


def test_converter_resumes_and_verify_catches_swapped_files(
    tmp_path: Path, synthetic_release: SyntheticRelease
) -> None:
    root = tmp_path / "release"
    shutil.copytree(synthetic_release.release_root, root)
    work = tmp_path / "work"
    shutil.copytree(synthetic_release.work_dir, work)
    config = ConvertConfig(
        source_root=synthetic_release.zarr_root,
        output_root=root,
        work_dir=work,
        sizes=(252, 12, 1),
    )
    target = patch_dir(root, 252) / "101" / "s1.rumi"
    before = target.stat().st_mtime_ns
    convert(config, [101])
    assert target.stat().st_mtime_ns == before
    assert done_sizes(work, 101) == {252, 12, 1}

    other = patch_dir(root, 252) / "102" / "s1.rumi"
    swapped = tmp_path / "swap.rumi"
    shutil.move(target, swapped)
    shutil.move(other, target)
    shutil.move(swapped, other)
    errors = verify_sample(config, 101)
    assert errors and all("252 s1" in error for error in errors)
    assert verify_sample(config, 102)


def test_converter_adds_a_size_without_rewriting_others(
    tmp_path: Path, synthetic_release: SyntheticRelease
) -> None:
    root = tmp_path / "release"
    shutil.copytree(synthetic_release.release_root, root)
    work = tmp_path / "work"
    shutil.copytree(synthetic_release.work_dir, work)
    target = patch_dir(root, 252) / "101" / "s1.rumi"
    before = target.stat().st_mtime_ns
    config = ConvertConfig(
        source_root=synthetic_release.zarr_root,
        output_root=root,
        work_dir=work,
        sizes=(252, 24),
    )
    convert(config, [101])
    assert done_sizes(work, 101) == {252, 12, 1, 24}
    assert target.stat().st_mtime_ns == before
    info = rumi.info(source=patch_dir(root, 24) / "101" / "s2_60m.rumi")
    assert info.shape == (30, 2, 4, 4)


def test_check_input_ids_and_shards(tmp_path: Path, synthetic_release: SyntheticRelease) -> None:
    zarr_root = synthetic_release.zarr_root
    assert check_input_ids(zarr_root, SYNTHETIC_SAMPLES) == sorted(SYNTHETIC_SAMPLES)
    assert check_input_ids(zarr_root, SYNTHETIC_SAMPLES, only=[102]) == [102]
    with pytest.raises(ValueError, match="differ"):
        check_input_ids(zarr_root, [101, 102, 103])
    with pytest.raises(ValueError, match="not DISFOR samples"):
        check_input_ids(zarr_root, SYNTHETIC_SAMPLES, only=[7])
    assert shard_sample_ids(range(10), 1, 3) == [1, 4, 7]
    assert sorted(sum((shard_sample_ids(range(10), i, 3) for i in range(3)), [])) == list(range(10))
    with pytest.raises(ValueError):
        shard_sample_ids(range(10), 3, 3)


# --- loader -----------------------------------------------------------------------------


def _zarr_centre_series(zarr_root: Path, sample_id: int, array: str) -> dict[date, np.ndarray]:
    group = zarr.open_group(zarr_root / "patches" / f"{sample_id}.zarr", mode="r")
    source = "s1" if array == "s1" else "s2_scl"
    dates = [date.fromisoformat(value) for value in group[source].attrs["dates"]]
    values = np.asarray(group[array][:])
    if values.ndim == 3:
        values = values[:, None]
    centre = values.shape[-1] // 2
    series: dict[date, list[np.ndarray]] = {}
    for k, day in enumerate(dates):
        series.setdefault(day, []).append(values[k, :, centre, centre])
    return series


@pytest.mark.parametrize("size", [252, 12, 1])
def test_rumi_arrays_hold_zarr_centre_pixel(size: int, synthetic_release: SyntheticRelease) -> None:
    store = resolve_patch_root(synthetic_release.release_root, size)
    timeline = load_timeline(synthetic_release.release_root)
    for sample_id in SYNTHETIC_SAMPLES:
        with open_patch_group(store, sample_id) as group:
            for array in ("s1", "s2_10m", "s2_20m", "s2_60m", "s2_scl"):
                sensor = "s1" if array == "s1" else "s2"
                rows = timeline.filter(
                    (pl.col("sample_id") == sample_id) & (pl.col("sensor") == sensor)
                ).sort("t")
                values = load_rumi_array(group, array_name=array, time_indices=None, dtype=None)
                centre = values.shape[-1] // 2
                expected = _zarr_centre_series(synthetic_release.zarr_root, sample_id, array)
                for t, day in enumerate(rows["date"].to_list()):
                    pixel = values[t, :, centre, centre].numpy()
                    assert any(np.array_equal(pixel, candidate) for candidate in expected[day])


def _datamodule(root: Path, size: int, **kwargs: object) -> DISFORDataModule:
    return DISFORDataModule(
        data_root=root,
        patch_size=size,
        sensors=["s1", "s2"],
        dataset_kind="full_timeseries",
        no_disturbance_class_id=10,
        disturbance_label_id_map={},
        normalization_stats=None,
        num_workers=0,
        rumi_device="cpu",
        **kwargs,
    )


def test_loader_returns_same_centre_series_for_every_size(
    synthetic_release: SyntheticRelease,
) -> None:
    series: dict[int, dict[int, dict[str, torch.Tensor]]] = {}
    for size in (252, 12, 1):
        module = _datamodule(synthetic_release.release_root, size)
        module.prepare_data()
        module.setup("validate")
        assert module.store_root == patch_dir(synthetic_release.release_root, size)
        dataset = FullTimeSeriesDataset(
            data_root=module.store_root,
            frames=module.frames,
            labels=module.labels,
            sensors=[SensorType.S1, SensorType.S2],
        )
        series[size] = {}
        for sample_id in SYNTHETIC_SAMPLES:
            sample = dataset.load_sample(sample_id)
            series[size][sample_id] = {}
            for sensor, timeseries in sample.sensors.items():
                values = timeseries.values
                centre = values.shape[-1] // 2
                series[size][sample_id][sensor] = values[:, :, centre, centre]
                series[size][sample_id][f"{sensor}_dates"] = timeseries.dates
    legacy = load_legacy_frame_index(synthetic_release.zarr_root)
    for sample_id in SYNTHETIC_SAMPLES:
        group = zarr.open_group(
            synthetic_release.zarr_root / "patches" / f"{sample_id}.zarr", mode="r"
        )
        for sensor, arrays, s2_bands in (
            ("s1", ["s1"], None),
            # Band order B01..B12: the 10 m bands sit at positions 1, 2, 3 and 7.
            ("s2", ["s2_10m"], [1, 2, 3, 7]),
        ):
            rows = legacy.filter(
                (pl.col("sample_id") == sample_id) & (pl.col("sensor") == sensor)
            ).sort("date")
            expected = torch.as_tensor(
                np.asarray(group[arrays[0]][:])[rows["t"].to_list(), :, 126, 126],
                dtype=torch.float32,
            )
            for size in (252, 12, 1):
                got = series[size][sample_id][sensor]
                if s2_bands is not None:
                    got = got[:, s2_bands]
                assert series[size][sample_id][f"{sensor}_dates"] == rows["date"].to_list()
                assert torch.equal(got, expected), (sample_id, sensor, size)


def test_loader_skips_samples_missing_from_a_partial_download(
    tmp_path: Path, synthetic_release: SyntheticRelease
) -> None:
    root = tmp_path / "partial"
    shutil.copytree(synthetic_release.release_root, root)
    shutil.rmtree(patch_dir(root, 12) / "101")
    module = _datamodule(root, 12)
    with pytest.warns(UserWarning, match="1 of 2 samples"):
        module.setup("validate")
    assert module.frames["sample_id"].unique().to_list() == [102]
    shutil.rmtree(patch_dir(root, 12) / "102")
    clear_rumi_store_cache()  # the header catalog is cached per process
    with pytest.raises(FileNotFoundError, match="No sample"):
        _datamodule(root, 12).setup("validate")


def test_datamodule_picks_the_only_downloaded_size(
    tmp_path: Path, synthetic_release: SyntheticRelease
) -> None:
    with pytest.raises(ValueError, match=r"holds patch sizes \[1, 12, 252\]"):
        _datamodule(synthetic_release.release_root, None)  # type: ignore[arg-type]
    root = tmp_path / "one_size"
    shutil.copytree(synthetic_release.release_root, root)
    shutil.rmtree(patch_dir(root, 252))
    shutil.rmtree(patch_dir(root, 1))
    module = _datamodule(root, None)  # type: ignore[arg-type]
    assert module.store_root == patch_dir(root, 12)
    module.prepare_data()
    module.setup("validate")
    assert len(module.data_val) == len(SYNTHETIC_SAMPLES) // 2


def test_datamodule_rejects_unknown_fold_and_empty_split(
    tmp_path: Path, synthetic_release: SyntheticRelease
) -> None:
    module = _datamodule(synthetic_release.release_root, 12, fold_id=7)
    module.prepare_data()
    with pytest.raises(ValueError, match="fold_id=7 is not a fold"):
        module.setup("validate")
    root = tmp_path / "partial"
    shutil.copytree(synthetic_release.release_root, root)
    splits = pl.read_parquet(root / "splits.parquet")
    val_ids = splits.filter(pl.col("fold_id") == 0)["sample_id"].to_list()
    for sample_id in val_ids:
        shutil.rmtree(patch_dir(root, 12) / str(sample_id))
    module = _datamodule(root, 12, fold_id=0)
    module.prepare_data()
    with pytest.warns(UserWarning, match="val split of fold 0 has no sample"):
        module.setup("validate")
    assert len(module.data_val) == 0


def test_datamodule_needs_labels_and_a_size_that_exists(
    tmp_path: Path, synthetic_release: SyntheticRelease
) -> None:
    with pytest.raises(FileNotFoundError, match="not available"):
        _datamodule(synthetic_release.release_root, 132)
    with pytest.raises(ValueError, match="data_root"):
        _datamodule(None, 252)  # type: ignore[arg-type]
    root = tmp_path / "nolabels"
    shutil.copytree(synthetic_release.release_root, root)
    (root / "labels.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="prepare_labels"):
        _datamodule(root, 252).prepare_data()


def test_rumi_path_never_imports_zarr(synthetic_release: SyntheticRelease) -> None:
    code = textwrap.dedent(
        f"""
        import sys
        sys.modules["zarr"] = None  # any `import zarr` now raises ImportError
        sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
        from src.data.disfor_datamodule import DISFORDataModule
        from src.data.components.layout import load_official_timeline
        from src.utils.saved_prediction_eval import load_official_s2_frames
        for kind in ("full_timeseries", "windowed", "dense_timeseries"):
            module = DISFORDataModule(
                data_root={str(synthetic_release.release_root)!r},
                patch_size=1,
                sensors=["s1", "s2"],
                dataset_kind=kind,
                no_disturbance_class_id=10,
                disturbance_label_id_map={{}},
                normalization_stats=None,
                num_workers=0,
                rumi_device="cpu",
                days_before=30,
                years_context=0,
                window_years=2.0,
                warmup_years=1.0,
                t_end=20,
            )
            module.prepare_data()
            module.setup("validate")
            assert len(module.data_val) > 0
            module.data_val[0]
        assert load_official_timeline({str(synthetic_release.release_root)!r}).height
        assert load_official_s2_frames({str(synthetic_release.release_root)!r}).height
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONWARNINGS": "ignore"},
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("ok")


# --- exported model configs --------------------------------------------------------------


@pytest.mark.parametrize("model", ["gru-universat-s2", "gru-mlp-raw-s2"])
def test_exported_model_configs_load(model: str, synthetic_release: SyntheticRelease) -> None:
    block = yaml.safe_load((FIXTURES / f"{model}.data.yaml").read_text())["data"]
    assert block["data_root"] is None  # private paths are removed from the export
    for key in ("rebuild_frames", "s2_legacy_cloud_filter"):
        assert key in block
    config = OmegaConf.create(block)
    module = instantiate(
        config, data_root=str(synthetic_release.release_root), patch_size=252, num_workers=0
    )
    assert isinstance(module, DISFORDataModule)
    assert module.patch_size == 252
    if model == "gru-mlp-raw-s2":
        module.prepare_data()
        module.setup("validate")
        assert module.data_val is not None and len(module.data_val) == 1
        sample = module.data_val[0]
        assert sample.sensors["s2"].values.shape[1:] == (12, 1, 1)
