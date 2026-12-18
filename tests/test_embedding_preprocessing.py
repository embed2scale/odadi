from __future__ import annotations

import json
import zipfile
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import pytest
import torch
import zarr
from conftest import SyntheticRelease
from scripts.operational_eval import _compute_evaluation_starts, _load_official_timeline
from zarr.storage import ZipStore

from src.data.components.disfor_dataset import load_sensor_arrays
from src.data.components.patch_store import open_patch_group
from src.data.components.rumi_store import (
    RUMI_HEADERS_FILENAME,
    is_rumi_dataset,
)
from src.data.components.sensors import SensorType
from src.data.disfor_datamodule import DISFORDataModule
from src.data.embeddings.base import IdentityEmbeddingExtractor
from src.data.embeddings.preprocessing import (
    preprocess_embedding_dataset,
)


def _write_source_dataset(root: Path) -> None:
    sample_ids = [1, 2]
    pl.DataFrame(
        {
            "sample_id": sample_ids,
            "fold_id": [0, 0],
            "split": ["train", "val"],
        }
    ).write_parquet(root / "splits.parquet")
    pl.DataFrame(
        {
            "sample_id": sample_ids,
            "period_idx": [0, 0],
            "label": [10, 10],
            "start": [date(2019, 1, 1)] * 2,
            "end_evidence": [date(2021, 12, 31)] * 2,
            "end_validity": [date(2021, 12, 31)] * 2,
            "is_event": [False, False],
        }
    ).write_parquet(root / "labels.parquet")
    pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 2, 2, 2],
            "sensor": ["s1", "s1", "s2", "s1", "s1", "s2"],
            "date": [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 1)] * 2,
            "zarr_id": [0, 1, 0, 0, 1, 0],
            "orbit": [1, 1, None, 1, 1, None],
            "direction": ["ascending", "ascending", None, "ascending", "ascending", None],
        }
    ).write_parquet(root / "zarr_frames.parquet")

    for sample_id in sample_ids:
        group = zarr.open_group(root / "patches" / f"{sample_id}.zarr", mode="w")
        group.attrs.update({"lat": 60.0, "lon": 25.0})
        rows, columns = np.indices((7, 7))
        spatial = rows * 10 + columns + sample_id * 100
        values = np.stack(
            [
                np.stack((spatial, spatial + 1_000)),
                np.stack((spatial + 10_000, spatial + 11_000)),
            ]
        ).astype(np.int16)
        array = group.create_array("s1", data=values)
        array.attrs.update(
            {
                "dates": ["2020-01-01", "2020-01-02"],
                "orbits": [1, 1],
                "directions": ["ascending", "ascending"],
            }
        )
        s2_10m = np.broadcast_to(
            np.arange(4, dtype=np.uint16)[None, :, None, None],
            (1, 4, 7, 7),
        ).copy()
        s2_20m = np.broadcast_to(
            np.arange(10, 16, dtype=np.uint16)[None, :, None, None],
            (1, 6, 4, 4),
        ).copy()
        s2_60m = np.broadcast_to(
            np.arange(20, 22, dtype=np.uint16)[None, :, None, None],
            (1, 2, 2, 2),
        ).copy()
        group.create_array("s2_10m", data=s2_10m)
        group.create_array("s2_20m", data=s2_20m)
        group.create_array("s2_60m", data=s2_60m)
        s2_scl = group.create_array("s2_scl", data=np.ones((1, 4, 4), dtype=np.uint8))
        s2_scl.attrs["dates"] = ["2020-01-01"]


@pytest.mark.parametrize("shared_cache", [False, True])
def test_identity_preprocessing_is_fold_independent_and_keeps_original_center(
    tmp_path: Path,
    shared_cache: bool,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_source_dataset(source)
    output = tmp_path / "embeddings"

    manifest_path = preprocess_embedding_dataset(
        source_root=source,
        output_dir=output,
        extractor=IdentityEmbeddingExtractor(input_size=3),
        sensors=["s1", "s2"],
        saved_patch_size=1,
        batch_size=1,
        device="cpu",
        storage_format="zarr",
        seed=7,
    )

    manifest = json.loads(manifest_path.read_text())
    assert manifest["output_dtype"] == "float16"
    assert manifest["storage_format"] == "zarr"
    assert "fold_id" not in manifest
    assert "splits" not in manifest
    assert manifest["num_samples"] == 2

    train_store = ZipStore(output / "patches" / "1.zarr.zip", mode="r")
    val_store = ZipStore(output / "patches" / "2.zarr.zip", mode="r")
    train_group = zarr.open_group(store=train_store, mode="r")
    val_group = zarr.open_group(store=val_store, mode="r")
    assert train_group["s1"].shape == (1, 2, 2, 1, 1)
    assert train_group["s1"].chunks == (1, 2, 2, 1, 1)
    assert train_group["s1"].shards == (1, 2, 2, 1, 1)
    with zipfile.ZipFile(output / "patches" / "1.zarr.zip") as archive:
        assert all(item.compress_type == zipfile.ZIP_STORED for item in archive.infolist())
        assert len([name for name in archive.namelist() if name.startswith("s1/c/")]) == 1
    assert train_group["s1"].dtype == np.dtype("float16")
    assert train_group["s2"].shape == (1, 1, 12, 1, 1)
    assert train_group["s2"].chunks == (1, 1, 12, 1, 1)
    assert train_group["s2"].shards == (1, 1, 12, 1, 1)
    assert val_group["s1"].shape == (1, 2, 2, 1, 1)
    assert val_group["s1"].shards == (1, 2, 2, 1, 1)
    offsets = [(item["x"], item["y"]) for item in train_group.attrs["view_offsets"]]
    assert offsets == [(0, 0)]
    assert val_group.attrs["view_offsets"] == [{"x": 0, "y": 0}]

    # Every shifted model window is re-anchored to the original source center.
    expected_center = np.array([[133, 1_133], [10_133, 11_133]], dtype=np.float32)
    stored = np.asarray(train_group["s1"][:, :, :, 0, 0])
    np.testing.assert_allclose(
        stored,
        np.broadcast_to(expected_center, stored.shape),
        rtol=0,
        atol=4,
    )
    val_store.close()
    train_store.close()

    module = DISFORDataModule(
        data_root=output,
        fold_id=0,
        sensors=["s1"],
        no_disturbance_class_id=10,
        disturbance_label_id_map={},
        days_before=0,
        years_context=0,
        days_context=0,
        normalization_stats=None,
        importance_sampling_alpha=0,
        num_workers=0,
        shared_embedding_cache=shared_cache,
        cache_sensor_timelines=shared_cache,
        test_split="val",
    )
    module.setup("fit")

    assert module.data_train is not None
    assert module.data_val is not None
    assert (module.data_train._shared_embeddings is not None) == shared_cache
    assert (module.data_val._shared_embeddings is not None) == shared_cache
    if shared_cache:
        assert not module.data_train.cache_sensor_timelines
        assert not module.data_val.cache_sensor_timelines
    assert len(module.data_train) == 2
    assert len(module.data_val) == 2
    first_view = module.data_train[0]["sample"].sensors["s1"].recent.values
    assert first_view.shape == (1, 2, 1, 1)
    module.setup("test")
    assert module.data_test is not None
    assert (module.data_test._shared_embeddings is not None) == shared_cache
    np.testing.assert_array_equal(
        module.data_test[0]["sample"].sensors["s1"].recent.values.numpy(),
        module.data_val[0]["sample"].sensors["s1"].recent.values.numpy(),
    )
    empty_test = module._make_dataset("test")
    assert len(empty_test) == 0
    assert empty_test._shared_embeddings is None


class _CropAwareExtractor(IdentityEmbeddingExtractor):
    def forward(
        self,
        images: torch.Tensor,
        *,
        sensor: str,
        dates: tuple[date, ...] | None = None,
        location: tuple[float, float] | None = None,
    ) -> torch.Tensor:
        return images + images[..., :1, :1]


@pytest.mark.parametrize("storage_format", ["rumi", "zarr"])
def test_random_offset_changes_context_but_is_independent_of_fold(
    tmp_path: Path, storage_format: Literal["rumi", "zarr"]
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_source_dataset(source)

    def embed(name: str, seed: int) -> torch.Tensor:
        output = tmp_path / name
        manifest = preprocess_embedding_dataset(
            source_root=source,
            output_dir=output,
            extractor=_CropAwareExtractor(input_size=3),
            sensors=["s1"],
            device="cpu",
            storage_format=storage_format,
            random_offset=1,
            seed=seed,
            output_dtype="float32",
        )
        assert json.loads(manifest.read_text())["random_offset"] == 1
        with open_patch_group(output, 1) as patch:
            return load_sensor_arrays(
                patch_store=patch,
                sensor=SensorType.S1,
                time_indices=[0],
                image_size=1,
            )

    shifted = embed("first", seed=0)
    splits_path = source / "splits.parquet"
    splits = pl.read_parquet(splits_path)
    splits.with_columns(
        pl.lit(1).alias("fold_id"),
        pl.col("split").replace({"train": "val", "val": "train"}),
    ).write_parquet(splits_path)
    torch.testing.assert_close(embed("another-fold", seed=0), shifted)

    # The fixture's source center is 133. Seed 0 shifts the top-left context
    # pixel to 132, while seed 1 leaves it at 122. The saved cell stays centered.
    assert shifted[0, 0, 0, 0].item() == 265
    assert embed("another-seed", seed=1)[0, 0, 0, 0].item() == 255


@pytest.mark.parametrize("destination_kind", ["same", "ancestor", "descendant"])
def test_preprocessing_rejects_overlapping_source_and_destination(
    tmp_path: Path,
    destination_kind: str,
) -> None:
    source = tmp_path / "datasets" / "source"
    source.mkdir(parents=True)
    destinations = {
        "same": source,
        "ancestor": source.parent,
        "descendant": source / "embeddings",
    }

    with pytest.raises(ValueError, match="must be disjoint directories"):
        preprocess_embedding_dataset(
            source_root=source,
            output_dir=destinations[destination_kind],
            extractor=IdentityEmbeddingExtractor(input_size=3),
            sensors=["s1"],
            device="cpu",
        )


def test_preprocessing_never_replaces_existing_destination(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "embeddings"
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("original\n")

    with pytest.raises(FileExistsError, match="destination already exists"):
        preprocess_embedding_dataset(
            source_root=source,
            output_dir=destination,
            extractor=IdentityEmbeddingExtractor(input_size=3),
            sensors=["s1"],
            device="cpu",
        )

    assert marker.read_text() == "original\n"


@pytest.mark.parametrize("shared_cache", [False, True])
@pytest.mark.parametrize("saved_patch_size", [1, 3])
@pytest.mark.parametrize("output_dtype", ["float16", "float32"])
def test_rumi_embedding_preprocessing_matches_zarr_across_datasets(
    tmp_path: Path,
    shared_cache: bool,
    saved_patch_size: int,
    output_dtype: str,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_source_dataset(source)
    pl.DataFrame(
        {
            "sample_id": [1, 2],
            "lat": [60.0, 60.0],
            "lon": [25.0, 25.0],
        }
    ).write_parquet(source / "samples.parquet")

    zarr_out = tmp_path / "emb_zarr"
    rumi_out = tmp_path / "emb_rumi"

    preprocess_embedding_dataset(
        source_root=source,
        output_dir=zarr_out,
        extractor=IdentityEmbeddingExtractor(input_size=3),
        sensors=["s1", "s2"],
        saved_patch_size=saved_patch_size,
        batch_size=1,
        device="cpu",
        output_dtype=output_dtype,
        storage_format="zarr",
    )
    rumi_manifest_path = preprocess_embedding_dataset(
        source_root=source,
        output_dir=rumi_out,
        extractor=IdentityEmbeddingExtractor(input_size=3),
        sensors=["s1", "s2"],
        saved_patch_size=saved_patch_size,
        batch_size=1,
        device="cpu",
        output_dtype=output_dtype,
    )

    manifest = json.loads(rumi_manifest_path.read_text())
    assert manifest["storage_format"] == "rumi"
    assert manifest["output_dtype"] == output_dtype
    assert is_rumi_dataset(rumi_out)
    assert (rumi_out / RUMI_HEADERS_FILENAME).is_file()
    assert (rumi_out / "patches" / "1" / "s1.rumi").is_file()
    assert (rumi_out / "patches" / "1" / "s2.rumi").is_file()

    # Check windowed + shared cache + center crop parity against Zarr embeddings
    common = dict(
        fold_id=0,
        sensors=["s1", "s2"],
        no_disturbance_class_id=10,
        disturbance_label_id_map={},
        days_before=1,
        years_context=0,
        days_context=0,
        image_size=1 if saved_patch_size == 3 else None,
        normalization_stats=None,
        importance_sampling_alpha=0,
        num_workers=0,
        shared_embedding_cache=shared_cache,
        rumi_device="cpu",
    )
    zarr_dm = DISFORDataModule(data_root=zarr_out, **common)
    rumi_dm = DISFORDataModule(data_root=rumi_out, **common)
    zarr_dm.prepare_data()
    rumi_dm.prepare_data()
    zarr_dm.setup("fit")
    rumi_dm.setup("fit")

    assert zarr_dm.data_train is not None and rumi_dm.data_train is not None
    assert (rumi_dm.data_train._shared_embeddings is not None) == shared_cache
    if shared_cache:
        expected_dtype = torch.float16 if output_dtype == "float16" else torch.float32
        assert rumi_dm.data_train._shared_embeddings is not None
        assert rumi_dm.data_train._shared_embeddings.dtype == expected_dtype
    assert len(rumi_dm.data_train) == len(zarr_dm.data_train)
    for idx in range(len(zarr_dm.data_train)):
        z_sample = zarr_dm.data_train[idx]["sample"]
        r_sample = rumi_dm.data_train[idx]["sample"]
        for sensor in ("s1", "s2"):
            torch.testing.assert_close(
                r_sample.sensors[sensor].recent.values,
                z_sample.sensors[sensor].recent.values,
                rtol=0,
                atol=0,
            )


def test_rumi_embeddings_from_release_source_match_legacy_zarr_source(
    tmp_path: Path, synthetic_release: SyntheticRelease
) -> None:
    outputs = {}
    for name, source in (
        ("release", synthetic_release.release_root),
        ("zarr", synthetic_release.zarr_root),
    ):
        outputs[name] = tmp_path / f"emb_{name}"
        preprocess_embedding_dataset(
            source_root=source,
            output_dir=outputs[name],
            extractor=IdentityEmbeddingExtractor(input_size=3),
            sensors=["s1", "s2"],
            saved_patch_size=1,
            batch_size=8,
            device="cpu",
            storage_format="rumi",
        )
        assert is_rumi_dataset(outputs[name])
        assert (outputs[name] / "timeline.parquet").is_file()
        assert not (outputs[name] / "zarr_frames.parquet").exists()

    # The release timeline carries the per-frame metadata into the embedding root.
    timeline = pl.read_parquet(outputs["release"] / "timeline.parquet")
    assert timeline.filter(pl.col("sensor") == "s2")["cloud_frac"].null_count() == 0
    assert timeline["t"].null_count() == 0

    for dataset_kind in ("windowed", "full_timeseries"):
        modules = {
            name: DISFORDataModule(
                data_root=root,
                fold_id=0,
                sensors=["s1", "s2"],
                dataset_kind=dataset_kind,
                no_disturbance_class_id=10,
                disturbance_label_id_map={},
                days_before=30,
                years_context=0,
                days_context=0,
                normalization_stats=None,
                num_workers=0,
                rumi_device="cpu",
            )
            for name, root in outputs.items()
        }
        for module in modules.values():
            module.setup("fit")
        direct, legacy = modules["release"].data_train, modules["zarr"].data_train
        assert direct is not None and legacy is not None
        assert len(direct) == len(legacy) > 0
        for idx in range(len(direct)):
            a = direct[idx]["sample"]
            b = legacy[idx]["sample"]
            for sensor in ("s1", "s2"):
                va = (
                    a.sensors[sensor].recent.values
                    if dataset_kind == "windowed"
                    else a.sensors[sensor].values
                )
                vb = (
                    b.sensors[sensor].recent.values
                    if dataset_kind == "windowed"
                    else b.sensors[sensor].values
                )
                torch.testing.assert_close(va, vb, rtol=0, atol=0)


def test_zarr_embedding_output_rejects_release_source(
    tmp_path: Path, synthetic_release: SyntheticRelease
) -> None:
    with pytest.raises(ValueError, match="legacy Zarr source"):
        preprocess_embedding_dataset(
            source_root=synthetic_release.release_root,
            output_dir=tmp_path / "emb",
            extractor=IdentityEmbeddingExtractor(input_size=3),
            device="cpu",
            storage_format="zarr",
        )


@pytest.mark.parametrize("convert_from_zarr", [False, True])
def test_s1_only_rumi_embeddings_preserve_official_s2_timeline(
    tmp_path: Path, convert_from_zarr: bool
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_source_dataset(source)
    frames_path = source / "zarr_frames.parquet"
    pl.read_parquet(frames_path).cast({"zarr_id": pl.UInt32}).write_parquet(frames_path)
    output = tmp_path / "rumi"
    preprocess_embedding_dataset(
        source_root=source,
        output_dir=tmp_path / "zarr" if convert_from_zarr else output,
        extractor=IdentityEmbeddingExtractor(input_size=3),
        sensors=["s1"],
        device="cpu",
        storage_format="zarr" if convert_from_zarr else "rumi",
    )
    timeline = _load_official_timeline(tmp_path / "zarr" if convert_from_zarr else output)
    assert _compute_evaluation_starts(timeline, sample_ids=(1, 2), offset_years=1) == {
        1: date(2021, 1, 1),
        2: date(2021, 1, 1),
    }
    if not convert_from_zarr:
        headers = pl.read_parquet(output / RUMI_HEADERS_FILENAME)
        assert headers["array_name"].unique().to_list() == ["s1"]


def test_rumi_embedding_handles_empty_sensor_timeline(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_source_dataset(source)
    # Remove all s2 frames for sample 1
    frames = pl.read_parquet(source / "zarr_frames.parquet").filter(
        ~((pl.col("sample_id") == 1) & (pl.col("sensor") == "s2"))
    )
    frames.write_parquet(source / "zarr_frames.parquet")

    rumi_out = tmp_path / "emb_rumi"
    preprocess_embedding_dataset(
        source_root=source,
        output_dir=rumi_out,
        extractor=IdentityEmbeddingExtractor(input_size=3),
        sensors=["s1", "s2"],
        saved_patch_size=1,
        batch_size=2,
        device="cpu",
        storage_format="rumi",
    )

    for shared_cache in (False, True):
        dm = DISFORDataModule(
            data_root=rumi_out,
            fold_id=0,
            sensors=["s1", "s2"],
            no_disturbance_class_id=10,
            disturbance_label_id_map={},
            days_before=1,
            years_context=0,
            days_context=0,
            normalization_stats=None,
            num_workers=0,
            shared_embedding_cache=shared_cache,
            rumi_device="cpu",
        )
        dm.setup("fit")
        assert dm.data_train is not None
        sample = dm.data_train[0]["sample"]
        assert sample.sensors["s1"].recent.values.shape == (2, 2, 1, 1)
        assert sample.sensors["s2"].recent.values.shape == (0, 12, 1, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shared_cache", [False, True])
def test_rumi_embedding_cuda_stream_prefetch_parity(tmp_path: Path, shared_cache: bool) -> None:
    source = tmp_path / "source"
    source.mkdir()
    _write_source_dataset(source)
    rumi_out = tmp_path / "emb_rumi"
    preprocess_embedding_dataset(
        source_root=source,
        output_dir=rumi_out,
        extractor=IdentityEmbeddingExtractor(input_size=3),
        sensors=["s1", "s2"],
        saved_patch_size=1,
        batch_size=2,
        device="cpu",
        storage_format="rumi",
    )

    common = dict(
        data_root=rumi_out,
        fold_id=0,
        sensors=["s1", "s2"],
        no_disturbance_class_id=10,
        disturbance_label_id_map={},
        days_before=1,
        years_context=0,
        days_context=0,
        normalization_stats=None,
        batch_size=2,
        num_workers=0,
        shared_embedding_cache=shared_cache,
    )
    cpu_dm = DISFORDataModule(rumi_device="cpu", **common)
    gpu_dm = DISFORDataModule(rumi_device="cuda:0", **common)
    cpu_dm.setup("fit")
    gpu_dm.setup("fit")

    cpu_batches = list(cpu_dm.val_dataloader())
    gpu_batches = list(gpu_dm.val_dataloader())
    assert len(cpu_batches) == len(gpu_batches) > 0
    for cpu_b, gpu_b in zip(cpu_batches, gpu_batches, strict=True):
        for sensor in ("s1", "s2"):
            assert gpu_b.samples.sensors[sensor].recent.values.is_cuda
            torch.testing.assert_close(
                gpu_b.samples.sensors[sensor].recent.values.cpu(),
                cpu_b.samples.sensors[sensor].recent.values,
                rtol=0,
                atol=0,
            )
