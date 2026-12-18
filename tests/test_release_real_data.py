"""Round trip on real Zarr stores (opt-in: needs local copies of a few stores).

Set ``ODADI_TEST_ZARR_ROOT`` to a directory with ``patches/<sid>.zarr`` plus the
dataset's ``samples.parquet`` and ``splits.parquet``, ``ODADI_TEST_DISFOR_DIR`` to the
three pinned DISFOR files, and ``ODADI_TEST_SAMPLES`` to the comma-separated IDs.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import zarr
from scripts import convert_to_rumi

from src.data.components.layout import crop_window, load_frame_index, patch_dir
from src.data.components.patch_store import open_patch_group
from src.data.components.release_convert import _parse_datetime
from src.data.components.rumi_store import load_rumi_array
from src.data.components.sensors import SensorType
from src.data.components.timeline_dataset import FullTimeSeriesDataset
from src.data.disfor_datamodule import DISFORDataModule
from src.data.disfor_labels import prepare_labels

ZARR_ROOT = os.environ.get("ODADI_TEST_ZARR_ROOT")
DISFOR_DIR = os.environ.get("ODADI_TEST_DISFOR_DIR")
SAMPLES = [int(v) for v in os.environ.get("ODADI_TEST_SAMPLES", "").split(",") if v]

pytestmark = pytest.mark.skipif(
    not (ZARR_ROOT and DISFOR_DIR and SAMPLES),
    reason="set ODADI_TEST_ZARR_ROOT, ODADI_TEST_DISFOR_DIR and ODADI_TEST_SAMPLES",
)
SIZES = (252, 132, 1)


@pytest.fixture(scope="module")
def release_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("real_release")
    output = base / "odadi"
    common = [
        "--source",
        str(ZARR_ROOT),
        "--output",
        str(output),
        "--disfor-dir",
        str(DISFOR_DIR),
        "--only",
        *map(str, SAMPLES),
        "--num-threads",
        "8",
    ]
    assert convert_to_rumi.main(common) == 0
    assert convert_to_rumi.main([*common, "--finalize"]) == 0
    assert convert_to_rumi.main([*common, "--verify"]) == 0
    prepare_labels(output, source_dir=DISFOR_DIR)
    return output


def _zarr_frames(sample_id: int, sensor: str, frames: pl.DataFrame) -> list[int]:
    """Store slots of the selected frames, matched by acquisition key."""
    group = zarr.open_group(Path(ZARR_ROOT) / "patches" / f"{sample_id}.zarr", mode="r")
    source = "s1" if sensor == "s1" else "s2_scl"
    attrs = dict(group[source].attrs)
    if sensor == "s1":
        keys = {_parse_datetime(value): k for k, value in enumerate(attrs["datetimes"])}
        return [keys[value] for value in frames["datetime"].to_list()]
    keys = {date.fromisoformat(value): k for k, value in enumerate(attrs["dates"])}
    return [keys[value] for value in frames["date"].to_list()]


def test_loader_centre_series_match_zarr_for_every_size(release_root: Path) -> None:
    timeline = pl.read_parquet(release_root / "timeline.parquet")
    frames = load_frame_index(release_root)
    for sample_id in SAMPLES:
        group = zarr.open_group(Path(ZARR_ROOT) / "patches" / f"{sample_id}.zarr", mode="r")
        expected: dict[str, np.ndarray] = {}
        for sensor in ("s1", "s2"):
            rows = (
                frames.filter((pl.col("sample_id") == sample_id) & (pl.col("sensor") == sensor))
                .join(timeline, on=["sample_id", "sensor", "t"], suffix="_tl")
                .sort("date")
            )
            slots = _zarr_frames(sample_id, sensor, rows)
            if sensor == "s1":
                expected["s1"] = np.asarray(
                    group["s1"].get_orthogonal_selection((slots, slice(None), 126, 126))
                )
            else:
                b10 = group["s2_10m"].get_orthogonal_selection((slots, slice(None), 126, 126))
                b20 = group["s2_20m"].get_orthogonal_selection((slots, slice(None), 63, 63))
                b60 = group["s2_60m"].get_orthogonal_selection((slots, slice(None), 21, 21))
                # Loader band order B01, B02-B04, B05-B07, B08, B8A, B09, B11, B12.
                expected["s2"] = np.concatenate(
                    [b60[:, :1], b10[:, :3], b20[:, :3], b10[:, 3:], b20[:, 3:4], b60[:, 1:],
                     b20[:, 4:]],
                    axis=1,
                )  # fmt: skip

        splits = pl.read_parquet(release_root / "splits.parquet")
        fold_id = int(splits.filter(pl.col("sample_id") == sample_id)["fold_id"][0])
        for size in SIZES:
            module = DISFORDataModule(
                data_root=release_root,
                patch_size=size,
                fold_id=fold_id,
                sensors=["s1", "s2"],
                dataset_kind="full_timeseries",
                image_size=1,
                no_disturbance_class_id=6,
                disturbance_label_id_map={},
                normalization_stats=None,
                num_workers=0,
                rumi_device="cpu",
            )
            module.prepare_data()
            module.setup("validate")
            dataset = FullTimeSeriesDataset(
                data_root=module.store_root,
                frames=module.frames,
                labels=module.labels,
                sensors=[SensorType.S1, SensorType.S2],
                image_size=None if size == 1 else 1,
            )
            sample = dataset.load_sample(sample_id)
            for sensor in ("s1", "s2"):
                values = sample.sensors[sensor].values
                assert values.shape[-2:] == (1, 1)
                assert torch.equal(
                    values[:, :, 0, 0], torch.as_tensor(expected[sensor], dtype=torch.float32)
                ), (sample_id, sensor, size)


@pytest.mark.parametrize("size", SIZES)
def test_native_centre_pixels_match_zarr(release_root: Path, size: int) -> None:
    timeline = pl.read_parquet(release_root / "timeline.parquet")
    for sample_id in SAMPLES:
        group = zarr.open_group(Path(ZARR_ROOT) / "patches" / f"{sample_id}.zarr", mode="r")
        with open_patch_group(patch_dir(release_root, size), sample_id) as rumi_group:
            for array, full_centre in (
                ("s1", 126),
                ("s2_10m", 126),
                ("s2_20m", 63),
                ("s2_60m", 21),
                ("s2_scl", 63),
            ):
                sensor = "s1" if array == "s1" else "s2"
                rows = timeline.filter(
                    (pl.col("sample_id") == sample_id) & (pl.col("sensor") == sensor)
                ).sort("t")[:40]
                slots = _zarr_frames(sample_id, sensor, rows)
                values = load_rumi_array(
                    rumi_group, array_name=array, time_indices=list(range(rows.height)), dtype=None
                )
                centre = values.shape[-1] // 2
                assert values.shape[-1] == crop_window(size, array)[1]
                source = group[array]
                if source.ndim == 3:
                    reference = source.get_orthogonal_selection((slots, full_centre, full_centre))
                    reference = np.asarray(reference)[:, None]
                else:
                    reference = np.asarray(
                        source.get_orthogonal_selection(
                            (slots, slice(None), full_centre, full_centre)
                        )
                    )
                assert np.array_equal(values[:, :, centre, centre].numpy(), reference), (
                    sample_id,
                    array,
                    size,
                )
