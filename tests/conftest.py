import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.resolvers import register_resolvers  # noqa: E402

register_resolvers()


# ---------------------------------------------------------------------------
# Synthetic 252-pixel Zarr stores and their RUMI conversion, shared by the tests
# of the converter, the release layout and the RUMI loader.
# ---------------------------------------------------------------------------

from dataclasses import dataclass  # noqa: E402
from datetime import date, timedelta  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pytest  # noqa: E402

SYNTHETIC_SAMPLES = {101: 1, 102: 0}  # sample_id -> validation fold
SYNTHETIC_SIZES = (252, 12, 1)
SYNTHETIC_TRANSFORM = [10.0, 0.0, 500000.0, 0.0, -10.0, 5600000.0]


@dataclass(frozen=True)
class SyntheticRelease:
    """A legacy Zarr root and its converted release root (sizes ``SYNTHETIC_SIZES``)."""

    zarr_root: Path
    release_root: Path
    work_dir: Path


def build_synthetic_zarr_dataset(root: Path, *, seed: int = 42) -> Path:
    """Write 252-pixel stores whose time axes are in shuffled (download) order.

    Each sample has 35 S1 dates plus 5 second acquisitions on an existing date with a
    larger orbit (dropped by the one-per-date rule), and 30 S2 dates of which the first
    3 are cloudy (scene classification only, zero-filled bands).
    """
    import zarr

    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    label_rows, sample_rows, split_rows = [], [], []
    for sample_id, val_fold in SYNTHETIC_SAMPLES.items():
        group = zarr.open_group(root / "patches" / f"{sample_id}.zarr", mode="w")
        group.attrs.update(
            {
                "sample_id": sample_id,
                "crs": "EPSG:32632",
                "patch_transform": SYNTHETIC_TRANSFORM,
                "tile": "32UNA",
                "lat": 50.5,
                "lon": 9.0,
            }
        )
        s1 = [
            (date(2017, 1, 1) + timedelta(days=24 * i), 44 if i % 2 == 0 else 88, "06:00")
            for i in range(35)
        ] + [(date(2017, 1, 1) + timedelta(days=24 * 3 * j), 150, "18:00") for j in range(5)]
        s1_order = rng.permutation(len(s1))
        s1 = [s1[k] for k in s1_order]
        s1_array = group.create_array(
            "s1",
            data=rng.integers(-3000, 3000, size=(len(s1), 2, 252, 252), dtype=np.int16),
        )
        s1_array.attrs.update(
            {
                "dates": [d.isoformat() for d, _, _ in s1],
                "datetimes": [f"{d.isoformat()}T{hm}:00Z" for d, _, hm in s1],
                "orbits": [orbit for _, orbit, _ in s1],
                "directions": ["DESCENDING" if hm == "18:00" else "ASCENDING" for *_, hm in s1],
                "incidence_angles": [None if orbit == 150 else 38.5 for _, orbit, _ in s1],
            }
        )
        n_s2 = 30
        s2_dates = [date(2017, 1, 5) + timedelta(days=30 * i) for i in range(n_s2)]
        cloudy = np.array([i < 3 for i in range(n_s2)])
        s2_order = rng.permutation(n_s2)
        s2_dates = [s2_dates[k] for k in s2_order]
        cloudy = cloudy[s2_order]
        for name, shape in (
            ("s2_10m", (4, 252, 252)),
            ("s2_20m", (6, 126, 126)),
            ("s2_60m", (2, 42, 42)),
        ):
            values = rng.integers(100, 10000, size=(n_s2, *shape), dtype=np.uint16)
            values[cloudy] = 0
            group.create_array(name, data=values)
        scl = group.create_array(
            "s2_scl", data=rng.integers(0, 12, size=(n_s2, 126, 126), dtype=np.uint8)
        )
        cloud = np.where(cloudy, 90.0, 10.0)
        scl.attrs.update(
            {
                "dates": [d.isoformat() for d in s2_dates],
                "datetimes": [f"{d.isoformat()}T10:30:00+00:00" for d in s2_dates],
                "platforms": ["sentinel-2a"] * n_s2,
                "cloud_fracs": cloud.tolist(),
                "centre_cloud_frac": cloud.tolist(),
                "is_clear": (~cloudy).tolist(),
                "has_spectral": (~cloudy).tolist(),
                "processing_baselines": ["05.00"] * n_s2,
                "boa_offset_applied": [True] * n_s2,
                "sun_azimuths": [150.0] * n_s2,
                "sun_elevations": [45.0] * n_s2,
            }
        )
        label_rows.append(
            {
                "sample_id": sample_id,
                "period_idx": 0,
                "label": 110,
                "start": date(2017, 1, 1),
                "end_evidence": date(2025, 1, 1),
                "end_validity": date(2025, 1, 1),
                "is_event": False,
            }
        )
        sample_rows.append(
            {
                "sample_id": sample_id,
                "window_start": date(2017, 1, 1),
                "window_end": date(2025, 1, 1),
            }
        )
        for fold_id in (0, 1):
            split_rows.append(
                {
                    "sample_id": sample_id,
                    "fold_id": fold_id,
                    "split": "val" if fold_id == val_fold else "train",
                }
            )

    from src.data.components.legacy_zarr import write_legacy_frame_index

    pl.DataFrame(label_rows).write_parquet(root / "labels.parquet")
    pl.DataFrame(sample_rows).write_parquet(root / "samples.parquet")
    pl.DataFrame(split_rows).write_parquet(root / "splits.parquet")
    write_legacy_frame_index(root, list(SYNTHETIC_SAMPLES))
    return root


def convert_synthetic(zarr_root: Path, release_root: Path, work_dir: Path) -> None:
    """Convert, finalize and verify the synthetic stores; copy the labels like prepare_labels."""
    import shutil

    from src.data.components.release_convert import (
        ConvertConfig,
        convert,
        finalize,
        verify_sample,
    )

    config = ConvertConfig(
        source_root=zarr_root,
        output_root=release_root,
        work_dir=work_dir,
        sizes=SYNTHETIC_SIZES,
        tile_size=64,
        num_threads=2,
    )
    convert(config, list(SYNTHETIC_SAMPLES))
    finalize(config, list(SYNTHETIC_SAMPLES))
    for sample_id in SYNTHETIC_SAMPLES:
        assert verify_sample(config, sample_id) == []
    shutil.copy2(zarr_root / "labels.parquet", release_root / "labels.parquet")
    pl.DataFrame(
        {"sample_id": list(SYNTHETIC_SAMPLES), "lat": 50.5, "lon": 9.0},
        schema={"sample_id": pl.Int64, "lat": pl.Float64, "lon": pl.Float64},
    ).write_parquet(release_root / "samples.parquet")


@pytest.fixture(scope="session")
def synthetic_release(tmp_path_factory: pytest.TempPathFactory) -> SyntheticRelease:
    """Session-wide synthetic Zarr root and its converted release root (read only)."""
    base = tmp_path_factory.mktemp("synthetic_release")
    zarr_root = build_synthetic_zarr_dataset(base / "zarr")
    release_root = base / "release"
    work_dir = base / "release.convert_state"
    convert_synthetic(zarr_root, release_root, work_dir)
    return SyntheticRelease(zarr_root=zarr_root, release_root=release_root, work_dir=work_dir)
