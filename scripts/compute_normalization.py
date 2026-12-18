"""Compute per-band DISFOR sensor normalization statistics."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import zarr
from jaxtyping import Float
from torch.nn import functional as F
from tqdm import tqdm

from src.data.components.sensors import S1_BANDS, S2_BANDS


@dataclass
class RunningStats:
    """Numerically stable per-band population statistics accumulator."""

    count: int = 0
    mean: torch.Tensor | None = None
    squared_deviations: torch.Tensor | None = None

    def update(
        self,
        values: Float[torch.Tensor, "time channel height width"],  # noqa: F722
    ) -> None:
        """Merge one float32 tensor batch into the accumulator.

        Args:
            values: Values from one bounded processing batch.
        """
        batch_count = values.shape[0] * values.shape[2] * values.shape[3]
        variance, mean = torch.var_mean(values, dim=(0, 2, 3), correction=0)
        mean = mean.to(torch.float64)
        variance = variance.to(torch.float64)
        if self.mean is None or self.squared_deviations is None:
            self.mean = torch.zeros_like(mean)
            self.squared_deviations = torch.zeros_like(mean)
        delta = mean - self.mean
        combined_count = self.count + batch_count
        self.squared_deviations += (
            variance * batch_count + delta.square() * self.count * batch_count / combined_count
        )
        self.mean += delta * batch_count / combined_count
        self.count = combined_count

    @property
    def std(self) -> Float[torch.Tensor, "channel"]:  # noqa: F722, F821
        """Return per-band population standard deviations."""
        if self.count == 0 or self.squared_deviations is None:
            raise ValueError("Cannot compute statistics from an empty sensor timeline.")
        return (self.squared_deviations / self.count).sqrt()


def compute_normalization_stats(
    data_root: str | Path,
    *,
    processing_batch_size: int = 8,
    show_progress: bool = True,
) -> dict[str, dict[str, list[float]]]:
    """Compute per-band S1 and S2 statistics using the dataset loading contract.

    Sentinel-2 20 m and 60 m arrays are bilinearly resized to the 10 m shape
    before accumulation, matching :class:`DisforDataset`. Reads align with the
    physical Zarr chunks while tensor processing stays bounded by
    ``processing_batch_size``.

    Args:
        data_root: DISFOR root containing the ``patches`` directory.
        processing_batch_size: Acquisitions processed in memory at once.
        show_progress: Whether to display an acquisition-level tqdm progress bar.

    Returns:
        Per-band population means and standard deviations in model channel order.
    """
    if processing_batch_size <= 0:
        raise ValueError("processing_batch_size must be positive.")
    patch_paths = sorted(Path(data_root).joinpath("patches").glob("*.zarr"))
    if not patch_paths:
        raise ValueError(f"No patch stores found under {Path(data_root) / 'patches'}.")

    total_acquisitions = sum(_acquisition_count(path) for path in patch_paths)
    stats = {"s1": RunningStats(), "s2": RunningStats()}
    with tqdm(
        total=total_acquisitions,
        unit="acquisition",
        desc="Normalization",
        disable=not show_progress,
    ) as progress:
        for path in patch_paths:
            group = zarr.open_group(path, mode="r")
            progress.set_postfix_str(path.name)
            _accumulate_s1(group, stats["s1"], processing_batch_size, progress)
            _accumulate_s2(group, stats["s2"], processing_batch_size, progress)

    output: dict[str, dict[str, list[float]]] = {}
    for sensor, values in stats.items():
        if values.mean is None:
            raise ValueError(f"Cannot compute statistics from an empty {sensor} timeline.")
        output[sensor] = {
            "mean": values.mean.tolist(),
            "std": values.std.tolist(),
        }
    return output


def _acquisition_count(path: Path) -> int:
    group = zarr.open_group(path, mode="r")
    return int(group["s1"].shape[0] + group["s2_10m"].shape[0])


def _accumulate_s1(
    group: zarr.Group,
    stats: RunningStats,
    processing_batch_size: int,
    progress: tqdm[object],
) -> None:
    array = group["s1"]
    for start in range(0, array.shape[0], array.chunks[0]):
        shard = np.asarray(array[start : start + array.chunks[0]])
        for offset in range(0, shard.shape[0], processing_batch_size):
            batch = torch.from_numpy(shard[offset : offset + processing_batch_size]).float()
            stats.update(batch)
            progress.update(batch.shape[0])


def _accumulate_s2(
    group: zarr.Group,
    stats: RunningStats,
    processing_batch_size: int,
    progress: tqdm[object],
) -> None:
    arrays = [group[name] for name in ("s2_10m", "s2_20m", "s2_60m")]
    if len({array.shape[0] for array in arrays}) != 1:
        raise ValueError("Sentinel-2 arrays must have matching acquisition counts.")
    io_batch_size = arrays[0].chunks[0]
    for start in range(0, arrays[0].shape[0], io_batch_size):
        shards = [np.asarray(array[start : start + io_batch_size]) for array in arrays]
        for offset in range(0, shards[0].shape[0], processing_batch_size):
            s2_10m, s2_20m, s2_60m = [
                torch.from_numpy(shard[offset : offset + processing_batch_size]).float()
                for shard in shards
            ]
            target_size = s2_10m.shape[-2:]
            s2_20m = F.interpolate(
                s2_20m,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
            s2_60m = F.interpolate(
                s2_60m,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
            stats.update(
                torch.cat(
                    (
                        s2_60m[:, :1],
                        s2_10m[:, :3],
                        s2_20m[:, :3],
                        s2_10m[:, 3:],
                        s2_20m[:, 3:4],
                        s2_60m[:, 1:],
                        s2_20m[:, 4:],
                    ),
                    dim=1,
                )
            )
            progress.update(s2_10m.shape[0])


def main() -> None:
    """Compute statistics and print a YAML-ready normalization mapping."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    stats = compute_normalization_stats(
        args.data_root,
        processing_batch_size=args.batch_size,
    )
    print("normalization_stats:")
    for sensor, bands in (("s1", S1_BANDS), ("s2", S2_BANDS)):
        values = stats[sensor]
        print(f"  {sensor}:")
        print(f"    # bands: {', '.join(bands)}")
        means = ", ".join(f"{value:.10f}" for value in values["mean"])
        standard_deviations = ", ".join(f"{value:.10f}" for value in values["std"])
        print(f"    mean: [{means}]")
        print(f"    std: [{standard_deviations}]")


if __name__ == "__main__":
    main()
