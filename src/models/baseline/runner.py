"""Shared execution loop for classical baselines."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import polars as pl
from tqdm import tqdm

from src.data.disfor_datamodule import DISFORDataModule
from src.utils import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class BatchPredictionOutput(Protocol):
    """Rows and integer counters returned by a baseline batch processor."""

    rows: tuple[dict[str, object], ...]

    @property
    def metrics(self) -> Mapping[str, int]: ...


@dataclass(frozen=True)
class BaselineJob:
    """One prediction output produced for every configured split."""

    name: str
    process_batch: Callable[[Any], BatchPredictionOutput]
    schema: Mapping[str, pl.DataType]
    output_path: str = "{split}.parquet"
    metric_prefix: str | None = None


def execute_baseline_run(
    *,
    datamodule: DISFORDataModule,
    splits: Sequence[object],
    jobs: Sequence[BaselineJob],
    output_dir: Path,
    progress_label: str,
) -> dict[str, Any]:
    """Process and persist baseline predictions for every configured split.

    Args:
        datamodule: Configured datamodule spanning the requested splits.
        splits: Split names to process.
        jobs: Prediction outputs to produce for each split, in one dataloader pass.
        output_dir: Directory receiving the prediction parquets.
        progress_label: Prefix for the per-split progress bars.

    Returns:
        Flattened counters keyed by split, optional metric prefix, and counter name.
    """
    split_names = tuple(str(split) for split in splits)
    datamodule.prepare_data()
    datamodule.setup(None)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, Any] = {}
    for split in split_names:
        rows_by_job: dict[str, list[dict[str, object]]] = {job.name: [] for job in jobs}
        counters: dict[str, dict[str, int]] = {job.name: defaultdict(int) for job in jobs}
        for batch in tqdm(
            _dataloader_for_split(datamodule, split),
            desc=f"{progress_label} {split}",
            leave=False,
        ):
            for job in jobs:
                output = job.process_batch(batch)
                rows_by_job[job.name].extend(output.rows)
                for name, value in output.metrics.items():
                    counters[job.name][name] += value

        for job in jobs:
            path = output_dir / job.output_path.format(split=split)
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = rows_by_job[job.name]
            pl.DataFrame(rows, schema=job.schema).write_parquet(path)
            log.info(f"Wrote {len(rows)} {job.name} prediction rows to {path}")

            metric_root = split if job.metric_prefix is None else f"{split}/{job.metric_prefix}"
            job_metrics = dict(counters[job.name])
            metrics.update({f"{metric_root}/{key}": value for key, value in job_metrics.items()})
            log.info(f"{metric_root} metrics: {job_metrics}")

    return metrics


def _dataloader_for_split(datamodule: DISFORDataModule, split: str) -> Any:
    normalized_split = {"validate": "val", "validation": "val"}.get(split, split)
    if normalized_split not in {"train", "val", "test", "predict"}:
        raise ValueError(f"Unsupported split {split!r}.")
    return getattr(datamodule, f"{normalized_split}_dataloader")()
