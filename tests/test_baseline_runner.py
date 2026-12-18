from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pytest

from src.models.baseline.runner import BaselineJob, execute_baseline_run


@dataclass(frozen=True)
class _Output:
    rows: tuple[dict[str, object], ...]
    metrics: dict[str, int]


class _DataModule:
    def __init__(self) -> None:
        self.prepare_calls = 0
        self.setup_stages: list[str | None] = []
        self.val_calls = 0

    def prepare_data(self) -> None:
        self.prepare_calls += 1

    def setup(self, stage: str | None) -> None:
        self.setup_stages.append(stage)

    def val_dataloader(self) -> list[int]:
        self.val_calls += 1
        return [1, 2]


def test_execute_baseline_run_processes_jobs_in_one_split_pass(tmp_path: Path) -> None:
    datamodule = _DataModule()
    schema = {"value": pl.Int64}
    jobs = (
        BaselineJob(
            name="first",
            process_batch=lambda batch: _Output(
                rows=({"value": batch},),
                metrics={"processed": 1},
            ),
            schema=schema,
        ),
        BaselineJob(
            name="second",
            process_batch=lambda batch: _Output(
                rows=({"value": batch * 10},),
                metrics={"alerts": batch},
            ),
            schema=schema,
            output_path="second/{split}.parquet",
            metric_prefix="second",
        ),
    )

    metrics = execute_baseline_run(
        datamodule=datamodule,  # type: ignore[arg-type]
        splits=("validation",),
        jobs=jobs,
        output_dir=tmp_path,
        progress_label="baseline",
    )

    assert datamodule.prepare_calls == 1
    assert datamodule.setup_stages == [None]
    assert datamodule.val_calls == 1
    assert pl.read_parquet(tmp_path / "validation.parquet")["value"].to_list() == [1, 2]
    assert pl.read_parquet(tmp_path / "second/validation.parquet")["value"].to_list() == [10, 20]
    assert metrics == {
        "validation/processed": 2,
        "validation/second/alerts": 3,
    }


def test_execute_baseline_run_rejects_unknown_split(tmp_path: Path) -> None:
    job = BaselineJob(
        name="job",
        process_batch=lambda batch: _Output(rows=(), metrics={}),
        schema={"value": pl.Int64},
    )

    with pytest.raises(ValueError, match="Unsupported split"):
        execute_baseline_run(
            datamodule=_DataModule(),  # type: ignore[arg-type]
            splits=("evaluation",),
            jobs=(job,),
            output_dir=tmp_path,
            progress_label="baseline",
        )
