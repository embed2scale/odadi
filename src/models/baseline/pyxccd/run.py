from __future__ import annotations

from dataclasses import fields
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

import hydra
import rootutils
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.disfor_datamodule import DISFORDataModule
from src.models.baseline.pyxccd.adapter import (
    COLD_SCHEMA,
    SCCD_SCHEMA,
    pyxccd_rows_for_batch,
    sccd_rows_for_batch,
)
from src.models.baseline.pyxccd.engine import PyxccdParameters
from src.models.baseline.pyxccd.sccd_engine import SccdParameters
from src.models.baseline.runner import BaselineJob, execute_baseline_run
from src.utils import register_resolvers

register_resolvers()
ParametersT = TypeVar("ParametersT", PyxccdParameters, SccdParameters)


def run_baseline(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the configured COLD or online S-CCD baseline."""
    algorithm = str(cfg.baseline.algorithm)
    if algorithm == "cold":
        parameters = _parameters(PyxccdParameters, cfg.baseline)
        process_batch = pyxccd_rows_for_batch
        schema = COLD_SCHEMA
        progress_label = "pyxccd"
    elif algorithm == "sccd":
        parameters = _parameters(SccdParameters, cfg.baseline)
        process_batch = sccd_rows_for_batch
        schema = SCCD_SCHEMA
        progress_label = "S-CCD"
    else:
        raise ValueError(f"Unsupported pyxccd algorithm {algorithm!r}.")

    baseline = cfg.baseline
    datamodule: DISFORDataModule = hydra.utils.instantiate(
        cfg.data,
        dataset_kind="full_timeseries",
        sensors=["s2"],
        image_size=baseline.image_size,
        batch_size=baseline.batch_size,
        num_workers=baseline.num_workers,
        prefetch_factor=baseline.prefetch_factor,
        persistent_workers=baseline.num_workers > 0,
        pin_memory=False,
        importance_sampling_alpha=0.0,
    )
    output_dir = Path(baseline.output_dir)
    metrics = execute_baseline_run(
        datamodule=datamodule,
        splits=baseline.splits,
        jobs=(
            BaselineJob(
                name=progress_label,
                process_batch=partial(process_batch, parameters=parameters),
                schema=schema,
            ),
        ),
        output_dir=output_dir,
        progress_label=progress_label,
    )
    return metrics, {"cfg": cfg, "datamodule": datamodule}


def _parameters(cls: type[ParametersT], config: DictConfig) -> ParametersT:
    kwargs = {field.name: config[field.name] for field in fields(cls)}
    kwargs["bands"] = tuple(kwargs["bands"])
    return cls(**kwargs)


@hydra.main(
    version_base="1.3", config_path="../../../../configs", config_name="baseline/pyxccd.yaml"
)
def main(cfg: DictConfig) -> None:
    """Hydra entry point for COLD and online S-CCD."""
    run_baseline(cfg)


if __name__ == "__main__":
    main()
