# SPDX-License-Identifier: GPL-3.0-or-later
# See LICENSE and NOTICE in this directory.

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import hydra
import rootutils
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.disfor_datamodule import DISFORDataModule
from src.models.baseline.adapter import BaselineTargetConfig
from src.models.baseline.radd.adapter import prediction_schema, radd_rows_for_batch
from src.models.baseline.radd.bayts import RaddBandMode, RaddParameters
from src.models.baseline.runner import BaselineJob, execute_baseline_run
from src.utils import RankedLogger, register_resolvers

register_resolvers()

log = RankedLogger(__name__, rank_zero_only=True)


def run_baseline(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the RADD baseline over configured DISFOR splits."""
    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: DISFORDataModule = hydra.utils.instantiate(
        cfg.data,
        dataset_kind="full_timeseries",
        sensors=["s1"],
        batch_size=cfg.radd.batch_size,
        num_workers=cfg.radd.num_workers,
        prefetch_factor=cfg.radd.prefetch_factor,
        persistent_workers=cfg.radd.num_workers > 0,
        pin_memory=False,
        importance_sampling_alpha=0.0,
    )
    parameters = RaddParameters(
        formula=cfg.radd.formula,
        order=int(cfg.radd.order),
        pdfsd=tuple(float(value) for value in cfg.radd.pdfsd),
        dist_nf=None
        if cfg.radd.dist_nf is None
        else tuple(float(value) for value in cfg.radd.dist_nf),
        bwf=tuple(float(value) for value in cfg.radd.bwf),
        pnf_min=float(cfg.radd.pnf_min),
        low_confidence_threshold=float(cfg.radd.low_confidence_threshold),
        confirmation_threshold=float(cfg.radd.confirmation_threshold),
        confirmation_window_days=int(cfg.radd.confirmation_window_days),
        residuals=bool(cfg.radd.residuals),
        min_history_observations=int(cfg.radd.min_history_observations),
        variance_floor=float(cfg.radd.variance_floor),
        history_years=int(cfg.radd.history_years),
        band_mode=RaddBandMode(str(cfg.radd.band_mode)),
    )
    target_config = BaselineTargetConfig(
        disturbance_label_id_map=datamodule.disturbance_label_id_map or {},
        revegetalisation_label_id_map=datamodule.revegetalisation_label_id_map,
        no_disturbance_class_id=datamodule.no_disturbance_class_id,
        ignored_label_codes=datamodule.ignored_label_codes,
        filtered_label_codes=datamodule.filtered_label_codes,
    )

    output_dir = Path(cfg.radd.output_dir)
    metrics = execute_baseline_run(
        datamodule=datamodule,
        splits=cfg.radd.splits,
        jobs=(
            BaselineJob(
                name="RADD",
                process_batch=partial(
                    radd_rows_for_batch,
                    parameters=parameters,
                    target_config=target_config,
                ),
                schema=prediction_schema(),
            ),
        ),
        output_dir=output_dir,
        progress_label="RADD",
    )
    return metrics, {"cfg": cfg, "datamodule": datamodule}


@hydra.main(version_base="1.3", config_path="../../../../configs", config_name="baseline/radd.yaml")
def main(cfg: DictConfig) -> None:
    """Hydra entry point for RADD baseline evaluation."""
    run_baseline(cfg)


if __name__ == "__main__":
    main()
