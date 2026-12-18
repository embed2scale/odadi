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
from src.models.baseline.fordead.adapter import fordead_rows_for_batch, prediction_schema
from src.models.baseline.fordead.fordead import FordeadParameters
from src.models.baseline.runner import BaselineJob, execute_baseline_run
from src.utils import RankedLogger, register_resolvers

register_resolvers()

log = RankedLogger(__name__, rank_zero_only=True)


def run_baseline(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the FORDEAD-style baseline over configured DISFOR splits."""
    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: DISFORDataModule = hydra.utils.instantiate(
        cfg.data,
        dataset_kind="full_timeseries",
        sensors=["s2"],
        batch_size=cfg.fordead.batch_size,
        num_workers=cfg.fordead.num_workers,
        prefetch_factor=cfg.fordead.prefetch_factor,
        persistent_workers=cfg.fordead.num_workers > 0,
        pin_memory=False,
        importance_sampling_alpha=0.0,
    )
    parameters = FordeadParameters(
        spectral_index=str(cfg.fordead.spectral_index),
        threshold=float(cfg.fordead.threshold),
        nmax_anomaly=int(cfg.fordead.nmax_anomaly),
        definitive_anomaly=bool(cfg.fordead.definitive_anomaly),
        min_history_observations=int(cfg.fordead.min_history_observations),
        history_years=int(cfg.fordead.history_years),
        harmonic_order=int(cfg.fordead.harmonic_order),
        invalid_crswir_range=tuple(float(value) for value in cfg.fordead.invalid_crswir_range),
        cloud_shadow_b02_threshold=float(cfg.fordead.cloud_shadow_b02_threshold),
    )
    target_config = BaselineTargetConfig(
        disturbance_label_id_map=datamodule.disturbance_label_id_map or {},
        revegetalisation_label_id_map=datamodule.revegetalisation_label_id_map,
        no_disturbance_class_id=datamodule.no_disturbance_class_id,
        ignored_label_codes=datamodule.ignored_label_codes,
        filtered_label_codes=datamodule.filtered_label_codes,
    )

    output_dir = Path(cfg.fordead.output_dir)
    metrics = execute_baseline_run(
        datamodule=datamodule,
        splits=cfg.fordead.splits,
        jobs=(
            BaselineJob(
                name="FORDEAD",
                process_batch=partial(
                    fordead_rows_for_batch,
                    parameters=parameters,
                    target_config=target_config,
                ),
                schema=prediction_schema(),
            ),
        ),
        output_dir=output_dir,
        progress_label="FORDEAD",
    )
    return metrics, {"cfg": cfg, "datamodule": datamodule}


@hydra.main(
    version_base="1.3", config_path="../../../../configs", config_name="baseline/fordead.yaml"
)
def main(cfg: DictConfig) -> None:
    """Hydra entry point for FORDEAD-style baseline evaluation."""
    run_baseline(cfg)


if __name__ == "__main__":
    main()
