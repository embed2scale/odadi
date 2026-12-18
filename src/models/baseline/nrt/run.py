from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, cast

import hydra
import rootutils
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.components.sensors import S1_BANDS, S2_BANDS
from src.data.disfor_datamodule import DISFORDataModule
from src.models.baseline.adapter import BaselineTargetConfig
from src.models.baseline.nrt.adapter import nrt_rows_for_batch, prediction_schema
from src.models.baseline.nrt.engine import (
    NRT_ALGORITHMS,
    NrtAlgorithm,
    NrtCcdcParameters,
    NrtCusumParameters,
    NrtEwmaParameters,
    NrtFitMethod,
    NrtIqrParameters,
    NrtMosumParameters,
    NrtOutlierScreen,
    NrtParameters,
    NrtSensor,
    validate_nrt_parameters,
)
from src.models.baseline.nrt.indices import validate_nrt_signal_input
from src.models.baseline.runner import BaselineJob, execute_baseline_run
from src.utils import RankedLogger, register_resolvers

register_resolvers()

log = RankedLogger(__name__, rank_zero_only=True)


def run_baseline(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run configured NRT algorithms in one pass over each DISFOR split."""
    parameters = _parameters_from_config(cfg)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: DISFORDataModule = hydra.utils.instantiate(
        cfg.data,
        dataset_kind="full_timeseries",
        sensors=[str(cfg.nrt.sensor).lower()],
        image_size=cfg.nrt.image_size,
        batch_size=cfg.nrt.batch_size,
        num_workers=cfg.nrt.num_workers,
        prefetch_factor=cfg.nrt.prefetch_factor,
        persistent_workers=cfg.nrt.num_workers > 0,
        pin_memory=False,
        importance_sampling_alpha=0.0,
    )
    target_config = BaselineTargetConfig(
        disturbance_label_id_map=datamodule.disturbance_label_id_map or {},
        revegetalisation_label_id_map=datamodule.revegetalisation_label_id_map,
        no_disturbance_class_id=datamodule.no_disturbance_class_id,
        ignored_label_codes=datamodule.ignored_label_codes,
        filtered_label_codes=datamodule.filtered_label_codes,
    )

    output_dir = Path(cfg.nrt.output_dir)
    metrics = execute_baseline_run(
        datamodule=datamodule,
        splits=cfg.nrt.splits,
        jobs=tuple(
            BaselineJob(
                name=f"NRT {item.algorithm.upper()}",
                process_batch=partial(
                    nrt_rows_for_batch,
                    parameters=item,
                    target_config=target_config,
                ),
                schema=prediction_schema(),
                output_path=f"{item.algorithm}/{{split}}_{_output_suffix(item.input_name)}.parquet",
                metric_prefix=item.algorithm,
            )
            for item in parameters
        ),
        output_dir=output_dir,
        progress_label="NRT",
    )
    return metrics, {"cfg": cfg, "datamodule": datamodule}


def _parameters_from_config(cfg: DictConfig) -> tuple[NrtParameters, ...]:
    algorithms = tuple(str(value).lower() for value in cfg.nrt.algorithms)
    if not algorithms:
        raise ValueError("nrt.algorithms must contain at least one algorithm.")
    unknown = sorted(set(algorithms) - set(NRT_ALGORITHMS))
    if unknown:
        raise ValueError(
            f"Unsupported NRT algorithms {unknown}; supported: {list(NRT_ALGORITHMS)}."
        )
    if len(algorithms) != len(set(algorithms)):
        raise ValueError("nrt.algorithms must not contain duplicates.")

    sensor = cast(NrtSensor, str(cfg.nrt.sensor).lower())
    common = {
        "sensor": sensor,
        "input_name": str(cfg.nrt.input),
        "history_years": int(cfg.nrt.history_years),
        "min_history_observations": int(cfg.nrt.min_history_observations),
    }
    parameters: list[NrtParameters] = []
    for raw_algorithm in algorithms:
        algorithm = cast(NrtAlgorithm, raw_algorithm)
        algorithm_cfg = cfg.nrt[algorithm]
        shared = {
            **common,
            "trend": bool(algorithm_cfg.trend),
            "harmonic_order": int(algorithm_cfg.harmonic_order),
            "sensitivity": float(algorithm_cfg.sensitivity),
            "fit_method": cast(NrtFitMethod, str(algorithm_cfg.fit_method)),
        }
        if algorithm == "ewma":
            parameters.append(
                NrtEwmaParameters(
                    **shared,
                    lambda_=float(algorithm_cfg.lambda_),
                    threshold_outlier=float(algorithm_cfg.threshold_outlier),
                    screen_outliers=_outlier_screen(algorithm_cfg.screen_outliers),
                    shewhart_l=float(algorithm_cfg.shewhart_l),
                )
            )
        elif algorithm == "cusum":
            parameters.append(
                NrtCusumParameters(
                    **shared,
                    fit_alpha=float(algorithm_cfg.fit_alpha),
                )
            )
        elif algorithm == "mosum":
            parameters.append(
                NrtMosumParameters(
                    **shared,
                    fit_alpha=float(algorithm_cfg.fit_alpha),
                    h=float(algorithm_cfg.h),
                )
            )
        elif algorithm == "ccdc":
            screen_outliers = _outlier_screen(algorithm_cfg.screen_outliers)
            if sensor == "s1" and screen_outliers == "CCDC_RIRLS":
                log.warning("Disabling CCDC_RIRLS cloud screening for Sentinel-1 input.")
                screen_outliers = None
            parameters.append(
                NrtCcdcParameters(
                    **shared,
                    boundary=int(algorithm_cfg.boundary),
                    screen_outliers=screen_outliers,
                    scaling_factor=float(algorithm_cfg.scaling_factor),
                )
            )
        elif algorithm == "iqr":
            parameters.append(
                NrtIqrParameters(
                    **shared,
                    boundary=int(algorithm_cfg.boundary),
                )
            )
    for item in parameters:
        validate_nrt_parameters(item)
        validate_nrt_signal_input(
            band_names=S1_BANDS if item.sensor == "s1" else S2_BANDS,
            input_name=item.input_name,
        )
    return tuple(parameters)


def _outlier_screen(value: object) -> NrtOutlierScreen | None:
    if value is None:
        return None
    return cast(NrtOutlierScreen, str(value))


def _output_suffix(input_name: str) -> str:
    return str(input_name).strip().replace("/", "_").replace(" ", "_")


@hydra.main(version_base="1.3", config_path="../../../../configs", config_name="baseline/nrt.yaml")
def main(cfg: DictConfig) -> None:
    """Hydra entry point for single-pass NRT baseline evaluation."""
    run_baseline(cfg)


if __name__ == "__main__":
    main()
