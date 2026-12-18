from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

import hydra
import rootutils
import torch
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.disfor_datamodule import DISFORDataModule
from src.models.baseline.dist_s1.adapter import (
    DistS1AdapterParameters,
    dist_s1_rows_for_batch,
    prediction_schema,
)
from src.models.baseline.dist_s1.engine import (
    DistS1InferenceParameters,
    load_dist_s1_model,
)
from src.models.baseline.runner import BaselineJob, execute_baseline_run
from src.utils import RankedLogger, register_resolvers

register_resolvers()

log = RankedLogger(__name__, rank_zero_only=True)


def run_baseline(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the OPERA DIST-S1 baseline over configured DISFOR splits."""
    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: DISFORDataModule = hydra.utils.instantiate(
        cfg.data,
        batch_size=int(cfg.dist_s1.batch_size),
        num_workers=int(cfg.dist_s1.num_workers),
        prefetch_factor=cfg.dist_s1.prefetch_factor,
        persistent_workers=int(cfg.dist_s1.num_workers) > 0,
        pin_memory=False,
        importance_sampling_alpha=0.0,
    )
    adapter_parameters, inference_parameters = _parameters_from_config(cfg)
    log.info(f"Loading DIST-S1 model <{inference_parameters.model_source}>")
    model = load_dist_s1_model(inference_parameters)
    _validate_source_image_size(
        model=model,
        image_size=datamodule.image_size,
        spatial_downsample_factor=inference_parameters.spatial_downsample_factor,
        stride=inference_parameters.stride,
    )

    output_dir = Path(cfg.dist_s1.output_dir)
    metrics = execute_baseline_run(
        datamodule=datamodule,
        splits=cfg.dist_s1.splits,
        jobs=(
            BaselineJob(
                name="DIST-S1",
                process_batch=partial(
                    dist_s1_rows_for_batch,
                    model=model,
                    inference_parameters=inference_parameters,
                    adapter_parameters=adapter_parameters,
                    no_disturbance_class_id=datamodule.no_disturbance_class_id,
                ),
                schema=prediction_schema(),
            ),
        ),
        output_dir=output_dir,
        progress_label="DIST-S1",
    )
    return metrics, {"cfg": cfg, "datamodule": datamodule, "model": model}


def _parameters_from_config(
    cfg: DictConfig,
) -> tuple[DistS1AdapterParameters, DistS1InferenceParameters]:
    adapter = DistS1AdapterParameters(
        max_pre_images_per_window=tuple(
            int(value) for value in cfg.dist_s1.max_pre_images_per_window
        ),
        min_pre_images=int(cfg.dist_s1.min_pre_images),
    )
    inference = DistS1InferenceParameters(
        spatial_downsample_factor=int(cfg.dist_s1.spatial_downsample_factor),
        apply_despeckling=bool(cfg.dist_s1.apply_despeckling),
        despeckling_interpolation_method=cast(
            Literal["none", "nearest", "bilinear"],
            str(cfg.dist_s1.despeckling_interpolation_method),
        ),
        model_source=str(cfg.dist_s1.model_source),
        model_config_path=None
        if cfg.dist_s1.model_config_path is None
        else str(cfg.dist_s1.model_config_path),
        model_weights_path=None
        if cfg.dist_s1.model_weights_path is None
        else str(cfg.dist_s1.model_weights_path),
        memory_strategy=cast(Literal["high", "low"], str(cfg.dist_s1.memory_strategy)),
        stride=int(cfg.dist_s1.stride),
        patch_batch_size=int(cfg.dist_s1.patch_batch_size),
        device=None if cfg.dist_s1.device is None else str(cfg.dist_s1.device),
        dtype=cast(Literal["float32", "bfloat16"], str(cfg.dist_s1.dtype)),
        model_compilation=bool(cfg.dist_s1.model_compilation),
        tqdm_enabled=bool(cfg.dist_s1.tqdm_enabled),
        low_confidence_threshold=float(cfg.dist_s1.low_confidence_threshold),
        high_confidence_threshold=float(cfg.dist_s1.high_confidence_threshold),
    )
    return adapter, inference


def _validate_source_image_size(
    *,
    model: torch.nn.Module,
    image_size: int | None,
    spatial_downsample_factor: int,
    stride: int,
) -> None:
    """Require enough source pixels for three model windows along each axis."""
    model_input_size = getattr(model, "input_size", None)
    if model_input_size is None:
        raise ValueError("The loaded DIST-S1 model does not expose input_size.")
    if image_size is None:
        raise ValueError(
            "DIST-S1 data.image_size must be configured to avoid loading full DISFOR patches."
        )
    if image_size % spatial_downsample_factor != 0:
        raise ValueError(
            f"DIST-S1 data.image_size={image_size} must be divisible by "
            f"spatial_downsample_factor={spatial_downsample_factor}."
        )
    minimum_model_size = int(model_input_size) + 2 * stride
    minimum_image_size = minimum_model_size * spatial_downsample_factor
    if image_size < minimum_image_size:
        raise ValueError(
            f"DIST-S1 data.image_size={image_size} must be at least {minimum_image_size} "
            f"to provide three stride={stride} model windows per axis."
        )


@hydra.main(
    version_base="1.3", config_path="../../../../configs", config_name="baseline/dist_s1.yaml"
)
def main(cfg: DictConfig) -> None:
    """Hydra entry point for DIST-S1 baseline evaluation."""
    run_baseline(cfg)


if __name__ == "__main__":
    main()
