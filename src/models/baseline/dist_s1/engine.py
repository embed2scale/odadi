from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from jaxtyping import Float, UInt8

if TYPE_CHECKING:
    from src.models.baseline.dist_s1.adapter import DistS1SampleInput

NormalParameterEstimator = Callable[..., tuple[np.ndarray, np.ndarray]]
Despeckler = Callable[..., np.ndarray]

NO_DISTURBANCE_STATUS = 0
FIRST_LOW_CONFIDENCE_STATUS = 1
FIRST_HIGH_CONFIDENCE_STATUS = 4
NODATA_STATUS = 255


@dataclass(frozen=True)
class DistS1InferenceParameters:
    """Model and metric parameters matching the OPERA DIST-S1 workflow."""

    spatial_downsample_factor: int = 3
    apply_despeckling: bool = True
    despeckling_interpolation_method: Literal["none", "nearest", "bilinear"] = "bilinear"
    model_source: str = "transformer_optimized"
    model_config_path: str | None = None
    model_weights_path: str | None = None
    memory_strategy: Literal["high", "low"] = "high"
    stride: int = 7
    patch_batch_size: int = 32
    device: str | None = None
    dtype: Literal["float32", "bfloat16"] = "float32"
    model_compilation: bool = False
    tqdm_enabled: bool = False
    low_confidence_threshold: float = 2.5
    high_confidence_threshold: float = 4.5


@dataclass(frozen=True)
class DistS1Result:
    """Per-pixel DIST-S1 metric and first-acquisition alert status."""

    metric: Float[np.ndarray, "height width"]  # noqa: F722
    alert_status: UInt8[np.ndarray, "height width"]  # noqa: F722
    baseline_mean: Float[np.ndarray, "2 height width"]  # noqa: F722
    baseline_sigma: Float[np.ndarray, "2 height width"]  # noqa: F722


def load_dist_s1_model(parameters: DistS1InferenceParameters) -> torch.nn.Module:
    """Load a packaged or external DIST-S1 transformer through distmetrics."""
    _validate_parameters(parameters)
    try:
        from distmetrics.model_load import load_transformer_model
    except ImportError as error:  # pragma: no cover - dependency is part of the baseline group
        raise RuntimeError(
            "DIST-S1 inference requires the 'baseline' dependency group. "
            "Install it with `uv sync --group baseline`."
        ) from error

    external_paths = (parameters.model_config_path, parameters.model_weights_path)
    if parameters.model_source == "external" and any(path is None for path in external_paths):
        raise ValueError("External DIST-S1 models require config and weights paths.")
    if parameters.model_source != "external" and any(path is not None for path in external_paths):
        raise ValueError("Packaged DIST-S1 models do not accept config or weights paths.")

    return load_transformer_model(
        lib_model_token=parameters.model_source,
        model_cfg_path=parameters.model_config_path,
        model_wts_path=parameters.model_weights_path,
        device=parameters.device,
        model_compilation=parameters.model_compilation,
        batch_size=parameters.patch_batch_size,
        dtype=parameters.dtype,
    )


def run_dist_s1_sample(
    sample: DistS1SampleInput,
    *,
    model: torch.nn.Module,
    parameters: DistS1InferenceParameters,
    estimate_normal_parameters: NormalParameterEstimator | None = None,
    despeckle_gamma0: Despeckler | None = None,
) -> DistS1Result:
    """Estimate a learned S1 baseline and compare one post acquisition against it.

    DISFOR stores 10 m S1 backscatter in dB, while the released DIST-S1
    transformer consumes 30 m ``logit(gamma0)`` values. Backscatter is therefore
    converted to linear gamma0, spatially averaged, TV-despeckled, and only then
    transformed to the logit domain. Values outside the final logit domain are
    represented as NaN and follow distmetrics' nodata path.

    Args:
        sample: Curated S1 baseline and target acquisition from the adapter.
        model: Loaded distmetrics spatiotemporal transformer.
        parameters: Inference, device, and alert-threshold settings.
        estimate_normal_parameters: Optional injected distmetrics-compatible
            estimator, primarily for focused tests.
        despeckle_gamma0: Optional injected distmetrics-compatible despeckler,
            primarily for focused tests.

    Returns:
        Per-pixel metric, alert status, and learned baseline parameters.
    """
    _validate_parameters(parameters)
    baseline_db = sample.baseline_db.detach().cpu().numpy().astype(np.float32, copy=False)
    post_db = sample.post_db.detach().cpu().numpy().astype(np.float32, copy=False)
    _validate_sample_shapes(
        baseline_db,
        post_db,
        model=model,
        spatial_downsample_factor=parameters.spatial_downsample_factor,
        stride=parameters.stride,
    )

    if parameters.apply_despeckling and despeckle_gamma0 is None:
        despeckle_gamma0 = _distmetrics_despeckler()

    baseline_model_values = prepare_dist_s1_model_values(
        baseline_db,
        spatial_downsample_factor=parameters.spatial_downsample_factor,
        despeckle_gamma0=despeckle_gamma0 if parameters.apply_despeckling else None,
        despeckling_interpolation_method=parameters.despeckling_interpolation_method,
    )
    post_model_values = prepare_dist_s1_model_values(
        post_db,
        spatial_downsample_factor=parameters.spatial_downsample_factor,
        despeckle_gamma0=despeckle_gamma0 if parameters.apply_despeckling else None,
        despeckling_interpolation_method=parameters.despeckling_interpolation_method,
    )
    estimator = (
        _distmetrics_estimator()
        if estimate_normal_parameters is None
        else estimate_normal_parameters
    )
    mean, sigma = estimator(
        model,
        list(baseline_model_values[:, 0]),
        list(baseline_model_values[:, 1]),
        stride=parameters.stride,
        batch_size=parameters.patch_batch_size,
        tqdm_enabled=parameters.tqdm_enabled,
        memory_strategy=parameters.memory_strategy,
        device=parameters.device,
        dtype=parameters.dtype,
        fill_value=0.0,
    )
    mean = np.asarray(mean, dtype=np.float32)
    sigma = np.asarray(sigma, dtype=np.float32)
    if mean.shape != post_model_values.shape or sigma.shape != post_model_values.shape:
        raise ValueError(
            "DIST-S1 baseline estimator must return mean and sigma with shape "
            f"{post_model_values.shape}, got {mean.shape} and {sigma.shape}."
        )

    metric = _maximum_standardized_deviation(
        post=post_model_values,
        mean=mean,
        sigma=sigma,
    )
    alert_status = classify_dist_s1_metric(
        metric,
        low_confidence_threshold=parameters.low_confidence_threshold,
        high_confidence_threshold=parameters.high_confidence_threshold,
    )
    return DistS1Result(
        metric=metric,
        alert_status=alert_status,
        baseline_mean=mean,
        baseline_sigma=sigma,
    )


def db_to_logit_gamma0(
    values_db: Float[np.ndarray, "..."],  # noqa: F722
) -> Float[np.ndarray, "..."]:  # noqa: F722
    """Convert decibel backscatter to the DIST-S1 ``logit(gamma0)`` domain."""
    return _gamma0_to_logit(_db_to_gamma0(values_db))


def prepare_dist_s1_model_values(
    values_db: Float[np.ndarray, "... height width"],  # noqa: F722
    *,
    spatial_downsample_factor: int,
    despeckle_gamma0: Despeckler | None = None,
    despeckling_interpolation_method: Literal["none", "nearest", "bilinear"] = "bilinear",
) -> Float[np.ndarray, "... model_height model_width"]:  # noqa: F722
    """Convert 10 m DISFOR dB pixels to despeckled model-resolution logits."""
    if spatial_downsample_factor <= 0:
        raise ValueError("spatial_downsample_factor must be positive.")
    if despeckling_interpolation_method not in {"none", "nearest", "bilinear"}:
        raise ValueError(
            "despeckling_interpolation_method must be 'none', 'nearest', or 'bilinear'."
        )

    gamma0 = _db_to_gamma0(values_db)
    if spatial_downsample_factor > 1:
        gamma0 = _spatial_block_mean(gamma0, factor=spatial_downsample_factor)
    if despeckle_gamma0 is not None:
        gamma0 = _despeckle_stack(
            gamma0,
            despeckle_gamma0=despeckle_gamma0,
            interpolation_method=despeckling_interpolation_method,
        )
    return _gamma0_to_logit(gamma0)


def _db_to_gamma0(values_db: np.ndarray) -> np.ndarray:
    values = np.asarray(values_db, dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        gamma0 = np.power(10.0, values / 10.0)
    gamma0[~np.isfinite(values)] = np.nan
    return gamma0


def _gamma0_to_logit(gamma0: np.ndarray) -> np.ndarray:
    valid = np.isfinite(gamma0) & (gamma0 > 0.0) & (gamma0 < 1.0)
    output = np.full(gamma0.shape, np.nan, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        output[valid] = np.log(gamma0[valid]) - np.log1p(-gamma0[valid])
    return output


def _spatial_block_mean(values: np.ndarray, *, factor: int) -> np.ndarray:
    height, width = values.shape[-2:]
    if height % factor != 0 or width % factor != 0:
        raise ValueError(
            f"Spatial dimensions {(height, width)} must be divisible by "
            f"spatial_downsample_factor={factor}."
        )

    reshaped = values.reshape(
        *values.shape[:-2],
        height // factor,
        factor,
        width // factor,
        factor,
    )
    finite = np.isfinite(reshaped)
    totals = np.where(finite, reshaped, 0.0).sum(axis=(-3, -1))
    counts = finite.sum(axis=(-3, -1))
    output = np.full(totals.shape, np.nan, dtype=np.float32)
    np.divide(totals, counts, out=output, where=counts > 0)
    return output


def _despeckle_stack(
    values: np.ndarray,
    *,
    despeckle_gamma0: Despeckler,
    interpolation_method: Literal["none", "nearest", "bilinear"],
) -> np.ndarray:
    height, width = values.shape[-2:]
    flattened = values.reshape(-1, height, width)
    despeckled = [
        np.asarray(
            despeckle_gamma0(
                image,
                interp_method=interpolation_method,
                preserve_exterior_mask=True,
            ),
            dtype=np.float32,
        )
        for image in flattened
    ]
    return np.stack(despeckled).reshape(values.shape)


def classify_dist_s1_metric(
    metric: Float[np.ndarray, "height width"],  # noqa: F722
    *,
    low_confidence_threshold: float,
    high_confidence_threshold: float,
) -> UInt8[np.ndarray, "height width"]:  # noqa: F722
    """Classify a DIST-S1 metric into first low/high acquisition statuses."""
    if low_confidence_threshold < 0.0:
        raise ValueError("low_confidence_threshold must be non-negative.")
    if high_confidence_threshold <= low_confidence_threshold:
        raise ValueError("high_confidence_threshold must exceed low_confidence_threshold.")

    values = np.asarray(metric)
    status = np.full(values.shape, NODATA_STATUS, dtype=np.uint8)
    finite = np.isfinite(values)
    status[finite] = NO_DISTURBANCE_STATUS
    status[finite & (values >= low_confidence_threshold)] = FIRST_LOW_CONFIDENCE_STATUS
    status[finite & (values >= high_confidence_threshold)] = FIRST_HIGH_CONFIDENCE_STATUS
    return status


def _distmetrics_estimator() -> NormalParameterEstimator:
    try:
        from distmetrics.tf_inference import estimate_normal_params
    except ImportError as error:  # pragma: no cover - dependency is part of the baseline group
        raise RuntimeError(
            "DIST-S1 inference requires the 'baseline' dependency group. "
            "Install it with `uv sync --group baseline`."
        ) from error
    return estimate_normal_params


def _distmetrics_despeckler() -> Despeckler:
    try:
        from distmetrics.despeckle import despeckle_one_rtc_arr_with_tv
    except ImportError as error:  # pragma: no cover - dependency is part of the baseline group
        raise RuntimeError(
            "DIST-S1 inference requires the 'baseline' dependency group. "
            "Install it with `uv sync --group baseline`."
        ) from error
    return despeckle_one_rtc_arr_with_tv


def _validate_parameters(parameters: DistS1InferenceParameters) -> None:
    if parameters.spatial_downsample_factor <= 0:
        raise ValueError("spatial_downsample_factor must be positive.")
    if parameters.despeckling_interpolation_method not in {"none", "nearest", "bilinear"}:
        raise ValueError(
            "despeckling_interpolation_method must be 'none', 'nearest', or 'bilinear'."
        )
    if parameters.stride <= 0:
        raise ValueError("stride must be positive.")
    if parameters.patch_batch_size <= 0:
        raise ValueError("patch_batch_size must be positive.")
    if parameters.memory_strategy not in {"high", "low"}:
        raise ValueError("memory_strategy must be 'high' or 'low'.")
    if parameters.dtype not in {"float32", "bfloat16"}:
        raise ValueError("dtype must be 'float32' or 'bfloat16'.")
    classify_dist_s1_metric(
        np.empty((0, 0), dtype=np.float32),
        low_confidence_threshold=parameters.low_confidence_threshold,
        high_confidence_threshold=parameters.high_confidence_threshold,
    )


def _validate_sample_shapes(
    baseline: np.ndarray,
    post: np.ndarray,
    *,
    model: torch.nn.Module,
    spatial_downsample_factor: int,
    stride: int,
) -> None:
    if baseline.ndim != 4 or baseline.shape[1] != 2:
        raise ValueError(
            f"DIST-S1 baseline must have shape time/2/height/width, got {baseline.shape}."
        )
    if post.shape != baseline.shape[1:]:
        raise ValueError(
            f"DIST-S1 post image must have shape {baseline.shape[1:]}, got {post.shape}."
        )
    if baseline.shape[0] == 0:
        raise ValueError("DIST-S1 baseline must contain at least one acquisition.")

    max_sequence_length = getattr(model, "max_seq_len", None)
    if max_sequence_length is not None and baseline.shape[0] > int(max_sequence_length):
        raise ValueError(
            f"DIST-S1 baseline has {baseline.shape[0]} acquisitions, but the model accepts "
            f"at most {max_sequence_length}."
        )
    input_size = getattr(model, "input_size", None)
    if input_size is not None:
        source_shape = post.shape[-2:]
        if any(size % spatial_downsample_factor != 0 for size in source_shape):
            raise ValueError(
                f"DIST-S1 source image dimensions {source_shape} must be divisible by "
                f"spatial_downsample_factor={spatial_downsample_factor}."
            )
        model_shape = tuple(size // spatial_downsample_factor for size in source_shape)
        minimum_model_size = int(input_size) + 2 * stride
        if min(model_shape) < minimum_model_size:
            minimum_source_size = minimum_model_size * spatial_downsample_factor
            raise ValueError(
                f"DIST-S1 source image dimensions {source_shape} must be at least "
                f"{(minimum_source_size, minimum_source_size)} to provide three "
                f"stride={stride} model windows per axis."
            )


def _maximum_standardized_deviation(
    *,
    post: np.ndarray,
    mean: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    valid = np.isfinite(post) & np.isfinite(mean) & np.isfinite(sigma) & (sigma > 0.0)
    z_scores = np.full(post.shape, np.nan, dtype=np.float32)
    z_scores[valid] = np.abs(post[valid] - mean[valid]) / sigma[valid]
    metric = np.full(post.shape[-2:], np.nan, dtype=np.float32)
    has_value = np.any(np.isfinite(z_scores), axis=0)
    if np.any(has_value):
        metric[has_value] = np.nanmax(z_scores[:, has_value], axis=0)
    return metric
