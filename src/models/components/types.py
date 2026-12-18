from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float, Int


@dataclass(frozen=True)
class DisforPrediction:
    """Model disturbance classification output."""

    disturbance_logits: Float[torch.Tensor, "batch disturbance_class"]  # noqa: F722


@dataclass(frozen=True)
class EncodedTimeSeriesBatch:
    """Image-encoded time series with original temporal metadata."""

    dates: Int[torch.Tensor, "batch time"]  # noqa: F722
    values: Float[torch.Tensor, "batch time embedding height width"]  # noqa: F722
    valid_mask: Bool[torch.Tensor, "batch time"]  # noqa: F722


@dataclass(frozen=True)
class EncodedSensorTimeSeriesBatch:
    """Image-encoded recent and yearly time series for one sensor."""

    recent: EncodedTimeSeriesBatch
    yearly: list[EncodedTimeSeriesBatch]


@dataclass(frozen=True)
class EncodedSampleBatch:
    """Image-encoded DISFOR model inputs before aggregation."""

    sample_ids: Int[torch.Tensor, "batch"]  # noqa: F722, F821
    target_dates: Int[torch.Tensor, "batch"]  # noqa: F722, F821
    target_sensors: list[str]
    sensors: dict[str, EncodedSensorTimeSeriesBatch]
