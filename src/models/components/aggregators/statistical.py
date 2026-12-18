import re
from collections.abc import Sequence

import torch
from jaxtyping import Float, Int
from torch import nn

from src.models.components.dl_blocks import MLP
from src.models.components.types import EncodedSampleBatch, EncodedTimeSeriesBatch

from .base import DisforAggregator


class StatisticalAggregator(DisforAggregator):
    """Aggregate recent and context time series with configurable statistics."""

    def __init__(
        self,
        statistics: Sequence[str],
        post_mlps_output_dim: int | None,
        position_embedding: nn.Module | None = None,
        pre_mlp_input_dim: int | None = None,
        pre_mlp_hidden_dims: Sequence[int] = (),
        pre_mlp_output_dim: int | None = None,
        post_mlps_hidden_dims: Sequence[int] = (),
        share_mlp_recent_context: bool = False,
        dropout: float = 0.0,
    ) -> None:
        """Initialize the statistical aggregator.

        Args:
            statistics: Statistics to compute. Supported values are ``mean``,
                ``max``, ``min``, ``std``, and any number of quartiles such as
                ``quartile25``, ``quartil75``, or ``quartile0.5``.
            post_mlps_output_dim: Output size of the post-statistics MLPs. If
                omitted, skip the post-MLPs.
            position_embedding: Optional module embedding frame age in days. Its
                output size must match the image embedding size because it is
                summed into frame embeddings before computing statistics.
            pre_mlp_input_dim: Input size of the pre-statistics MLP. If omitted, use a
                lazy first layer.
            pre_mlp_hidden_dims: Hidden layer sizes for the pre-statistics MLP applied
                after adding position embeddings and before temporal statistics.
            pre_mlp_output_dim: Output size of the pre-statistics MLP. If omitted,
                skip the pre-MLP.
            post_mlps_hidden_dims: Hidden layer sizes for the post-statistics MLPs.
            share_mlp_recent_context: If true, use one shared post-MLP instance
                for recent and context features.
            dropout: Dropout probability in branch MLP hidden layers.
        """
        super().__init__()
        if not statistics:
            msg = "StatisticalAggregator requires at least one statistic."
            raise ValueError(msg)

        self.statistics = tuple(statistics)
        self._parsed_statistics = tuple(_parse_statistic(statistic) for statistic in statistics)
        self.position_embedding = position_embedding
        self.pre_mlp = (
            None
            if pre_mlp_output_dim is None
            else MLP(
                input_dim=pre_mlp_input_dim,
                hidden_dims=pre_mlp_hidden_dims,
                output_dim=pre_mlp_output_dim,
                dropout=dropout,
            )
        )
        self.post_mlp_recent = (
            nn.Identity()
            if post_mlps_output_dim is None
            else MLP(
                input_dim=None,
                hidden_dims=post_mlps_hidden_dims,
                output_dim=post_mlps_output_dim,
                dropout=dropout,
            )
        )
        if share_mlp_recent_context:
            self.post_mlp_context = self.post_mlp_recent
        elif post_mlps_output_dim is None:
            self.post_mlp_context = nn.Identity()
        else:
            self.post_mlp_context = MLP(
                input_dim=None,
                hidden_dims=post_mlps_hidden_dims,
                output_dim=post_mlps_output_dim,
                dropout=dropout,
            )

    def forward(
        self,
        samples: EncodedSampleBatch,
    ) -> Float[torch.Tensor, "batch embedding"]:  # noqa: F722
        """Compute recent/context statistics and return their fused embedding."""
        recent_features = []
        context_features = []
        for sensor_series in samples.sensors.values():
            recent_features.append(
                self._series_statistics(sensor_series.recent, samples.target_dates)
            )
            if sensor_series.yearly:
                context_features.append(
                    self._series_statistics(
                        self._concatenate(sensor_series.yearly),
                        samples.target_dates,
                    )
                )
            else:
                context_features.append(torch.zeros_like(recent_features[-1]))

        recent = torch.cat(recent_features, dim=-1)
        context = torch.cat(context_features, dim=-1)
        return torch.cat((self.post_mlp_recent(recent), self.post_mlp_context(context)), dim=-1)

    def _series_statistics(
        self,
        series: EncodedTimeSeriesBatch,
        target_dates: Int[torch.Tensor, "batch"] | None = None,  # noqa: F722, F821
    ) -> Float[torch.Tensor, "batch feature"]:  # noqa: F722
        assert series.values.shape[-2:] == (1, 1), (
            f"StatisticalAggregator expects (1, 1) spatial input, got {series.values.shape[-2:]}."
        )
        series = self._add_time_embedding(series, target_dates)
        series = self._apply_pre_mlp(series)
        valid = series.valid_mask[:, :, None, None, None]
        stats = [
            _compute_statistic(series.values, valid, statistic)
            for statistic in self._parsed_statistics
        ]
        return torch.cat([stat.flatten(start_dim=1) for stat in stats], dim=-1)

    def _add_time_embedding(
        self,
        series: EncodedTimeSeriesBatch,
        target_dates: Int[torch.Tensor, "batch"] | None,  # noqa: F722, F821
    ) -> EncodedTimeSeriesBatch:
        if self.position_embedding is None:
            return series
        if target_dates is None:
            msg = "target_dates are required when StatisticalAggregator uses position_embedding."
            raise ValueError(msg)

        frame_age_days = (target_dates[:, None] - series.dates).to(dtype=series.values.dtype)
        positional_embedding = self.position_embedding(frame_age_days, series.valid_mask)
        if positional_embedding.shape[-1] != series.values.shape[2]:
            msg = (
                "Position embedding output dimension must match image embedding dimension, "
                f"got {positional_embedding.shape[-1]} and {series.values.shape[2]}."
            )
            raise ValueError(msg)

        expanded_positional_embedding = positional_embedding[:, :, :, None, None]
        return EncodedTimeSeriesBatch(
            dates=series.dates,
            values=series.values + expanded_positional_embedding,
            valid_mask=series.valid_mask,
        )

    def _apply_pre_mlp(self, series: EncodedTimeSeriesBatch) -> EncodedTimeSeriesBatch:
        if self.pre_mlp is None:
            return series

        channels_last = series.values.movedim(2, -1)
        transformed = self.pre_mlp(channels_last).movedim(-1, 2)
        return EncodedTimeSeriesBatch(
            dates=series.dates,
            values=transformed,
            valid_mask=series.valid_mask,
        )

    def _concatenate(self, series: Sequence[EncodedTimeSeriesBatch]) -> EncodedTimeSeriesBatch:
        return EncodedTimeSeriesBatch(
            dates=torch.cat([item.dates for item in series], dim=1),
            values=torch.cat([item.values for item in series], dim=1),
            valid_mask=torch.cat([item.valid_mask for item in series], dim=1),
        )


def _parse_statistic(name: str) -> tuple[str, float | None]:
    normalized = name.lower().replace("_", "")
    if normalized in {"mean", "max", "min", "std"}:
        return normalized, None

    match = re.fullmatch(r"(?:quartil(?:e)?|q)(\d{1,2}|100|0?\.\d+)", normalized)
    if match is not None:
        value = float(match.group(1))
        quantile = value if value <= 1.0 else value / 100.0
        if not 0.0 <= quantile <= 1.0:
            msg = f"Quartile value must be between 0 and 100, got {name}."
            raise ValueError(msg)
        return "quartile", quantile

    msg = f"Unsupported statistic: {name}."
    raise ValueError(msg)


def _compute_statistic(
    values: Float[torch.Tensor, "batch time embedding height width"],  # noqa: F722
    valid: torch.Tensor,
    statistic: tuple[str, float | None],
) -> Float[torch.Tensor, "batch embedding height width"]:  # noqa: F722
    name, quantile = statistic
    if values.shape[1] == 0:
        return values.new_zeros(values.shape[0], values.shape[2], values.shape[3], values.shape[4])

    if name == "mean":
        numerator = values.masked_fill(~valid, 0.0).sum(dim=1)
        denominator = valid.sum(dim=1).clamp_min(1)
        return numerator / denominator
    if name == "max":
        masked = values.masked_fill(~valid, -torch.inf)
        return torch.nan_to_num(masked.max(dim=1).values, neginf=0.0)
    if name == "min":
        masked = values.masked_fill(~valid, torch.inf)
        return torch.nan_to_num(masked.min(dim=1).values, posinf=0.0)
    if name == "std":
        mean = _compute_statistic(values, valid, ("mean", None))
        centered = (values - mean[:, None]).masked_fill(~valid, 0.0)
        denominator = valid.sum(dim=1).clamp_min(1)
        return torch.sqrt(
            centered.square().sum(dim=1) / denominator + torch.finfo(values.dtype).eps
        )
    if name == "quartile":
        if quantile is None:
            msg = "Quartile statistic requires a quantile value."
            raise ValueError(msg)
        masked = values.masked_fill(~valid, torch.nan)
        if masked.dtype not in (torch.float32, torch.float64):
            masked = masked.float()
        return torch.nan_to_num(torch.nanquantile(masked, q=quantile, dim=1))

    msg = f"Unsupported parsed statistic: {name}."
    raise ValueError(msg)
