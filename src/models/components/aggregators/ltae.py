from collections.abc import Sequence
from math import sqrt
from typing import Literal

import torch
from jaxtyping import Float
from torch import nn

from src.models.components.dl_blocks import MLP
from src.models.components.types import EncodedSampleBatch

from .base import DisforAggregator
from .temporal import _extract_current, _merge_series, _sort_by_date, _time_positions


class MaskedLTAE(nn.Module):
    """Lightweight temporal attention with support for padded sequences.

    Adapted from the MIT-licensed implementation at
    https://github.com/VSainteuf/lightweight-temporal-attention-pytorch. The
    fixed-length input normalization is replaced with per-timestep
    normalization, and invalid timesteps are masked before softmax.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_head: int,
        d_k: int,
        mlp_hidden_dims: Sequence[int],
        output_dim: int,
        position_embedding: nn.Module,
        dropout: float = 0.2,
    ) -> None:
        """Initialize the masked LTAE.

        Args:
            input_dim: Input feature dimension per timestep.
            d_model: Feature dimension used by temporal attention.
            n_head: Number of attention heads.
            d_k: Key and learned-query dimension per head.
            mlp_hidden_dims: Hidden dimensions after concatenating head outputs.
            output_dim: Output feature dimension.
            position_embedding: Module mapping scalar positions to ``d_model`` features.
            dropout: Dropout probability in attention and the output MLP.
        """
        super().__init__()
        if min(input_dim, d_model, n_head, d_k, output_dim) <= 0:
            raise ValueError("LTAE dimensions must be positive.")
        if d_model % n_head != 0:
            msg = f"d_model must be divisible by n_head, got {d_model} and {n_head}."
            raise ValueError(msg)
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")

        self.input_dim = input_dim
        self.d_model = d_model
        self.n_head = n_head
        self.d_k = d_k
        self.position_embedding = position_embedding
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.queries = nn.Parameter(torch.empty(n_head, d_k))
        nn.init.normal_(self.queries, mean=0.0, std=sqrt(2.0 / d_k))
        self.key_projection = nn.Linear(d_model, n_head * d_k)
        nn.init.normal_(self.key_projection.weight, mean=0.0, std=sqrt(2.0 / d_k))
        self.attention_dropout = nn.Dropout(dropout)
        self.output_mlp = MLP(
            input_dim=d_model,
            hidden_dims=mlp_hidden_dims,
            output_dim=output_dim,
            dropout=dropout,
        )
        self.output_norm = nn.LayerNorm(output_dim)

    def forward(
        self,
        values: Float[torch.Tensor, "batch time input"],  # noqa: F722
        positions: Float[torch.Tensor, "batch time"],  # noqa: F722
        valid_mask: torch.Tensor,
    ) -> Float[torch.Tensor, "batch output"]:  # noqa: F722
        """Aggregate a padded temporal sequence into one feature vector."""
        if values.ndim != 3 or values.shape[-1] != self.input_dim:
            msg = f"Expected LTAE input shape [batch, time, {self.input_dim}], got {values.shape}."
            raise ValueError(msg)
        if positions.shape != values.shape[:2] or valid_mask.shape != values.shape[:2]:
            raise ValueError("LTAE positions and valid_mask must match the batch and time axes.")
        torch._assert_async(
            valid_mask.any(dim=1).all(),
            "Every LTAE sequence must contain at least one valid observation.",
        )

        encoded = self.input_projection(self.input_norm(values))
        positional = self.position_embedding(positions, valid_mask).to(dtype=encoded.dtype)
        if positional.shape != encoded.shape:
            msg = f"Expected positional embeddings shaped {encoded.shape}, got {positional.shape}."
            raise ValueError(msg)
        encoded = encoded + positional

        batch_size, sequence_length, _ = encoded.shape
        keys = self.key_projection(encoded).reshape(
            batch_size, sequence_length, self.n_head, self.d_k
        )
        logits = torch.einsum("hd,bthd->bht", self.queries, keys) / sqrt(self.d_k)
        logits = logits.masked_fill(~valid_mask[:, None], -torch.inf)
        attention = self.attention_dropout(torch.softmax(logits, dim=-1))

        head_dim = self.d_model // self.n_head
        head_values = encoded.reshape(batch_size, sequence_length, self.n_head, head_dim)
        attended = torch.einsum("bht,bthd->bhd", attention, head_values)
        attended = attended.flatten(start_dim=1)
        return self.output_norm(self.output_mlp(attended))


class LTAEAggregator(DisforAggregator):
    """Apply masked LTAE per pixel over one merged cross-sensor timeline."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_head: int,
        d_k: int,
        mlp_hidden_dims: Sequence[int],
        ltae_output_dim: int,
        position_embedding: nn.Module,
        mode: Literal["context_only", "context_and_current"] = "context_and_current",
        time_mode: Literal["target_relative", "target_year_end"] = "target_year_end",
        post_mlp_hidden_dims: Sequence[int] = (),
        post_mlp_output_dim: int | None = None,
        dropout: float = 0.2,
    ) -> None:
        """Initialize the LTAE aggregator.

        Args:
            input_dim: Common output dimension of every sensor image processor.
            d_model: Feature dimension used by temporal attention.
            n_head: Number of attention heads.
            d_k: Key and learned-query dimension per head.
            mlp_hidden_dims: Hidden dimensions inside LTAE's output MLP.
            ltae_output_dim: LTAE output dimension per pixel.
            position_embedding: Module mapping temporal positions to ``d_model`` features.
            mode: Whether LTAE sees the current observation or only its context.
            time_mode: Anchor used to calculate temporal positions.
            post_mlp_hidden_dims: Hidden dimensions in the pointwise post-LTAE MLP.
            post_mlp_output_dim: Pointwise output size. If omitted, skip the post-MLP.
            dropout: Dropout probability in LTAE and the pointwise post-MLP.
        """
        super().__init__()
        if mode not in {"context_only", "context_and_current"}:
            raise ValueError(f"Unsupported LTAE aggregation mode: {mode}.")
        if time_mode not in {"target_relative", "target_year_end"}:
            raise ValueError(f"Unsupported LTAE time mode: {time_mode}.")
        if mode == "context_only" and post_mlp_output_dim is None:
            raise ValueError(
                "context_only requires post_mlp_output_dim to fuse history and current."
            )

        self.input_dim = input_dim
        self.mode = mode
        self.time_mode = time_mode
        self.ltae = MaskedLTAE(
            input_dim=input_dim,
            d_model=d_model,
            n_head=n_head,
            d_k=d_k,
            mlp_hidden_dims=mlp_hidden_dims,
            output_dim=ltae_output_dim,
            position_embedding=position_embedding,
            dropout=dropout,
        )
        post_input_dim = ltae_output_dim + (input_dim if mode == "context_only" else 0)
        self.post_mlp = (
            nn.Identity()
            if post_mlp_output_dim is None
            else MLP(
                input_dim=post_input_dim,
                hidden_dims=post_mlp_hidden_dims,
                output_dim=post_mlp_output_dim,
                dropout=dropout,
            )
        )

    def forward(
        self,
        samples: EncodedSampleBatch,
    ) -> Float[torch.Tensor, "batch embedding"]:  # noqa: F722
        """Merge sensors, run per-pixel LTAE, and return a flattened embedding."""
        dates, values, valid_mask, current_mask = _merge_series(samples, self.input_dim)
        current = _extract_current(values, current_mask)

        if self.mode == "context_only":
            valid_mask = valid_mask & ~current_mask
            torch._assert_async(
                valid_mask.any(dim=1).all(),
                "context_only requires at least one valid historical observation per sample.",
            )

        dates, values, valid_mask = _sort_by_date(dates, values, valid_mask)
        positions = _time_positions(dates, samples.target_dates, self.time_mode, valid_mask)
        batch_size, sequence_length, _, height, width = values.shape
        pixel_values = values.permute(0, 3, 4, 1, 2).reshape(
            batch_size * height * width, sequence_length, self.input_dim
        )
        pixel_positions = (
            positions[:, None, None]
            .expand(-1, height, width, -1)
            .reshape(batch_size * height * width, sequence_length)
        )
        pixel_mask = (
            valid_mask[:, None, None]
            .expand(-1, height, width, -1)
            .reshape(batch_size * height * width, sequence_length)
        )
        aggregated = self.ltae(pixel_values, pixel_positions, pixel_mask).reshape(
            batch_size, height, width, -1
        )

        if self.mode == "context_only":
            aggregated = torch.cat((aggregated, current.movedim(1, -1)), dim=-1)
        return self.post_mlp(aggregated).flatten(start_dim=1)
