"""Current-date attention over image embeddings, independently at each pixel."""

from typing import Literal

import torch
from jaxtyping import Bool, Float
from torch import nn

from src.models.components.types import EncodedSampleBatch

from .base import DisforAggregator
from .temporal import _extract_current, _merge_series, _time_positions


def _expand_pixel_mask(
    mask: Bool[torch.Tensor, "batch time"],  # noqa: F722
    height: int,
    width: int,
) -> Bool[torch.Tensor, "pixels time"]:  # noqa: F722
    """Repeat each sample's temporal mask across its spatial locations."""
    batch, time = mask.shape
    return (
        mask[:, None, None, :].expand(-1, height, width, -1).reshape(batch * height * width, time)
    )


class _AttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, expansion: float, dropout: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, int(d_model * expansion)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(d_model * expansion), d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        tokens: Float[torch.Tensor, "pixels queries embedding"],  # noqa: F722
        context: Float[torch.Tensor, "pixels time embedding"] | None,  # noqa: F722
        valid_mask: Bool[torch.Tensor, "pixels time"],  # noqa: F722
    ) -> Float[torch.Tensor, "pixels queries embedding"]:  # noqa: F722
        query = self.attention_norm(tokens)
        keys = query if context is None else self.attention_norm(context)
        attended, _ = self.attention(
            query, keys, keys, key_padding_mask=~valid_mask, need_weights=False
        )
        tokens = tokens + self.attention_dropout(attended)
        return tokens + self.ffn(self.ffn_norm(tokens))


class PerceiverAggregator(DisforAggregator):
    """Refine the current-date embedding with pixel-wise temporal attention."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_head: int,
        position_embedding: nn.Module,
        mode: Literal["cross_attention", "self_attention"] = "cross_attention",
        depth: int = 2,
        ffn_expansion: float = 2.0,
        time_mode: Literal["target_relative", "target_year_end"] = "target_relative",
        dropout: float = 0.0,
        observation_dropout: float = 0.0,
        include_current_in_context: bool = True,
    ) -> None:
        """Initialize temporal attention.

        Args:
            input_dim: Common channel count produced by the image processors.
            d_model: Token width and output channel count per pixel.
            n_head: Number of attention heads, dividing ``d_model``.
            position_embedding: Maps temporal positions to ``d_model`` features.
            mode: Current token querying fixed context, or full self-attention.
            depth: Number of independently parameterized attention/FFN blocks.
            ffn_expansion: Multiplier for the FFN hidden width.
            time_mode: Anchor used for temporal position embeddings.
            dropout: Attention and residual-branch dropout probability.
            observation_dropout: Training-only probability of masking each context
                observation, shared across pixels. Preserve the current observation
                and restore one context observation if all available context is dropped.
            include_current_in_context: Include the original current token in the
                fixed cross-attention context. Self-attention always includes it.
        """
        super().__init__()
        if min(input_dim, d_model, n_head, depth) <= 0:
            raise ValueError("Attention dimensions and depth must be positive.")
        if d_model % n_head:
            raise ValueError("d_model must be divisible by n_head.")
        if not 0 < ffn_expansion < float("inf") or int(d_model * ffn_expansion) < 1:
            raise ValueError("ffn_expansion must produce a positive finite hidden width.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        if not 0 <= observation_dropout < 1:
            raise ValueError("observation_dropout must be in [0, 1).")
        if mode not in {"cross_attention", "self_attention"}:
            raise ValueError(f"Unsupported attention mode: {mode}.")
        if time_mode not in {"target_relative", "target_year_end"}:
            raise ValueError(f"Unsupported temporal anchor: {time_mode}.")

        self.input_dim = input_dim
        self.d_model = d_model
        self.mode = mode
        self.time_mode = time_mode
        self.observation_dropout = observation_dropout
        self.include_current_in_context = include_current_in_context
        self.position_embedding = position_embedding
        self.input_projection = (
            nn.Identity() if input_dim == d_model else nn.Linear(input_dim, d_model)
        )
        self.blocks = nn.ModuleList(
            [_AttentionBlock(d_model, n_head, ffn_expansion, dropout) for _ in range(depth)]
        )
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, samples: EncodedSampleBatch) -> Float[torch.Tensor, "batch embedding"]:  # noqa: F722
        """Return only the updated current date, flattened in HWC order.

        Attention never mixes spatial locations. Cross-attention requires at
        least one valid context observation per sample unless self-inclusion is enabled.
        """
        dates, values, valid_mask, current_mask = _merge_series(samples, self.input_dim)
        if self.training and self.observation_dropout > 0:
            valid_mask = self._mask_observations(valid_mask, current_mask)
        positions = _time_positions(dates, samples.target_dates, self.time_mode, valid_mask)
        batch, _, _, height, width = values.shape
        tokens = self._encode_tokens(values, positions, valid_mask)
        pixel_current = _expand_pixel_mask(current_mask, height, width)

        context = None
        if self.mode == "cross_attention":
            if not self.include_current_in_context:
                valid_mask = valid_mask & ~current_mask
            torch._assert_async(
                valid_mask.any(dim=1).all(),
                "Cross-attention requires at least one valid context observation per sample.",
            )
            context = tokens
            tokens = _extract_current(tokens, pixel_current)[:, None, :]
        pixel_valid = _expand_pixel_mask(valid_mask, height, width)
        for block in self.blocks:
            tokens = block(tokens, context, pixel_valid)
        current = tokens[:, 0] if context is not None else _extract_current(tokens, pixel_current)
        return self.output_norm(current).reshape(batch, height * width * self.d_model)

    def _encode_tokens(
        self,
        values: Float[torch.Tensor, "batch time channels height width"],  # noqa: F722
        positions: Float[torch.Tensor, "batch time"],  # noqa: F722
        valid_mask: Bool[torch.Tensor, "batch time"],  # noqa: F722
    ) -> Float[torch.Tensor, "pixels time embedding"]:  # noqa: F722
        """Project observations and add temporal embeddings for each pixel."""
        positional = self.position_embedding(positions, valid_mask)
        if positional.shape != (*positions.shape, self.d_model):
            raise ValueError("Position embeddings must have shape [batch, time, d_model].")
        batch, time, _, height, width = values.shape
        padding = ~valid_mask[:, :, None, None, None]
        # Clear padding before projection so even non-finite padding cannot leak into attention.
        values = values.masked_fill(padding, 0.0)
        encoded = self.input_projection(values.movedim(2, -1))
        encoded = encoded + positional.to(dtype=encoded.dtype)[:, :, None, None, :]
        encoded = encoded.masked_fill(padding, 0.0)
        return encoded.permute(0, 2, 3, 1, 4).reshape(batch * height * width, time, self.d_model)

    def _mask_observations(
        self,
        valid_mask: Bool[torch.Tensor, "batch time"],  # noqa: F722
        current_mask: Bool[torch.Tensor, "batch time"],  # noqa: F722
    ) -> Bool[torch.Tensor, "batch time"]:  # noqa: F722
        context = valid_mask & ~current_mask
        draws = torch.rand(valid_mask.shape, device=valid_mask.device)
        keep = context & (draws >= self.observation_dropout)
        # Rescue one uniformly chosen context only when Bernoulli masking drops all.
        restore = context.any(dim=1) & ~keep.any(dim=1)
        indices = draws.masked_fill(~context, -1.0).argmax(dim=1, keepdim=True)
        rescued = torch.zeros_like(keep).scatter(1, indices, restore[:, None])
        return keep | rescued | current_mask
