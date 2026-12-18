import math

import torch
from jaxtyping import Float
from torch import nn


class OneDPositionalEmbedding(nn.Module):
    """Embed scalar 1D positions with fixed sinusoidal Fourier features."""

    def __init__(
        self,
        output_dim: int,
        max_period: float,
        min_period: float = 1.0,
        noise_std: float = 0.0,
        clamp_positions: bool = True,
        wrap_above_period: bool = False,
    ) -> None:
        """Initialize the 1D positional embedding.

        Args:
            output_dim: Embedding size.
            max_period: Largest sinusoidal period.
            min_period: Smallest sinusoidal period.
            noise_std: Standard deviation of train-time Gaussian position noise.
            clamp_positions: Whether to clamp positions into ``[0, max_period]``.
            wrap_above_period: Whether to wrap positions modulo ``max_period`` after
                adding noise.

        Raises:
            ValueError: If any dimension, period, or noise parameter is invalid.
        """
        super().__init__()
        if output_dim <= 0:
            msg = f"output_dim must be positive, got {output_dim}."
            raise ValueError(msg)
        if min_period <= 0.0:
            msg = f"min_period must be positive, got {min_period}."
            raise ValueError(msg)
        if max_period <= 0.0:
            msg = f"max_period must be positive, got {max_period}."
            raise ValueError(msg)
        if min_period > max_period:
            msg = f"min_period must be <= max_period, got {min_period} and {max_period}."
            raise ValueError(msg)
        if noise_std < 0.0:
            msg = f"noise_std must be non-negative, got {noise_std}."
            raise ValueError(msg)
        self.output_dim = output_dim
        self.min_period = min_period
        self.max_period = max_period
        self.noise_std = noise_std
        self.clamp_positions = clamp_positions
        self.wrap_above_period = wrap_above_period
        num_periods = math.ceil(output_dim / 2)
        self.register_buffer(
            "periods",
            torch.logspace(
                math.log10(min_period),
                math.log10(max_period),
                steps=num_periods,
            ),
        )

    def forward(
        self,
        positions: Float[torch.Tensor, "..."],  # noqa: F722
        valid_mask: torch.Tensor | None = None,
    ) -> Float[torch.Tensor, "... embedding"]:  # noqa: F722
        """Embed scalar positions.

        Args:
            positions: Scalar positions to embed.
            valid_mask: Optional mask identifying real, non-padded positions.

        Returns:
            Per-position embeddings, with padded positions zeroed when a mask is
            provided.
        """
        output_dtype = positions.dtype if torch.is_floating_point(positions) else self.periods.dtype
        compute_dtype = (
            torch.float32 if output_dtype in {torch.float16, torch.bfloat16} else output_dtype
        )
        positions = positions.to(device=self.periods.device, dtype=compute_dtype)
        if self.training and self.noise_std > 0.0:
            positions = positions + torch.randn_like(positions) * self.noise_std
        if self.wrap_above_period:
            positions = positions.remainder(self.max_period)
        if self.clamp_positions:
            positions = positions.clamp(min=0.0, max=self.max_period)

        scaled_positions = positions[..., None] / self.periods.to(dtype=positions.dtype)
        embedding = positions.new_empty(*positions.shape, self.output_dim)
        embedding[..., 0::2] = torch.sin(2.0 * math.pi * scaled_positions)
        embedding[..., 1::2] = torch.cos(
            2.0 * math.pi * scaled_positions[..., : embedding[..., 1::2].shape[-1]]
        )
        embedding = embedding.to(dtype=output_dtype)
        if valid_mask is None:
            return embedding
        valid_mask = valid_mask.to(device=embedding.device)
        return embedding.masked_fill(~valid_mask[..., None], 0.0)
