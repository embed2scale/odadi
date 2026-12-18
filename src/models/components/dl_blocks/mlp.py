from collections.abc import Sequence

import torch
from jaxtyping import Float
from torch import nn


class MLP(nn.Module):
    """Fully connected network for vector or per-position tensor embeddings."""

    def __init__(
        self,
        input_dim: int | None,
        hidden_dims: Sequence[int],
        output_dim: int,
        dropout: float = 0.0,
        activation: type[nn.Module] = nn.ReLU,
    ) -> None:
        """Initialize the MLP.

        Args:
            input_dim: Input feature size. If omitted, use a lazy first layer.
            hidden_dims: Hidden layer sizes.
            output_dim: Output feature size.
            dropout: Dropout probability applied after hidden activations.
            activation: Activation module type used between linear layers.
        """
        super().__init__()
        dims = [*hidden_dims, output_dim]
        layers: list[nn.Module] = []
        previous_dim = input_dim

        for layer_idx, dim in enumerate(dims):
            is_first = layer_idx == 0
            is_last = layer_idx == len(dims) - 1
            if is_first and previous_dim is None:
                layers.append(nn.LazyLinear(dim))
            else:
                if previous_dim is None:
                    msg = "Only the first MLP layer can be lazy."
                    raise ValueError(msg)
                layers.append(nn.Linear(previous_dim, dim))

            if not is_last:
                layers.append(nn.LayerNorm(dim))
                layers.append(activation())
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
            previous_dim = dim

        self.network = nn.Sequential(*layers)

    def forward(
        self,
        x: Float[torch.Tensor, "... feature"],  # noqa: F722
    ) -> Float[torch.Tensor, "... output"]:  # noqa: F722
        """Apply the MLP to the final tensor dimension."""
        return self.network(x)
