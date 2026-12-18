from abc import ABC, abstractmethod

import torch
from jaxtyping import Float, Int
from torch import nn

from src.models.components.dl_blocks import MLP
from src.models.components.types import DisforPrediction


class DisforPredictor(nn.Module, ABC):
    """Predict DISFOR targets from a fused sample feature map."""

    @abstractmethod
    def forward(
        self,
        embedding: Float[torch.Tensor, "batch embedding"],  # noqa: F722
        target_dates: Int[torch.Tensor, "batch"] | None = None,  # noqa: F722, F821
    ) -> DisforPrediction:
        """Predict disturbance classes.

        Args:
            embedding: Fused sample embedding.
            target_dates: Optional target dates as proleptic Gregorian ordinals.

        Returns:
            Disturbance logits.
        """


class PaperBinaryPredictor(DisforPredictor):
    """Expose the paper's scalar disturbance logit as a two-class prediction."""

    def __init__(
        self,
        hidden_size: int = 128,
        disturbance_class_id: int = 0,
        no_disturbance_class_id: int = 1,
    ) -> None:
        """Initialize the paper's linear binary classification head.

        Args:
            hidden_size: Temporal embedding dimension.
            disturbance_class_id: Output index representing disturbance.
            no_disturbance_class_id: Output index representing no disturbance.
        """
        super().__init__()
        if {disturbance_class_id, no_disturbance_class_id} != {0, 1}:
            raise ValueError(
                "PaperBinaryPredictor requires disturbance and no-disturbance IDs to be 0 and 1."
            )
        self.disturbance_class_id = disturbance_class_id
        self.no_disturbance_class_id = no_disturbance_class_id
        self.linear = nn.Linear(hidden_size, 1)

    def forward(
        self,
        embedding: Float[torch.Tensor, "batch hidden"],  # noqa: F722
        target_dates: Int[torch.Tensor, "batch"] | None = None,  # noqa: F722, F821
    ) -> DisforPrediction:
        """Return equivalent two-class logits."""
        del target_dates
        disturbance_logit = self.linear(embedding).squeeze(-1)
        baseline_logit = torch.zeros_like(disturbance_logit)
        logits = [baseline_logit, baseline_logit]
        logits[self.disturbance_class_id] = disturbance_logit
        return DisforPrediction(disturbance_logits=torch.stack(logits, dim=1))


class MLPDisforPredictor(DisforPredictor):
    """Shared MLP trunk with a disturbance classification head."""

    def __init__(
        self,
        trunk_output_dim: int | None,
        disturbance_classes: int,
        trunk_hidden_dims: list[int] | tuple[int, ...] = (),
        head_hidden_dims: list[int] | tuple[int, ...] = (),
        absolute_date_embedding: nn.Module | None = None,
        dropout: float = 0.0,
        absolute_date_reference_ordinal: float = 730120.0,
    ) -> None:
        """Initialize the disturbance classification head.

        Args:
            trunk_output_dim: Output size of the shared MLP trunk. If omitted,
                skip the trunk MLP.
            disturbance_classes: Number of disturbance classes.
            trunk_hidden_dims: Hidden layer sizes in the shared trunk.
            head_hidden_dims: Hidden layer sizes in the classification head.
            absolute_date_embedding: Optional embedding for target day-of-year.
            dropout: Dropout probability in hidden layers.
            absolute_date_reference_ordinal: Reference ordinal defining phase
                zero for absolute date embeddings. Defaults to 2000-01-01.
        """
        super().__init__()
        self.absolute_date_embedding = absolute_date_embedding
        self.absolute_date_reference_ordinal = absolute_date_reference_ordinal
        self.trunk = (
            nn.Identity()
            if trunk_output_dim is None
            else MLP(
                input_dim=None,
                hidden_dims=trunk_hidden_dims,
                output_dim=trunk_output_dim,
                dropout=dropout,
            )
        )
        self.disturbance_head = MLP(
            input_dim=trunk_output_dim,
            hidden_dims=head_hidden_dims,
            output_dim=disturbance_classes,
            dropout=dropout,
        )

    def forward(
        self,
        embedding: Float[torch.Tensor, "batch embedding"],  # noqa: F722
        target_dates: Int[torch.Tensor, "batch"] | None = None,  # noqa: F722, F821
    ) -> DisforPrediction:
        """Predict disturbance classes from an aggregated embedding."""
        embedding = self._add_absolute_date_embedding(embedding, target_dates)
        shared = self.trunk(embedding)
        return DisforPrediction(disturbance_logits=self.disturbance_head(shared))

    def _add_absolute_date_embedding(
        self,
        embedding: Float[torch.Tensor, "batch embedding"],  # noqa: F722
        target_dates: Int[torch.Tensor, "batch"] | None,  # noqa: F722, F821
    ) -> Float[torch.Tensor, "batch embedding_with_date"]:  # noqa: F722
        if self.absolute_date_embedding is None:
            return embedding
        if target_dates is None:
            msg = "target_dates are required when MLPDisforPredictor uses absolute_date_embedding."
            raise ValueError(msg)

        if not getattr(self.absolute_date_embedding, "wrap_above_period", False):
            msg = "absolute_date_embedding must enable wrap_above_period for yearly phase wrapping."
            raise ValueError(msg)

        target_date_phase = (
            target_dates.to(
                device=embedding.device,
                dtype=torch.float32,
            )
            - self.absolute_date_reference_ordinal
        )
        date_embedding = self.absolute_date_embedding(target_date_phase).to(
            device=embedding.device,
            dtype=embedding.dtype,
        )
        return torch.cat((embedding, date_embedding.flatten(start_dim=1)), dim=-1)
