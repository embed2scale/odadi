from abc import ABC, abstractmethod

import torch
from jaxtyping import Float
from torch import nn

from src.models.components.types import EncodedSampleBatch


class DisforAggregator(nn.Module, ABC):
    """Aggregate image-encoded DISFOR inputs into one embedding."""

    @abstractmethod
    def forward(
        self,
        samples: EncodedSampleBatch,
    ) -> Float[torch.Tensor, "batch embedding"]:  # noqa: F722
        """Aggregate encoded recent/yearly sensor inputs.

        Args:
            samples: Image-encoded sample batch with temporal metadata retained.

        Returns:
            One embedding per sample for the prediction head.
        """
