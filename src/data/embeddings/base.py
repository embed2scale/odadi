from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import date
from typing import Any

import torch
from jaxtyping import Float
from torch import nn


class ImageEmbeddingExtractor(nn.Module, ABC):
    """Interface for models that embed independent sensor frames."""

    def __init__(self, input_size: int) -> None:
        super().__init__()
        if input_size <= 0:
            raise ValueError("input_size must be positive.")
        self.input_size = input_size

    @abstractmethod
    def forward(
        self,
        images: Float[torch.Tensor, "batch channel height width"],  # noqa: F722
        *,
        sensor: str,
        dates: tuple[date, ...] | None = None,
        location: tuple[float, float] | None = None,
    ) -> Float[torch.Tensor, "batch embedding height_out width_out"]:  # noqa: F722
        """Embed independent frames for one sensor."""

    def configuration(self) -> Mapping[str, Any]:
        """Return serializable extractor provenance."""
        return {"class": f"{type(self).__module__}.{type(self).__qualname__}"}


class IdentityEmbeddingExtractor(ImageEmbeddingExtractor):
    """Return frames unchanged for pipeline verification."""

    def forward(
        self,
        images: Float[torch.Tensor, "batch channel height width"],  # noqa: F722
        *,
        sensor: str,
        dates: tuple[date, ...] | None = None,
        location: tuple[float, float] | None = None,
    ) -> Float[torch.Tensor, "batch channel height width"]:  # noqa: F722
        """Return input frames unchanged."""
        del sensor, dates, location
        return images
