from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float, Int


@dataclass
class TargetBatch:
    """Tensor batch of DISFOR model targets."""

    disturbance_ids: Int[torch.Tensor, "batch"]  # noqa: F722, F821
    time_since_last_event: Float[torch.Tensor, "batch"]  # noqa: F722, F821
    last_event_starts: Float[torch.Tensor, "batch"]  # noqa: F722, F821
    last_event_ends: Float[torch.Tensor, "batch"]  # noqa: F722, F821
    revegetalisation_states: Int[torch.Tensor, "batch"]  # noqa: F722, F821
    is_period: torch.Tensor

    def pin_memory(self) -> TargetBatch:
        """Return a copy whose tensors reside in pinned CPU memory."""
        return TargetBatch(
            disturbance_ids=self.disturbance_ids.pin_memory(),
            time_since_last_event=self.time_since_last_event.pin_memory(),
            last_event_starts=self.last_event_starts.pin_memory(),
            last_event_ends=self.last_event_ends.pin_memory(),
            revegetalisation_states=self.revegetalisation_states.pin_memory(),
            is_period=self.is_period.pin_memory(),
        )
