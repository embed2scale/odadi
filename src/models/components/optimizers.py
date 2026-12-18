"""Optimizers for matrix weights and auxiliary model parameters."""

from collections.abc import Callable, Iterable

import torch
from torch import nn


class MuonAdamW(torch.optim.Optimizer):
    """Use Muon for matrices and AdamW for other tensors at one learning rate.

    Parameter routing happens after the first closure, allowing lazy layers to
    initialize. Both optimizers share the standard checkpointed optimizer state.
    Muon uses the RMS adjustment intended for AdamW-comparable learning rates.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
    ) -> None:
        if lr < 0 or weight_decay < 0:
            raise ValueError("Learning rate and weight decay must be non-negative.")
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay})
        self._optimizers: tuple[torch.optim.Muon, torch.optim.AdamW] | None = None

    @torch.no_grad()
    def step(
        self, closure: Callable[[], torch.Tensor | float | None] | None = None
    ) -> torch.Tensor | float | None:
        """Run the closure once, then update matrix and auxiliary parameters."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        assert len(self.param_groups) == 1, "MuonAdamW uses one common learning rate."
        group = self.param_groups[0]
        if self._optimizers is None:
            matrices = [p for p in group["params"] if p.ndim == 2]
            auxiliary = [p for p in group["params"] if p.ndim != 2]
            assert matrices and auxiliary, "MuonAdamW requires matrices and auxiliary tensors."
            self._optimizers = (
                torch.optim.Muon(
                    matrices,
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    adjust_lr_fn="match_rms_adamw",
                ),
                torch.optim.AdamW(auxiliary, lr=group["lr"], weight_decay=group["weight_decay"]),
            )
        for optimizer in self._optimizers:
            optimizer.state = self.state
            optimizer.param_groups[0]["lr"] = group["lr"]
            optimizer.param_groups[0]["weight_decay"] = group["weight_decay"]
            optimizer.step()
        return loss
