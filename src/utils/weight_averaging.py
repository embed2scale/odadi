"""Average final-epoch weights and persist them for downstream evaluation."""

import logging

import torch
from jaxtyping import Float
from lightning import Callback, LightningModule, Trainer
from torch import nn

log = logging.getLogger(__name__)


class LastEpochWeightAveraging(Callback):
    """Apply SWA to completed final epochs without changing the learning rate.

    Args:
        last_epochs: Number of final epoch-end parameter snapshots to average.
    """

    def __init__(self, last_epochs: int = 4) -> None:
        self.last_epochs = last_epochs
        self._averages: dict[str, Float[torch.Tensor, "..."]] = {}
        self._count = 0

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Require a fixed averaging window and a model without BatchNorm."""
        assert trainer.max_epochs is not None and 0 < self.last_epochs <= trainer.max_epochs
        assert not any(
            isinstance(m, nn.modules.batchnorm._BatchNorm) for m in pl_module.modules()
        ), "Final-epoch averaging does not recompute BatchNorm statistics."

    @torch.no_grad()
    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Accumulate one snapshot after each of the final training epochs."""
        assert trainer.max_epochs is not None
        if trainer.current_epoch < trainer.max_epochs - self.last_epochs:
            return
        self._count += 1
        for name, parameter in pl_module.named_parameters():
            value = parameter.detach().cpu()
            if self._count == 1:
                self._averages[name] = value.clone()
            else:
                self._averages[name].lerp_(value, 1 / self._count)

    @torch.no_grad()
    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Install the average after all final-epoch snapshots are collected."""
        assert self._count == self.last_epochs, (
            f"Expected {self.last_epochs} SWA snapshots, collected {self._count}."
        )
        for name, parameter in pl_module.named_parameters():
            parameter.copy_(self._averages[name])

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Persist SWA after ModelCheckpoint has established its final path."""
        checkpoint = trainer.checkpoint_callback
        assert checkpoint is not None and checkpoint.last_model_path, (
            "Final-epoch averaging requires a saved last checkpoint."
        )
        trainer.save_checkpoint(checkpoint.last_model_path)
        log.info(
            "Saved SWA weights from %d final epochs to %s", self._count, checkpoint.last_model_path
        )
