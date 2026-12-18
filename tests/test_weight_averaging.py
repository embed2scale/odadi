"""Verify epoch-end SWA and the persisted evaluation checkpoint."""

from pathlib import Path

import pytest
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils.weight_averaging import LastEpochWeightAveraging


class _CounterModel(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.value = nn.Parameter(torch.tensor(0.0))

    def training_step(self, batch: object, batch_idx: int) -> torch.Tensor:
        return self.value

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=1.0)


@pytest.mark.parametrize(("last_epochs", "expected"), [(4, -18.5), (5, -18.0)])
def test_averages_final_completed_epochs_and_saves_checkpoint(
    tmp_path: Path, last_epochs: int, expected: float
) -> None:
    model = _CounterModel()
    checkpoint = ModelCheckpoint(dirpath=tmp_path, save_last=True, save_top_k=0)
    trainer = Trainer(
        accelerator="cpu",
        max_epochs=20,
        callbacks=[LastEpochWeightAveraging(last_epochs=last_epochs), checkpoint],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, DataLoader(TensorDataset(torch.ones(1)), batch_size=1))
    # SGD produces snapshots -1, ..., -20; average only the requested final snapshots.
    assert model.value.item() == expected
    saved = torch.load(checkpoint.last_model_path, weights_only=False)
    assert saved["state_dict"]["value"].item() == expected
