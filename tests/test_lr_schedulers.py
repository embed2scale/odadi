"""Check the warmup boundary and cosine decay of the experimental schedule."""

import pytest
import torch

from src.utils.lr_schedulers import warmup_cosine_scheduler


def test_warmup_cosine_reaches_peak_then_decays_to_zero() -> None:
    """A five-times peak starts at the previous LR and warms up for two epochs."""
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=5e-4)
    scheduler = warmup_cosine_scheduler(optimizer, warmup_epochs=2, total_epochs=20)
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(20):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    assert rates[:3] == pytest.approx([1e-4, 3e-4, 5e-4])
    assert all(a > b for a, b in zip(rates[2:-1], rates[3:], strict=True))
    assert rates[-1] == pytest.approx(0.0)
