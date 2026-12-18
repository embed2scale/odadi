"""Learning-rate schedules used by training experiments."""

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


def warmup_cosine_scheduler(
    optimizer: Optimizer,
    warmup_epochs: int,
    total_epochs: int,
    start_factor: float = 0.2,
) -> SequentialLR:
    """Warm up linearly to the optimizer LR, then decay with cosine to zero.

    Args:
        optimizer: Optimizer configured with the peak learning rate.
        warmup_epochs: Number of scheduler steps before reaching the peak.
        total_epochs: Total training epochs, including warmup.
        start_factor: Initial learning rate as a fraction of the peak.

    Returns:
        Scheduler stepped once per epoch by Lightning.
    """
    assert 0 < warmup_epochs < total_epochs, "Warmup must end before training does."
    return SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=start_factor, total_iters=warmup_epochs),
            CosineAnnealingLR(optimizer, T_max=total_epochs - warmup_epochs, eta_min=0.0),
        ],
        milestones=[warmup_epochs],
    )
