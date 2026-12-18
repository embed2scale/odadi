from __future__ import annotations

from typing import Any

import matplotlib
import torch
from lightning.pytorch.loggers import WandbLogger

matplotlib.use("Agg", force=True)
from matplotlib import pyplot as plt


def log_confusion_matrix_image(
    logger: Any,
    *,
    key: str,
    confusion: torch.Tensor,
    class_names: list[str],
    title: str,
    epoch: int,
) -> None:
    """Log a confusion matrix heatmap image to W&B when using WandbLogger.

    Args:
        logger: Lightning logger or logger collection.
        key: W&B metric key for the image.
        confusion: Square confusion-count tensor with target rows and prediction
            columns.
        class_names: Class names for both axes.
        title: Figure title.
        epoch: Validation epoch used as the W&B step metric for the image.
    """
    wandb_logger = _find_wandb_logger(logger)
    if wandb_logger is None:
        return

    import wandb

    figure = _confusion_matrix_figure(
        confusion=confusion.detach().cpu(),
        class_names=class_names,
        title=title,
    )
    try:
        wandb_logger.experiment.define_metric("epoch")
        wandb_logger.experiment.define_metric(key, step_metric="epoch")
        wandb_logger.experiment.log({"epoch": epoch, key: wandb.Image(figure)})
    finally:
        plt.close(figure)


def _find_wandb_logger(logger: Any) -> WandbLogger | None:
    if isinstance(logger, WandbLogger):
        return logger
    if isinstance(logger, (list, tuple)):
        for item in logger:
            found = _find_wandb_logger(item)
            if found is not None:
                return found
    return None


def _confusion_matrix_figure(
    *,
    confusion: torch.Tensor,
    class_names: list[str],
    title: str,
) -> plt.Figure:
    matrix = confusion.to(dtype=torch.float32).numpy()
    size = max(5.0, min(14.0, 0.65 * len(class_names) + 3.0))
    figure, axis = plt.subplots(figsize=(size, size))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    ticks = range(len(class_names))
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xticklabels(class_names, rotation=45, ha="right")
    axis.set_yticklabels(class_names)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(title)

    max_value = float(matrix.max()) if matrix.size else 0.0
    threshold = max_value / 2.0
    integer_matrix = confusion.cpu().numpy()
    for row in range(confusion.shape[0]):
        for column in range(confusion.shape[1]):
            value = int(integer_matrix[row, column])
            color = "white" if value > threshold else "black"
            axis.text(column, row, str(value), ha="center", va="center", color=color)

    figure.tight_layout()
    return figure
