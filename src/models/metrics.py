from __future__ import annotations

import warnings

import torch
from torch import nn
from torchmetrics import Metric, MetricCollection
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryF1Score,
    BinaryPrecision,
    BinaryRecall,
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

from src.data.components.labels import IGNORE_TARGET
from src.data.components.target import TargetBatch
from src.models.components.types import DisforPrediction


class DisforMetrics(nn.Module):
    """Accumulate all DISFOR validation or test metrics over an epoch."""

    def __init__(
        self,
        *,
        disturbance_classes: int,
        no_disturbance_class_id: int,
        forget_period: float,
        disturbance_negative_after_days: float | None = None,
        ignore_index: int = IGNORE_TARGET,
    ) -> None:
        """Initialize classification, detection, and attribution metrics."""
        super().__init__()
        self.disturbance_classes = disturbance_classes
        self.no_disturbance_class_id = no_disturbance_class_id
        self.forget_period = forget_period
        self.disturbance_negative_after_days = (
            2.0 * forget_period
            if disturbance_negative_after_days is None
            else disturbance_negative_after_days
        )
        self.ignore_index = ignore_index

        per_class = {"num_classes": disturbance_classes, "average": None, "zero_division": 0}
        common = {"sync_on_compute": False}
        self.classification = MetricCollection(
            {
                "precision": MulticlassPrecision(**per_class, **common),
                "recall": MulticlassRecall(**per_class, **common),
                "f1": MulticlassF1Score(**per_class, **common),
                "accuracy": MulticlassAccuracy(
                    num_classes=disturbance_classes, average="micro", **common
                ),
            }
        )
        self.agent = self.classification.clone()
        self.binary = MetricCollection(
            {
                "precision": BinaryPrecision(**common),
                "recall": BinaryRecall(**common),
                "f1": BinaryF1Score(**common),
                "accuracy": BinaryAccuracy(**common),
            }
        )
        self.disturbance_confusion = MulticlassConfusionMatrix(
            num_classes=disturbance_classes, **common
        )
        self.binary_disturbance_confusion = MulticlassConfusionMatrix(num_classes=2, **common)
        self.agent_confusion = MulticlassConfusionMatrix(num_classes=disturbance_classes, **common)

    @torch.no_grad()
    def update(self, prediction: DisforPrediction, target: TargetBatch) -> None:
        """Update all metric groups with one batch of predictions and targets."""
        predicted_classes = prediction.disturbance_logits.argmax(dim=1)
        valid = (
            (target.disturbance_ids != self.ignore_index)
            & (target.disturbance_ids >= 0)
            & (target.disturbance_ids < self.disturbance_classes)
        )
        if valid.any():
            self.classification.update(predicted_classes[valid], target.disturbance_ids[valid])
            self.disturbance_confusion.update(
                predicted_classes[valid], target.disturbance_ids[valid]
            )

        time_targets = target.time_since_last_event
        finite_time = torch.isfinite(time_targets)
        no_disturbance = valid & (target.disturbance_ids == self.no_disturbance_class_id)
        disturbance = valid & (target.disturbance_ids != self.no_disturbance_class_id)
        binary_positive = disturbance & finite_time & (time_targets <= self.forget_period)
        binary_negative = no_disturbance | (
            disturbance & finite_time & (time_targets >= self.disturbance_negative_after_days)
        )
        binary_mask = binary_positive | binary_negative
        binary_targets = binary_positive[binary_mask].long()
        binary_predictions = (predicted_classes[binary_mask] != self.no_disturbance_class_id).long()
        if binary_mask.any():
            self.binary.update(binary_predictions, binary_targets)
            self.binary_disturbance_confusion.update(binary_predictions, binary_targets)

        if disturbance.any():
            self.agent.update(predicted_classes[disturbance], target.disturbance_ids[disturbance])
            self.agent_confusion.update(
                predicted_classes[disturbance], target.disturbance_ids[disturbance]
            )

    def compute(self, *, prefix: str, sync_dist: bool = False) -> dict[str, torch.Tensor]:
        """Compute all metrics with ``prefix`` prepended to metric names."""
        classification = _compute_collection(self.classification, sync_dist)
        agent = _compute_collection(self.agent, sync_dist)
        binary = _compute_collection(self.binary, sync_dist)
        disturbance_confusion = _compute_metric(self.disturbance_confusion, sync_dist)
        agent_confusion = _compute_metric(self.agent_confusion, sync_dist)
        agent_labels = torch.arange(self.disturbance_classes, device=agent_confusion.device)
        agent_labels = agent_labels[agent_labels != self.no_disturbance_class_id]

        return {
            f"{prefix}/binary_disturbance_precision": binary["precision"],
            f"{prefix}/binary_disturbance_recall": binary["recall"],
            f"{prefix}/binary_disturbance_f1": binary["f1"],
            f"{prefix}/binary_disturbance_accuracy": binary["accuracy"],
            f"{prefix}/disturbance_classification_precision": _mean_present(
                classification["precision"], disturbance_confusion.sum(dim=0) > 0
            ),
            f"{prefix}/disturbance_classification_recall": _mean_present(
                classification["recall"], disturbance_confusion.sum(dim=1) > 0
            ),
            f"{prefix}/disturbance_classification_f1": _mean_present(
                classification["f1"],
                disturbance_confusion.sum(dim=0) + disturbance_confusion.sum(dim=1) > 0,
            ),
            f"{prefix}/disturbance_classification_accuracy": classification["accuracy"],
            f"{prefix}/disturbance_agent_precision": _mean_present(
                agent["precision"][agent_labels], agent_confusion[:, agent_labels].sum(dim=0) > 0
            ),
            f"{prefix}/disturbance_agent_recall": _mean_present(
                agent["recall"][agent_labels], agent_confusion[agent_labels].sum(dim=1) > 0
            ),
            f"{prefix}/disturbance_agent_f1": _mean_present(
                agent["f1"][agent_labels],
                agent_confusion[:, agent_labels].sum(dim=0)
                + agent_confusion[agent_labels].sum(dim=1)
                > 0,
            ),
            f"{prefix}/disturbance_agent_accuracy": agent["accuracy"],
        }

    def reset(self) -> None:
        """Reset all accumulated metric state."""
        for metric in (
            self.classification,
            self.agent,
            self.binary,
            self.disturbance_confusion,
            self.binary_disturbance_confusion,
            self.agent_confusion,
        ):
            metric.reset()


def _compute_metric(metric: Metric, sync_dist: bool) -> torch.Tensor:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The ``compute`` method of metric .* was called before the ``update`` method",
            category=UserWarning,
        )
        with metric.sync_context(should_sync=sync_dist):
            return metric.compute()


def _compute_collection(metrics: MetricCollection, sync_dist: bool) -> dict[str, torch.Tensor]:
    return {name: _compute_metric(metric, sync_dist) for name, metric in metrics.items()}


def _mean_present(values: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    return values[present].mean() if present.any() else values.sum() * 0.0
