from abc import ABC, abstractmethod

import torch
from jaxtyping import Bool, Float
from torch import nn
from torch.nn import functional as F

from src.data.components.labels import IGNORE_TARGET
from src.data.components.target import TargetBatch
from src.models.components.types import DisforPrediction


class DisforLoss(nn.Module, ABC):
    """Compute the training objective for DISFOR predictions."""

    @abstractmethod
    def forward(
        self,
        prediction: DisforPrediction,
        target: TargetBatch,
    ) -> dict[str, Float[torch.Tensor, ""]]:  # noqa: F722
        """Compute named scalar losses.

        Args:
            prediction: Model predictions.
            target: Ground-truth target batch.

        Returns:
            Dictionary containing ``loss`` for optimization and optional
            component losses.
        """


class PaperBinaryClassificationLoss(DisforLoss):
    """Classification-only objective equivalent to the paper's binary BCE loss."""

    def __init__(self, no_disturbance_class_id: int = 1, ignore_index: int = IGNORE_TARGET) -> None:
        """Initialize the binary classification loss.

        Args:
            no_disturbance_class_id: Compact class ID for no disturbance.
            ignore_index: Target value excluded from optimization.
        """
        super().__init__()
        if no_disturbance_class_id not in {0, 1}:
            raise ValueError(
                f"no_disturbance_class_id must be 0 or 1, got {no_disturbance_class_id}."
            )
        self.no_disturbance_class_id = no_disturbance_class_id
        self.ignore_index = ignore_index

    def forward(
        self,
        prediction: DisforPrediction,
        target: TargetBatch,
    ) -> dict[str, Float[torch.Tensor, ""]]:  # noqa: F722
        """Compute binary disturbance cross entropy without event-age forgetting."""
        if prediction.disturbance_logits.shape[1] != 2:
            raise ValueError(
                "PaperBinaryClassificationLoss requires exactly two disturbance logits, "
                f"got {prediction.disturbance_logits.shape[1]}."
            )
        loss = _mean_cross_entropy_or_zero(
            prediction.disturbance_logits,
            target.disturbance_ids,
            self.ignore_index,
        )
        return {"loss": loss, "disturbance_ce": loss}


class HardSwitchClassificationLoss(DisforLoss):
    """Classify the latest disturbance until a fixed age, then no disturbance."""

    def __init__(
        self,
        no_disturbance_class_id: int,
        disturbance_weight: float = 1.0,
        forget_period: float = 365.0,
        ignore_index: int = IGNORE_TARGET,
    ) -> None:
        """Initialize hard-switch cross entropy.

        Args:
            no_disturbance_class_id: Class used after the event-age cutoff.
            disturbance_weight: Weight for the disturbance cross entropy.
            forget_period: First event age supervised as no disturbance, in days.
            ignore_index: Target value excluded from optimization.
        """
        super().__init__()
        if not 0.0 < forget_period < float("inf"):
            raise ValueError("forget_period must be finite and positive.")
        self.no_disturbance_class_id = no_disturbance_class_id
        self.disturbance_weight = disturbance_weight
        self.forget_period = forget_period
        self.ignore_index = ignore_index

    def forward(
        self,
        prediction: DisforPrediction,
        target: TargetBatch,
        supervision_mask: Bool[torch.Tensor, "batch time"] | None = None,  # noqa: F722
    ) -> dict[str, Float[torch.Tensor, ""]]:  # noqa: F722
        """Switch targets at the cutoff, optionally weighting dense sequences equally."""
        age = target.time_since_last_event
        forget = ~torch.isfinite(age) | (age >= self.forget_period)
        targets = torch.where(
            forget & (target.disturbance_ids != self.ignore_index),
            torch.full_like(target.disturbance_ids, self.no_disturbance_class_id),
            target.disturbance_ids,
        )
        if supervision_mask is None:
            loss = self.disturbance_weight * _mean_cross_entropy_or_zero(
                prediction.disturbance_logits, targets, self.ignore_index
            )
        else:
            values = self.disturbance_weight * _cross_entropy_or_zero(
                prediction.disturbance_logits, targets, self.ignore_index
            )
            loss = _sequence_mean(values, targets != self.ignore_index, supervision_mask)
        return {"loss": loss, "disturbance_ce": loss}


class RecentEventClassificationLoss(DisforLoss):
    """Legacy disturbance loss with sigmoid or minimum-loss transition regimes."""

    def __init__(
        self,
        no_disturbance_class_id: int,
        disturbance_weight: float = 1.0,
        forget_period: float = 30.0,
        forget_transition_days: float = 0.1,
        ignore_index: int = IGNORE_TARGET,
        step_transition: bool = False,
        end_transition_center: float | None = None,
        end_transition_days: float = 10.0,
    ) -> None:
        """Initialize the classification loss.

        Args:
            no_disturbance_class_id: Disturbance-head class id used when there
                is no disturbance or the last event is older than the forgetting
                horizon.
            disturbance_weight: Weight for the disturbance cross entropy.
            forget_period: Sigmoid midpoint, or first no-event age for a hard transition.
            forget_transition_days: Sigmoid transition width in days. Zero switches
                directly to no disturbance at ``forget_period``.
            ignore_index: Target value ignored by disturbance classification.
            step_transition: Switch fully into forgetting at ``forget_period``
                instead of blending with a sigmoid. The final no-disturbance
                cutoff remains ``forget_period + 4 * forget_transition_days``.
            end_transition_center: Optional second sigmoid midpoint for mixing
                the minimum loss into no-disturbance loss. Enables the three-regime
                loss and locks age-zero targets to disturbance cross entropy.
            end_transition_days: Positive width of the second sigmoid in days.
        """
        super().__init__()
        if not 0.0 <= forget_transition_days < float("inf"):
            raise ValueError("forget_transition_days must be finite and non-negative.")
        if end_transition_center is not None:
            if step_transition or forget_transition_days == 0.0:
                raise ValueError("The second sigmoid requires a positive-width first sigmoid.")
            if (
                not forget_period
                < end_transition_center
                < forget_period + 4 * forget_transition_days
            ):
                raise ValueError("The second midpoint must lie between the first and final cutoff.")
            if not 0.0 < end_transition_days < float("inf"):
                raise ValueError("end_transition_days must be finite and positive.")
        self.no_disturbance_class_id = no_disturbance_class_id
        self.disturbance_weight = disturbance_weight
        self.forget_period = forget_period
        self.forget_transition_days = forget_transition_days
        self.ignore_index = ignore_index
        self.step_transition = step_transition
        self.end_transition_center = end_transition_center
        self.end_transition_days = end_transition_days

    def forward(
        self,
        prediction: DisforPrediction,
        target: TargetBatch,
    ) -> dict[str, Float[torch.Tensor, ""]]:  # noqa: F722
        """Compute disturbance cross entropy with event-age forgetting."""
        values = self.per_target(prediction, target)
        ce_loss = _mean_or_zero(
            values, target.disturbance_ids != self.ignore_index, prediction.disturbance_logits
        )
        return {"loss": ce_loss, "disturbance_ce": ce_loss}

    def per_target(
        self,
        prediction: DisforPrediction,
        target: TargetBatch,
    ) -> Float[torch.Tensor, "target"]:  # noqa: F821
        """Return weighted forgetting losses without reducing across target dates."""
        valid_disturbance_targets = target.disturbance_ids != self.ignore_index
        disturbance_loss = _cross_entropy_or_zero(
            prediction.disturbance_logits,
            target.disturbance_ids,
            self.ignore_index,
        )
        no_disturbance_targets = torch.full_like(
            target.disturbance_ids,
            self.no_disturbance_class_id,
        )
        no_disturbance_loss = _cross_entropy_or_zero(
            prediction.disturbance_logits,
            no_disturbance_targets,
            self.ignore_index,
        )
        forget_factor = self._forget_factor(target.time_since_last_event)
        middle_loss = torch.minimum(disturbance_loss, no_disturbance_loss)
        if self.end_transition_center is not None:
            finite_age = torch.where(
                torch.isfinite(target.time_since_last_event),
                target.time_since_last_event,
                torch.full_like(target.time_since_last_event, self.end_transition_center),
            )
            end_factor = torch.sigmoid(
                (finite_age - self.end_transition_center) / self.end_transition_days
            )
            middle_loss = (1.0 - end_factor) * middle_loss + end_factor * no_disturbance_loss
        blended_disturbance_loss = (1.0 - forget_factor) * disturbance_loss + (
            forget_factor * middle_loss
        )
        if self.end_transition_center is not None:
            blended_disturbance_loss = torch.where(
                target.time_since_last_event == 0.0,
                disturbance_loss,
                blended_disturbance_loss,
            )
        hard_forget_mask = self._hard_forget_mask(target.time_since_last_event)
        blended_disturbance_loss = torch.where(
            hard_forget_mask,
            no_disturbance_loss,
            blended_disturbance_loss,
        )
        recent_disturbance_loss = torch.where(
            valid_disturbance_targets,
            blended_disturbance_loss,
            torch.zeros_like(blended_disturbance_loss),
        )

        return self.disturbance_weight * recent_disturbance_loss

    def _forget_factor(
        self,
        time_since_last_event: Float[torch.Tensor, "batch"],  # noqa: F722, F821
    ) -> Float[torch.Tensor, "batch"]:  # noqa: F722, F821
        if self.forget_transition_days == 0.0:
            return self._hard_forget_mask(time_since_last_event).to(torch.float32)
        if self.step_transition:
            return (
                ~torch.isfinite(time_since_last_event)
                | (time_since_last_event >= self.forget_period)
            ).to(torch.float32)
        transition_days = max(self.forget_transition_days, torch.finfo(torch.float32).eps)
        finite_age = torch.where(
            torch.isfinite(time_since_last_event),
            time_since_last_event,
            torch.full_like(time_since_last_event, self.forget_period + transition_days * 100.0),
        )
        forget_factor = torch.sigmoid((finite_age - self.forget_period) / transition_days)
        return torch.where(
            self._hard_forget_mask(time_since_last_event),
            torch.ones_like(forget_factor),
            forget_factor,
        )

    def _hard_forget_mask(
        self,
        time_since_last_event: Float[torch.Tensor, "batch"],  # noqa: F722, F821
    ) -> torch.Tensor:
        hard_forget_period = self.forget_period + 4.0 * self.forget_transition_days
        return ~torch.isfinite(time_since_last_event) | (
            time_since_last_event >= hard_forget_period
        )


class DenseRecentEventClassificationLoss(RecentEventClassificationLoss):
    """Average forgetting loss within supervised sequences, then across sequences."""

    def forward(
        self,
        prediction: DisforPrediction,
        target: TargetBatch,
        supervision_mask: Bool[torch.Tensor, "batch time"],  # noqa: F722
    ) -> dict[str, Float[torch.Tensor, ""]]:  # noqa: F722
        """Compute equal-weight sequence means, excluding sequences without targets."""
        values = self.per_target(prediction, target)
        loss = _sequence_mean(values, target.disturbance_ids != self.ignore_index, supervision_mask)
        return {"loss": loss, "disturbance_ce": loss}


def _sequence_mean(
    values: Float[torch.Tensor, "target"],  # noqa: F821
    valid: Bool[torch.Tensor, "target"],  # noqa: F821
    supervision_mask: Bool[torch.Tensor, "batch time"],  # noqa: F722
) -> Float[torch.Tensor, ""]:  # noqa: F722
    """Average valid dates within each sequence, then average nonempty sequences."""
    sequences = supervision_mask.nonzero(as_tuple=True)[0]
    if values.shape != sequences.shape:
        raise ValueError("Dense target losses must match supervised acquisition count.")
    totals = values.new_zeros(supervision_mask.shape[0]).scatter_add(0, sequences, values)
    counts = values.new_zeros(supervision_mask.shape[0]).scatter_add(
        0, sequences, valid.to(values.dtype)
    )
    means = totals / counts.clamp_min(1)
    supervised_sequences = counts > 0
    return (means * supervised_sequences).sum() / supervised_sequences.sum().clamp_min(1)


class SoftTargetRecentEventLoss(RecentEventClassificationLoss):
    """Recent-event loss that applies forgetting to the target distribution."""

    def forward(
        self,
        prediction: DisforPrediction,
        target: TargetBatch,
    ) -> dict[str, Float[torch.Tensor, ""]]:  # noqa: F722
        """Compute soft-target disturbance cross entropy."""
        valid_disturbance_targets = target.disturbance_ids != self.ignore_index
        forget_factor = self._forget_factor(target.time_since_last_event)
        disturbance_loss = _forgotten_target_cross_entropy_or_zero(
            prediction.disturbance_logits,
            target.disturbance_ids,
            no_disturbance_class_id=self.no_disturbance_class_id,
            forget_factor=forget_factor,
            ignore_index=self.ignore_index,
        )
        recent_disturbance_loss = torch.where(
            valid_disturbance_targets,
            disturbance_loss,
            torch.zeros_like(disturbance_loss),
        )

        ce_loss = self.disturbance_weight * _mean_or_zero(
            recent_disturbance_loss,
            valid_disturbance_targets,
            prediction.disturbance_logits,
        )
        return {"loss": ce_loss, "disturbance_ce": ce_loss}


def _mean_cross_entropy_or_zero(
    logits: Float[torch.Tensor, "batch classes"],  # noqa: F722
    targets: torch.Tensor,
    ignore_index: int,
) -> Float[torch.Tensor, ""]:  # noqa: F722
    losses = _cross_entropy_or_zero(logits, targets, ignore_index)
    return _mean_or_zero(losses, targets != ignore_index, logits)


def _cross_entropy_or_zero(
    logits: Float[torch.Tensor, "batch classes"],  # noqa: F722
    targets: torch.Tensor,
    ignore_index: int,
) -> Float[torch.Tensor, "batch"]:  # noqa: F722, F821
    valid_targets = targets != ignore_index
    if not valid_targets.any():
        return logits.sum(dim=1) * 0.0
    return F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="none")


def _forgotten_target_cross_entropy_or_zero(
    logits: Float[torch.Tensor, "batch classes"],  # noqa: F722
    targets: torch.Tensor,
    *,
    no_disturbance_class_id: int,
    forget_factor: Float[torch.Tensor, "batch"],  # noqa: F722, F821
    ignore_index: int,
) -> Float[torch.Tensor, "batch"]:  # noqa: F722, F821
    valid_targets = targets != ignore_index
    if not valid_targets.any():
        return logits.sum(dim=1) * 0.0

    safe_targets = torch.where(
        valid_targets,
        targets,
        torch.full_like(targets, no_disturbance_class_id),
    )
    target_distribution = F.one_hot(safe_targets, num_classes=logits.shape[1]).to(logits.dtype)
    no_disturbance_distribution = F.one_hot(
        torch.full_like(safe_targets, no_disturbance_class_id),
        num_classes=logits.shape[1],
    ).to(logits.dtype)
    soft_targets = (1.0 - forget_factor[:, None]) * target_distribution + (
        forget_factor[:, None] * no_disturbance_distribution
    )
    return -(soft_targets * F.log_softmax(logits, dim=1)).sum(dim=1)


def _mean_or_zero(
    values: Float[torch.Tensor, "batch"],  # noqa: F722, F821
    mask: torch.Tensor,
    zero_source: torch.Tensor,
) -> Float[torch.Tensor, ""]:  # noqa: F722
    if not mask.any():
        return zero_source.sum() * 0.0
    return values[mask].mean()
