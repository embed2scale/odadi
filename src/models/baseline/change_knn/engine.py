"""Masked temporal means and bounded-memory exact nearest-neighbor search."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

import torch
from jaxtyping import Float, Int
from torch.nn import functional as F

from src.data.components.labels import IGNORE_TARGET
from src.data.components.sample import SampleBatch, TimeSeriesBatch
from src.data.components.target import TargetBatch


def recent_event_targets(
    targets: TargetBatch,
    *,
    no_disturbance_class_id: int,
    disturbance_days: float = 180.0,
) -> TargetBatch:
    """Keep disturbance types during evidence intervals and for less than the age limit.

    Includes continuous disturbances such as Biotic periods. Age follows the
    dataloader: zero from annotation start through evidence end, then days since
    evidence end. Ignored targets and source temporal metadata are preserved.
    """
    assert disturbance_days > 0, "disturbance_days must be positive."
    age = targets.time_since_last_event
    positive = (
        (targets.disturbance_ids >= 0)
        & (targets.disturbance_ids != no_disturbance_class_id)
        & torch.isfinite(age)
        & (age >= 0)
        & (age < disturbance_days)
    )
    labels = torch.where(
        positive,
        targets.disturbance_ids,
        torch.full_like(targets.disturbance_ids, no_disturbance_class_id),
    ).masked_fill(targets.disturbance_ids == IGNORE_TARGET, IGNORE_TARGET)
    return replace(targets, disturbance_ids=labels)


def change_embeddings(
    samples: SampleBatch, *, context_std_floor: float | None = None
) -> Float[torch.Tensor, "batch feature"]:  # noqa: F722
    """Subtract context means from recent means, concatenating sensors in name order.

    Context acquisitions receive equal weight across all yearly windows. Inputs
    must contain center-pixel embeddings and at least one valid frame per window
    group. Padding is excluded, including nonfinite padded values.
    When context_std_floor is set, divide each delta feature by its population
    context standard deviation, floored at that positive value.
    """
    assert samples.sensors, "At least one embedding sensor is required."
    changes = []
    for name in sorted(samples.sensors):
        sensor = samples.sensors[name]
        context_mean = _mean(sensor.yearly)
        delta = _mean([sensor.recent]) - context_mean
        if context_std_floor is not None:
            assert context_std_floor > 0, "The context standard deviation floor must be positive."
            squared_sums, counts = [], []
            for window in sensor.yearly:
                centered = window.values[..., 0, 0].float() - context_mean[:, None, :]
                squared_sums.append(
                    centered.masked_fill(~window.valid_mask[..., None], 0).square().sum(dim=1)
                )
                counts.append(window.valid_mask.sum(dim=1))
            variance = (
                torch.stack(squared_sums).sum(dim=0) / torch.stack(counts).sum(dim=0)[:, None]
            )
            delta = delta / variance.sqrt().clamp_min(context_std_floor)
        changes.append(delta)
    return torch.cat(changes, dim=1)


def _mean(series: Sequence[TimeSeriesBatch]) -> Float[torch.Tensor, "batch feature"]:  # noqa: F722
    assert series, "Context windows are required to compute embedding changes."
    sums, counts = [], []
    for window in series:
        assert window.values.shape[-2:] == (1, 1), "Expected center-pixel embeddings."
        values = window.values[..., 0, 0].float()
        sums.append(values.masked_fill(~window.valid_mask[..., None], 0).sum(dim=1))
        counts.append(window.valid_mask.sum(dim=1))
    count = torch.stack(counts).sum(dim=0)
    assert (count > 0).all(), "Every sample needs valid recent and context embeddings."
    mean = torch.stack(sums).sum(dim=0) / count[:, None]
    assert torch.isfinite(mean).all(), "Valid embeddings must be finite."
    return mean


class ChangeKNN:
    """Exact k-NN with a CPU reference bank and chunked device-side distances."""

    def __init__(
        self,
        embeddings: Float[torch.Tensor, "reference feature"],  # noqa: F722
        labels: Int[torch.Tensor, "reference"],  # noqa: F821
        *,
        num_classes: int,
        k: int = 10,
        metric: Literal["cosine", "euclidean"] = "cosine",
        reference_chunk_size: int = 16384,
        device: str = "cpu",
    ) -> None:
        """Initialize a reference bank; ignored targets must already be excluded."""
        assert embeddings.ndim == 2 and labels.shape == embeddings.shape[:1]
        assert 0 < k <= len(labels), "k must be positive and no larger than the bank."
        assert reference_chunk_size > 0, "reference_chunk_size must be positive."
        assert metric in {"cosine", "euclidean"}, f"Unknown distance metric: {metric}."
        assert ((labels >= 0) & (labels < num_classes)).all(), "Invalid reference labels."
        assert torch.isfinite(embeddings).all(), "Reference changes must be finite."
        bank = embeddings.detach().to(device="cpu", dtype=torch.float32)
        self.bank = F.normalize(bank, dim=1) if metric == "cosine" else bank
        self.labels = labels.detach().to(device="cpu", dtype=torch.long)
        self.norms = self.bank.norm(dim=1).square()
        self.num_classes = num_classes
        self.k = k
        self.metric = metric
        self.reference_chunk_size = reference_chunk_size
        self.device = torch.device(device)

    @torch.inference_mode()
    def predict_proba(
        self,
        queries: Float[torch.Tensor, "batch feature"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch classes"]:  # noqa: F722
        """Return uniform neighbor vote fractions, with zero cosine similarity at zero.

        Equal-distance neighbor selection follows torch.topk's tie behavior.
        The caller controls the query batch size to bound distance-matrix memory.
        """
        return self.predict_proba_for_k(queries, [self.k])[self.k]

    @torch.inference_mode()
    def predict_proba_for_k(
        self,
        queries: Float[torch.Tensor, "batch feature"],  # noqa: F722
        k_values: Sequence[int],
    ) -> dict[int, Float[torch.Tensor, "batch classes"]]:  # noqa: F722
        """Return prefix vote fractions from one search for the largest requested k."""
        assert k_values and all(0 < k <= self.k for k in k_values)
        search_k = max(k_values)
        assert queries.ndim == 2 and queries.shape[1] == self.bank.shape[1]
        assert torch.isfinite(queries).all(), "Query changes must be finite."
        queries = queries.to(device=self.device, dtype=torch.float32)
        if self.metric == "cosine":
            queries = F.normalize(queries, dim=1)
        query_norms = queries.square().sum(dim=1, keepdim=True)
        best_distances = queries.new_empty((len(queries), 0))
        best_indices = torch.empty((len(queries), 0), device=self.device, dtype=torch.long)
        for start in range(0, len(self.bank), self.reference_chunk_size):
            end = start + self.reference_chunk_size
            reference = self.bank[start:end].to(self.device)
            distances = queries @ reference.T
            if self.metric == "cosine":
                distances.neg_().add_(1)
            else:
                distances.mul_(-2).add_(query_norms)
                distances.add_(self.norms[start:end].to(self.device)[None, :])
                distances.clamp_min_(0)
            local_distances, local_indices = distances.topk(
                min(search_k, len(reference)), largest=False, dim=1
            )
            candidates = torch.cat((best_distances, local_distances), dim=1)
            indices = torch.cat((best_indices, local_indices + start), dim=1)
            best_distances, selected = candidates.topk(
                min(search_k, candidates.shape[1]), largest=False, dim=1
            )
            best_indices = indices.gather(1, selected)
        neighbors = self.labels[best_indices.cpu()]
        results = {}
        for k in k_values:
            selected_labels = neighbors[:, :k]
            votes = torch.zeros((len(queries), self.num_classes))
            votes.scatter_add_(
                1, selected_labels, torch.ones_like(selected_labels, dtype=torch.float32)
            )
            results[k] = votes / k
        return results
