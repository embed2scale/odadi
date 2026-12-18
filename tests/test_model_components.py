from unittest.mock import patch

import torch
from torch import nn

from src.data.components.sensors import S2_BANDS
from src.data.components.target import TargetBatch
from src.models.components.aggregators import StatisticalAggregator
from src.models.components.dl_blocks import OneDPositionalEmbedding
from src.models.components.heads.losses import (
    HardSwitchClassificationLoss,
    RecentEventClassificationLoss,
    SoftTargetRecentEventLoss,
)
from src.models.components.image_processors import MLPImageProcessor, NDVIImageProcessor
from src.models.components.types import (
    DisforPrediction,
    EncodedTimeSeriesBatch,
)
from src.models.metrics import DisforMetrics


def _target_batch(
    *,
    disturbance_ids: torch.Tensor,
    time_since_last_event: torch.Tensor,
    is_period: torch.Tensor | None = None,
) -> TargetBatch:
    batch_size = disturbance_ids.shape[0]
    return TargetBatch(
        disturbance_ids=disturbance_ids,
        time_since_last_event=time_since_last_event,
        last_event_starts=torch.zeros(batch_size),
        last_event_ends=torch.zeros(batch_size),
        revegetalisation_states=torch.zeros(batch_size, dtype=torch.long),
        is_period=torch.zeros(batch_size, dtype=torch.bool) if is_period is None else is_period,
    )


class _PositionEmbedding(nn.Module):
    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.output_dim = output_dim

    def forward(self, positions: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        embedding = positions[:, :, None].expand(-1, -1, self.output_dim)
        return embedding.masked_fill(~valid_mask[:, :, None], 0.0)


def test_ndvi_image_processor_appends_indices_after_center_crop() -> None:
    processor = NDVIImageProcessor(output_dim=len(S2_BANDS) + 3)
    linear = processor.mlp.network[0]
    with torch.no_grad():
        linear.weight.copy_(torch.eye(len(S2_BANDS) + 3))
        linear.bias.zero_()

    values = torch.ones(1, 1, len(S2_BANDS), 3, 3)
    red_idx = S2_BANDS.index("B04")
    green_idx = S2_BANDS.index("B03")
    nir_idx = S2_BANDS.index("B08")
    swir_idx = S2_BANDS.index("B11")
    values[:, :, red_idx, 1, 1] = 2.0
    values[:, :, green_idx, 1, 1] = 4.0
    values[:, :, nir_idx, 1, 1] = 6.0
    values[:, :, swir_idx, 1, 1] = 3.0

    output = processor(values)

    assert output.shape == (1, 1, len(S2_BANDS) + 3, 1, 1)
    torch.testing.assert_close(output[:, :, red_idx], torch.full((1, 1, 1, 1), 2.0))
    torch.testing.assert_close(output[:, :, -3], torch.full((1, 1, 1, 1), 0.5))
    torch.testing.assert_close(output[:, :, -2], torch.full((1, 1, 1, 1), 1.0 / 3.0))
    torch.testing.assert_close(output[:, :, -1], torch.full((1, 1, 1, 1), -0.2))


def test_mlp_image_processor_projects_center_pixel() -> None:
    processor = MLPImageProcessor(
        input_channels=3,
        output_dim=2,
        sensor="s1",
        center_pixel_only=True,
    )
    linear = processor.mlp.network[0]
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
        linear.bias.zero_()

    values = torch.zeros(1, 2, 3, 3, 3)
    values[:, :, 0, 1, 1] = torch.tensor([1.0, 2.0])
    values[:, :, 2, 1, 1] = torch.tensor([3.0, 4.0])

    output = processor(values)

    assert output.shape == (1, 2, 2, 1, 1)
    torch.testing.assert_close(output[0, :, :, 0, 0], torch.tensor([[1.0, 3.0], [2.0, 4.0]]))


def test_one_dimensional_positional_embedding_masks_padded_positions() -> None:
    embedding = OneDPositionalEmbedding(
        output_dim=4,
        max_period=730.0,
    )
    positions = torch.tensor([[0.0, 30.0, 365.0]])
    valid_mask = torch.tensor([[True, False, True]])

    output = embedding(positions, valid_mask)

    assert output.shape == (1, 3, 4)
    torch.testing.assert_close(output[:, 1], torch.zeros(1, 4))

    unmasked_embedding = OneDPositionalEmbedding(
        output_dim=4,
        min_period=15.0,
        max_period=365.2425,
        clamp_positions=False,
    )
    unmasked_positions = torch.tensor([0.0, 30.0], dtype=torch.bfloat16)

    unmasked_output = unmasked_embedding(unmasked_positions)

    assert unmasked_output.shape == (2, 4)
    assert unmasked_output.dtype == torch.bfloat16
    torch.testing.assert_close(unmasked_embedding.periods[0], torch.tensor(15.0))
    torch.testing.assert_close(unmasked_embedding.periods[-1], torch.tensor(365.2425))


def test_one_dimensional_positional_embedding_adds_noise_only_in_training() -> None:
    embedding = OneDPositionalEmbedding(
        output_dim=4,
        min_period=15.0,
        max_period=365.2425,
        noise_std=7.0,
        clamp_positions=False,
    )
    positions = torch.full((8,), 42.0)

    embedding.eval()
    eval_first = embedding(positions)
    eval_second = embedding(positions)
    torch.testing.assert_close(eval_first, eval_second)

    embedding.train()
    torch.manual_seed(1)
    train_first = embedding(positions)
    torch.manual_seed(2)
    train_second = embedding(positions)
    assert not torch.allclose(train_first, train_second)

    wrapped_embedding = OneDPositionalEmbedding(
        output_dim=4,
        min_period=15.0,
        max_period=365.2425,
        noise_std=7.0,
        clamp_positions=False,
        wrap_above_period=True,
    )
    expected_embedding = OneDPositionalEmbedding(
        output_dim=4,
        min_period=15.0,
        max_period=365.2425,
        clamp_positions=False,
        wrap_above_period=True,
    )
    wrapped_positions = torch.tensor([0.0])

    wrapped_embedding.train()
    with patch("torch.randn_like", return_value=torch.full_like(wrapped_positions, -1.0)):
        wrapped_output = wrapped_embedding(wrapped_positions)

    expected = expected_embedding(torch.tensor([365.2425 - 7.0]))
    torch.testing.assert_close(wrapped_output, expected)


def test_statistical_aggregator_ignores_invalid_timesteps() -> None:
    aggregator = StatisticalAggregator(
        statistics=["mean", "max", "min", "std", "quartil25", "quartile0.5", "q75"],
        post_mlps_output_dim=3,
    )
    series = EncodedTimeSeriesBatch(
        dates=torch.tensor([[1, 2, 3]]),
        values=torch.tensor([[[[[1.0]]], [[[3.0]]], [[[100.0]]]]]),
        valid_mask=torch.tensor([[True, True, False]]),
    )

    stats = aggregator._series_statistics(series)

    expected = torch.tensor([[2.0, 3.0, 1.0, 1.0, 1.5, 2.0, 2.5]])
    torch.testing.assert_close(stats, expected)


def test_statistical_aggregator_applies_pre_mlp_after_time_embedding() -> None:
    aggregator = StatisticalAggregator(
        statistics=["mean"],
        post_mlps_output_dim=3,
        position_embedding=_PositionEmbedding(output_dim=2),
        pre_mlp_input_dim=2,
        pre_mlp_output_dim=2,
    )
    pre_mlp = aggregator.pre_mlp
    assert pre_mlp is not None
    linear = pre_mlp.network[0]
    with torch.no_grad():
        linear.weight.copy_(2.0 * torch.eye(2))
        linear.bias.zero_()
    series = EncodedTimeSeriesBatch(
        dates=torch.tensor([[8, 9, 1]]),
        values=torch.zeros(1, 3, 2, 1, 1),
        valid_mask=torch.tensor([[True, True, False]]),
    )

    stats = aggregator._series_statistics(series, target_dates=torch.tensor([10]))

    torch.testing.assert_close(stats, torch.tensor([[3.0, 3.0]]))


def test_statistical_aggregator_computes_quartiles_for_bfloat16_values() -> None:
    aggregator = StatisticalAggregator(
        statistics=["quartil50"],
        post_mlps_output_dim=3,
    )
    series = EncodedTimeSeriesBatch(
        dates=torch.tensor([[1, 2, 3]]),
        values=torch.tensor([[[[[0.0]]], [[[4.0]]], [[[8.0]]]]], dtype=torch.bfloat16),
        valid_mask=torch.tensor([[True, True, True]]),
    )

    stats = aggregator._series_statistics(series)

    assert stats.dtype == torch.float32
    torch.testing.assert_close(stats, torch.tensor([[4.0]]))


def test_statistical_aggregator_handles_empty_time_windows() -> None:
    aggregator = StatisticalAggregator(
        statistics=["mean", "max", "min", "std", "quartil50"],
        post_mlps_output_dim=3,
    )
    series = EncodedTimeSeriesBatch(
        dates=torch.zeros(2, 0, dtype=torch.int64),
        values=torch.zeros(2, 0, 4, 1, 1),
        valid_mask=torch.zeros(2, 0, dtype=torch.bool),
    )

    stats = aggregator._series_statistics(series)

    assert stats.shape == (2, 20)
    assert torch.isfinite(stats).all()
    torch.testing.assert_close(stats, torch.zeros_like(stats))


def test_statistical_aggregator_std_has_finite_gradient_for_constant_values() -> None:
    aggregator = StatisticalAggregator(
        statistics=["std"],
        post_mlps_output_dim=3,
    )
    values = torch.ones(2, 3, 4, 1, 1, requires_grad=True)
    series = EncodedTimeSeriesBatch(
        dates=torch.ones(2, 3, dtype=torch.int64),
        values=values,
        valid_mask=torch.ones(2, 3, dtype=torch.bool),
    )

    stats = aggregator._series_statistics(series)
    stats.sum().backward()

    assert values.grad is not None
    assert torch.isfinite(values.grad).all()


def test_hard_switch_loss_matches_legacy_loss_and_gradients() -> None:
    target = _target_batch(
        disturbance_ids=torch.tensor([1, 1, 1, 2, -100]),
        time_since_last_event=torch.tensor([0.0, 334.0, 335.0, float("inf"), float("inf")]),
    )
    logits = torch.tensor([[0.0, 4.0, 1.0]] * 5, requires_grad=True)
    legacy_logits = logits.detach().clone().requires_grad_()
    loss = HardSwitchClassificationLoss(
        no_disturbance_class_id=2, disturbance_weight=2.0, forget_period=335.0
    )
    legacy = RecentEventClassificationLoss(
        no_disturbance_class_id=2,
        disturbance_weight=2.0,
        forget_period=335.0,
        forget_transition_days=0.0,
    )
    actual = loss(DisforPrediction(disturbance_logits=logits), target)["loss"]
    expected = legacy(DisforPrediction(disturbance_logits=legacy_logits), target)["loss"]
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(logits.grad, legacy_logits.grad)


def test_hard_switch_loss_all_ignored_returns_differentiable_zero() -> None:
    logits = torch.randn(2, 3, requires_grad=True)
    target = _target_batch(
        disturbance_ids=torch.tensor([-100, -100]),
        time_since_last_event=torch.tensor([float("inf"), 335.0]),
    )
    loss = HardSwitchClassificationLoss(no_disturbance_class_id=2)(
        DisforPrediction(disturbance_logits=logits), target
    )["loss"]
    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


def test_recent_event_classification_loss_forget_factor_increases_with_event_age() -> None:
    loss = RecentEventClassificationLoss(
        no_disturbance_class_id=3,
        forget_period=30.0,
        forget_transition_days=1.0,
    )

    forget_factor = loss._forget_factor(torch.tensor([29.0, 30.0, 31.0, float("inf")]))

    assert forget_factor[0] < forget_factor[1] < forget_factor[2]
    torch.testing.assert_close(forget_factor[1], torch.tensor(0.5))
    torch.testing.assert_close(forget_factor[3], torch.tensor(1.0))


def test_recent_event_classification_loss_hard_threshold_forces_no_disturbance() -> None:
    loss = RecentEventClassificationLoss(
        no_disturbance_class_id=2,
        forget_period=30.0,
        forget_transition_days=1.0,
    )
    prediction = DisforPrediction(
        disturbance_logits=torch.tensor([[0.0, 4.0, 0.0]]),
    )
    target = _target_batch(
        disturbance_ids=torch.tensor([1]),
        time_since_last_event=torch.tensor([34.0]),
    )

    output = loss(prediction, target)
    expected = torch.nn.functional.cross_entropy(
        prediction.disturbance_logits,
        torch.tensor([2]),
    )

    torch.testing.assert_close(output["disturbance_ce"], expected)


def test_double_sigmoid_matches_three_regime_formula_and_gradients() -> None:
    loss = RecentEventClassificationLoss(
        no_disturbance_class_id=2,
        forget_period=215.0,
        forget_transition_days=30.0,
        end_transition_center=305.0,
        end_transition_days=10.0,
    )
    ages = torch.tensor([0.0, 215.0, 260.0, 305.0, 334.0, 335.0, float("inf"), 250.0])
    logits = torch.tensor([[0.0, 1.0, 4.0], [0.0, 4.0, 1.0]] * 4, requires_grad=True)
    target = _target_batch(
        disturbance_ids=torch.tensor([1, 1, 1, 1, 1, 1, 2, -100]),
        time_since_last_event=ages,
    )
    expected_logits = logits.detach().clone().requires_grad_()
    log_probs = expected_logits.log_softmax(dim=1)
    expected_rows = []
    for i, age in enumerate(ages[:7]):
        start = -log_probs[i, target.disturbance_ids[i]]
        end = -log_probs[i, 2]
        if age == 0:
            expected_rows.append(start)
        elif age >= 335:
            expected_rows.append(end)
        else:
            s1 = torch.sigmoid((age - 215) / 30)
            s2 = torch.sigmoid((age - 305) / 10)
            expected_rows.append(
                (1 - s1) * start + s1 * (1 - s2) * torch.minimum(start, end) + s1 * s2 * end
            )
    expected = torch.stack(expected_rows).mean()
    actual = loss(DisforPrediction(disturbance_logits=logits), target)["loss"]
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(logits.grad, expected_logits.grad)
    assert torch.isfinite(logits.grad).all()


def test_step_transition_preserves_ambiguous_period_and_final_cutoff() -> None:
    loss = RecentEventClassificationLoss(
        no_disturbance_class_id=2,
        forget_period=215.0,
        forget_transition_days=30.0,
        step_transition=True,
    )
    ages = torch.tensor([214.0, 215.0, 334.0, 335.0, float("inf"), 250.0])
    logits = torch.tensor(
        [
            [0.0, 1.0, 4.0],
            [0.0, 1.0, 4.0],
            [0.0, 4.0, 1.0],
            [0.0, 4.0, 1.0],
            [0.0, 4.0, 1.0],
            [0.0, 1.0, 4.0],
        ],
        requires_grad=True,
    )
    target = _target_batch(
        disturbance_ids=torch.tensor([1, 1, 1, 1, 2, -100]),
        time_since_last_event=ages,
    )
    expected_logits = logits.detach().clone().requires_grad_()
    expected = torch.nn.functional.cross_entropy(
        expected_logits, torch.tensor([1, 2, 1, 2, 2, -100])
    )

    output = loss(DisforPrediction(disturbance_logits=logits), target)["loss"]

    torch.testing.assert_close(output, expected)
    output.backward()
    expected.backward()
    torch.testing.assert_close(logits.grad, expected_logits.grad)


def test_zero_transition_uses_hard_targets_and_preserves_gradients() -> None:
    ages = torch.tensor([214.0, 215.0, 216.0, float("inf"), 215.0])
    target = _target_batch(
        disturbance_ids=torch.tensor([1, 1, 1, 2, -100]),
        time_since_last_event=ages,
    )
    for loss_type in (RecentEventClassificationLoss, SoftTargetRecentEventLoss):
        loss = loss_type(
            no_disturbance_class_id=2,
            forget_period=215.0,
            forget_transition_days=0.0,
        )
        logits = torch.tensor([[0.0, 4.0, 1.0]] * 5, requires_grad=True)
        expected_logits = logits.detach().clone().requires_grad_()
        output = loss(DisforPrediction(disturbance_logits=logits), target)["loss"]
        expected = torch.nn.functional.cross_entropy(
            expected_logits, torch.tensor([1, 2, 2, 2, -100])
        )

        torch.testing.assert_close(
            loss._forget_factor(ages), torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0])
        )
        torch.testing.assert_close(output, expected)
        output.backward()
        expected.backward()
        torch.testing.assert_close(logits.grad, expected_logits.grad)


def test_recent_event_classification_loss_ignores_ignored_targets() -> None:
    prediction = DisforPrediction(
        disturbance_logits=torch.tensor([[0.0, 0.0, 4.0], [0.0, 0.0, 4.0]]),
    )
    target = _target_batch(
        disturbance_ids=torch.tensor([-100, -100]),
        time_since_last_event=torch.tensor([-100.0, -100.0]),
    )

    for loss in (
        RecentEventClassificationLoss(no_disturbance_class_id=2),
        SoftTargetRecentEventLoss(no_disturbance_class_id=2),
    ):
        output = loss(prediction, target)
        assert output["loss"].ndim == 0
        assert torch.isfinite(output["loss"])
        assert output["loss"] == 0.0


def test_recent_event_classification_loss_handles_infinite_no_disturbance_time() -> None:
    loss = RecentEventClassificationLoss(no_disturbance_class_id=2)
    prediction = DisforPrediction(
        disturbance_logits=torch.tensor([[0.0, 0.0, 4.0]]),
    )
    target = _target_batch(
        disturbance_ids=torch.tensor([2]),
        time_since_last_event=torch.tensor([float("inf")]),
    )

    output = loss(prediction, target)

    assert output["loss"].ndim == 0
    assert torch.isfinite(output["loss"])
    assert output["loss"] < 0.1


def test_soft_target_recent_event_loss_blends_target_probabilities() -> None:
    loss = SoftTargetRecentEventLoss(
        no_disturbance_class_id=2,
        forget_period=30.0,
        forget_transition_days=1.0,
    )
    prediction = DisforPrediction(
        disturbance_logits=torch.tensor([[0.0, 4.0, 0.0]]),
    )
    target = _target_batch(
        disturbance_ids=torch.tensor([1]),
        time_since_last_event=torch.tensor([30.0]),
    )

    output = loss(prediction, target)

    hard_target_ce = torch.nn.functional.cross_entropy(
        prediction.disturbance_logits,
        torch.tensor([1]),
    )
    no_disturbance_ce = torch.nn.functional.cross_entropy(
        prediction.disturbance_logits,
        torch.tensor([2]),
    )
    torch.testing.assert_close(output["disturbance_ce"], 0.5 * (hard_target_ce + no_disturbance_ce))


def test_disfor_metrics_compute_binary_classification_and_agent_scores() -> None:
    metrics = DisforMetrics(
        disturbance_classes=4,
        no_disturbance_class_id=3,
        forget_period=30.0,
    )
    prediction = DisforPrediction(
        disturbance_logits=torch.tensor(
            [
                [0.0, 5.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 5.0],
                [0.0, 5.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 5.0],
            ]
        ),
    )
    target = _target_batch(
        disturbance_ids=torch.tensor([1, 1, 1, 3]),
        time_since_last_event=torch.tensor([10.0, 20.0, 80.0, float("inf")]),
    )

    metrics.update(prediction, target)
    output = metrics.compute(prefix="val")

    assert metrics.binary_disturbance_confusion.confmat.tolist() == [[1, 1], [1, 1]]
    torch.testing.assert_close(output["val/binary_disturbance_precision"], torch.tensor(0.5))
    torch.testing.assert_close(output["val/binary_disturbance_recall"], torch.tensor(0.5))
    torch.testing.assert_close(output["val/binary_disturbance_f1"], torch.tensor(0.5))
    torch.testing.assert_close(output["val/binary_disturbance_accuracy"], torch.tensor(0.5))
    torch.testing.assert_close(
        output["val/disturbance_classification_accuracy"], torch.tensor(0.75)
    )
    torch.testing.assert_close(output["val/disturbance_agent_accuracy"], torch.tensor(2.0 / 3.0))


def test_disfor_metrics_skips_empty_metric_subsets() -> None:
    metrics = DisforMetrics(
        disturbance_classes=3,
        no_disturbance_class_id=2,
        forget_period=30.0,
    )
    prediction = DisforPrediction(
        disturbance_logits=torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
    )
    target = _target_batch(
        disturbance_ids=torch.tensor([2, 2]),
        time_since_last_event=torch.tensor([float("inf"), float("inf")]),
    )

    metrics.update(prediction, target)
    output = metrics.compute(prefix="val")

    torch.testing.assert_close(output["val/disturbance_agent_accuracy"], torch.tensor(0.0))


def test_disfor_metrics_forwards_distributed_sync_to_torchmetrics(monkeypatch) -> None:
    metrics = DisforMetrics(
        disturbance_classes=3,
        no_disturbance_class_id=2,
        forget_period=30.0,
    )
    metrics.update(
        DisforPrediction(
            disturbance_logits=torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        ),
        _target_batch(
            disturbance_ids=torch.tensor([1, 2]),
            time_since_last_event=torch.tensor([5.0, float("inf")]),
        ),
    )
    sync_flags: list[bool] = []
    original_sync_context = metrics.disturbance_confusion.sync_context

    def record_sync_context(*, should_sync: bool, **kwargs):
        sync_flags.append(should_sync)
        return original_sync_context(should_sync=False, **kwargs)

    monkeypatch.setattr(metrics.disturbance_confusion, "sync_context", record_sync_context)

    metrics.compute(prefix="val", sync_dist=True)

    assert sync_flags[0] is True
