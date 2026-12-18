from collections.abc import Callable
from dataclasses import replace

import pytest
import torch
from torch import nn

from src.models.components.aggregators import PerceiverAggregator
from src.models.components.dl_blocks import OneDPositionalEmbedding
from src.models.components.types import (
    EncodedSampleBatch,
    EncodedSensorTimeSeriesBatch,
    EncodedTimeSeriesBatch,
)


def _samples() -> EncodedSampleBatch:
    # The current token occupies different indices and belongs to different sensors.
    return EncodedSampleBatch(
        sample_ids=torch.tensor([1, 2]),
        target_dates=torch.tensor([100, 100]),
        target_sensors=["s2", "s1"],
        sensors={
            name: EncodedSensorTimeSeriesBatch(
                recent=EncodedTimeSeriesBatch(
                    dates=torch.tensor([[100, 90, 0], [80, 100, 0]]),
                    values=torch.randn(2, 3, 4, 2, 2),
                    valid_mask=torch.tensor([[True, True, False], [True, True, False]]),
                ),
                yearly=[
                    EncodedTimeSeriesBatch(
                        dates=torch.tensor([[50], [40]]),
                        values=torch.randn(2, 1, 4, 2, 2),
                        valid_mask=torch.ones(2, 1, dtype=torch.bool),
                    )
                ],
            )
            for name in ("s1", "s2")
        },
    )


def _aggregator(mode: str, depth: int = 2) -> PerceiverAggregator:
    return PerceiverAggregator(
        input_dim=4,
        d_model=8,
        n_head=2,
        position_embedding=OneDPositionalEmbedding(8, max_period=1000),
        mode=mode,
        depth=depth,
        ffn_expansion=2.0,
        time_mode="target_relative",
    )


def _map_series(
    samples: EncodedSampleBatch,
    transform: Callable[[EncodedTimeSeriesBatch], EncodedTimeSeriesBatch],
) -> EncodedSampleBatch:
    return replace(
        samples,
        sensors={
            name: EncodedSensorTimeSeriesBatch(
                recent=transform(sensor.recent),
                yearly=[transform(series) for series in sensor.yearly],
            )
            for name, sensor in samples.sensors.items()
        },
    )


@pytest.mark.parametrize("mode", ["cross_attention", "self_attention"])
def test_attention_is_pixel_wise_and_ignores_padding_and_token_order(mode: str) -> None:
    torch.manual_seed(1)
    samples = _samples()
    aggregator = _aggregator(mode).eval()
    output = aggregator(samples).reshape(2, 2, 2, 8)
    for row in range(2):
        for col in range(2):
            pixel = _map_series(
                samples,
                lambda s, row=row, col=col: replace(
                    s, values=s.values[..., row : row + 1, col : col + 1]
                ),
            )
            torch.testing.assert_close(aggregator(pixel), output[:, row, col])

    changed_padding = _map_series(
        samples,
        lambda s: replace(
            s, values=s.values.masked_fill(~s.valid_mask[:, :, None, None, None], torch.nan)
        ),
    )
    torch.testing.assert_close(aggregator(changed_padding), output.flatten(1))
    permuted = _map_series(
        samples,
        lambda s: replace(
            s, values=s.values.flip(1), dates=s.dates.flip(1), valid_mask=s.valid_mask.flip(1)
        ),
    )
    torch.testing.assert_close(aggregator(permuted), output.flatten(1))


@pytest.mark.parametrize("mode", ["cross_attention", "self_attention"])
def test_attention_backpropagates_through_history_current_and_every_block(mode: str) -> None:
    samples = _map_series(_samples(), lambda s: replace(s, values=s.values.requires_grad_()))
    aggregator = _aggregator(mode)
    output = aggregator(samples)
    (output * torch.randn_like(output)).sum().backward()
    for sensor in samples.sensors.values():
        for series in (sensor.recent, *sensor.yearly):
            grad = series.values.grad
            assert grad is not None and torch.isfinite(grad).all()
            assert (grad[series.valid_mask].flatten(1).abs().sum(1) > 0).all()
            assert (grad[~series.valid_mask] == 0).all()
    for block in aggregator.blocks:
        for parameter in block.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["cross_attention", "self_attention"])
def test_stacked_blocks_update_queries_and_only_sa_updates_context(mode: str) -> None:
    aggregator = _aggregator(mode)
    calls = []

    def record(module, args):
        calls.append(tuple(value.detach().clone() if value is not None else None for value in args))

    handles = [block.register_forward_pre_hook(record) for block in aggregator.blocks]
    aggregator(_samples())
    for handle in handles:
        handle.remove()
    first_tokens, first_context, first_mask = calls[0]
    next_tokens, next_context, _ = calls[1]
    assert not torch.allclose(first_tokens, next_tokens)
    if mode == "cross_attention":
        assert first_tokens.shape[1] == 1
        assert first_mask.sum(1).tolist() == [6] * 8
        torch.testing.assert_close(first_context, next_context)
    else:
        assert first_context is next_context is None
        assert first_tokens.shape[1] == 8
        assert first_mask.sum(1).tolist() == [6] * 8


@pytest.mark.parametrize("mode", ["cross_attention", "self_attention"])
def test_returns_current_token_identified_by_sensor_and_date(mode: str) -> None:
    samples = _samples()
    aggregator = _aggregator(mode)
    # Zero the residual branches to make the expected current embedding explicit.
    for block in aggregator.blocks:
        for parameter in block.parameters():
            nn.init.zeros_(parameter)
    expected = []
    for index, sensor in enumerate(samples.target_sensors):
        series = samples.sensors[sensor].recent
        current = series.values[index, index].movedim(0, -1)
        position = aggregator.position_embedding(
            torch.zeros(1, 1), torch.ones(1, 1, dtype=torch.bool)
        )
        expected.append(
            aggregator.output_norm(aggregator.input_projection(current) + position[0, 0])
        )
    torch.testing.assert_close(aggregator(samples), torch.stack(expected).flatten(1))


def test_current_only_sequence_uses_default_self_inclusion() -> None:
    samples = _samples()
    series = samples.sensors["s2"].recent
    samples = replace(
        samples,
        target_sensors=["s2", "s2"],
        sensors={
            "s2": EncodedSensorTimeSeriesBatch(
                recent=replace(series, valid_mask=series.dates == 100), yearly=[]
            )
        },
    )
    ca = _aggregator("cross_attention")
    assert ca.include_current_in_context
    assert torch.isfinite(ca(samples)).all()
    ca.include_current_in_context = False
    with pytest.raises(RuntimeError, match="at least one valid context"):
        ca(samples)
    assert torch.isfinite(_aggregator("self_attention")(samples)).all()


def test_single_block_ca_with_self_inclusion_matches_sa_outputs_and_gradients() -> None:
    torch.manual_seed(7)
    sa = _aggregator("self_attention", depth=1).eval()
    ca = _aggregator("cross_attention", depth=1).eval()
    ca.include_current_in_context = True
    ca.load_state_dict(sa.state_dict())
    samples = _samples()
    sa_output, ca_output = sa(samples), ca(samples)
    torch.testing.assert_close(sa_output, ca_output)
    weights = torch.randn_like(sa_output)
    (sa_output * weights).sum().backward()
    (ca_output * weights).sum().backward()
    for sa_parameter, ca_parameter in zip(sa.parameters(), ca.parameters(), strict=True):
        torch.testing.assert_close(sa_parameter.grad, ca_parameter.grad, atol=2e-5, rtol=2e-5)


def test_observation_mask_uses_independent_draws_and_preserves_current_and_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _aggregator("cross_attention")
    model.observation_dropout = 0.5
    valid = torch.tensor([[True, True, True, False], [True, True, True, False]])
    current = torch.tensor([[True, False, False, False], [False, True, False, False]])
    draws = torch.tensor([[0.0, 0.6, 0.8, 0.99], [0.1, 0.0, 0.2, 0.99]])
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: draws)
    expected = torch.tensor([[True, True, True, False], [False, True, True, False]])
    torch.testing.assert_close(model._mask_observations(valid, current), expected)


@pytest.mark.parametrize("mode", ["cross_attention", "self_attention"])
def test_observation_dropout_only_during_training_and_shared_across_pixels(mode: str) -> None:
    torch.manual_seed(9)
    model = _aggregator(mode)
    samples = _map_series(_samples(), lambda s: replace(s, values=s.values.requires_grad_()))
    model.observation_dropout = 0.9
    masks = []
    handle = model.blocks[0].register_forward_pre_hook(
        lambda module, args: masks.append(args[2].detach().clone())
    )
    output = model(samples)
    (output * torch.randn_like(output)).sum().backward()
    mask = masks[0].reshape(2, 4, 8)
    assert (mask == mask[:, :1]).all()
    assert (mask.sum(-1) >= (1 if mode == "cross_attention" else 2)).all()
    assert (mask.sum(-1) < (5 if mode == "cross_attention" else 6)).any()
    # Current and retained history still receive finite gradients.
    for sensor in samples.sensors.values():
        assert torch.isfinite(sensor.recent.values.grad).all()
    model.eval()
    masked_config_output = model(samples)
    model.observation_dropout = 0.0
    torch.testing.assert_close(masked_config_output, model(samples))
    handle.remove()
