from datetime import date

import torch
from torch import nn

from src.models.components.aggregators import (
    LTAEAggregator,
    MaskedLTAE,
    _gregorian_year_end_ordinals,
)
from src.models.components.dl_blocks import OneDPositionalEmbedding
from src.models.components.types import (
    EncodedSampleBatch,
    EncodedSensorTimeSeriesBatch,
    EncodedTimeSeriesBatch,
)


class _RecordingMeanLTAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.positions: torch.Tensor | None = None
        self.valid_mask: torch.Tensor | None = None

    def forward(
        self,
        values: torch.Tensor,
        positions: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        self.positions = positions
        self.valid_mask = valid_mask
        valid = valid_mask[:, :, None]
        return values.masked_fill(~valid, 0.0).sum(dim=1) / valid.sum(dim=1)


def _aggregator(
    *,
    mode: str = "context_and_current",
    time_mode: str = "target_year_end",
    post_mlp_output_dim: int | None = 2,
) -> LTAEAggregator:
    return LTAEAggregator(
        input_dim=2,
        d_model=4,
        n_head=2,
        d_k=2,
        mlp_hidden_dims=[4],
        ltae_output_dim=2,
        position_embedding=OneDPositionalEmbedding(
            output_dim=4,
            max_period=1000.0,
            clamp_positions=False,
        ),
        mode=mode,
        time_mode=time_mode,
        post_mlp_output_dim=post_mlp_output_dim,
        dropout=0.0,
    )


def _series(dates: list[int], values: torch.Tensor) -> EncodedTimeSeriesBatch:
    return EncodedTimeSeriesBatch(
        dates=torch.tensor([dates]),
        values=values[None, :, :, :, :],
        valid_mask=torch.ones(1, len(dates), dtype=torch.bool),
    )


def test_masked_ltae_ignores_padded_values() -> None:
    ltae = MaskedLTAE(
        input_dim=2,
        d_model=4,
        n_head=2,
        d_k=2,
        mlp_hidden_dims=[4],
        output_dim=2,
        position_embedding=OneDPositionalEmbedding(
            output_dim=4,
            max_period=100.0,
            clamp_positions=False,
        ),
        dropout=0.0,
    ).eval()
    positions = torch.tensor([[0.0, 10.0, 20.0]])
    valid_mask = torch.tensor([[True, True, False]])
    first = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]]])
    second = first.clone()
    second[:, 2] = torch.tensor([1e6, -1e6])

    torch.testing.assert_close(
        ltae(first, positions, valid_mask),
        ltae(second, positions, valid_mask),
    )


def test_context_only_merges_sensors_and_fuses_current_per_pixel() -> None:
    target = date(2024, 8, 20).toordinal()
    height = width = 2
    s1_values = torch.full((1, 2, height, width), 1.0)
    s2_values = torch.stack(
        (
            torch.full((2, height, width), 2.0),
            torch.tensor(
                [
                    [[10.0, 11.0], [12.0, 13.0]],
                    [[20.0, 21.0], [22.0, 23.0]],
                ]
            ),
        )
    )
    samples = EncodedSampleBatch(
        sample_ids=torch.tensor([1]),
        target_dates=torch.tensor([target]),
        target_sensors=["s2"],
        sensors={
            "s1": EncodedSensorTimeSeriesBatch(recent=_series([target - 2], s1_values), yearly=[]),
            "s2": EncodedSensorTimeSeriesBatch(
                recent=_series([target - 1, target], s2_values), yearly=[]
            ),
        },
    )
    aggregator = _aggregator(mode="context_only", time_mode="target_relative")
    recorder = _RecordingMeanLTAE()
    aggregator.ltae = recorder
    post_linear = aggregator.post_mlp.network[0]
    with torch.no_grad():
        post_linear.weight.copy_(torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]))
        post_linear.bias.zero_()

    output = aggregator(samples)

    assert recorder.valid_mask is not None
    assert recorder.positions is not None
    assert recorder.valid_mask.shape == (height * width, 3)
    assert recorder.valid_mask.sum(dim=1).tolist() == [2] * (height * width)
    expected_positions = torch.tensor([1.0, 2.0])
    for pixel_positions, pixel_mask in zip(recorder.positions, recorder.valid_mask, strict=True):
        torch.testing.assert_close(pixel_positions[pixel_mask].sort().values, expected_positions)
    torch.testing.assert_close(output, s2_values[1].movedim(0, -1).flatten()[None])


def test_target_year_end_positions_use_the_target_calendar_year() -> None:
    targets = torch.tensor(
        [
            date(2023, 1, 1).toordinal(),
            date(2024, 2, 29).toordinal(),
            date(2024, 12, 31).toordinal(),
        ]
    )

    output = _gregorian_year_end_ordinals(targets)

    expected = torch.tensor(
        [
            date(2023, 12, 31).toordinal(),
            date(2024, 12, 31).toordinal(),
            date(2024, 12, 31).toordinal(),
        ]
    )
    torch.testing.assert_close(output, expected)
