from datetime import date, timedelta

import torch
from torch.nn import functional as F

from src.data.components.sensors import S2_BANDS
from src.data.components.target import TargetBatch
from src.models.components.heads.losses import PaperBinaryClassificationLoss
from src.models.components.heads.predictors import PaperBinaryPredictor
from src.models.components.paper_sits_bert import (
    PAPER_S2_BANDS,
    PaperS2ImageProcessor,
    PaperSITSBERTAggregator,
    PaperSITSBERTModel,
)
from src.models.components.types import DisforPrediction, EncodedTimeSeriesBatch


def _aggregator(*, sequence_length: int = 5) -> PaperSITSBERTAggregator:
    return PaperSITSBERTAggregator(
        hidden_size=8,
        n_layers=1,
        attention_heads=2,
        sequence_length=sequence_length,
    )


def _encoded_series(values: torch.Tensor, dates: list[date]) -> EncodedTimeSeriesBatch:
    return EncodedTimeSeriesBatch(
        dates=torch.tensor([[value.toordinal() for value in dates]], dtype=torch.long),
        values=values[None, :, :, None, None],
        valid_mask=torch.ones(1, len(dates), dtype=torch.bool),
    )


def _target_batch(disturbance_ids: torch.Tensor) -> TargetBatch:
    batch_size = disturbance_ids.shape[0]
    return TargetBatch(
        disturbance_ids=disturbance_ids,
        time_since_last_event=torch.zeros(batch_size),
        last_event_starts=torch.zeros(batch_size),
        last_event_ends=torch.zeros(batch_size),
        revegetalisation_states=torch.zeros(batch_size, dtype=torch.long),
        is_period=torch.zeros(batch_size, dtype=torch.bool),
    )


def test_paper_s2_processor_selects_exact_bands_at_center_pixel() -> None:
    processor = PaperS2ImageProcessor()
    values = torch.zeros(1, 1, len(S2_BANDS), 3, 3)
    for channel in range(len(S2_BANDS)):
        values[0, 0, channel, 1, 1] = float(channel + 1)

    output = processor(values)

    expected = torch.tensor([float(S2_BANDS.index(band) + 1) for band in PAPER_S2_BANDS])
    assert output.shape == (1, 1, len(PAPER_S2_BANDS), 1, 1)
    torch.testing.assert_close(output[0, 0, :, 0, 0], expected)


def test_paper_sequence_preparation_right_pads_and_z_normalizes() -> None:
    aggregator = _aggregator(sequence_length=5)
    values = torch.stack((torch.ones(10), torch.full((10,), 3.0)))
    dates = [date(2019, 12, 31), date(2020, 1, 10)]

    normalized, positions, valid_mask = aggregator.prepare_sequence(_encoded_series(values, dates))

    assert normalized.shape == (1, 5, 10)
    torch.testing.assert_close(normalized[0, :2], torch.tensor([[-1.0] * 10, [1.0] * 10]))
    torch.testing.assert_close(normalized[0, 2:], torch.zeros(3, 10))
    torch.testing.assert_close(positions, torch.tensor([[365, 375, 0, 0, 0]]))
    torch.testing.assert_close(
        valid_mask,
        torch.tensor([[True, True, False, False, False]]),
    )


def test_paper_sequence_preparation_uniformly_samples_including_endpoints() -> None:
    aggregator = _aggregator(sequence_length=3)
    values = torch.arange(5, dtype=torch.float32)[:, None].expand(-1, 10)
    start = date(2020, 1, 1)

    normalized, positions, valid_mask = aggregator.prepare_sequence(
        _encoded_series(values, [start + timedelta(days=offset) for offset in (0, 2, 7, 11, 20)])
    )

    scale = torch.tensor(2.0 / 3.0).sqrt()
    expected = torch.tensor([-1.0, 0.0, 1.0]) / scale
    torch.testing.assert_close(normalized[0, :, 0], expected)
    torch.testing.assert_close(positions, torch.tensor([[1, 8, 21]]))
    assert valid_mask.all()


def test_paper_subsampling_uses_each_samples_valid_length() -> None:
    aggregator = _aggregator(sequence_length=3)
    start = date(2020, 1, 1).toordinal()
    dates = torch.tensor([[start + index for index in range(7)]] * 3)
    values = torch.arange(7, dtype=torch.float32)[None, :, None, None, None].expand(3, -1, 10, 1, 1)
    valid_mask = torch.arange(7)[None, :] < torch.tensor([[7], [4], [2]])
    normalized, positions, selected_mask = aggregator.prepare_sequence(
        EncodedTimeSeriesBatch(dates=dates, values=values, valid_mask=valid_mask)
    )
    torch.testing.assert_close(positions, torch.tensor([[1, 4, 7], [1, 3, 4], [1, 2, 0]]))
    torch.testing.assert_close(
        selected_mask, torch.tensor([[True, True, True], [True, True, True], [True, True, False]])
    )
    torch.testing.assert_close(normalized[2, :2], torch.tensor([[-1.0] * 10, [1.0] * 10]))
    torch.testing.assert_close(normalized[2, 2], torch.zeros(10))


def test_paper_sequence_preparation_drops_positions_above_checkpoint_limit() -> None:
    aggregator = _aggregator(sequence_length=4)
    start = date(2000, 12, 31)
    values = torch.stack(
        (
            torch.ones(10),
            torch.full((10,), 3.0),
            torch.full((10,), 100.0),
        )
    )

    normalized, positions, valid_mask = aggregator.prepare_sequence(
        _encoded_series(
            values,
            [start, start + timedelta(days=1459), start + timedelta(days=1460)],
        )
    )

    torch.testing.assert_close(normalized[0, :2], torch.tensor([[-1.0] * 10, [1.0] * 10]))
    torch.testing.assert_close(normalized[0, 2:], torch.zeros(2, 10))
    torch.testing.assert_close(positions, torch.tensor([[366, 1825, 0, 0]]))
    torch.testing.assert_close(valid_mask, torch.tensor([[True, True, False, False]]))


def test_paper_binary_head_and_cross_entropy_equal_binary_bce() -> None:
    predictor = PaperBinaryPredictor(hidden_size=2)
    with torch.no_grad():
        predictor.linear.weight.copy_(torch.tensor([[1.0, 0.0]]))
        predictor.linear.bias.zero_()
    embedding = torch.tensor([[1.2, 4.0], [-0.7, 2.0]])

    prediction = predictor(embedding)
    target = _target_batch(torch.tensor([0, 1]))
    output = PaperBinaryClassificationLoss()(prediction, target)

    expected = F.binary_cross_entropy_with_logits(
        torch.tensor([1.2, -0.7]),
        torch.tensor([1.0, 0.0]),
    )
    torch.testing.assert_close(prediction.disturbance_logits[:, 0], torch.tensor([1.2, -0.7]))
    torch.testing.assert_close(prediction.disturbance_logits[:, 1], torch.zeros(2))
    torch.testing.assert_close(output["loss"], expected)


def test_reference_checkpoint_loader_remaps_original_parameter_names(tmp_path) -> None:
    source = PaperSITSBERTModel(
        image_processor=PaperS2ImageProcessor(),
        aggregator=_aggregator(sequence_length=5),
        predictor=PaperBinaryPredictor(hidden_size=8),
    )
    reference_state = {
        **{
            f"sbert.{key}": value.detach().clone()
            for key, value in source.aggregator.state_dict().items()
        },
        **{
            f"classification.linear.{key}": value.detach().clone()
            for key, value in source.predictor.linear.state_dict().items()
        },
    }
    checkpoint_path = tmp_path / "published.tar"
    torch.save({"epoch": 7, "model_state_dict": reference_state}, checkpoint_path)

    target = PaperSITSBERTModel(
        image_processor=PaperS2ImageProcessor(),
        aggregator=_aggregator(sequence_length=5),
        predictor=PaperBinaryPredictor(hidden_size=8),
        reference_checkpoint_path=checkpoint_path,
    )

    for source_value, target_value in zip(
        source.aggregator.state_dict().values(),
        target.aggregator.state_dict().values(),
        strict=True,
    ):
        torch.testing.assert_close(target_value, source_value)
    torch.testing.assert_close(target.predictor.linear.weight, source.predictor.linear.weight)
    torch.testing.assert_close(target.predictor.linear.bias, source.predictor.linear.bias)


def test_paper_binary_loss_ignores_configured_targets() -> None:
    prediction = DisforPrediction(
        disturbance_logits=torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True),
    )
    target = _target_batch(torch.tensor([-100, 1]))

    output = PaperBinaryClassificationLoss()(prediction, target)
    output["loss"].backward()

    assert prediction.disturbance_logits.grad is not None
    torch.testing.assert_close(prediction.disturbance_logits.grad[0], torch.zeros(2))
