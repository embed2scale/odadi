from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize
from hydra.utils import instantiate
from lightning import Trainer
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data.components.collate import collate_dense_timeseries
from src.data.components.sample import DenseTimeSeriesSample, TimeSeries
from src.models.components.heads.losses import DenseRecentEventClassificationLoss
from src.models.components.heads.predictors import MLPDisforPredictor
from src.models.components.image_processors import MLPImageProcessor
from src.models.components.rnn_dense import RnnDenseModel
from src.models.components.types import DisforPrediction
from src.models.disfor_module import DisforLitModule, _validation_prediction_rows


def _sample(
    sample_id: int = 1, *, extra: bool = False, supervised: bool = True
) -> DenseTimeSeriesSample:
    dates = [date(2016, 1, 1), date(2017, 1, 1), date(2018, 1, 1), date(2018, 2, 1)]
    if extra:
        dates += [date(2018, 3, 1), date(2018, 4, 1)]
    sensor_dates = {"s1": dates[::2], "s2": dates[1::2]}
    sensors = {
        sensor: TimeSeries(
            dates=timeline,
            values=torch.randn(len(timeline), channels, 1, 1, requires_grad=True),
        )
        for (sensor, timeline), channels in zip(sensor_dates.items(), (3, 4), strict=True)
    }
    mask = torch.tensor([False, False] + [supervised] * (len(dates) - 2))
    return DenseTimeSeriesSample(
        sample_id=sample_id,
        sensors=sensors,
        dates=torch.tensor([d.toordinal() for d in dates]),
        sensor_ids=torch.tensor([index % 2 for index in range(len(dates))]),
        sensor_indices=torch.tensor([index // 2 for index in range(len(dates))]),
        prior_year_indices=torch.tensor([-1, 0] + [1] * (len(dates) - 2)),
        supervision_mask=mask,
        targets=[
            {
                "disturbance_id": 0,
                "time_since_last_event": 1.0,
                "last_event_start": -1.0,
                "last_event_end": -1.0,
                "revegetalisation_state": 0,
                "is_period": False,
            }
            for _ in range(int(mask.sum()))
        ],
    )


def _model(
    cell: type[nn.GRU] | type[nn.LSTM] = nn.GRU, *, use_prior_year_state: bool = True
) -> RnnDenseModel:
    return RnnDenseModel(
        image_processors={
            "s1": MLPImageProcessor(input_channels=3, output_dim=4, sensor="s1"),
            "s2": MLPImageProcessor(input_channels=4, output_dim=4, sensor="s2"),
        },
        rnn=cell(input_size=6, hidden_size=8, num_layers=1, batch_first=True),
        predictor=MLPDisforPredictor(trunk_output_dim=8, disturbance_classes=2),
        use_prior_year_state=use_prior_year_state,
    )


@pytest.mark.parametrize("cell", [nn.GRU, nn.LSTM])
@pytest.mark.parametrize("use_prior_year_state", [True, False])
def test_dense_rnn_pairs_states_and_backpropagates_through_warmup(
    cell, use_prior_year_state: bool
) -> None:
    torch.manual_seed(3)
    sample = _sample()
    batch = collate_dense_timeseries([sample])
    model = _model(cell, use_prior_year_state=use_prior_year_state)
    captured = {}
    model.rnn.register_forward_hook(lambda module, args, output: captured.update(states=output[0]))
    model.predictor.register_forward_pre_hook(lambda module, args: captured.update(paired=args[0]))

    prediction = model(batch)
    expected = captured["states"][0, 2:]
    if use_prior_year_state:
        expected = torch.cat((expected, captured["states"][0, [1, 1]]), dim=-1)
    torch.testing.assert_close(captured["paired"], expected)
    assert prediction.disturbance_logits.shape == (2, 2)
    loss = DenseRecentEventClassificationLoss(no_disturbance_class_id=1)(
        prediction, batch.targets, batch.supervision_mask
    )["loss"]
    loss.backward()
    assert torch.isfinite(loss)
    for series in sample.sensors.values():
        assert torch.isfinite(series.values.grad).all()
        assert series.values.grad[0].abs().sum() > 0
    assert model.rnn.weight_ih_l0.grad.abs().sum() > 0


def test_dense_rnn_is_causal_resets_state_and_ignores_trailing_padding() -> None:
    torch.manual_seed(4)
    first = _sample()
    second = _sample(2, extra=True)
    model = _model().eval()
    alone = model(collate_dense_timeseries([first])).disturbance_logits
    together = model(collate_dense_timeseries([first, second])).disturbance_logits
    torch.testing.assert_close(alone, together[:2])
    torch.testing.assert_close(
        together[2:], model(collate_dense_timeseries([second])).disturbance_logits
    )
    future_values = first.sensors["s2"].values.detach().clone()
    future_values[-1] += 100
    changed = replace(
        first,
        sensors={**first.sensors, "s2": replace(first.sensors["s2"], values=future_values)},
    )
    changed_logits = model(collate_dense_timeseries([changed])).disturbance_logits
    torch.testing.assert_close(alone[0], changed_logits[0])
    assert not torch.allclose(alone[1], changed_logits[1])


def test_dense_loss_gives_equal_sequence_weight_despite_unequal_date_counts() -> None:
    batch = collate_dense_timeseries(
        [_sample(), _sample(2, extra=True), _sample(3, supervised=False)]
    )
    logits = torch.tensor([[2.0, 0.0]] * 2 + [[0.0, 2.0]] * 4, requires_grad=True)
    loss = DenseRecentEventClassificationLoss(
        no_disturbance_class_id=1, forget_period=215, forget_transition_days=30
    )
    actual = loss(DisforPrediction(logits), batch.targets, batch.supervision_mask)["loss"]
    per_date = loss.per_target(DisforPrediction(logits), batch.targets)
    expected = (per_date[:2].mean() + per_date[2:].mean()) / 2
    torch.testing.assert_close(actual, expected)
    expected_gradient = torch.autograd.grad(expected, logits, retain_graph=True)[0]
    actual.backward()
    torch.testing.assert_close(logits.grad, expected_gradient)


def test_dense_rnn_and_loss_handle_no_supervised_evaluation_dates() -> None:
    batch = collate_dense_timeseries([_sample(supervised=False)])
    prediction = _model()(batch)
    assert prediction.disturbance_logits.shape == (0, 2)
    loss = DenseRecentEventClassificationLoss(no_disturbance_class_id=1)(
        prediction, batch.targets, batch.supervision_mask
    )["loss"]
    assert loss.item() == 0
    loss.backward()


def test_dense_validation_rows_preserve_site_date_and_sensor_order() -> None:
    samples = [_sample(), _sample(2, extra=True)]
    batch = collate_dense_timeseries(samples)
    prediction = _model()(batch)
    rows = _validation_prediction_rows(
        batch=batch, prediction=prediction, class_names=["Event", "None"]
    )
    assert [(row["sample_id"], row["date"], row["sensor"]) for row in rows] == [
        (
            sample.sample_id,
            date.fromordinal(int(sample.dates[index])),
            list(sample.sensors)[sample.sensor_ids[index]],
        )
        for sample in samples
        for index in range(2, len(sample.dates))
    ]


def test_dense_validation_epoch_loss_averages_over_supervised_sequences(monkeypatch) -> None:
    batches = [
        collate_dense_timeseries([_sample(1)]),
        collate_dense_timeseries([_sample(2, extra=True), _sample(3, extra=True)]),
        collate_dense_timeseries([_sample(4, supervised=False)]),
    ]
    module = DisforLitModule(
        network=_model(),
        loss=DenseRecentEventClassificationLoss(no_disturbance_class_id=1),
        disturbance_classes=2,
    )

    def predict(batch) -> DisforPrediction:
        sequences = batch.supervision_mask.nonzero(as_tuple=True)[0]
        scores = batch.sample_ids[sequences].float()
        return DisforPrediction(torch.stack((scores, -scores), dim=1))

    monkeypatch.setattr(module, "forward", predict)
    trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
    trainer.validate(module, dataloaders=DataLoader(batches, batch_size=None))
    scores = torch.tensor([1.0, 2.0, 3.0])
    expected = F.cross_entropy(
        torch.stack((scores, -scores), dim=1), torch.zeros(3, dtype=torch.long)
    )
    torch.testing.assert_close(trainer.callback_metrics["val/loss"], expected)


@pytest.mark.parametrize("input_kind", ["bands", "embeddings"])
@pytest.mark.parametrize("cell", ["GRU", "LSTM"])
@pytest.mark.parametrize("time_dim", [2, 16])
def test_rnn_configs_instantiate_and_optimize_raw_and_inferred_embedding_inputs(
    tmp_path: Path, input_kind: str, cell: str, time_dim: int
) -> None:
    input_overrides = []
    if input_kind == "embeddings":
        input_overrides = [
            "data/normalization=None",
            "data.sensors=[s1,s2]",
            "model.network.image_processors.s2._target_="
            "src.models.components.image_processors.MLPImageProcessor",
            "+model.network.image_processors.s2.input_channels=null",
            "+model.network.image_processors.s1={"
            "_target_:src.models.components.image_processors.MLPImageProcessor,"
            "sensor:s1,input_channels:null,center_pixel_only:true,output_dim:32,"
            "hidden_dims:[],dropout:0.0}",
        ]
    with initialize(version_base="1.3", config_path="../configs"):
        config = compose(
            config_name="train",
            overrides=[
                "data=rnn_dense",
                "model=rnn_dense",
                *input_overrides,
                f"model.network.rnn._target_=torch.nn.{cell}",
                f"model.network.annual_embedding.output_dim={time_dim}",
                f"model.network.annual_embedding.min_period={7.0 if time_dim == 16 else 365.2425}",
                f"model.network.annual_embedding.wrap_above_period={str(time_dim == 2).lower()}",
                f"paths.output_dir={tmp_path}",
                f"paths.data_dir={tmp_path}",
            ],
        )
    module = instantiate(config.model)
    assert isinstance(module.network, RnnDenseModel)
    assert isinstance(module.network.rnn, getattr(nn, cell))
    assert module.network.rnn.hidden_size == 256
    assert module.network.rnn.input_size == 32 + time_dim
    assert module.network.annual_embedding.output_dim == time_dim
    assert module.network.annual_embedding.wrap_above_period == (time_dim == 2)
    periods = module.network.annual_embedding.periods
    assert periods.numel() == time_dim // 2
    assert periods[0].item() == pytest.approx(7.0 if time_dim == 16 else 365.2425)
    assert periods[-1].item() == pytest.approx(365.2425)
    assert not module.compile_model
    assert config.data.batch_size == 16
    sample = _sample()
    if input_kind == "bands":
        sample = replace(
            sample,
            sensors={
                "s2": TimeSeries(
                    dates=[date.fromordinal(int(value)) for value in sample.dates],
                    values=torch.rand(4, 12, 1, 1),
                )
            },
            sensor_ids=torch.zeros(4, dtype=torch.long),
            sensor_indices=torch.arange(4),
        )
    else:
        assert config.data.normalization_stats is None
        assert list(module.network.image_processors) == ["s2", "s1"]
    batch = collate_dense_timeseries([sample])
    optimizer = module.configure_optimizers()
    prediction = module(batch)
    assert prediction.disturbance_logits.shape == (2, 7)
    loss = module.loss(prediction, batch.targets, batch.supervision_mask)["loss"]
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)


def test_dense_hard_switch_preserves_sequence_weight_and_cutoff() -> None:
    """Hard switching at 335 days retains equal sequence weight and ignored targets."""
    from src.data.components.labels import IGNORE_TARGET
    from src.models.components.heads.losses import HardSwitchClassificationLoss

    batch = collate_dense_timeseries(
        [_sample(), _sample(2, extra=True), _sample(3, supervised=False)]
    )
    targets = replace(
        batch.targets,
        disturbance_ids=torch.tensor([0, 0, 0, 0, 0, IGNORE_TARGET]),
        time_since_last_event=torch.tensor([334.0, 335.0, 0.0, 336.0, float("inf"), 1.0]),
    )
    logits = torch.tensor([[2.0, 0.0]] * 2 + [[0.0, 2.0]] * 4, requires_grad=True)
    loss = HardSwitchClassificationLoss(no_disturbance_class_id=1, forget_period=335)
    actual = loss(DisforPrediction(logits), targets, batch.supervision_mask)["loss"]
    per_date = F.cross_entropy(
        logits, torch.tensor([0, 1, 0, 1, 1, IGNORE_TARGET]), reduction="none"
    )
    expected = (per_date[:2].mean() + per_date[2:5].mean()) / 2
    torch.testing.assert_close(actual, expected)
    expected_gradient = torch.autograd.grad(expected, logits, retain_graph=True)[0]
    actual.backward()
    torch.testing.assert_close(logits.grad, expected_gradient)


def test_dense_hard_switch_handles_empty_targets() -> None:
    """An evaluation batch without supervised dates has differentiable zero loss."""
    from src.models.components.heads.losses import HardSwitchClassificationLoss

    batch = collate_dense_timeseries([_sample(supervised=False)])
    prediction = _model()(batch)
    loss = HardSwitchClassificationLoss(no_disturbance_class_id=1)(
        prediction, batch.targets, batch.supervision_mask
    )["loss"]
    assert loss.item() == 0
    loss.backward()
