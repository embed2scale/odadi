from datetime import date
from pathlib import Path

import polars as pl
import pytest
import torch
from hydra import compose, initialize_config_dir

from src.data.components.sample import SampleBatch, SensorTimeSeriesBatch, TimeSeriesBatch
from src.models.baseline.change_knn.engine import (
    ChangeKNN,
    change_embeddings,
    recent_event_targets,
)


def _series(values: list[list[float]], valid: list[bool]) -> TimeSeriesBatch:
    return TimeSeriesBatch(
        dates=torch.zeros((1, len(values)), dtype=torch.long),
        values=torch.tensor(values)[None, :, :, None, None],
        valid_mask=torch.tensor([valid]),
    )


def _samples() -> SampleBatch:
    return SampleBatch(
        sample_ids=torch.tensor([1]),
        target_dates=torch.tensor([date(2021, 1, 1).toordinal()]),
        target_sensors=["s2"],
        target_orbits=[None],
        target_directions=[None],
        sensors={
            "s2": SensorTimeSeriesBatch(
                recent=_series([[6, 8], [8, 10], [float("nan"), 0]], [True, True, False]),
                yearly=[
                    _series([[1, 3]], [True]),
                    _series([[3, 5], [5, 7]], [True, True]),
                ],
            )
        },
    )


def test_change_means_mask_padding_and_weight_context_acquisitions() -> None:
    samples = _samples()
    torch.testing.assert_close(change_embeddings(samples), torch.tensor([[4.0, 4.0]]))
    samples.sensors["s2"].yearly[0].valid_mask[:] = False
    samples.sensors["s2"].yearly[1].valid_mask[:] = False
    with pytest.raises(AssertionError, match="valid recent and context"):
        change_embeddings(samples)


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
@pytest.mark.parametrize("chunk_size", [1, 7, 100])
def test_chunked_search_matches_full_search(metric: str, chunk_size: int) -> None:
    generator = torch.Generator().manual_seed(42)
    bank = torch.randn(23, 8, generator=generator)
    queries = torch.randn(4, 8, generator=generator)
    labels = torch.arange(23) % 3
    knn = ChangeKNN(
        bank, labels, num_classes=3, k=10, metric=metric, reference_chunk_size=chunk_size
    )
    if metric == "euclidean":
        distances = torch.cdist(queries, bank)
    else:
        distances = (
            1 - torch.nn.functional.normalize(queries) @ torch.nn.functional.normalize(bank).T
        )
    neighbors = distances.topk(10, largest=False).indices
    expected = torch.nn.functional.one_hot(labels[neighbors], num_classes=3).float().mean(1)
    torch.testing.assert_close(knn.predict_proba(queries), expected)


def test_cosine_and_euclidean_use_different_neighbors_and_zero_is_finite() -> None:
    bank = torch.tensor([[100.0, 0], [1.0, 1]])
    labels = torch.tensor([0, 1])
    query = torch.tensor([[1.0, 0]])
    for metric, expected in [("cosine", 0), ("euclidean", 1)]:
        knn = ChangeKNN(bank, labels, num_classes=2, k=1, metric=metric)
        assert knn.predict_proba(query).argmax(1).item() == expected
        assert torch.isfinite(knn.predict_proba(torch.zeros_like(query))).all()
    with pytest.raises(AssertionError, match="no larger than the bank"):
        ChangeKNN(bank, labels, num_classes=2, k=10)


@pytest.mark.parametrize("age, expected_class", [(0.0, 0), (180.0, 1)])
def test_runner_uses_unsampled_bank_and_writes_standard_predictions(
    tmp_path, monkeypatch, age: float, expected_class: int
) -> None:
    from dataclasses import replace

    from src.data.components.sample import DisforBatch
    from src.data.components.target import TargetBatch
    from src.models.baseline.change_knn import run

    batch = DisforBatch(
        samples=_samples(),
        targets=TargetBatch(
            disturbance_ids=torch.tensor([0]),
            time_since_last_event=torch.tensor([age]),
            last_event_starts=torch.tensor([0.0]),
            last_event_ends=torch.tensor([0.0]),
            revegetalisation_states=torch.tensor([0]),
            is_period=torch.tensor([False]),
        ),
    )

    other_batch = replace(batch, samples=replace(batch.samples, sample_ids=torch.tensor([2])))

    class DataModule:
        dataset_kind = "windowed"
        num_disturbance_classes = 2
        no_disturbance_class_id = 1
        disturbance_class_name_map = {0: "Wildfire", 1: "No Disturbance"}

        def prepare_data(self):
            pass

        def setup(self, stage):
            pass

        def train_dataloader(self):
            return [batch, other_batch]

        def val_dataloader(self):
            return [batch]

    def instantiate(config, **kwargs):
        assert kwargs == {"importance_sampling_alpha": 0.0}
        return DataModule()

    monkeypatch.setattr(run.hydra.utils, "instantiate", instantiate)
    operational_calls = []

    def evaluate(path, *, datamodule, split, config_path, search_config_path, output_dir):
        assert path.exists()
        assert split == "val"
        assert output_dir == tmp_path
        assert config_path.name == "operational.yaml"
        assert search_config_path.name == "optimize_binary_filter.yaml"
        operational_calls.append(path)
        return {"60d/classwise_macro/f1": 0.5, "365d/pooled_binary/f1": 0.75}

    monkeypatch.setattr(run, "fit_and_evaluate_operational", evaluate)
    with initialize_config_dir(version_base="1.3", config_dir=str(Path("configs").resolve())):
        cfg = compose(config_name="baseline/change_knn")
    assert cfg.data.sensors == ["s2"]
    assert cfg.change_knn.k == 5
    cfg.change_knn.metrics = ["cosine", "euclidean"]
    cfg.change_knn.k = 1
    cfg.change_knn.splits = ["val"]
    cfg.change_knn.output_dir = str(tmp_path)
    result = run.run_baseline(cfg)
    assert result["reference_entries"] == 2
    assert result["reference_positive_entries"] == 2 * (1 - expected_class)
    assert result["reference_negative_entries"] == 2 * expected_class
    for metric in ["cosine", "euclidean"]:
        frame = pl.read_parquet(tmp_path / f"val_{metric}_k1.parquet")
        assert frame["target_id"].to_list() == [expected_class]
        assert frame["proba_wildfire"].to_list() == [float(1 - expected_class)]
        assert frame["proba_no_disturbance"].to_list() == [float(expected_class)]
        assert result[f"val/{metric}/operational/365d/pooled_binary/f1"] == 0.75
    assert len(operational_calls) == 2
    assert (tmp_path / "metrics.json").exists()


def test_recent_targets_preserve_types_for_events_and_periods_younger_than_180_days() -> None:
    from src.data.components.labels import IGNORE_TARGET
    from src.data.components.target import TargetBatch

    ages = torch.tensor([0, 179, 180, 500, float("inf"), -1, 20, 20, -100.0])
    ids = torch.tensor([0, 1, 2, 3, 4, 5, 6, 0, IGNORE_TARGET])
    targets = TargetBatch(
        disturbance_ids=ids.clone(),
        time_since_last_event=ages,
        last_event_starts=torch.zeros(9),
        last_event_ends=torch.zeros(9),
        revegetalisation_states=torch.zeros(9, dtype=torch.long),
        is_period=torch.tensor([False] * 7 + [True, False]),
    )
    actual = recent_event_targets(targets, no_disturbance_class_id=6)
    assert actual.disturbance_ids.tolist() == [0, 1, 6, 6, 6, 6, 6, 0, IGNORE_TARGET]
    torch.testing.assert_close(targets.disturbance_ids, ids)
    assert actual.time_since_last_event is ages


def test_filters_fit_val_at_60_days_and_freeze_for_both_validation_horizons(
    tmp_path, monkeypatch
) -> None:
    import json

    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from src.models.baseline.change_knn import evaluation

    with initialize_config_dir(version_base="1.3", config_dir=str(Path("configs").resolve())):
        cfg = compose(config_name="baseline/change_knn")
    datamodule = instantiate(cfg.data, data_root=str(tmp_path), num_workers=0)
    datamodule.labels = pl.DataFrame(
        {
            "sample_id": [1, 2, 3, 10],
            "period_idx": [0] * 4,
            "label": [242] * 4,
            "start": [date(2021, 1, 1)] * 4,
            "end_evidence": [date(2021, 1, 1)] * 4,
            "is_event": [True] * 4,
        }
    )
    pl.DataFrame(
        {
            "sample_id": [1, 2, 3, 10],
            "fold_id": [0] * 4,
            "split": ["val", "val", "val", "train"],
        }
    ).write_parquet(tmp_path / "splits.parquet")
    pl.DataFrame(
        {
            "sample_id": [1, 1, 2, 2, 3, 3, 10, 10],
            "date": [date(2019, 1, 1), date(2022, 1, 1)] * 4,
            "sensor": ["s2"] * 8,
        }
    ).write_parquet(tmp_path / "zarr_frames.parquet")
    columns = [
        "proba_clear_cut",
        "proba_thinning",
        "proba_salvage",
        "proba_wildfire",
        "proba_wind",
        "proba_biotic",
        "proba_no_disturbance",
    ]

    def prediction(sample_id, day):
        return pl.DataFrame(
            {
                "sample_id": [sample_id],
                "date": [day],
                "sensor": ["s2"],
                "target_id": [6],
                **{
                    column: [
                        0.8
                        if column == "proba_wildfire"
                        else 0.2
                        if column == "proba_no_disturbance"
                        else 0.0
                    ]
                    for column in columns
                },
            }
        )

    val_path = tmp_path / "val.parquet"
    # One early alert, one late alert, and a third validation site without predictions.
    pl.concat(
        [
            prediction(1, date(2021, 1, 2)),
            prediction(2, date(2021, 4, 11)),
        ]
    ).write_parquet(val_path)
    search = OmegaConf.load("configs/optimize_binary_filter.yaml")
    search.alphas, search.accumulator_thresholds = [0.3, 0.9], [1.0, 2.0]
    search_path = tmp_path / "search.yaml"
    OmegaConf.save(search, search_path)
    original_fit = evaluation.fit_binary_filters
    calls = []

    def fit(predictions, **kwargs):
        assert predictions["sample_id"].to_list() == [1, 2]
        assert kwargs["evaluation_sample_ids"] == (1, 2, 3)
        assert kwargs["config"].t_after_days == 60
        calls.append(kwargs["config"])
        return original_fit(predictions, **kwargs)

    monkeypatch.setattr(evaluation, "fit_binary_filters", fit)
    metrics = evaluation.fit_and_evaluate_operational(
        val_path,
        split="val",
        output_dir=tmp_path,
        datamodule=datamodule,
        config_path=Path("configs/evaluation/operational.yaml"),
        search_config_path=search_path,
    )
    assert len(calls) == 1
    assert metrics["60d/classwise_binary/f1"] == pytest.approx(0.4)
    assert metrics["365d/counts/samples"] == 3
    assert metrics["365d/counts/included_events"] == 3
    assert metrics["365d/class/Wildfire/tp"] == 2
    assert metrics["365d/class/Wildfire/fn"] == 1
    assert metrics["365d/classwise_binary/f1"] == pytest.approx(0.8)
    assert metrics["365d/pooled_binary/f1"] == pytest.approx(0.8)
    assert metrics["365d/classwise_macro/f1"] == pytest.approx(0.8 / 6)
    reports = [json.loads((tmp_path / f"val_operational_{h}d.json").read_text()) for h in (60, 365)]
    assert [report["parameters"]["t_after_days"] for report in reports] == [60, 365]
    for report in reports:
        assert report["parameters"]["alpha"]["Wildfire"] == 0.3
        assert report["parameters"]["accumulator_threshold"]["Wildfire"] == 1.0
        assert report["parameters"]["negative_binary"]["alpha"] == 0.3
        assert report["parameters"]["start_offset_years"] == 1
        assert report["fitting_horizon_days"] == 60
    fitted = json.loads((tmp_path / "val_optimized_binary_filter.json").read_text())
    assert fitted["fitting_split"] == "val"
    assert fitted["in_sample"] is True
    assert fitted["sample_count"] == 3


def test_biotic_targets_cover_start_through_evidence_end_plus_180_days() -> None:
    from datetime import timedelta

    from src.data.components.labels import target_for_date
    from src.data.components.target import TargetBatch

    start, end = date(2020, 1, 1), date(2021, 1, 1)
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [231],
            "start": [start],
            "end_evidence": [end],
            "end_validity": [end],
            "is_event": [False],
        }
    )
    dates = [
        start - timedelta(days=1),
        start,
        start + timedelta(days=200),
        end,
        end + timedelta(days=179),
        end + timedelta(days=180),
    ]
    resolved = [
        target_for_date(
            labels,
            sample_id=1,
            target_date=day,
            disturbance_label_id_map={231: 5},
            revegetalisation_label_id_map={},
            no_disturbance_class_id=6,
        )
        for day in dates
    ]
    targets = TargetBatch(
        disturbance_ids=torch.tensor([row["disturbance_id"] for row in resolved]),
        time_since_last_event=torch.tensor([row["time_since_last_event"] for row in resolved]),
        last_event_starts=torch.tensor([row["last_event_start"] for row in resolved]),
        last_event_ends=torch.tensor([row["last_event_end"] for row in resolved]),
        revegetalisation_states=torch.zeros(len(dates), dtype=torch.long),
        is_period=torch.tensor([row["is_period"] for row in resolved]),
    )
    actual = recent_event_targets(targets, no_disturbance_class_id=6)
    assert actual.disturbance_ids.tolist() == [6, 5, 5, 5, 5, 6]


def test_argmax_accumulator_and_independent_binary_probability_rule(tmp_path) -> None:
    import json
    from datetime import timedelta

    from hydra.utils import instantiate

    from src.models.baseline.change_knn.evaluation import evaluate_argmax_operational

    with initialize_config_dir(version_base="1.3", config_dir=str(Path("configs").resolve())):
        cfg = compose(config_name="baseline/change_knn")
    datamodule = instantiate(cfg.data, data_root=str(tmp_path), num_workers=0)
    datamodule.labels = pl.DataFrame(
        {
            "sample_id": [1, 2, 3],
            "period_idx": [0] * 3,
            "label": [242] * 3,
            "start": [date(2021, 1, 1)] * 3,
            "end_evidence": [date(2021, 1, 1)] * 3,
            "is_event": [True] * 3,
        }
    )
    pl.DataFrame({"sample_id": [1, 2, 3], "fold_id": [0] * 3, "split": ["val"] * 3}).write_parquet(
        tmp_path / "splits.parquet"
    )
    pl.DataFrame(
        {
            "sample_id": [1, 1, 2, 2, 3, 3],
            "date": [date(2019, 1, 1), date(2022, 1, 1)] * 3,
            "sensor": ["s2"] * 6,
        }
    ).write_parquet(tmp_path / "zarr_frames.parquet")
    rows = []
    for sample_id, no_disturbance in [
        (1, [0.45, 0.45, 0.5, 0.45, 0.45]),
        (2, [0.4] * 3),
        (3, [0.5] * 3),
    ]:
        for index, probability in enumerate(no_disturbance):
            # Site 1: multiclass argmax is no disturbance while pooled binary is positive.
            wildfire = 0.4 if sample_id == 1 else 1 - probability
            rows.append(
                {
                    "sample_id": sample_id,
                    "date": date(2021, 1, 2) + timedelta(days=index),
                    "sensor": "s2",
                    "proba_no_disturbance": probability,
                    "proba_wildfire": wildfire,
                    "proba_clear_cut": 1 - probability - wildfire,
                    "proba_thinning": 0.0,
                    "proba_salvage": 0.0,
                    "proba_wind": 0.0,
                    "proba_biotic": 0.0,
                }
            )
    path = tmp_path / "val.parquet"
    pl.DataFrame(rows).write_parquet(path)
    metrics = evaluate_argmax_operational(
        path,
        datamodule=datamodule,
        split="val",
        config_path=Path("configs/evaluation/operational.yaml"),
        output_dir=tmp_path,
        accumulator_threshold=3,
    )
    for horizon in (60, 365):
        report = json.loads((tmp_path / f"val_argmax_acc3_operational_{horizon}d.json").read_text())
        assert report["parameters"]["prediction_mode"] == "hard"
        assert report["parameters"]["accumulator_threshold"] == 3
        assert report["parameters"]["alpha"] is None
        assert report["filter_fitted"] is False
        assert report["parameters"]["exclude_initial_disturbance_samples"] is False
        assert report["parameters"]["monitoring_start_sensor"] is None
        assert report["class_metrics"]["Wildfire"]["tp"] == 2
        assert {alert["sample_id"] for alert in report["alerts"]} == {2, 3}
        binary_alerts = report["negative_binary"]["alerts"]
        assert {alert["sample_id"] for alert in binary_alerts} == {1, 2}
        assert (
            next(alert["date"] for alert in binary_alerts if alert["sample_id"] == 1)
            == "2021-01-06"
        )
        assert metrics[f"{horizon}d/pooled_binary/f1"] == pytest.approx(0.8)


def test_saved_prediction_entrypoint_preserves_every_requested_threshold(
    tmp_path, monkeypatch
) -> None:
    from omegaconf import OmegaConf

    from src.models.baseline.change_knn import evaluation

    class DataModule:
        data_root = tmp_path
        labels = None

    monkeypatch.setattr(evaluation.hydra.utils, "instantiate", lambda _: DataModule())
    monkeypatch.setattr(evaluation, "load_official_labels", lambda _: pl.DataFrame())
    path = tmp_path / "predictions.parquet"
    path.touch()
    calls = []

    def evaluate(path, **kwargs):
        threshold = kwargs["accumulator_threshold"]
        calls.append(threshold)
        return {"60d/classwise_macro/f1": threshold / 100}

    monkeypatch.setattr(evaluation, "evaluate_argmax_operational", evaluate)
    cfg = OmegaConf.create(
        {
            "data": {},
            "prediction_path": str(path),
            "filter_output_dir": str(tmp_path),
            "argmax_accumulator": [1, 2, 3, 5, 10],
            "change_knn": {"operational_config": "configs/evaluation/operational.yaml"},
        }
    )
    evaluation.main.__wrapped__(cfg)
    import json

    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert calls == [1, 2, 3, 5, 10]
    assert saved == {f"acc{value}/60d/classwise_macro/f1": value / 100 for value in calls}


def test_multi_k_votes_match_direct_search() -> None:
    generator = torch.Generator().manual_seed(12)
    bank = torch.randn(31, 7, generator=generator)
    queries = torch.randn(4, 7, generator=generator)
    labels = torch.arange(31) % 3
    knn = ChangeKNN(bank, labels, num_classes=3, k=10, reference_chunk_size=8)
    predictions = knn.predict_proba_for_k(queries, [1, 3, 5, 10])
    neighbors = (
        torch.nn.functional.normalize(queries, dim=1) @ torch.nn.functional.normalize(bank, dim=1).T
    )
    for k, actual in predictions.items():
        selected = labels[neighbors.topk(k, dim=1).indices]
        expected = torch.nn.functional.one_hot(selected, 3).float().mean(dim=1)
        torch.testing.assert_close(actual, expected)


def test_raw_changes_use_temporal_mlp_indices_before_averaging() -> None:
    from src.models.baseline.change_knn.folds import _changes
    from src.models.components.image_processors import NDVIImageProcessor

    samples = _samples()
    sensor = samples.sensors["s2"]
    sensor.recent = _series([[float(i + 1) for i in range(12)]], [True])
    sensor.yearly = [_series([[float(i + 2) for i in range(12)]], [True])]
    processor = NDVIImageProcessor(output_dim=None)
    expected = (processor(sensor.recent.values) - processor(sensor.yearly[0].values))[:, 0, :, 0, 0]
    actual = _changes(samples, processor)
    assert actual.shape == (1, 15)
    assert not list(processor.parameters())
    torch.testing.assert_close(actual, expected)


def test_context_std_scaling_uses_all_valid_context_acquisitions() -> None:
    samples = _samples()
    actual = change_embeddings(samples, context_std_floor=1e-6)
    # Three context acquisitions, split across windows: [1, 3, 5] and [3, 5, 7].
    expected = torch.full((1, 2), 4 / (8 / 3) ** 0.5)
    torch.testing.assert_close(actual, expected)


def test_context_std_scaling_masks_padding_and_floors_zero_std() -> None:
    samples = _samples()
    sensor = samples.sensors["s2"]
    sensor.yearly = [_series([[1, 3], [3, 3], [float("nan"), float("nan")]], [True, True, False])]
    actual = change_embeddings(samples, context_std_floor=1e-6)
    torch.testing.assert_close(actual, torch.tensor([[5.0, 6e6]]))
    sensor.yearly = [_series([[1, 3]], [True])]
    actual = change_embeddings(samples, context_std_floor=1e-6)
    torch.testing.assert_close(actual, torch.tensor([[6e6, 6e6]]))
