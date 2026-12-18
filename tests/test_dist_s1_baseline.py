from datetime import date

import numpy as np
import polars as pl
import pytest
import torch
from torch import nn

from src.data.components.collate import collate_disfor
from src.data.components.sample import Sample, SensorTimeSeries, TimeSeries
from src.models.baseline.dist_s1.adapter import (
    DistS1AdapterParameters,
    DistS1SampleInput,
    dist_s1_inputs_from_batch,
    dist_s1_rows_for_batch,
    prediction_schema,
)
from src.models.baseline.dist_s1.engine import (
    FIRST_LOW_CONFIDENCE_STATUS,
    DistS1InferenceParameters,
    classify_dist_s1_metric,
    db_to_logit_gamma0,
    prepare_dist_s1_model_values,
    run_dist_s1_sample,
)


def _series(dates: list[date], values: list[float]) -> TimeSeries:
    tensor = torch.tensor(values, dtype=torch.float32).view(-1, 1, 1, 1).repeat(1, 2, 1, 1)
    return TimeSeries(dates=dates, values=tensor)


def _item(
    *,
    sample_id: int,
    target_date: date,
    yearly: list[TimeSeries],
    orbit: int = 12,
    recent_value: float | None = None,
) -> dict[str, object]:
    return {
        "sample": Sample(
            sample_id=sample_id,
            target_date=target_date,
            target_sensor="s1",
            target_orbit=orbit,
            target_direction="ASCENDING",
            sensors={
                "s1": SensorTimeSeries(
                    recent=_series(
                        [target_date],
                        [100.0 + sample_id if recent_value is None else recent_value],
                    ),
                    yearly=yearly,
                )
            },
        ),
        "target": {
            "disturbance_id": sample_id,
            "time_since_last_event": float(sample_id * 10),
            "last_event_start": -20.0,
            "last_event_end": -10.0,
            "revegetalisation_state": 0,
            "is_period": False,
        },
    }


def test_dist_s1_adapter_caps_windows_and_builds_chronological_baseline() -> None:
    target_date = date(2021, 6, 10)
    item = _item(
        sample_id=1,
        target_date=target_date,
        yearly=[
            _series(
                [date(2020, 4, day) for day in range(1, 6)],
                [11.0, 12.0, 13.0, 14.0, 15.0],
            ),
            _series(
                [date(2019, 4, day) for day in range(1, 5)],
                [21.0, 22.0, 23.0, 24.0],
            ),
            _series(
                [date(2018, 4, day) for day in range(1, 5)],
                [31.0, 32.0, 33.0, 34.0],
            ),
        ],
    )
    batch = collate_disfor([item])

    output = dist_s1_inputs_from_batch(batch)

    assert output.processed_samples == 1
    assert output.skipped_samples == 0
    sample = output.samples[0]
    assert sample.sample_id == 1
    assert sample.target_date == target_date
    assert sample.target_orbit == 12
    assert sample.target_direction == "ASCENDING"
    assert sample.target_id == 1
    assert sample.target_time == 10.0
    assert sample.baseline_dates == tuple(sorted(sample.baseline_dates))
    assert sample.baseline_db[:, 0, 0, 0].tolist() == [
        32.0,
        33.0,
        34.0,
        22.0,
        23.0,
        24.0,
        12.0,
        13.0,
        14.0,
        15.0,
    ]
    assert sample.post_db[:, 0, 0].tolist() == [101.0, 101.0]


def test_dist_s1_adapter_reports_samples_with_insufficient_history() -> None:
    empty_yearly = [_series([], []), _series([], []), _series([], [])]
    batch = collate_disfor(
        [
            _item(
                sample_id=7,
                target_date=date(2021, 6, 10),
                yearly=empty_yearly,
            )
        ]
    )

    output = dist_s1_inputs_from_batch(
        batch,
        parameters=DistS1AdapterParameters(min_pre_images=1),
    )

    assert output.samples == ()
    assert output.skipped_sample_ids == (7,)


def test_dist_s1_engine_converts_db_and_computes_metric_with_injected_estimator() -> None:
    sample = DistS1SampleInput(
        sample_id=3,
        target_date=date(2021, 6, 10),
        target_orbit=12,
        target_direction="ASCENDING",
        baseline_dates=(date(2020, 6, 1), date(2019, 6, 1)),
        baseline_db=torch.full((2, 2, 12, 12), -10.0),
        post_db=torch.full((2, 12, 12), -10.0),
        target_id=6,
        target_time=float("inf"),
    )
    model = nn.Identity()
    model.max_seq_len = 10  # type: ignore[attr-defined]
    model.input_size = 2  # type: ignore[attr-defined]
    captured: dict[str, object] = {}

    def estimator(
        model_arg: nn.Module,
        copol: list[np.ndarray],
        crosspol: list[np.ndarray],
        **kwargs: object,
    ) -> tuple[np.ndarray, np.ndarray]:
        captured.update(
            model=model_arg,
            copol=copol,
            crosspol=crosspol,
            kwargs=kwargs,
        )
        return np.zeros((2, 4, 4), dtype=np.float32), np.ones((2, 4, 4), dtype=np.float32)

    parameters = DistS1InferenceParameters(
        apply_despeckling=False,
        stride=1,
        low_confidence_threshold=2.0,
        high_confidence_threshold=3.0,
    )
    result = run_dist_s1_sample(
        sample,
        model=model,
        parameters=parameters,
        estimate_normal_parameters=estimator,
    )

    expected_logit = np.log(0.1 / 0.9)
    assert np.asarray(captured["copol"]).shape == (2, 4, 4)
    assert np.asarray(captured["copol"])[0, 0, 0] == pytest.approx(expected_logit)
    assert captured["model"] is model
    assert captured["kwargs"]["stride"] == 1  # type: ignore[index]
    assert result.metric == pytest.approx(np.full((4, 4), abs(expected_logit)))
    assert np.all(result.alert_status == FIRST_LOW_CONFIDENCE_STATUS)


def test_dist_s1_domain_conversion_and_status_nodata_behavior() -> None:
    converted = db_to_logit_gamma0(
        np.array([-10.0, -3.0102999566, 0.0, 1.0, np.nan], dtype=np.float32)
    )

    assert converted[0] == pytest.approx(np.log(0.1 / 0.9))
    assert converted[1] == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(converted[2:]).all()
    status = classify_dist_s1_metric(
        np.array([[0.0, 2.5, 4.5, np.nan]], dtype=np.float32),
        low_confidence_threshold=2.5,
        high_confidence_threshold=4.5,
    )
    assert status.tolist() == [[0, 1, 4, 255]]


def test_dist_s1_downsamples_in_linear_backscatter_before_logit() -> None:
    values_db = np.array(
        [[-10.0, -20.0, -10.0], [-20.0, -10.0, -20.0], [-10.0, -20.0, -10.0]],
        dtype=np.float32,
    )

    converted = prepare_dist_s1_model_values(
        values_db,
        spatial_downsample_factor=3,
    )

    expected_gamma0 = (5 * 0.1 + 4 * 0.01) / 9
    assert converted.shape == (1, 1)
    assert converted[0, 0] == pytest.approx(np.log(expected_gamma0 / (1 - expected_gamma0)))


def test_dist_s1_despeckles_each_model_resolution_acquisition_before_logit() -> None:
    values_db = np.full((2, 2, 6, 6), -10.0, dtype=np.float32)
    inputs: list[np.ndarray] = []
    keyword_arguments: list[dict[str, object]] = []

    def despeckler(image: np.ndarray, **kwargs: object) -> np.ndarray:
        inputs.append(image.copy())
        keyword_arguments.append(kwargs)
        return image * 0.5

    converted = prepare_dist_s1_model_values(
        values_db,
        spatial_downsample_factor=3,
        despeckle_gamma0=despeckler,
        despeckling_interpolation_method="bilinear",
    )

    assert len(inputs) == 4
    assert inputs[0] == pytest.approx(np.full((2, 2), 0.1))
    assert keyword_arguments == [{"interp_method": "bilinear", "preserve_exterior_mask": True}] * 4
    assert converted == pytest.approx(np.full((2, 2, 2, 2), np.log(0.05 / 0.95)))


def test_dist_s1_center_crop_is_aligned_with_full_patch_downsampling() -> None:
    rng = np.random.default_rng(0)
    full_patch_db = rng.uniform(-25.0, -5.0, size=(2, 252, 252)).astype(np.float32)

    full_model_values = prepare_dist_s1_model_values(
        full_patch_db,
        spatial_downsample_factor=3,
    )
    cropped_model_values = prepare_dist_s1_model_values(
        full_patch_db[:, 81:171, 81:171],
        spatial_downsample_factor=3,
    )

    np.testing.assert_allclose(cropped_model_values, full_model_values[:, 27:57, 27:57])


def test_dist_s1_batch_inference_builds_evaluation_row() -> None:
    yearly = [
        _series([date(2020, 6, 1)], [-10.0]),
        _series([date(2019, 6, 1)], [-10.0]),
        _series([date(2018, 6, 1)], [-10.0]),
    ]
    batch = collate_disfor(
        [
            _item(
                sample_id=1,
                target_date=date(2021, 6, 10),
                yearly=yearly,
                recent_value=-10.0,
            )
        ]
    )

    def estimator(
        model: nn.Module,
        copol: list[np.ndarray],
        crosspol: list[np.ndarray],
        **kwargs: object,
    ) -> tuple[np.ndarray, np.ndarray]:
        del model, copol, crosspol, kwargs
        return np.zeros((2, 1, 1), dtype=np.float32), np.ones((2, 1, 1), dtype=np.float32)

    output = dist_s1_rows_for_batch(
        batch,
        model=nn.Identity(),
        inference_parameters=DistS1InferenceParameters(
            spatial_downsample_factor=1,
            apply_despeckling=False,
            stride=1,
            low_confidence_threshold=2.0,
            high_confidence_threshold=3.0,
        ),
        no_disturbance_class_id=6,
        estimate_normal_parameters=estimator,
    )

    assert output.processed_samples == 1
    assert output.skipped_samples == 0
    assert output.low_confidence_alerts == 1
    assert output.high_confidence_alerts == 0
    assert output.nodata_samples == 0
    row = output.rows[0]
    assert row["dist_s1_detected"] is True
    assert row["dist_s1_alert_status"] == 1
    assert row["dist_s1_baseline_observations"] == 3
    assert row["dist_s1_target_orbit"] == 12
    assert row["proba_disturbance"] == pytest.approx(abs(np.log(0.1 / 0.9)) / 3.0)
    assert pl.DataFrame(output.rows, schema=prediction_schema()).height == 1
