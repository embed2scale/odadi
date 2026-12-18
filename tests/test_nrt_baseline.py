from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.data.components.sample import FullTimeSeriesBatch, TimeSeriesBatch
from src.data.components.sensors import S2_BANDS
from src.models.baseline.adapter import BaselineTargetConfig
from src.models.baseline.nrt import run as nrt_run
from src.models.baseline.nrt.adapter import (
    nrt_rows_for_batch,
    prediction_schema,
    signal_series_from_batch,
)
from src.models.baseline.nrt.engine import (
    NRT_ALGORITHMS,
    NrtCcdcParameters,
    NrtCusumParameters,
    NrtEwmaParameters,
    NrtIqrParameters,
    NrtMosumParameters,
    NrtParameters,
    NrtSignalSeries,
    run_nrt_timeline,
    validate_nrt_parameters,
)


def test_signal_series_from_batch_uses_center_pixel_and_valid_mask() -> None:
    batch = _full_timeseries_batch()

    series = signal_series_from_batch(batch, sample_index=0, sensor="s2", input_name="B08")

    assert series.dates == tuple(_dates()[:-1])
    assert series.values.tolist() == pytest.approx(_b08_values()[:-1])


def test_nrt_rows_for_batch_outputs_saved_prediction_schema() -> None:
    pytest.importorskip("nrt.monitor.ewma")

    output = nrt_rows_for_batch(
        _full_timeseries_batch(),
        parameters=NrtEwmaParameters(
            input_name="B08",
            history_years=2,
            min_history_observations=8,
            trend=False,
            harmonic_order=0,
            sensitivity=2.0,
            threshold_outlier=100.0,
            screen_outliers=None,
        ),
        target_config=BaselineTargetConfig(
            disturbance_label_id_map={10: 1},
            revegetalisation_label_id_map={},
            no_disturbance_class_id=0,
        ),
    )

    assert output.processed_samples == 1
    assert output.skipped_samples == 0
    assert output.confirmed_alerts == 1
    assert len(output.rows) == 10
    assert set(prediction_schema()) <= set(output.rows[0])
    detected_rows = [row for row in output.rows if row["nrt_detected"]]
    assert len(detected_rows) == 1
    assert detected_rows[0]["date"] == date(2022, 2, 1)
    assert detected_rows[0]["target_id"] == 1
    assert detected_rows[0]["proba_disturbance"] >= 0.5
    assert detected_rows[0]["nrt_detection_date"] == date(2022, 2, 1)


@pytest.mark.parametrize(
    "parameters",
    [
        NrtEwmaParameters(
            input_name="B08",
            history_years=2,
            min_history_observations=7,
            trend=False,
            harmonic_order=0,
            sensitivity=2.0,
            threshold_outlier=100.0,
            screen_outliers=None,
        ),
        NrtIqrParameters(
            input_name="B08",
            history_years=2,
            min_history_observations=7,
            trend=False,
            harmonic_order=0,
            boundary=1,
        ),
    ],
)
def test_nrt_filters_non_finite_history_and_monitoring_observations(
    parameters: NrtParameters,
) -> None:
    pytest.importorskip("nrt")
    dates = tuple(_dates()[:-1])
    values = np.asarray(_b08_values()[:-1], dtype=np.float64)
    values_with_nan = values.copy()
    values_with_nan[1] = float("nan")
    values_with_nan = np.insert(values_with_nan, 9, float("nan"))
    dates_with_nan = (*dates[:9], date(2022, 1, 15), *dates[9:])
    finite_indices = np.arange(len(values)) != 1

    expected = run_nrt_timeline(
        NrtSignalSeries(
            dates=tuple(item for item, keep in zip(dates, finite_indices, strict=True) if keep),
            values=values[finite_indices],
            input_name="B08",
        ),
        parameters=parameters,
    )
    result = run_nrt_timeline(
        NrtSignalSeries(dates=dates_with_nan, values=values_with_nan, input_name="B08"),
        parameters=parameters,
    )

    assert result.history_observations == 7
    assert result.observations == expected.observations
    assert date(2022, 1, 15) not in [obs.date for obs in result.observations]


def test_nrt_ccdc_rirls_filters_non_finite_auxiliary_signals_from_fit() -> None:
    pytest.importorskip("nrt")
    dates = tuple(_dates()[:-1])
    values = np.asarray(_b08_values()[:-1], dtype=np.float64)
    green = np.full(len(values), 0.2, dtype=np.float64)
    swir = np.full(len(values), 0.3, dtype=np.float64)
    green[2] = float("nan")

    parameters = NrtCcdcParameters(
        input_name="B08",
        history_years=2,
        min_history_observations=7,
        trend=True,
        harmonic_order=1,
        fit_method="CCDC-stable",
        screen_outliers="CCDC_RIRLS",
    )
    result = run_nrt_timeline(
        NrtSignalSeries(
            dates=dates,
            values=values,
            input_name="B08",
            green_values=green,
            swir_values=swir,
        ),
        parameters=parameters,
    )
    assert result.history_observations == 7


def test_nrt_ccdc_rirls_keeps_monitoring_observations_when_auxiliary_signals_are_non_finite() -> (
    None
):
    pytest.importorskip("nrt")
    dates = tuple(_dates()[:-1])
    values = np.asarray(_b08_values()[:-1], dtype=np.float64)
    green = np.full(len(values), 0.2, dtype=np.float64)
    swir = np.full(len(values), 0.3, dtype=np.float64)
    monitoring_index = len(dates) - 1
    green[monitoring_index] = float("nan")
    swir[monitoring_index] = float("nan")

    parameters = NrtCcdcParameters(
        input_name="B08",
        history_years=2,
        min_history_observations=8,
        trend=True,
        harmonic_order=1,
        fit_method="CCDC-stable",
        screen_outliers="CCDC_RIRLS",
    )
    result = run_nrt_timeline(
        NrtSignalSeries(
            dates=dates,
            values=values,
            input_name="B08",
            green_values=green,
            swir_values=swir,
        ),
        parameters=parameters,
    )

    assert result.history_observations == 8
    matching = [obs for obs in result.observations if obs.date == dates[monitoring_index]]
    assert len(matching) == 1
    assert matching[0].value == pytest.approx(values[monitoring_index])
    assert matching[0].process is not None


@pytest.mark.parametrize(
    ("parameters", "algorithm"),
    [
        (
            NrtCusumParameters(
                input_name="B08",
                history_years=2,
                min_history_observations=8,
                trend=False,
                harmonic_order=0,
                fit_method="OLS",
            ),
            "cusum",
        ),
        (
            NrtMosumParameters(
                input_name="B08",
                history_years=2,
                min_history_observations=8,
                trend=False,
                harmonic_order=0,
                fit_method="OLS",
            ),
            "mosum",
        ),
        (
            NrtCcdcParameters(
                input_name="B08",
                history_years=2,
                min_history_observations=8,
                trend=False,
                harmonic_order=0,
                fit_method="OLS",
                boundary=1,
                screen_outliers=None,
            ),
            "ccdc",
        ),
        (
            NrtIqrParameters(
                input_name="B08",
                history_years=2,
                min_history_observations=8,
                trend=False,
                harmonic_order=0,
                boundary=1,
            ),
            "iqr",
        ),
    ],
)
def test_nrt_rows_for_batch_supports_every_upstream_algorithm(
    parameters: NrtParameters,
    algorithm: str,
) -> None:
    pytest.importorskip("nrt")

    output = nrt_rows_for_batch(
        _full_timeseries_batch(),
        parameters=parameters,
        target_config=BaselineTargetConfig(
            disturbance_label_id_map={10: 1},
            revegetalisation_label_id_map={},
            no_disturbance_class_id=0,
        ),
    )

    assert output.processed_samples == 1
    assert output.skipped_samples == 0
    assert output.confirmed_alerts == 1
    assert {row["nrt_algorithm"] for row in output.rows} == {algorithm}


def test_nrt_s1_config_and_rows() -> None:
    pytest.importorskip("nrt")

    cfg = OmegaConf.load(Path(__file__).parents[1] / "configs" / "baseline" / "nrt.yaml")
    cfg.nrt.sensor = "s1"
    cfg.nrt.input = "VH"
    cfg.nrt.algorithms = ["ewma", "cusum", "mosum", "ccdc", "iqr"]
    configured_parameters = nrt_run._parameters_from_config(cfg)

    assert tuple(item.algorithm for item in configured_parameters) == NRT_ALGORITHMS
    assert {item.sensor for item in configured_parameters} == {"s1"}
    assert {item.input_name for item in configured_parameters} == {"VH"}
    configured_ccdc = next(item for item in configured_parameters if item.algorithm == "ccdc")
    assert isinstance(configured_ccdc, NrtCcdcParameters)
    assert configured_ccdc.screen_outliers is None

    series = signal_series_from_batch(
        _full_s1_timeseries_batch(),
        sample_index=0,
        sensor="s1",
        input_name="VV",
    )
    assert series.dates == tuple(_dates()[:-1])
    assert series.values.tolist() == pytest.approx(_vv_values()[:-1])
    assert series.green_values is None
    assert series.swir_values is None

    output = nrt_rows_for_batch(
        _full_s1_timeseries_batch(),
        parameters=NrtEwmaParameters(
            sensor="s1",
            input_name="VV",
            history_years=2,
            min_history_observations=8,
            trend=False,
            harmonic_order=0,
            threshold_outlier=100.0,
            screen_outliers=None,
        ),
        target_config=BaselineTargetConfig(
            disturbance_label_id_map={10: 1},
            revegetalisation_label_id_map={},
            no_disturbance_class_id=0,
        ),
    )

    assert output.processed_samples == 1
    assert output.skipped_samples == 0
    assert {row["sensor"] for row in output.rows} == {"s1"}
    assert {row["nrt_input"] for row in output.rows} == {"VV"}


def test_ccdc_s1_requires_ols_and_runs() -> None:
    pytest.importorskip("nrt")

    with pytest.raises(ValueError, match="requires Sentinel-2 B03 and B11"):
        validate_nrt_parameters(NrtCcdcParameters(sensor="s1", input_name="VV"))

    output = nrt_rows_for_batch(
        _full_s1_timeseries_batch(),
        parameters=NrtCcdcParameters(
            sensor="s1",
            input_name="VV",
            history_years=2,
            min_history_observations=8,
            trend=False,
            harmonic_order=0,
            fit_method="OLS",
            boundary=1,
            screen_outliers=None,
        ),
        target_config=BaselineTargetConfig(
            disturbance_label_id_map={10: 1},
            revegetalisation_label_id_map={},
            no_disturbance_class_id=0,
        ),
    )
    assert output.processed_samples == 1
    assert output.skipped_samples == 0
    assert {row["sensor"] for row in output.rows} == {"s1"}
    assert {row["nrt_algorithm"] for row in output.rows} == {"ccdc"}


def _full_timeseries_batch() -> FullTimeSeriesBatch:
    dates = _dates()
    values = torch.zeros((1, len(dates), 12, 3, 3), dtype=torch.float32)
    physical = torch.zeros((len(dates), 12), dtype=torch.float32)
    physical[:, S2_BANDS.index("B02")] = 0.05
    physical[:, S2_BANDS.index("B03")] = 0.2
    physical[:, S2_BANDS.index("B04")] = 0.2
    physical[:, S2_BANDS.index("B05")] = 0.25
    physical[:, S2_BANDS.index("B08")] = torch.tensor(_b08_values())
    physical[:, S2_BANDS.index("B8A")] = 0.6
    physical[:, S2_BANDS.index("B11")] = 0.3
    physical[:, S2_BANDS.index("B12")] = 0.1
    values[0, :, :, 1, 1] = physical
    return FullTimeSeriesBatch(
        sample_ids=torch.tensor([1]),
        sensors={
            "s2": TimeSeriesBatch(
                dates=torch.tensor([[item.toordinal() for item in dates]], dtype=torch.long),
                values=values,
                valid_mask=torch.tensor([[True] * (len(dates) - 1) + [False]], dtype=torch.bool),
            )
        },
        labels=[
            [
                {
                    "sample_id": 1,
                    "period_idx": 0,
                    "label": 10,
                    "start": date(2022, 2, 1),
                    "end_evidence": date(2022, 2, 5),
                    "end_validity": date(2022, 2, 5),
                    "is_event": True,
                }
            ]
        ],
    )


def _full_s1_timeseries_batch() -> FullTimeSeriesBatch:
    dates = _dates()
    values = torch.zeros((1, len(dates), 2, 3, 3), dtype=torch.float32)
    values[0, :, 0, 1, 1] = torch.tensor(_vv_values())
    values[0, :, 1, 1, 1] = -15.0
    return FullTimeSeriesBatch(
        sample_ids=torch.tensor([1]),
        sensors={
            "s1": TimeSeriesBatch(
                dates=torch.tensor([[item.toordinal() for item in dates]], dtype=torch.long),
                values=values,
                valid_mask=torch.tensor([[True] * (len(dates) - 1) + [False]], dtype=torch.bool),
            )
        },
        labels=[
            [
                {
                    "sample_id": 1,
                    "period_idx": 0,
                    "label": 10,
                    "start": date(2022, 2, 1),
                    "end_evidence": date(2022, 2, 5),
                    "end_validity": date(2022, 2, 5),
                    "is_event": True,
                }
            ]
        ],
    )


def _dates() -> list[date]:
    return [
        date(2020, 1, 1),
        date(2020, 4, 1),
        date(2020, 7, 1),
        date(2020, 10, 1),
        date(2021, 1, 1),
        date(2021, 4, 1),
        date(2021, 7, 1),
        date(2021, 10, 1),
        date(2022, 1, 1),
        date(2022, 2, 1),
        date(2029, 1, 1),
    ]


def _b08_values() -> list[float]:
    return [1.0, 1.02, 0.98, 1.01, 0.99, 1.0, 1.02, 0.98, 1.0, 1.3, 9.9]


def _vv_values() -> list[float]:
    return [-10.0, -9.9, -10.1, -9.95, -10.05, -10.0, -9.9, -10.1, -10.0, -14.0, 99.0]
