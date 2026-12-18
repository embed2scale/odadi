from __future__ import annotations

from datetime import date
from math import cos, pi, sin

import numpy as np
import pytest
import torch

from src.data.components.sample import FullTimeSeriesBatch, TimeSeriesBatch
from src.models.baseline.adapter import BaselineTargetConfig
from src.models.baseline.radd.adapter import (
    prediction_rows_for_result,
    prediction_schema,
    radd_rows_for_batch,
    sensor_series_from_batch,
)
from src.models.baseline.radd.bayts import (
    BaytsObservation,
    BaytsPdf,
    RaddBandMode,
    RaddParameters,
    SensorSeries,
    bayts_dd,
    calc_pnf,
    calc_posterior,
    create_bayts,
    detect_bayts,
    normal_pdf_scalar,
)
from src.models.baseline.radd.features import (
    build_bfastpp_like_features,
    date_to_decimal_year,
    dates_to_bfastpp_trend,
)


def test_date_to_decimal_year_and_harmonic_features() -> None:
    assert date_to_decimal_year(date(2020, 1, 1)) == 2020.0
    assert date_to_decimal_year(date(2021, 1, 1)) == 2021.0

    trend = dates_to_bfastpp_trend((date(2020, 1, 1), date(2020, 4, 1)))
    features = build_bfastpp_like_features(trend, formula="response ~ harmon", order=1)

    assert features.shape == (2, 3)
    np.testing.assert_allclose(features[0], [1.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        features[1],
        [1.0, cos(2.0 * pi * 90.0 / 365.0), sin(2.0 * pi * 90.0 / 365.0)],
        atol=1e-12,
    )


def test_calc_pnf_matches_gaussian_formula_and_applies_bwf() -> None:
    pdf = BaytsPdf(forest_mean=0.0, forest_sd=1.0, nonforest_mean=-4.0, nonforest_sd=1.0)
    values = np.array([0.0, -4.0], dtype=np.float64)

    pnf = calc_pnf(values, pdf, bwf=(0.1, 0.9))

    expected_first = normal_pdf_scalar(0.0, -4.0, 1.0) / (
        normal_pdf_scalar(0.0, 0.0, 1.0) + normal_pdf_scalar(0.0, -4.0, 1.0)
    )
    assert pnf.tolist() == [pytest.approx(max(expected_first, 0.1)), pytest.approx(0.9)]


def test_calc_posterior_matches_bayts_formula() -> None:
    assert calc_posterior(0.2, 0.8) == pytest.approx(0.5)
    assert calc_posterior(0.5, 0.8) == pytest.approx(0.8)

    observation_date = date(2022, 1, 1)
    pdf_vv = BaytsPdf(forest_mean=0.0, forest_sd=1.0, nonforest_mean=-4.0, nonforest_sd=1.0)
    pdf_vh = BaytsPdf(forest_mean=0.0, forest_sd=1.0, nonforest_mean=-4.0, nonforest_sd=1.0)
    table = create_bayts(
        (
            SensorSeries("VV", (observation_date,), np.array([-4.0], dtype=np.float64)),
            SensorSeries("VH", (observation_date,), np.array([-4.0], dtype=np.float64)),
        ),
        {"VV": pdf_vv, "VH": pdf_vh},
        bwf=(0.1, 0.9),
    )

    assert len(table) == 1
    assert table[0].pnf == pytest.approx(calc_posterior(0.9, 0.9))
    assert table[0].values == {"VV": -4.0, "VH": -4.0}


def test_detect_bayts_confirms_and_stops_at_first_change() -> None:
    observations = (
        BaytsObservation(date=date(2021, 1, 1), pnf=0.2),
        BaytsObservation(date=date(2022, 1, 1), pnf=0.9),
        BaytsObservation(date=date(2022, 1, 12), pnf=0.9),
        BaytsObservation(date=date(2022, 1, 24), pnf=0.9),
        BaytsObservation(date=date(2022, 1, 25), pnf=0.2),
    )

    detected = detect_bayts(observations, pnf_min=0.75, start=date(2022, 1, 1))

    assert [item.flag for item in detected] == ["0", "Flag", "LowConfidence", "Change", "0"]
    assert detected[1].pchange == pytest.approx(calc_posterior(0.2, 0.9))
    assert detected[2].pchange == pytest.approx(calc_posterior(detected[1].pchange, 0.9))
    assert detected[3].pchange == pytest.approx(calc_posterior(detected[2].pchange, 0.9))


def test_detect_bayts_rejects_flagged_sequence_below_half() -> None:
    observations = (
        BaytsObservation(date=date(2021, 1, 1), pnf=0.2),
        BaytsObservation(date=date(2022, 1, 1), pnf=0.8),
        BaytsObservation(date=date(2022, 1, 12), pnf=0.2),
    )

    detected = detect_bayts(observations, pnf_min=0.75, start=date(2022, 1, 1))

    assert [item.flag for item in detected] == ["0", "oldFlag", "0"]
    assert all(item.pchange is None for item in detected[1:])


def test_bayts_dd_uses_first_two_years_as_history() -> None:
    series = SensorSeries(
        name="VH",
        dates=(
            date(2020, 1, 1),
            date(2020, 7, 1),
            date(2021, 1, 1),
            date(2021, 7, 1),
            date(2022, 1, 1),
            date(2022, 1, 13),
        ),
        values=np.array([-10.0, -9.0, -11.0, -10.0, -16.0, -16.0], dtype=np.float64),
    )
    parameters = RaddParameters(min_history_observations=4, pnf_min=0.75)

    result = bayts_dd((series,), parameters=parameters)

    assert result.monitoring_start == date(2022, 1, 1)
    assert result.pdfs["VH"].forest_mean == pytest.approx(-10.0)
    assert result.pdfs["VH"].nonforest_mean < result.pdfs["VH"].forest_mean


def test_prediction_rows_include_radd_schema() -> None:
    result = detect_bayts(
        (
            BaytsObservation(date=date(2021, 1, 1), pnf=0.2),
            BaytsObservation(date=date(2022, 1, 1), pnf=0.9),
            BaytsObservation(date=date(2022, 1, 12), pnf=0.9),
            BaytsObservation(date=date(2022, 1, 24), pnf=0.9),
        ),
        pnf_min=0.75,
        start=date(2022, 1, 1),
    )
    rows = prediction_rows_for_result(
        sample_id=1,
        result=bayts_result_for_rows(result),
        labels=[
            {
                "sample_id": 1,
                "period_idx": 0,
                "label": 10,
                "start": date(2022, 1, 1),
                "end_evidence": date(2022, 1, 5),
                "end_validity": date(2022, 1, 5),
                "is_event": True,
            }
        ],
        target_config=BaselineTargetConfig(
            disturbance_label_id_map={10: 1},
            revegetalisation_label_id_map={},
            no_disturbance_class_id=0,
        ),
        band="VH",
    )

    assert set(prediction_schema()) <= set(rows[0])
    assert rows[0]["target_id"] == 0
    assert rows[1]["target_id"] == 1
    assert rows[1]["proba_disturbance"] == pytest.approx(calc_posterior(0.2, 0.9))
    assert rows[1]["radd_change_flagged_date"] == date(2022, 1, 12)
    assert rows[1]["radd_change_confirmed_date"] == date(2022, 1, 24)

    batch = _full_timeseries_batch()
    parameters = RaddParameters(
        band_mode=RaddBandMode.VH,
        min_history_observations=4,
        pnf_min=0.75,
    )
    (series,) = sensor_series_from_batch(batch, sample_index=0, parameters=parameters)
    assert series.name == "VH"
    assert series.dates == (
        date(2020, 1, 1),
        date(2020, 7, 1),
        date(2021, 1, 1),
        date(2021, 7, 1),
        date(2022, 1, 1),
        date(2022, 1, 13),
    )
    assert series.values.tolist() == [-10.0, -9.0, -11.0, -10.0, -16.0, -16.0]

    output = radd_rows_for_batch(
        batch,
        parameters=parameters,
        target_config=BaselineTargetConfig(
            disturbance_label_id_map={10: 1},
            revegetalisation_label_id_map={},
            no_disturbance_class_id=0,
        ),
    )

    assert output.processed_samples == 1
    assert output.skipped_samples == 0
    assert len(output.rows) == 6
    assert output.rows[-1]["radd_band"] == "VH"
    assert "proba_no_disturbance" in output.rows[-1]


def bayts_result_for_rows(observations: tuple[BaytsObservation, ...]):
    from src.models.baseline.radd.bayts import BaytsResult

    low_confidence = [item for item in observations if item.flag == "LowConfidence"]
    changes = [item for item in observations if item.flag == "Change"]
    return BaytsResult(
        observations=observations,
        pdfs={"VH": BaytsPdf(0.0, 1.0, -4.0, 1.0)},
        monitoring_start=date(2022, 1, 1),
        flag=None,
        change_flagged=low_confidence[0].date
        if low_confidence
        else changes[0].date
        if changes
        else None,
        change_confirmed=changes[-1].date if changes else None,
        oldflag=(),
        vchange=tuple(item.pchange for item in changes if item.pchange is not None),
        vflag=(),
    )


def _full_timeseries_batch() -> FullTimeSeriesBatch:
    dates = [
        date(2020, 1, 1),
        date(2020, 7, 1),
        date(2021, 1, 1),
        date(2021, 7, 1),
        date(2022, 1, 1),
        date(2022, 1, 13),
        date(2029, 1, 1),
    ]
    vh = torch.tensor([-10.0, -9.0, -11.0, -10.0, -16.0, -16.0, 99.0])
    vv = torch.zeros_like(vh)
    values = torch.zeros((1, len(dates), 2, 1, 1), dtype=torch.float32)
    values[0, :, 0, 0, 0] = vv
    values[0, :, 1, 0, 0] = vh
    return FullTimeSeriesBatch(
        sample_ids=torch.tensor([1]),
        sensors={
            "s1": TimeSeriesBatch(
                dates=torch.tensor([[item.toordinal() for item in dates]], dtype=torch.long),
                values=values,
                valid_mask=torch.tensor(
                    [[True, True, True, True, True, True, False]],
                    dtype=torch.bool,
                ),
            )
        },
        labels=[
            [
                {
                    "sample_id": 1,
                    "period_idx": 0,
                    "label": 10,
                    "start": date(2022, 1, 1),
                    "end_evidence": date(2022, 1, 5),
                    "end_validity": date(2022, 1, 5),
                    "is_event": True,
                }
            ]
        ],
    )
