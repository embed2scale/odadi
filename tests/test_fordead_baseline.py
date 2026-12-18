from __future__ import annotations

from datetime import date

import numpy as np
import pytest
import torch

from src.data.components.sample import FullTimeSeriesBatch, TimeSeriesBatch
from src.data.components.sensors import S2_BANDS
from src.models.baseline.adapter import BaselineTargetConfig
from src.models.baseline.fordead.adapter import (
    fordead_rows_for_batch,
    prediction_schema,
)
from src.models.baseline.fordead.fordead import (
    FordeadParameters,
    Sentinel2Series,
    compute_crswir,
    invalid_pixel_mask,
    run_fordead_timeline,
)


def test_compute_crswir_uses_b8a_b12_continuum_at_b11() -> None:
    values = np.zeros((2, 12), dtype=np.float64)
    values[:, 8] = [1000.0, 1200.0]
    values[:, 11] = [2000.0, 1800.0]
    continuum_weight = (1610.4 - 864.0) / (2185.7 - 864.0)
    continuum = values[:, 8] + (values[:, 11] - values[:, 8]) * continuum_weight
    values[:, 10] = continuum * np.array([1.0, 1.5])

    crswir = compute_crswir(values, band_names=S2_BANDS)

    assert crswir.tolist() == pytest.approx([1.0, 1.5])


def test_compute_crswir_is_scale_invariant() -> None:
    reflectance = np.zeros((1, 12), dtype=np.float64)
    reflectance[:, 8] = 0.3
    reflectance[:, 11] = 0.1
    reflectance[:, 10] = 0.2
    crswir_ref = compute_crswir(reflectance, band_names=S2_BANDS)
    crswir_scaled = compute_crswir(reflectance * 10000.0, band_names=S2_BANDS)

    assert crswir_ref.tolist() == pytest.approx(crswir_scaled.tolist())


def test_invalid_pixel_mask_matches_default_fordead_bounds() -> None:
    values = np.zeros((3, 12), dtype=np.float64)
    values[:, 1] = [0.01, 0.08, 0.01]
    values[:, 8] = 0.2
    values[:, 10] = [0.2, 0.2, 0.6]
    values[:, 11] = [0.2, 0.2, 0.2]
    crswir = compute_crswir(values, band_names=S2_BANDS)

    mask = invalid_pixel_mask(
        values,
        crswir,
        band_names=S2_BANDS,
        parameters=FordeadParameters(),
    )

    assert mask.tolist() == [False, True, True]


def test_fordead_timeline_flags_and_confirms_anomaly() -> None:
    series = _sentinel2_series([1.0] * 8 + [1.3, 1.3, 1.3, 1.0])
    parameters = FordeadParameters(
        harmonic_order=1,
        min_history_observations=4,
        threshold=0.16,
        nmax_anomaly=3,
    )

    result = run_fordead_timeline(series, parameters=parameters)

    assert result.model.monitoring_start == date(2022, 1, 1)
    assert result.change_flagged == date(2022, 1, 1)
    assert result.change_confirmed == date(2022, 3, 1)
    assert [item.anomaly_count for item in result.observations[-4:]] == [1, 2, 3, 2]
    assert [item.anomaly_confirmed for item in result.observations[-4:]] == [
        False,
        False,
        True,
        True,
    ]


def test_fordead_rows_for_batch_outputs_saved_prediction_schema() -> None:
    output = fordead_rows_for_batch(
        _full_timeseries_batch(),
        parameters=FordeadParameters(
            harmonic_order=1,
            min_history_observations=4,
            threshold=0.16,
            nmax_anomaly=3,
        ),
        target_config=BaselineTargetConfig(
            disturbance_label_id_map={10: 1},
            revegetalisation_label_id_map={},
            no_disturbance_class_id=0,
        ),
    )

    assert output.processed_samples == 1
    assert output.skipped_samples == 0
    assert output.flagged_alerts == 1
    assert output.confirmed_alerts == 1
    assert len(output.rows) == 12
    assert set(prediction_schema()) <= set(output.rows[0])
    assert output.rows[8]["target_id"] == 1
    assert output.rows[8]["proba_disturbance"] == pytest.approx(0.9375)
    assert output.rows[10]["proba_disturbance"] == pytest.approx(0.9375)
    assert output.rows[10]["fordead_anomaly_confirmed"] is True
    assert output.rows[10]["fordead_change_confirmed_date"] == date(2022, 3, 1)


def _sentinel2_series(crswir_values: list[float]) -> Sentinel2Series:
    values = np.zeros((len(crswir_values), 12), dtype=np.float64)
    values[:, 1] = 0.02
    values[:, 8] = 0.3
    values[:, 11] = 0.3
    values[:, 10] = np.array(crswir_values, dtype=np.float64) * 0.3
    return Sentinel2Series(dates=_dates(), values=values, band_names=S2_BANDS)


def _full_timeseries_batch() -> FullTimeSeriesBatch:
    values = torch.zeros((1, len(_dates()), 12, 1, 1), dtype=torch.float32)
    physical = torch.zeros((len(_dates()), 12), dtype=torch.float32)
    physical[:, 1] = 0.02
    physical[:, 8] = 0.3
    physical[:, 11] = 0.3
    physical[:, 10] = torch.tensor([1.0] * 8 + [1.3, 1.3, 1.3, 1.0]) * 0.3
    values[0, :, :, 0, 0] = physical
    return FullTimeSeriesBatch(
        sample_ids=torch.tensor([1]),
        sensors={
            "s2": TimeSeriesBatch(
                dates=torch.tensor([[item.toordinal() for item in _dates()]], dtype=torch.long),
                values=values,
                valid_mask=torch.ones((1, len(_dates())), dtype=torch.bool),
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
        date(2022, 3, 1),
        date(2022, 4, 1),
    ]
