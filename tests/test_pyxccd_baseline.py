from datetime import date, timedelta
from typing import Any

import numpy as np
import pytest
import torch

from src.data.components.sample import FullTimeSeriesBatch, TimeSeriesBatch
from src.data.components.sensors import S2_BANDS
from src.models.baseline.pyxccd import adapter, engine, sccd_engine
from src.models.baseline.pyxccd.engine import (
    PyxccdParameters,
    Sentinel2Series,
    run_pyxccd_timeline,
)
from src.models.baseline.pyxccd.sccd_engine import SccdParameters, run_sccd_timeline


def _series(start: date, count: int, spacing: int = 10) -> Sentinel2Series:
    dates = tuple(start + timedelta(days=spacing * index) for index in range(count))
    values = np.repeat(np.arange(2001, 2001 + len(S2_BANDS))[None, :], count, axis=0)
    return Sentinel2Series(
        dates=dates,
        values=values.astype(np.float64),
        band_names=S2_BANDS,
    )


def _cold_records(series: Sentinel2Series) -> np.ndarray:
    records = np.zeros(
        2,
        dtype=[
            ("t_end", np.int32),
            ("t_break", np.int32),
            ("t_confirmed", np.int32),
            ("change_prob", np.int16),
        ],
    )
    records[0]["t_break"] = series.dates[2].toordinal()
    records[0]["t_confirmed"] = series.dates[-2].toordinal()
    records[0]["change_prob"] = 100
    records[1]["t_end"] = series.dates[-1].toordinal()
    return records


def test_cold_converts_counts_and_alerts_when_classification_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    series = _series(date(2020, 1, 1), 13)
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_cold_detect(*args: Any, **kwargs: Any) -> np.ndarray:
        calls.append((args, kwargs))
        return _cold_records(series)

    def classify_break(*_args: Any, **kwargs: Any) -> int:
        assert kwargs["t_c"] == -200.0
        return 1

    def load(name: str) -> Any:
        if name == "cold_detect_flex":
            return fake_cold_detect
        assert name == "utils.getcategory_cold"
        return classify_break

    monkeypatch.setattr(engine, "_pyxccd_function", load)
    result = run_pyxccd_timeline(series)

    args, kwargs = calls[0]
    np.testing.assert_array_equal(args[0], [item.toordinal() for item in series.dates])
    expected = series.values[:, [S2_BANDS.index(band) for band in engine.PYXCCD_BANDS]] - 1000
    np.testing.assert_array_equal(args[1], expected)
    np.testing.assert_array_equal(args[2], np.zeros(len(series.dates), dtype=np.int64))
    assert kwargs["conse"] == 6
    assert result.breaks[0].is_disturbance

    rows = adapter._cold_rows(7, result)
    assert [row["pyxccd_detection_confirmed"] for row in rows].count(True) == 1
    assert rows[-1]["pyxccd_t_break"] == series.dates[2]
    assert rows[-1]["pyxccd_t_confirmed"] == series.dates[-2]
    assert rows[-1]["pred_time"] == 100.0


@pytest.mark.parametrize("next_end_index", [5, 11, 12, None])
def test_cold_classification_waits_for_confirmation_and_next_segment(
    monkeypatch: pytest.MonkeyPatch, next_end_index: int | None
) -> None:
    series = _series(date(2020, 1, 1), 13)
    records = _cold_records(series)
    if next_end_index is None:
        records = records[:1]
    else:
        records[1]["t_end"] = series.dates[next_end_index].toordinal()

    def load(name: str) -> Any:
        if name == "cold_detect_flex":
            return lambda *_args, **_kwargs: records
        assert name == "utils.getcategory_cold"
        assert next_end_index is not None, "A missing next segment cannot be classified."
        return lambda *_args, **_kwargs: 1

    monkeypatch.setattr(engine, "_pyxccd_function", load)
    result = run_pyxccd_timeline(series)
    change = result.breaks[0]
    assert change.t_break == series.dates[2]
    assert change.t_confirmed == series.dates[11]
    rows = adapter._cold_rows(7, result)
    alerts = [row for row in rows if row["pyxccd_detection_confirmed"]]
    if next_end_index is None:
        assert change.t_classified is None
        assert change.category is None
        assert not alerts
    else:
        expected = max(series.dates[next_end_index], change.t_confirmed)
        assert change.t_classified == expected
        assert len(alerts) == 1
        assert alerts[0]["date"] == expected
        assert alerts[0]["pyxccd_t_confirmed"] == change.t_confirmed


def test_cold_flags_radiometrically_invalid_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    series = _series(date(2020, 1, 1), 13)
    series.values[3] = 1000.0  # counts become zero after the DN offset.
    captured: list[np.ndarray] = []

    def fake_cold_detect(*args: Any, **_kwargs: Any) -> np.ndarray:
        captured.append(args[2])
        return _cold_records(series)

    def classify_break(*_args: Any, **_kwargs: Any) -> int:
        return 1

    def load(name: str) -> Any:
        if name == "cold_detect_flex":
            return fake_cold_detect
        assert name == "utils.getcategory_cold"
        return classify_break

    monkeypatch.setattr(engine, "_pyxccd_function", load)
    run_pyxccd_timeline(series)

    expected = np.zeros(len(series.dates), dtype=np.int64)
    expected[3] = 1
    np.testing.assert_array_equal(captured[0], expected)


def test_sccd_updates_online_and_deduplicates_confirmations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    series = _series(date(2018, 1, 1), 30, spacing=31)
    updates: list[np.ndarray] = []
    identify_calls = 0

    def identify(pack: object, **_kwargs: Any) -> tuple[object, int]:
        nonlocal identify_calls
        identify_calls += 1
        t_break = series.dates[24].toordinal() if identify_calls in {2, 3} else 0
        return pack, t_break

    def detect(*_args: Any, **_kwargs: Any) -> object:
        return object()

    def update(
        pack: object, dates: np.ndarray, _counts: np.ndarray, qas: np.ndarray, **_kwargs: Any
    ) -> object:
        updates.append((dates.copy(), qas.copy()))
        return pack

    def load(name: str) -> Any:
        if name == "sccd_detect_flex":
            return detect
        if name == "sccd_update_flex":
            return update
        assert name == "sccd_identify"
        return identify

    monkeypatch.setattr(sccd_engine, "_pyxccd_function", load)
    result = run_sccd_timeline(series)

    assert result.initialization_cutoff == date(2020, 1, 1)
    assert len(updates) == sum(item >= result.initialization_cutoff for item in series.dates)
    assert all(len(dates) == 1 for dates, _ in updates)
    assert all(np.all(qas == 0) for _, qas in updates)
    assert len(result.detections) == 1
    assert result.detections[0].t_break == series.dates[24]

    rows = adapter._sccd_rows(7, result)
    alerts = [row for row in rows if row["sccd_detection_confirmed"]]
    assert len(alerts) == 1
    assert alerts[0]["sccd_t_break"] == series.dates[24]
    assert {row["evaluation_start"] for row in rows} == {date(2020, 1, 1)}


@pytest.mark.parametrize(
    ("processor", "parameters", "flag"),
    [
        (adapter.pyxccd_rows_for_batch, PyxccdParameters(), "pyxccd_detection_confirmed"),
        (adapter.sccd_rows_for_batch, SccdParameters(), "sccd_detection_confirmed"),
    ],
)
def test_insufficient_batch_emits_no_detection_rows(
    processor: Any,
    parameters: Any,
    flag: str,
) -> None:
    series = _series(date(2018, 1, 1), 11, spacing=60)
    batch = FullTimeSeriesBatch(
        sample_ids=torch.tensor([7]),
        sensors={
            "s2": TimeSeriesBatch(
                dates=torch.tensor([[item.toordinal() for item in series.dates]]),
                values=torch.tensor(series.values)[None, :, :, None, None],
                valid_mask=torch.ones((1, len(series.dates)), dtype=torch.bool),
            )
        },
        labels=[[]],
    )

    output = processor(batch, parameters=parameters)

    assert output.metrics["skipped_samples"] == 1
    assert len(output.rows) == (0 if isinstance(parameters, SccdParameters) else len(series.dates))
    assert not any(row[flag] for row in output.rows)


def test_sccd_handles_leap_day_initialization() -> None:
    assert sccd_engine._calendar_years_after(date(2020, 2, 29), 2) == date(2022, 2, 28)


def test_local_pyxccd_sccd_identify_accepts_scalar_flexible_model() -> None:
    pyxccd = pytest.importorskip(
        "pyxccd",
        exc_type=ImportError,
        reason="The local pyxccd extension requires the GSL runtime.",
    )
    from pyxccd.common import SccdOutput, nrtmodel_dt

    model = np.zeros(1, dtype=nrtmodel_dt)
    model[0]["obs"] = 100
    model[0]["obs"][2] = 500
    model[0]["obs_date_since1982"] = np.arange(100, 108)
    model[0]["norm_cm"] = 3000
    model[0]["anomaly_conse"] = 6
    pack = SccdOutput(
        position=1,
        rec_cg=np.array([]),
        min_rmse=np.array([]),
        nrt_mode=1,
        nrt_model=model[0],
        nrt_queue=np.array([]),
    )

    returned_pack, t_break = pyxccd.sccd_identify(pack, transform_mode=True)

    assert returned_pack.nrt_mode == 11
    assert t_break == 723842
