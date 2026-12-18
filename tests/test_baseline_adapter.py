"""Check batched baseline targets against the original scalar resolution."""

from datetime import date, timedelta
from importlib import import_module
from random import Random
from typing import Any

import numpy as np
import polars as pl
import pytest

from src.data.components.labels import LabelTarget, target_for_date
from src.models.baseline.adapter import (
    BaselineTargetConfig,
    labels_frame,
    targets_for_observations,
)
from src.models.baseline.fordead.fordead import FordeadModel, FordeadObservation, FordeadResult
from src.models.baseline.nrt.engine import NrtObservation, NrtResult
from src.models.baseline.radd.bayts import BaytsObservation, BaytsPdf, BaytsResult

CONFIG = BaselineTargetConfig(
    disturbance_label_id_map={211: 0, 231: 5},
    revegetalisation_label_id_map={121: 2},
    no_disturbance_class_id=6,
    ignored_label_codes=frozenset({241}),
    filtered_label_codes=frozenset({213}),
)


def _scalar_targets(
    labels: pl.DataFrame,
    *,
    config: BaselineTargetConfig,
    sample_id: int,
    target_dates: list[date],
) -> list[tuple[LabelTarget, int, str]]:
    result = []
    for day in target_dates:
        target = target_for_date(
            labels,
            sample_id=sample_id,
            target_date=day,
            disturbance_label_id_map=config.disturbance_label_id_map,
            revegetalisation_label_id_map=config.revegetalisation_label_id_map,
            no_disturbance_class_id=config.no_disturbance_class_id,
            ignored_label_codes=config.ignored_label_codes,
            filtered_label_codes=config.filtered_label_codes,
        )
        value = target["disturbance_id"]
        if value == config.no_disturbance_class_id:
            result.append((target, 0, "no_disturbance"))
        elif value < 0:
            result.append((target, value, "ignore"))
        else:
            result.append((target, 1, "disturbance"))
    return result


def _labels_and_dates(seed: int) -> tuple[pl.DataFrame, list[date]]:
    rng = Random(seed)
    origin = date(2019, 12, 1)
    rows = []
    dates = [date(2020, 2, 29), origin - timedelta(days=100), origin + timedelta(days=500)]
    for sample_id in (1, 2):
        for index in range(12):
            start = origin + timedelta(days=index * 30 + rng.randrange(5))
            end = start + timedelta(days=rng.randrange(15))
            rows.append(
                dict(
                    sample_id=sample_id,
                    period_idx=index,
                    label=rng.choice([211, 231, 241, 213, 121, 110]),
                    start=start,
                    end_evidence=end,
                    end_validity=end + timedelta(days=20),
                    is_event=bool(rng.randrange(2)),
                )
            )
            dates.extend(
                day + timedelta(days=offset) for day in (start, end) for offset in (-1, 0, 1)
            )
        # Overlapping non-disturbance periods exercise period_idx priority independently of time.
        for index in (20, 21):
            rows.append(
                dict(
                    sample_id=sample_id,
                    period_idx=index,
                    label=121 if index == 20 else 110,
                    start=origin,
                    end_evidence=origin + timedelta(days=400),
                    end_validity=origin + timedelta(days=500),
                    is_event=False,
                )
            )
    dates += dates[:5]
    rng.shuffle(rows)
    rng.shuffle(dates)
    return pl.DataFrame(rows), dates


@pytest.mark.parametrize("seed", range(12))
def test_batched_baseline_targets_exactly_match_scalar(seed: int) -> None:
    labels, dates = _labels_and_dates(seed)
    for sample_id in (1, 2, 3):
        assert targets_for_observations(
            labels, config=CONFIG, sample_id=sample_id, target_dates=dates
        ) == _scalar_targets(labels, config=CONFIG, sample_id=sample_id, target_dates=dates)
    assert targets_for_observations(labels, config=CONFIG, sample_id=1, target_dates=[]) == []
    empty = labels_frame([])
    assert targets_for_observations(
        empty, config=CONFIG, sample_id=1, target_dates=dates[:5]
    ) == _scalar_targets(empty, config=CONFIG, sample_id=1, target_dates=dates[:5])


def test_batched_targets_reject_overlaps_like_scalar() -> None:
    rows = [
        dict(
            sample_id=1,
            period_idx=i,
            label=211,
            start=date(2020, 1, 3 if i == 2 else 1),
            end_evidence=date(2020, 1, 5 + i),
            end_validity=date(2020, 2, 1),
            is_event=True,
        )
        for i in range(3)
    ]
    labels = pl.DataFrame(rows)
    kwargs = dict(config=CONFIG, sample_id=1, target_dates=[date(2020, 1, 2), date(2020, 1, 4)])
    with pytest.raises(ValueError) as expected:
        _scalar_targets(labels, **kwargs)
    with pytest.raises(ValueError) as actual:
        targets_for_observations(labels, **kwargs)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("name", ["radd", "nrt", "fordead"])
@pytest.mark.parametrize("empty", [False, True])
def test_adapter_prediction_rows_match_scalar_targets(
    name: str,
    empty: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels, dates = _labels_and_dates(0)
    dates = [] if empty else dates[:20]
    start = date(2020, 1, 1)
    kwargs: dict[str, Any] = dict(sample_id=1, labels=labels.to_dicts(), target_config=CONFIG)
    if name == "radd":
        kwargs.update(
            result=BaytsResult(
                observations=tuple(BaytsObservation(day, 0.2, pchange=0.4) for day in dates),
                pdfs={"VH": BaytsPdf(0.0, 1.0, -4.0, 1.0)},
                monitoring_start=start,
                flag=None,
                change_flagged=start,
                change_confirmed=None,
                oldflag=(),
                vchange=(),
                vflag=(),
            ),
            band="VH",
        )
    elif name == "nrt":
        kwargs.update(
            result=NrtResult(
                algorithm="ewma",
                observations=tuple(
                    NrtObservation(day, 1.0, None, 2.0, 0.4, 0, False, None) for day in dates
                ),
                monitoring_start=start,
                history_observations=10,
                detection_date=start,
            ),
            sensor="s2",
            input_name="B08",
        )
    else:
        kwargs.update(
            result=FordeadResult(
                observations=tuple(
                    FordeadObservation(day, 1.0, 0.8, 0.2, False, 0, False, False) for day in dates
                ),
                model=FordeadModel(np.zeros(1), start, 10),
                change_flagged=start,
                change_confirmed=None,
            ),
            threshold=0.2,
        )
    adapter = import_module(f"src.models.baseline.{name}.adapter")
    actual = adapter.prediction_rows_for_result(**kwargs)
    monkeypatch.setattr(adapter, "targets_for_observations", _scalar_targets)
    expected = adapter.prediction_rows_for_result(**kwargs)
    assert actual == expected


def test_batched_targets_preserve_past_event_ties_and_filter_priority() -> None:
    labels = pl.DataFrame(
        [
            dict(
                sample_id=1,
                period_idx=index,
                label=code,
                start=start,
                end_evidence=date(2020, 2, 29),
                end_validity=date(2020, 3, 31),
                is_event=True,
            )
            for index, code, start in [
                (0, 211, date(2020, 2, 1)),
                (1, 231, date(2020, 2, 15)),
                (2, 213, date(2020, 2, 20)),
            ]
        ]
    )
    # After tied evidence ends, the larger period index wins; filtered events are absent.
    dates = [date(2020, 3, 1), date(2020, 1, 31), date(2020, 3, 1)]
    config = BaselineTargetConfig(
        disturbance_label_id_map={211: 0, 231: 5, 213: 3},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=6,
        ignored_label_codes=frozenset({213}),
        filtered_label_codes=frozenset({213}),
    )
    actual = targets_for_observations(labels, config=config, sample_id=1, target_dates=dates)
    assert actual == _scalar_targets(labels, config=config, sample_id=1, target_dates=dates)
    assert actual[0][0]["disturbance_id"] == 5
    assert actual[0][0]["time_since_last_event"] == 1.0
