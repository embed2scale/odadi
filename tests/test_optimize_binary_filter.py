"""Parity checks for the batched operational binary-filter search."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from scripts.operational_eval import (
    EXCLUDED_SAMPLE_IDS,
    Event,
    NegativeBinaryEvaluationConfig,
    OperationalEvaluationConfig,
    PreparedPredictions,
    _compute_metrics,
    _generate_alerts,
    _match_alerts_to_events,
    evaluate_operational_predictions,
)
from scripts.optimize_binary_filter import (
    _candidate_record,
    _grid_alerts,
    _grid_candidates,
    fit_binary_filters,
)

from src.utils.saved_prediction_eval import LabelMappingConfig


@pytest.mark.parametrize("include_excluded", [False, True])
def test_fit_binary_filters_selects_independent_class_parameters(include_excluded: bool) -> None:
    """Classwise fitting can reject a false alert that binary fitting accepts."""
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 2, 3],
            "date": [date(2022, 1, 10)] * 3,
            "clear": [0.4, 0.05, 0.2],
            "wind": [0.05, 0.8, 0.4],
            "quiet": [0.55, 0.15, 0.4],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1, 2],
            "period_idx": [0, 0],
            "label": [211, 243],
            "start": [date(2022, 1, 1)] * 2,
            "end_evidence": [date(2022, 1, 2)] * 2,
        }
    )
    timeline = pl.DataFrame(
        {
            "sample_id": [1, 2, 3],
            "date": [date(2020, 12, 31)] * 3,
            "sensor": ["s2"] * 3,
        }
    )
    label_mapping = LabelMappingConfig(
        disturbance_label_id_map={211: 0, 243: 1},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=2,
        disturbance_class_name_map={0: "Clear Cut", 1: "Wind", 2: "No Disturbance"},
        ignored_label_codes=frozenset(),
        filtered_label_codes=frozenset(),
    )
    config = OperationalEvaluationConfig(
        prediction_mode="probability",
        class_columns={"Clear Cut": "clear", "Wind": "wind", "No Disturbance": "quiet"},
        classless_column=None,
        filter_enabled=True,
        filter_type="binary",
        alpha=0.1,
        accumulator_threshold=1.0,
        direct_probability_threshold=None,
        rest_period_days=365,
        start_offset_years=1,
        negative_binary=NegativeBinaryEvaluationConfig(0.1, 1.0, 365, "binary"),
    )
    if include_excluded:
        excluded_ids = sorted(EXCLUDED_SAMPLE_IDS)
        predictions = pl.concat(
            [
                predictions,
                pl.DataFrame(
                    {
                        "sample_id": excluded_ids,
                        "date": [date(2022, 1, 10)] * len(excluded_ids),
                        "clear": [0.99] * len(excluded_ids),
                        "wind": [0.0] * len(excluded_ids),
                        "quiet": [0.01] * len(excluded_ids),
                    }
                ),
            ]
        )
        labels = pl.concat(
            [
                labels,
                pl.DataFrame(
                    {
                        "sample_id": excluded_ids,
                        "period_idx": [0] * len(excluded_ids),
                        "label": [211] * len(excluded_ids),
                        "start": [date(2021, 5, 8)] * len(excluded_ids),
                        "end_evidence": [date(2021, 5, 8)] * len(excluded_ids),
                    }
                ),
            ]
        )
        timeline = pl.concat(
            [
                timeline,
                pl.DataFrame(
                    {
                        "sample_id": excluded_ids,
                        "date": [date(2020, 12, 31)] * len(excluded_ids),
                        "sensor": ["s2"] * len(excluded_ids),
                    }
                ),
            ]
        )
    fitted, final_config = fit_binary_filters(
        predictions,
        labels=labels,
        timeline=timeline,
        label_mapping=label_mapping,
        config=config,
        evaluation_sample_ids=tuple(predictions["sample_id"].to_list()),
        alphas=[0.1, 0.3, 0.5],
        thresholds=[1.0, 2.0],
    )

    assert final_config.alpha == {"Clear Cut": 0.3, "Wind": 0.5}
    assert final_config.accumulator_threshold == {"Clear Cut": 1.0, "Wind": 1.0}
    assert fitted["best_binary"]["alpha"] == 0.1
    assert fitted["best_binary"]["binary_metrics"]["f1"] == pytest.approx(0.8)
    assert fitted["final_class_evaluation"]["binary_metrics"]["f1"] == 1.0
    assert fitted["final_class_evaluation"]["macro_metrics"]["f1"] == 1.0
    assert fitted["final_class_evaluation"]["counts"]["included_events"] == 2
    inferred_cohort = evaluate_operational_predictions(
        predictions,
        labels=labels,
        timeline=timeline,
        label_mapping=label_mapping,
        config=final_config,
    )
    assert inferred_cohort == fitted["final_class_evaluation"]


@pytest.mark.parametrize("horizon_days", [2, 60])
@pytest.mark.parametrize("rest_days", [2, 65, 36500])
def test_batched_filter_matches_reference_candidates(horizon_days: int, rest_days: int) -> None:
    """Check the default grid against reference alerts and metrics."""
    day = date(2020, 1, 1)
    frame = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
            "date": [
                day,
                day,
                day + timedelta(days=1),
                day + timedelta(days=2),
                day + timedelta(days=4),
                day + timedelta(days=5),
                day,
                day + timedelta(days=1),
                day + timedelta(days=3),
                day + timedelta(days=4),
                day + timedelta(days=64),
                day + timedelta(days=65),
            ],
            "clear": [0.8, 0.1, 0.9, 0.9, 0.1, 0.9, 0.1, 0.8, 0.9, 0.8, 0.1, 0.1],
            "wind": [0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9, 0.1, 0.8, 0.8, 0.9, 0.9],
            "binary": [0.8, 0.8, 0.2, 0.8, 0.8, 0.2, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9],
        }
    )
    prepared_classes = PreparedPredictions(frame, ("clear", "wind"), ("Clear Cut", "Wind"), True)
    prepared_binary = PreparedPredictions(frame, ("binary",), (None,), True)
    events = (
        Event("clear-1", 1, "Clear Cut", day + timedelta(days=1), day + timedelta(days=1), day),
        Event(
            "wind-1",
            1,
            "Wind",
            day + timedelta(days=4),
            day + timedelta(days=4),
            day + timedelta(days=3),
        ),
        Event(
            "wind-2",
            2,
            "Wind",
            day + timedelta(days=3),
            day + timedelta(days=4),
            day + timedelta(days=2),
            True,
        ),
    )
    alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
    thresholds = [1.0, 2.0, 4.0, 6.0, 10.0]
    fast = _grid_candidates(
        prepared_classes,
        prepared_binary,
        events=events,
        alphas=alphas,
        thresholds=thresholds,
        rest_days=rest_days,
        t_after_days=horizon_days,
    )

    reference = []
    for alpha in alphas:
        for threshold in thresholds:
            config = OperationalEvaluationConfig(
                prediction_mode="probability",
                class_columns={"Clear Cut": "clear", "Wind": "wind"},
                classless_column=None,
                filter_enabled=True,
                alpha=alpha,
                accumulator_threshold=threshold,
                direct_probability_threshold=None,
                rest_period_days=rest_days,
                t_after_days=horizon_days,
                filter_type="binary",
            )
            class_alerts = _generate_alerts(prepared_classes, config=config)
            class_matches = _match_alerts_to_events(
                class_alerts, events=events, t_after_days=horizon_days
            )
            class_result = _compute_metrics(
                class_matches,
                alerts=class_alerts,
                events=events,
                disturbance_classes=("Clear Cut", "Wind"),
                has_class_predictions=True,
                t_after_days=horizon_days,
            )
            binary_alerts = _generate_alerts(prepared_binary, config=config)
            binary_matches = _match_alerts_to_events(
                binary_alerts, events=events, t_after_days=horizon_days
            )
            binary_result = _compute_metrics(
                binary_matches,
                alerts=binary_alerts,
                events=events,
                disturbance_classes=(),
                has_class_predictions=False,
                t_after_days=horizon_days,
            )
            reference.append(
                _candidate_record(
                    alpha=alpha,
                    threshold=threshold,
                    result={
                        **class_result,
                        "negative_binary": {
                            "binary_metrics": binary_result["binary_metrics"],
                            "lag_metrics": binary_result["lag_metrics"],
                        },
                    },
                )
            )
    assert fast == reference


def test_batched_filter_handles_empty_predictions() -> None:
    """Keep events in the denominator when no sample has predictions."""
    frame = pl.DataFrame(schema={"sample_id": pl.Int64, "date": pl.Date, "score": pl.Float64})
    prepared = PreparedPredictions(frame, ("score",), (None,), True)
    alerts = list(
        _grid_alerts(
            prepared,
            score_column="score",
            class_name=None,
            alphas=np.array([0.5]),
            thresholds=np.array([1.0]),
            rest_days=2,
        )
    )
    assert alerts == [()]
