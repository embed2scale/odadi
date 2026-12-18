from dataclasses import replace
from datetime import date

import polars as pl
import pytest
from scripts.operational_eval import (
    Alert,
    Event,
    NegativeBinaryEvaluationConfig,
    OperationalEvaluationConfig,
    _compute_evaluation_starts,
    _compute_metrics,
    _match_alerts_to_events,
    convert_binary_probabilities_to_hard_predictions,
    evaluate_efda_attribution,
    evaluate_operational_predictions,
)

from src.utils.saved_prediction_eval import LabelMappingConfig


def test_continuous_event_counts_for_f1_but_not_lag() -> None:
    """Continuous events remain matchable after onset without adding a lag."""
    continuous = Event(
        event_id="1:0",
        sample_id=1,
        true_class="Biotic",
        start=date(2020, 1, 1),
        end_evidence=date(2020, 4, 1),
        window_start=date(2019, 12, 20),
        is_continuous=True,
    )
    point = Event(
        event_id="2:0",
        sample_id=2,
        true_class="Clear Cut",
        start=date(2020, 1, 1),
        end_evidence=date(2020, 1, 1),
        window_start=date(2019, 12, 20),
    )
    alerts = (
        Alert(sample_id=1, date=date(2020, 5, 20), predicted_class=None),
        Alert(sample_id=2, date=date(2020, 1, 20), predicted_class=None),
    )
    matches = _match_alerts_to_events(alerts, events=(continuous, point), t_after_days=60)
    metrics = _compute_metrics(
        matches,
        alerts=alerts,
        events=(continuous, point),
        disturbance_classes=(),
        has_class_predictions=False,
        t_after_days=60,
    )

    assert metrics["binary_metrics"]["f1"] == 1.0
    assert matches.alerts[0].lag_days is None
    assert metrics["lag_metrics"]["mean_days"] == 19.0
    assert metrics["lag_metrics"]["event_count"] == 1


LABEL_MAPPING = LabelMappingConfig(
    disturbance_label_id_map={211: 0, 243: 1},
    revegetalisation_label_id_map={},
    no_disturbance_class_id=2,
    disturbance_class_name_map={
        0: "Clear Cut",
        1: "Wind",
        2: "No Disturbance",
    },
    ignored_label_codes=frozenset(),
    filtered_label_codes=frozenset(),
)


def _labels(*, sample_id: int = 1, label: int = 211) -> pl.DataFrame:
    """Build one synthetic disturbance event."""
    return pl.DataFrame(
        {
            "sample_id": [sample_id],
            "period_idx": [0],
            "label": [label],
            "start": [date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 1)],
        }
    )


def _timeline(*sample_ids: int) -> pl.DataFrame:
    """Build an official timeline that starts before the synthetic event."""
    return pl.DataFrame(
        {
            "sample_id": list(sample_ids),
            "date": [date(2020, 1, 1)] * len(sample_ids),
            "sensor": ["s2"] * len(sample_ids),
        }
    )


def test_evaluation_start_uses_first_s2_observation() -> None:
    """Earlier S1 dates cannot advance monitoring, including for an S1-only model."""
    timeline = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 2],
            "date": [date(2018, 1, 1), date(2020, 2, 29), date(2020, 3, 1), date(2017, 1, 1)],
            "sensor": ["s1", "s2", "s2", "s2"],
        }
    )

    assert _compute_evaluation_starts(timeline, sample_ids=(1,), offset_years=1) == {
        1: date(2021, 2, 28)
    }
    assert _compute_evaluation_starts(timeline, sample_ids=(1,), offset_years=1, sensor=None) == {
        1: date(2019, 1, 1)
    }
    with pytest.raises(ValueError, match="no S2 observations"):
        _compute_evaluation_starts(
            timeline.filter(pl.col("sensor") == "s1"), sample_ids=(1,), offset_years=1
        )


@pytest.mark.parametrize("batched", [False, True])
def test_detector_context_controls_monitoring_and_event_cohort(batched: bool) -> None:
    """S1 dates cannot advance S2 readiness; unavailable context is not a miss."""
    from scripts.tune_baseline import _evaluate_validation

    cutoff = date(2020, 1, 1)
    event_day = date(2020, 1, 3)
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 2, 2, 4, 5],
            "date": [event_day, date(2019, 12, 31), event_day, date(2019, 12, 31), event_day],
            "detected": [True, True, True, True, False],
            "evaluation_start": [cutoff] * 5,
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1, 2, 3, 4, 5],
            "period_idx": [0] * 5,
            "label": [211] * 5,
            "start": [date(2019, 6, 1), event_day, event_day, event_day, event_day],
            "end_evidence": [date(2019, 6, 1), event_day, event_day, event_day, event_day],
        }
    )
    timeline = pl.DataFrame(
        {
            "sample_id": [s for s in range(1, 6) for _ in range(3)],
            "date": [date(2016, 1, 1), date(2018, 1, 1), event_day] * 5,
            "sensor": ["s1", "s2", "s2"] * 5,
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="hard",
        class_columns=None,
        classless_column="detected",
        filter_enabled=batched,
        alpha=None,
        accumulator_threshold=1.0 if batched else None,
        direct_probability_threshold=None,
        rest_period_days=365,
        start_offset_years=2,
        monitoring_start_column="evaluation_start",
    )
    evaluator = _evaluate_validation if batched else evaluate_operational_predictions
    result = evaluator(
        predictions,
        labels=labels,
        timeline=timeline,
        label_mapping=LABEL_MAPPING,
        config=config,
        evaluation_sample_ids=(1, 2, 3, 4, 5),
    )
    assert result["cohort"] == {
        "included_samples": 2,
        "excluded_fitting_sample_ids": [1],
        "excluded_context_sample_ids": [3, 4],
    }
    assert result["binary_metrics"]["tp"] == 1
    assert result["binary_metrics"]["fn"] == 1
    assert result["binary_metrics"]["fp"] == 0
    assert [alert["date"] for alert in result["alerts"]] == [event_day.isoformat()]


def test_first_year_disturbance_excludes_entire_site() -> None:
    """Drop early-disturbed sites and later alerts, including filtered classes."""
    labels = pl.DataFrame(
        {
            "sample_id": [1, 1, 2, 3],
            "period_idx": [0, 1, 0, 0],
            "label": [211, 243, 211, 213],
            "start": [date(2020, 6, 1), date(2021, 1, 1), date(2021, 1, 1), date(2020, 6, 1)],
            "end_evidence": [
                date(2020, 6, 1),
                date(2021, 1, 1),
                date(2021, 1, 1),
                date(2020, 6, 1),
            ],
        }
    )
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 2, 3],
            "date": [date(2021, 1, 1)] * 3,
            "score": [1.0] * 3,
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="probability",
        class_columns=None,
        classless_column="score",
        filter_enabled=False,
        alpha=None,
        accumulator_threshold=None,
        direct_probability_threshold=0.5,
        rest_period_days=365,
        start_offset_years=1,
    )
    result = evaluate_operational_predictions(
        predictions,
        labels=labels,
        timeline=_timeline(1, 2, 3),
        label_mapping=replace(LABEL_MAPPING, filtered_label_codes=frozenset({213})),
        config=config,
        evaluation_sample_ids=(1, 2, 3),
    )
    assert result["cohort"] == {
        "included_samples": 1,
        "excluded_fitting_sample_ids": [1, 3],
        "excluded_context_sample_ids": [],
    }
    assert result["counts"]["included_events"] == 1
    assert result["binary_metrics"]["f1"] == 1.0
    assert [alert["sample_id"] for alert in result["alerts"]] == [2]


def test_same_date_sensor_observations_update_cusum_once_per_class() -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 1],
            "date": [date(2020, 1, 2), date(2020, 1, 2)],
            "sensor": ["s1", "s2"],
            "clear": [0.7, 0.7],
            "wind": [0.7, 0.7],
            "quiet": [0.1, 0.1],
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="probability",
        class_columns={
            "Clear Cut": "clear",
            "Wind": "wind",
            "No Disturbance": "quiet",
        },
        classless_column=None,
        filter_enabled=True,
        alpha=0.2,
        accumulator_threshold=0.9,
        direct_probability_threshold=None,
        rest_period_days=10,
        start_offset_years=0,
    )

    result = evaluate_operational_predictions(
        predictions,
        labels=_labels(),
        timeline=_timeline(1),
        label_mapping=LABEL_MAPPING,
        config=config,
        evaluation_sample_ids=(1,),
    )

    assert result["binary_metrics"] == {
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
        "tp": 1,
        "fp": 0,
        "fn": 0,
    }
    assert result["class_metrics"]["Clear Cut"]["tp"] == 1
    assert result["class_metrics"]["Wind"]["fp"] == 1
    assert result["macro_metrics"]["f1"] == pytest.approx(0.5)
    assert result["lag_metrics"] == {"event_count": 1, "mean_days": 1.0, "median_days": 1.0}
    assert result["alerts"] == [
        {
            "sample_id": 1,
            "date": "2020-01-02",
            "predicted_class": "Clear Cut",
            "matched_event_id": "1:0",
            "true_class": "Clear Cut",
            "lag_days": 1,
        },
        {
            "sample_id": 1,
            "date": "2020-01-02",
            "predicted_class": "Wind",
            "matched_event_id": "1:0",
            "true_class": "Clear Cut",
            "lag_days": 1,
        },
    ]


def test_direct_hard_mode_emits_one_alert_for_two_same_date_observations() -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 1],
            "date": [date(2020, 1, 2), date(2020, 1, 2)],
            "detected": [1, 1],
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="hard",
        class_columns=None,
        classless_column="detected",
        filter_enabled=False,
        alpha=None,
        accumulator_threshold=None,
        direct_probability_threshold=None,
        rest_period_days=0,
        start_offset_years=0,
    )

    result = evaluate_operational_predictions(
        predictions,
        labels=_labels(),
        timeline=_timeline(1),
        label_mapping=LABEL_MAPPING,
        config=config,
        evaluation_sample_ids=(1,),
    )

    assert len(result["alerts"]) == 1
    assert result["alerts"][0]["predicted_class"] is None
    assert result["class_metrics"] == {}
    assert result["macro_metrics"] == {}


def test_rest_period_suppresses_rows_through_its_end_date() -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 1, 1],
            "date": [
                date(2020, 1, 2),
                date(2020, 1, 4),
                date(2020, 1, 5),
            ],
            "detected": [1, 1, 1],
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="hard",
        class_columns=None,
        classless_column="detected",
        filter_enabled=False,
        alpha=None,
        accumulator_threshold=None,
        direct_probability_threshold=None,
        rest_period_days=2,
        start_offset_years=0,
    )

    result = evaluate_operational_predictions(
        predictions,
        labels=_labels(),
        timeline=_timeline(1),
        label_mapping=LABEL_MAPPING,
        config=config,
        evaluation_sample_ids=(1,),
    )

    assert [alert["date"] for alert in result["alerts"]] == [
        "2020-01-02",
        "2020-01-05",
    ]


def test_multiclass_logits_use_softmax_before_direct_thresholding() -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [1],
            "date": [date(2020, 1, 2)],
            "clear_logit": [2.0],
            "wind_logit": [-2.0],
            "quiet_logit": [0.0],
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="logit",
        class_columns={
            "Clear Cut": "clear_logit",
            "Wind": "wind_logit",
            "No Disturbance": "quiet_logit",
        },
        classless_column=None,
        filter_enabled=False,
        alpha=None,
        accumulator_threshold=None,
        direct_probability_threshold=0.8,
        rest_period_days=0,
        start_offset_years=0,
    )

    result = evaluate_operational_predictions(
        predictions,
        labels=_labels(),
        timeline=_timeline(1),
        label_mapping=LABEL_MAPPING,
        config=config,
        evaluation_sample_ids=(1,),
    )

    assert [alert["predicted_class"] for alert in result["alerts"]] == ["Clear Cut"]


def test_missing_prediction_sample_keeps_its_event_as_false_negative() -> None:
    predictions = pl.DataFrame(
        schema={
            "sample_id": pl.Int64,
            "date": pl.Date,
            "detected": pl.Int8,
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="hard",
        class_columns=None,
        classless_column="detected",
        filter_enabled=True,
        alpha=None,
        accumulator_threshold=2.0,
        direct_probability_threshold=None,
        rest_period_days=0,
        start_offset_years=0,
    )

    result = evaluate_operational_predictions(
        predictions,
        labels=_labels(sample_id=2),
        timeline=_timeline(2),
        label_mapping=LABEL_MAPPING,
        config=config,
        evaluation_sample_ids=(2,),
    )

    assert result["binary_metrics"]["fn"] == 1
    assert result["binary_metrics"]["f1"] == 0.0
    assert result["alerts"] == []


def test_convert_binary_probabilities_to_hard_predictions_uses_strict_argmax() -> None:
    predictions = pl.DataFrame(
        {
            "proba_disturbance": [0.8, 0.2, 0.5],
            "proba_no_disturbance": [0.2, 0.8, 0.5],
        }
    )

    converted = convert_binary_probabilities_to_hard_predictions(predictions)

    assert converted["hard_disturbance"].to_list() == [1, 0, 0]


def test_negative_binary_evaluation_pools_disturbance_probabilities() -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [1],
            "date": [date(2020, 1, 2)],
            "clear": [0.3],
            "wind": [0.3],
            "quiet": [0.4],
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="probability",
        class_columns={
            "Clear Cut": "clear",
            "Wind": "wind",
            "No Disturbance": "quiet",
        },
        classless_column=None,
        filter_enabled=True,
        alpha=0.2,
        accumulator_threshold=0.3,
        direct_probability_threshold=None,
        rest_period_days=0,
        start_offset_years=0,
        negative_binary=NegativeBinaryEvaluationConfig(
            alpha=0.2,
            accumulator_threshold=0.3,
            rest_period_days=0,
        ),
    )

    result = evaluate_operational_predictions(
        predictions,
        labels=_labels(),
        timeline=_timeline(1),
        label_mapping=LABEL_MAPPING,
        config=config,
        evaluation_sample_ids=(1,),
    )

    assert result["binary_metrics"]["f1"] == 0.0
    assert result["negative_binary"]["binary_metrics"]["f1"] == 1.0
    assert result["negative_binary"]["alerts"] == [
        {
            "sample_id": 1,
            "date": "2020-01-02",
            "predicted_class": None,
            "matched_event_id": "1:0",
            "true_class": "Clear Cut",
            "lag_days": 1,
        }
    ]


def test_censored_event_stops_only_its_sample_before_event_start() -> None:
    """Drop cutoff-day alerts and later events while keeping earlier matches."""
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 1, 2],
            "date": [
                date(2020, 1, 2),
                date(2020, 1, 30),
                date(2020, 1, 31),
                date(2020, 2, 1),
                date(2020, 2, 1),
            ],
            "detected": [1, 1, 1, 1, 1],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 2],
            "period_idx": [0, 1, 2, 0],
            "label": [211] * 4,
            "start": [date(2020, 1, 1), date(2020, 1, 31), date(2020, 2, 1), date(2020, 2, 1)],
            "end_evidence": [
                date(2020, 1, 1),
                date(2020, 2, 10),
                date(2020, 2, 1),
                date(2020, 2, 1),
            ],
        }
    )
    timeline = pl.DataFrame(
        {
            "sample_id": [1, 1, 2, 2],
            "sensor": ["s2"] * 4,
            "date": [date(2020, 1, 1), date(2020, 2, 2), date(2020, 1, 1), date(2020, 2, 2)],
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="hard",
        class_columns=None,
        classless_column="detected",
        filter_enabled=False,
        alpha=None,
        accumulator_threshold=None,
        direct_probability_threshold=None,
        rest_period_days=0,
        start_offset_years=0,
        t_before_days=0,
        t_after_days=1,
        require_full_post_event_window=True,
    )
    result = evaluate_operational_predictions(
        predictions,
        labels=labels,
        timeline=timeline,
        label_mapping=LABEL_MAPPING,
        config=config,
        evaluation_sample_ids=(1, 2),
    )
    assert result["counts"] == {"included_events": 2, "censored_events": 2}
    assert [(a["sample_id"], a["date"]) for a in result["alerts"]] == [
        (1, "2020-01-02"),
        (1, "2020-01-30"),
        (2, "2020-02-01"),
    ]
    assert result["binary_metrics"]["tp"] == 2
    assert result["binary_metrics"]["fp"] == 1
    assert result["binary_metrics"]["fn"] == 0


@pytest.mark.parametrize("ignored_start", [date(2019, 12, 31), date(2020, 1, 1)])
def test_ignored_event_stops_monitoring_and_excludes_later_events(ignored_start: date) -> None:
    predictions = pl.DataFrame(
        {"sample_id": [1, 2], "date": [date(2020, 1, 2)] * 2, "detected": [1, 1]}
    )
    labels = pl.concat(
        [
            _labels(),
            _labels(label=241).with_columns(
                pl.lit(1).alias("period_idx").cast(pl.Int64),
                pl.lit(ignored_start).alias("start"),
            ),
            _labels(sample_id=2),
        ]
    )
    config = OperationalEvaluationConfig(
        prediction_mode="hard",
        class_columns=None,
        classless_column="detected",
        filter_enabled=False,
        alpha=None,
        accumulator_threshold=None,
        direct_probability_threshold=None,
        rest_period_days=0,
        start_offset_years=0,
    )
    result = evaluate_operational_predictions(
        predictions,
        labels=labels,
        timeline=_timeline(1, 2),
        label_mapping=replace(LABEL_MAPPING, ignored_label_codes=frozenset({241})),
        config=config,
        evaluation_sample_ids=(1, 2),
    )
    assert result["counts"] == {"included_events": 1, "censored_events": 1}
    assert [alert["sample_id"] for alert in result["alerts"]] == [2]
    assert result["binary_metrics"]["tp"] == 1
    assert result["binary_metrics"]["fp"] == 0


@pytest.fixture
def repeated_detection_inputs() -> tuple[
    pl.DataFrame, LabelMappingConfig, OperationalEvaluationConfig
]:
    """Provide alerts inside and outside a two-day matching window."""
    mapping = replace(
        LABEL_MAPPING,
        disturbance_label_id_map={230: 0, 231: 0, 232: 0, 211: 0, 243: 1},
        disturbance_class_name_map={0: "Biotic", 1: "Wind", 2: "No Disturbance"},
    )
    predictions = pl.DataFrame(
        {
            "sample_id": [1] * 4,
            "date": [date(2020, 1, day) for day in (1, 2, 3, 5)],
            "biotic": [0.0, 1.0, 1.0, 1.0],
            "wind": [1.0, 1.0, 0.0, 0.0],
            "quiet": [0.0] * 4,
            "detected": [1.0] * 4,
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="probability",
        class_columns={"Biotic": "biotic", "Wind": "wind", "No Disturbance": "quiet"},
        classless_column=None,
        filter_enabled=False,
        alpha=None,
        accumulator_threshold=None,
        direct_probability_threshold=0.5,
        rest_period_days=0,
        start_offset_years=0,
        t_before_days=0,
        t_after_days=2,
    )
    return predictions, mapping, config


@pytest.mark.parametrize(("label", "expected_fp"), [(230, 1), (211, 3)])
def test_continuous_events_allow_repeated_classless_detections(
    repeated_detection_inputs: tuple[pl.DataFrame, LabelMappingConfig, OperationalEvaluationConfig],
    label: int,
    expected_fp: int,
) -> None:
    predictions, mapping, config = repeated_detection_inputs
    result = evaluate_operational_predictions(
        predictions,
        labels=_labels(label=label),
        timeline=_timeline(1),
        label_mapping=mapping,
        config=replace(config, class_columns=None, classless_column="detected"),
    )
    assert result["binary_metrics"]["tp"] == 1
    assert result["binary_metrics"]["fp"] == expected_fp
    assert result["binary_metrics"]["fn"] == 0
    expected_lag = None if label in {230, 231, 232} else 0.0
    assert result["lag_metrics"] == {
        "mean_days": expected_lag,
        "median_days": expected_lag,
        "event_count": int(expected_lag is not None),
    }


@pytest.mark.parametrize(
    ("label", "binary_fp", "biotic_fp", "macro_f1"),
    [(231, 1, 1, 1 / 3), (211, 3, 2, 1 / 4)],
)
def test_continuous_events_allow_repeated_multiclass_detections(
    repeated_detection_inputs: tuple[pl.DataFrame, LabelMappingConfig, OperationalEvaluationConfig],
    label: int,
    binary_fp: int,
    biotic_fp: int,
    macro_f1: float,
) -> None:
    predictions, mapping, config = repeated_detection_inputs
    result = evaluate_operational_predictions(
        predictions,
        labels=_labels(label=label),
        timeline=_timeline(1),
        label_mapping=mapping,
        config=config,
    )
    assert result["binary_metrics"]["tp"] == 1
    assert result["binary_metrics"]["fp"] == binary_fp
    assert result["binary_metrics"]["fn"] == 0
    expected_lag = None if label in {230, 231, 232} else 0.0
    assert result["lag_metrics"] == {
        "mean_days": expected_lag,
        "median_days": expected_lag,
        "event_count": int(expected_lag is not None),
    }
    assert result["class_metrics"]["Biotic"]["tp"] == 1
    assert result["class_metrics"]["Biotic"]["fn"] == 0
    assert result["class_metrics"]["Biotic"]["fp"] == biotic_fp
    assert result["class_metrics"]["Wind"]["fp"] == 2
    assert result["macro_metrics"]["f1"] == pytest.approx(macro_f1)


@pytest.mark.parametrize(("label", "expected_fp"), [(232, 1), (211, 3)])
def test_continuous_events_allow_repeated_negative_binary_detections(
    repeated_detection_inputs: tuple[pl.DataFrame, LabelMappingConfig, OperationalEvaluationConfig],
    label: int,
    expected_fp: int,
) -> None:
    predictions, mapping, config = repeated_detection_inputs
    result = evaluate_operational_predictions(
        predictions,
        labels=_labels(label=label),
        timeline=_timeline(1),
        label_mapping=mapping,
        config=replace(
            config,
            negative_binary=NegativeBinaryEvaluationConfig(
                alpha=0.0, accumulator_threshold=0.5, rest_period_days=0
            ),
        ),
    )
    negative_binary = result["negative_binary"]
    assert negative_binary["binary_metrics"]["tp"] == 1
    assert negative_binary["binary_metrics"]["fp"] == expected_fp
    assert negative_binary["binary_metrics"]["fn"] == 0
    expected_lag = None if label in {230, 231, 232} else 0.0
    assert negative_binary["lag_metrics"] == {
        "mean_days": expected_lag,
        "median_days": expected_lag,
        "event_count": int(expected_lag is not None),
    }
    assert negative_binary["binary_metrics"] == result["binary_metrics"]
    assert negative_binary["lag_metrics"] == result["lag_metrics"]


@pytest.mark.parametrize("exclusion", ["ignored_label_codes", "filtered_label_codes"])
def test_excluded_continuous_labels_do_not_create_events(exclusion: str) -> None:
    from scripts.operational_eval import _prepare_events

    label = 230

    mapping = replace(
        LABEL_MAPPING,
        disturbance_label_id_map={label: 0},
        **{exclusion: frozenset({label})},
    )
    assert (
        _prepare_events(
            _labels(label=label),
            timeline=_timeline(1),
            t_before_days=14,
            label_mapping=mapping,
            sample_ids=(1,),
        )
        == ()
    )


def test_class_matching_separates_overlapping_events_on_the_same_date() -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 1],
            "date": [date(2020, 1, 2), date(2020, 1, 3)],
            "biotic": [1, 1],
            "wind": [1, 0],
        }
    )
    labels = pl.concat(
        [
            _labels(label=231),
            _labels(label=243).with_columns(pl.lit(1, dtype=pl.Int64).alias("period_idx")),
        ]
    )
    config = OperationalEvaluationConfig(
        prediction_mode="hard",
        class_columns={"Biotic": "biotic", "Wind": "wind"},
        classless_column=None,
        filter_enabled=False,
        alpha=None,
        accumulator_threshold=None,
        direct_probability_threshold=None,
        rest_period_days=0,
        start_offset_years=0,
    )
    result = evaluate_operational_predictions(
        predictions,
        labels=labels,
        timeline=_timeline(1),
        label_mapping=replace(
            LABEL_MAPPING,
            disturbance_label_id_map={231: 0, 243: 1},
            disturbance_class_name_map={0: "Biotic", 1: "Wind", 2: "No Disturbance"},
        ),
        config=config,
    )
    # Binary groups still consume the first event, then the second event.
    assert [alert["matched_event_id"] for alert in result["alerts"]] == ["1:0", "1:0", "1:1"]
    assert result["binary_metrics"]["tp"] == 2
    assert result["lag_metrics"] == {"event_count": 1, "mean_days": 2.0, "median_days": 2.0}
    # Each class independently finds its event, and the continuous repeat is free.
    for class_name in ("Biotic", "Wind"):
        assert result["class_metrics"][class_name]["tp"] == 1
        assert result["class_metrics"][class_name]["fp"] == 0
        assert result["class_metrics"][class_name]["fn"] == 0
    assert result["macro_metrics"]["f1"] == 1.0


@pytest.mark.parametrize(
    ("previous_s2", "window_start"),
    [(date(2020, 1, 18), 18), (date(2020, 1, 2), 6), (None, 6)],
)
def test_early_window_uses_previous_s2_capped_at_fourteen_days(
    previous_s2: date | None, window_start: int
) -> None:
    """Match at the inclusive boundary in both class and pooled binary metrics."""
    timeline = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 1, 2],
            "date": [
                date(2019, 1, 1),
                date(2020, 1, 1),
                date(2020, 1, 19),
                date(2020, 1, 20),
                date(2020, 1, 19),
            ],
            "sensor": ["s2", "s1", "s1", "s2", "s2"],
        }
    )
    if previous_s2 is not None:
        timeline = pl.concat(
            [timeline, pl.DataFrame({"sample_id": [1], "date": [previous_s2], "sensor": ["s2"]})]
        )
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 1],
            "date": [date(2020, 1, window_start - 1), date(2020, 1, window_start)],
            "clear": [1.0, 1.0],
            "quiet": [0.0, 0.0],
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="probability",
        class_columns={"Clear Cut": "clear", "No Disturbance": "quiet"},
        classless_column=None,
        filter_enabled=False,
        alpha=None,
        accumulator_threshold=None,
        direct_probability_threshold=0.5,
        rest_period_days=0,
        start_offset_years=0,
        negative_binary=NegativeBinaryEvaluationConfig(
            alpha=0.0, accumulator_threshold=0.5, rest_period_days=0
        ),
    )
    result = evaluate_operational_predictions(
        predictions,
        labels=_labels().with_columns(
            pl.lit(date(2020, 1, 20)).alias("start"),
            pl.lit(date(2020, 1, 20)).alias("end_evidence"),
        ),
        timeline=timeline,
        label_mapping=LABEL_MAPPING,
        config=config,
        evaluation_sample_ids=(1,),
    )
    for stream in (result, result["negative_binary"]):
        assert [alert["matched_event_id"] for alert in stream["alerts"]] == [None, "1:0"]
        assert stream["binary_metrics"]["tp"] == 1
        assert stream["binary_metrics"]["fp"] == 1
        assert stream["lag_metrics"]["mean_days"] == window_start - 20
    assert result["class_metrics"]["Clear Cut"]["tp"] == 1


def test_negative_binary_evaluation_with_binary_filter() -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 1, 1],
            "date": [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 4)],
            "clear": [0.35, 0.4, 0.1],
            "wind": [0.0, 0.0, 0.0],
            "quiet": [0.65, 0.6, 0.9],
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="probability",
        class_columns={
            "Clear Cut": "clear",
            "Wind": "wind",
            "No Disturbance": "quiet",
        },
        classless_column=None,
        filter_enabled=False,
        alpha=None,
        accumulator_threshold=None,
        direct_probability_threshold=0.5,
        rest_period_days=0,
        start_offset_years=0,
        negative_binary=NegativeBinaryEvaluationConfig(
            alpha=0.35,
            accumulator_threshold=1.0,
            rest_period_days=0,
            filter_type="binary",
        ),
    )

    result = evaluate_operational_predictions(
        predictions,
        labels=_labels(),
        timeline=_timeline(1),
        label_mapping=LABEL_MAPPING,
        config=config,
        evaluation_sample_ids=(1,),
    )

    assert result["negative_binary"]["binary_metrics"]["tp"] == 1
    assert result["negative_binary"]["alerts"] == [
        {
            "sample_id": 1,
            "date": "2020-01-03",
            "predicted_class": None,
            "matched_event_id": "1:0",
            "true_class": "Clear Cut",
            "lag_days": 2,
        }
    ]


def test_efda_projection_matches_collapsed_classes_and_deduplicates() -> None:
    """Collapsing creates valid matches and counts same-day merged alerts once."""
    day = date(2020, 1, 1)
    events = tuple(
        Event(str(i), i, name, day, day, day)
        for i, name in enumerate(("Wildfire", "Clear Cut", "Biotic", "Salvage"))
    )
    alerts = tuple(
        Alert(i, day, name) for i, name in enumerate(("Wildfire", "Thinning", "Wind", "Biotic"))
    ) + (Alert(2, day, "Salvage"), Alert(5, day, "Clear Cut"), Alert(5, day, "Thinning"))
    result = evaluate_efda_attribution(alerts, events=events, t_after_days=60)
    counts = result["class_metrics"]
    assert set(counts) == {"fire", "harvest", "wind_barkbeetle"}
    assert counts["fire"]["tp"] == 1
    assert counts["harvest"]["tp"] == 1
    assert counts["harvest"]["fp"] == 1
    assert counts["wind_barkbeetle"]["tp"] == 2
    assert counts["wind_barkbeetle"]["fp"] == 0
    assert result["macro_metrics"]["f1"] == pytest.approx((1 + 2 / 3 + 1) / 3)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("sample_id", [1, 398])
def test_fixed_evaluation_can_retain_events_before_monitoring(strict: bool, sample_id: int) -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [sample_id],
            "date": [date(2021, 1, 2)],
            "sensor": ["s2"],
            "binary": [0],
        }
    )
    config = OperationalEvaluationConfig(
        prediction_mode="hard",
        class_columns=None,
        classless_column="binary",
        filter_enabled=True,
        alpha=None,
        accumulator_threshold=3,
        direct_probability_threshold=None,
        rest_period_days=365,
        start_offset_years=1,
        assert_no_events_during_fitting=strict,
        exclude_initial_disturbance_samples=False,
    )
    arguments = dict(
        labels=_labels(sample_id=sample_id),
        timeline=_timeline(sample_id),
        label_mapping=LABEL_MAPPING,
        config=config,
        evaluation_sample_ids=(sample_id,),
    )
    if strict:
        with pytest.raises(AssertionError, match="start offset overlaps"):
            evaluate_operational_predictions(predictions, **arguments)
    else:
        result = evaluate_operational_predictions(predictions, **arguments)
        assert result["binary_metrics"]["fn"] == 1
        assert result["binary_metrics"]["tp"] == 0
