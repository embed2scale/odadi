import json
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from src.data.disfor_datamodule import DISFORDataModule
from src.models.baseline.evaluation import (
    EVALUATION_FILENAME,
    evaluate_baseline_predictions,
)
from src.utils.saved_prediction_eval import (
    LabelMappingConfig,
    _macro_f1,
    load_split_sample_ids,
)
from src.utils.saved_prediction_eval import (
    evaluate_prediction_frame as _evaluate_prediction_frame,
)

BINARY_MAPPING = LabelMappingConfig(
    disturbance_label_id_map={211: 1},
    revegetalisation_label_id_map={},
    no_disturbance_class_id=0,
    disturbance_class_name_map={0: "no_disturbance", 1: "disturbance"},
    ignored_label_codes=frozenset(),
    filtered_label_codes=frozenset(),
)


def evaluate_prediction_frame(
    predictions: pl.DataFrame,
    *,
    labels: pl.DataFrame,
    s2_frames: pl.DataFrame | None = None,
    **kwargs: object,
):
    """Evaluate synthetic rows with a one-day annotation uncertainty boundary."""
    if s2_frames is None:
        s2_frames = (
            labels.filter(pl.col("is_event"))
            .select(
                pl.col("sample_id").cast(pl.Int64),
                (pl.col("start") - timedelta(days=1)).alias("date"),
            )
            .unique()
        )
    return _evaluate_prediction_frame(
        predictions,
        labels=labels,
        s2_frames=s2_frames,
        **kwargs,
    )


def _binary_labels(*event_dates: date, sample_id: int = 1, label: int = 211) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "sample_id": [sample_id] * len(event_dates),
            "period_idx": list(range(len(event_dates))),
            "label": [label] * len(event_dates),
            "start": list(event_dates),
            "end_evidence": list(event_dates),
            "end_validity": list(event_dates),
            "is_event": [True] * len(event_dates),
        }
    )


def _binary_result(
    predictions: dict[str, list[object]] | pl.DataFrame,
    *event_dates: date,
    labels: pl.DataFrame | None = None,
    label_mapping: LabelMappingConfig = BINARY_MAPPING,
    horizons_days: tuple[int, ...] = (14,),
    **evaluation_kwargs: object,
):
    if labels is None:
        labels = _binary_labels(*event_dates)
    pred_df = predictions if isinstance(predictions, pl.DataFrame) else pl.DataFrame(predictions)
    return evaluate_prediction_frame(
        pred_df,
        labels=labels,
        label_mapping=label_mapping,
        horizons_days=horizons_days,
        **evaluation_kwargs,
    )


def test_macro_f1_weights_agent_classes_equally() -> None:
    targets = [0, 0, 0, 1]
    predictions = [0, 0, 1, 1]
    assert _macro_f1(targets=targets, predictions=predictions) == pytest.approx(11.0 / 15.0)


def test_saved_prediction_eval_scores_multiclass_probabilities() -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 1, 2, 3],
            "date": [
                date(2020, 1, 1),
                date(2020, 1, 11),
                date(2020, 1, 21),
                date(2021, 2, 4),
                date(2020, 1, 1),
                date(2020, 1, 1),
            ],
            "sensor": ["s2"] * 6,
            "target_id": [0, 0, 0, 0, 2, 1],
            "target": [
                "Clear Cut",
                "Clear Cut",
                "Clear Cut",
                "Clear Cut",
                "No Disturbance",
                "Thinning",
            ],
            "target_time": [0.0, 10.0, 20.0, 400.0, float("inf"), 0.0],
            "pred_time": [100.0, 3.0, 5.0, 2.0, 1.0, 1.0],
            "proba_clear_cut": [0.1, 0.8, 0.9, 0.7, 0.1, 0.1],
            "proba_thinning": [0.1, 0.1, 0.05, 0.1, 0.2, 0.2],
            "proba_no_disturbance": [0.8, 0.1, 0.05, 0.2, 0.7, 0.7],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1, 3],
            "period_idx": [0, 0],
            "label": [211, 212],
            "start": [date(2020, 1, 1), date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 5), date(2020, 1, 1)],
            "end_validity": [date(2020, 1, 5), date(2020, 1, 1)],
            "is_event": [True, True],
        }
    )
    label_mapping = LabelMappingConfig(
        disturbance_label_id_map={211: 0, 212: 1},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=2,
        disturbance_class_name_map={0: "Clear Cut", 1: "Thinning", 2: "No Disturbance"},
        ignored_label_codes=frozenset(),
        filtered_label_codes=frozenset(),
    )

    result = evaluate_prediction_frame(
        predictions,
        labels=labels,
        label_mapping=label_mapping,
        horizons_days=(14, 30),
    )

    assert result.prediction_kind == "proba_multiclass"
    assert result.event_count == 2
    assert result.detected_event_count == 1
    assert result.positive_alert_count == 3
    assert result.average_detection_delay_days == 10.0
    assert result.horizon_metrics[14]["binary_recall"] == pytest.approx(0.5)
    assert result.horizon_metrics[14]["first_alert_agent_accuracy"] == pytest.approx(0.5)
    assert result.horizon_metrics[14]["matched_alert_count"] == 1
    assert result.horizon_metrics[14]["false_alert_count"] == 1
    assert result.horizon_metrics[30]["matched_alert_count"] == 2
    assert result.horizon_metrics[30]["alert_precision"] == pytest.approx(2.0 / 3.0)


def test_saved_prediction_eval_cohort_and_missing_samples() -> None:
    predictions = {
        "sample_id": [1],
        "date": [date(2020, 1, 2)],
        "evaluation_start": [date(2020, 1, 1)],
        "proba_no_disturbance": [0.1],
        "proba_disturbance": [0.9],
    }
    labels = pl.DataFrame(
        {
            "sample_id": [1, 2],
            "period_idx": [0, 0],
            "label": [211, 211],
            "start": [date(2020, 1, 2), date(2020, 1, 2)],
            "end_evidence": [date(2020, 1, 2), date(2020, 1, 2)],
            "end_validity": [date(2020, 1, 2), date(2020, 1, 2)],
            "is_event": [True, True],
        }
    )
    result = _binary_result(predictions, labels=labels, evaluation_sample_ids=[1, 2])
    assert result.event_count == 2
    assert result.detected_event_count == 1
    assert result.detection_rate == 0.5

    with pytest.raises(ValueError, match=r"outside the evaluation cohort"):
        _binary_result(predictions, labels=labels, evaluation_sample_ids=[2])


def test_saved_prediction_eval_window_agent_without_detection() -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 1, 2, 2],
            "date": [
                date(2020, 1, 1),
                date(2020, 1, 2),
                date(2020, 1, 1),
                date(2020, 1, 2),
            ],
            "proba_clear_cut": [0.15, 0.10, 0.20, 0.25],
            "proba_thinning": [0.05, 0.10, 0.10, 0.15],
            "proba_no_disturbance": [0.80, 0.80, 0.70, 0.60],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1, 2],
            "period_idx": [0, 0],
            "label": [211, 212],
            "start": [date(2020, 1, 1), date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 2), date(2020, 1, 2)],
            "end_validity": [date(2020, 1, 2), date(2020, 1, 2)],
            "is_event": [True, True],
        }
    )
    result = evaluate_prediction_frame(
        predictions,
        labels=labels,
        label_mapping=LabelMappingConfig(
            disturbance_label_id_map={211: 0, 212: 1},
            revegetalisation_label_id_map={},
            no_disturbance_class_id=2,
            disturbance_class_name_map={0: "Clear Cut", 1: "Thinning", 2: "No Disturbance"},
            ignored_label_codes=frozenset(),
            filtered_label_codes=frozenset(),
        ),
        horizons_days=(14,),
    )
    assert result.detected_event_count == 0
    assert result.horizon_metrics[14]["window_agent_accuracy"] == pytest.approx(0.5)


def test_saved_prediction_eval_scores_binary_radd_without_agent_accuracy() -> None:
    predictions = {
        "sample_id": [1, 1, 2],
        "date": [date(2020, 1, 1), date(2020, 1, 20), date(2020, 1, 1)],
        "proba_no_disturbance": [0.9, 0.2, 0.4],
        "proba_disturbance": [0.1, 0.8, 0.6],
    }
    result = _binary_result(predictions, date(2020, 1, 1))
    assert result.prediction_kind == "proba_binary"
    assert result.detected_event_count == 1
    assert result.average_detection_delay_days == 19.0


def test_saved_prediction_eval_reports_undefined_precision_without_alerts() -> None:
    predictions = {
        "sample_id": [1],
        "date": [date(2020, 1, 1)],
        "proba_no_disturbance": [0.9],
        "proba_disturbance": [0.1],
    }
    result = _binary_result(predictions, date(2020, 1, 1))
    assert result.positive_alert_count == 0
    assert result.horizon_metrics[14]["alert_precision"] is None
    assert result.horizon_metrics[14]["false_alert_count"] == 0


def test_saved_prediction_eval_excludes_initialization_window() -> None:
    start = date(2020, 1, 1)
    result = _binary_result(
        {
            "sample_id": [1, 1, 1, 1],
            "date": [
                date(2019, 1, 1),
                date(2019, 6, 1),
                date(2020, 1, 1),
                date(2020, 1, 10),
            ],
            "evaluation_start": [start] * 4,
            "proba_no_disturbance": [0.0, 0.0, 1.0, 0.0],
            "proba_disturbance": [1.0, 1.0, 0.0, 1.0],
            "sccd_detection_confirmed": [True, True, False, True],
        },
        date(2019, 1, 1),
        start,
    )
    assert result.rows == 2
    assert result.event_count == 1
    assert result.positive_alert_count == 1
    assert result.detected_event_count == 1
    assert result.average_detection_delay_days == 9.0


@pytest.mark.parametrize(
    ("extra_col", "neg_val", "pos_val", "dates", "expected_delay"),
    [
        (
            "radd_flag",
            "Flag",
            "Change",
            [date(2020, 1, 1), date(2020, 1, 10), date(2020, 1, 20)],
            19.0,
        ),
        (
            "fordead_anomaly_confirmed",
            False,
            True,
            [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)],
            2.0,
        ),
        (
            "dist_s1_detected",
            False,
            True,
            [date(2020, 1, 1), date(2020, 1, 2)],
            1.0,
        ),
    ],
)
def test_saved_prediction_eval_prefers_detection_flags(
    extra_col: str,
    neg_val: object,
    pos_val: object,
    dates: list[date],
    expected_delay: float,
) -> None:
    predictions = {
        "sample_id": [1] * len(dates),
        "date": dates,
        "proba_no_disturbance": [0.1] * (len(dates) - 1) + [0.9],
        "proba_disturbance": [0.9] * (len(dates) - 1) + [0.1],
        extra_col: [neg_val] * (len(dates) - 1) + [pos_val],
    }
    if extra_col == "radd_flag":
        predictions[extra_col] = ["Flag", "LowConfidence", "Change"]
    elif extra_col == "fordead_anomaly_confirmed":
        predictions["fordead_anomaly_flag"] = [True] * len(dates)

    result = _binary_result(predictions, date(2020, 1, 1))
    assert result.positive_alert_count == 1
    assert result.average_detection_delay_days == expected_delay


def test_saved_prediction_eval_anchors_detection_horizon_to_end_evidence() -> None:
    predictions = {
        "sample_id": [1],
        "date": [date(2020, 1, 20)],
        "proba_no_disturbance": [0.2],
        "proba_disturbance": [0.8],
    }
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [211],
            "start": [date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 10)],
            "end_validity": [date(2020, 1, 10)],
            "is_event": [True],
        }
    )
    result = _binary_result(predictions, labels=labels)
    assert result.detected_event_count == 1
    assert result.horizon_metrics[14]["binary_recall"] == pytest.approx(1.0)


def test_saved_prediction_eval_attribution_metrics() -> None:
    predictions = {
        "sample_id": [1, 1],
        "date": [date(2020, 1, 2), date(2020, 1, 3)],
        "target_id": [0, 0],
        "target": ["Clear Cut", "Clear Cut"],
        "target_time": [1.0, 2.0],
        "pred_time": [0.0, 0.0],
        "proba_clear_cut": [0.3, 0.8],
        "proba_thinning": [0.6, 0.1],
        "proba_no_disturbance": [0.1, 0.1],
    }
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [211],
            "start": [date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 10)],
            "end_validity": [date(2020, 1, 10)],
            "is_event": [True],
        }
    )
    result = evaluate_prediction_frame(
        pl.DataFrame(predictions),
        labels=labels,
        label_mapping=LabelMappingConfig(
            disturbance_label_id_map={211: 0, 212: 1},
            revegetalisation_label_id_map={},
            no_disturbance_class_id=2,
            disturbance_class_name_map={0: "Clear Cut", 1: "Thinning", 2: "No Disturbance"},
            ignored_label_codes=frozenset(),
            filtered_label_codes=frozenset(),
        ),
        horizons_days=(14,),
    )
    metrics = result.horizon_metrics[14]
    assert metrics["first_alert_agent_accuracy"] == pytest.approx(0.0)
    assert metrics["max_window_agent_accuracy"] == pytest.approx(1.0)


def test_continuous_disturbance_windows_and_forgiving_metrics() -> None:
    event_start = date(2020, 1, 1)
    event_end = date(2020, 1, 31)
    predictions = {
        "sample_id": [1] * 5,
        "date": [
            event_start,
            event_end + timedelta(days=14),
            event_end + timedelta(days=15),
            event_end + timedelta(days=365),
            event_end + timedelta(days=366),
        ],
        "proba_no_disturbance": [0.1] * 5,
        "proba_disturbance": [0.9] * 5,
    }
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [231],
            "start": [event_start],
            "end_evidence": [event_end],
            "end_validity": [event_end],
            "is_event": [False],
        }
    )
    result = evaluate_prediction_frame(
        pl.DataFrame(predictions),
        labels=labels,
        s2_frames=pl.DataFrame({"sample_id": [1], "date": [event_start - timedelta(days=1)]}),
        label_mapping=LabelMappingConfig(
            disturbance_label_id_map={231: 1},
            revegetalisation_label_id_map={},
            no_disturbance_class_id=0,
            disturbance_class_name_map={0: "no_disturbance", 1: "disturbance"},
            ignored_label_codes=frozenset(),
            filtered_label_codes=frozenset(),
        ),
        horizons_days=(14,),
    )
    metrics = result.horizon_metrics[14]
    assert metrics["matched_alert_count"] == 2
    assert metrics["post_horizon_ignored_alert_count"] == 2
    assert metrics["false_alert_count"] == 1
    assert metrics["forgiving_false_alert_count"] == 0


def test_saved_prediction_eval_pr_auc_and_curves() -> None:
    predictions = {
        "sample_id": [1, 1, 2, 3],
        "date": [
            date(2020, 1, 1),
            date(2020, 1, 20),
            date(2020, 1, 1),
            date(2020, 1, 1),
        ],
        "proba_no_disturbance": [0.2, 0.01, 0.1, 0.9],
        "proba_disturbance": [0.8, 0.99, 0.9, 0.1],
        "radd_flag": ["change", "change", "none", "none"],
    }
    result_flag = _binary_result(predictions, date(2020, 1, 1), prefer_detection_flag=True)
    assert result_flag.horizon_metrics[14]["PR_AUC"] is None

    result_score = _binary_result(predictions, date(2020, 1, 1), prefer_detection_flag=False)
    assert result_score.horizon_metrics[14]["PR_AUC"] is not None
    assert result_score.horizon_metrics[14]["PR_AUC"] > 0.0


# ---------------------------------------------------------------------------
# Summary writing & split loading tests (consolidated from test_evaluate_saved_predictions)
# ---------------------------------------------------------------------------


def test_load_split_sample_ids_selects_fold_cohort(tmp_path: Path) -> None:
    pl.DataFrame(
        {
            "sample_id": [3, 1, 2, 4],
            "fold_id": [0, 0, 0, 1],
            "split": ["val", "train", "val", "val"],
        }
    ).write_parquet(tmp_path / "splits.parquet")

    assert load_split_sample_ids(tmp_path, split="validation", fold_id=0) == (2, 3)

    legacy_path = tmp_path / "splits_legacy.parquet"
    pl.DataFrame(
        {
            "sample_id": [1, 2],
            "fold_id": [0, 0],
            "split": ["val", "train"],
        }
    ).write_parquet(legacy_path)
    assert load_split_sample_ids(tmp_path, split="val", fold_id=0, splits_path=legacy_path) == (1,)


def test_evaluate_baseline_predictions_writes_summary_and_returns_metrics(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "baseline"
    output_dir.mkdir()
    prediction_path = output_dir / "val.parquet"
    pl.DataFrame(
        {
            "sample_id": [1],
            "date": [date(2022, 1, 10)],
            "proba_no_disturbance": [0.9],
            "proba_disturbance": [0.1],
            "fordead_anomaly_confirmed": [True],
        }
    ).write_parquet(prediction_path)

    datamodule = DISFORDataModule(
        data_root=tmp_path,
        disturbance_label_id_map={10: 1},
        disturbance_class_name_map={0: "No Disturbance", 1: "Disturbance"},
        no_disturbance_class_id=0,
    )
    datamodule.labels = pl.DataFrame(
        {
            "sample_id": [1, 2],
            "period_idx": [0, 0],
            "label": [10, 10],
            "start": [date(2022, 1, 1), date(2022, 1, 1)],
            "end_evidence": [date(2022, 1, 2), date(2022, 1, 2)],
            "end_validity": [date(2022, 1, 2), date(2022, 1, 2)],
            "is_event": [True, True],
        }
    )
    pl.DataFrame(
        {
            "sample_id": [1, 2],
            "fold_id": [0, 0],
            "split": ["val", "val"],
        }
    ).write_parquet(tmp_path / "splits.parquet")
    pl.DataFrame(
        {
            "sample_id": [1, 2],
            "sensor": ["s2", "s2"],
            "date": [date(2021, 12, 31), date(2021, 12, 31)],
        }
    ).write_parquet(tmp_path / "zarr_frames.parquet")

    metrics = evaluate_baseline_predictions(
        (prediction_path,),
        splits=("val",),
        datamodule=datamodule,
        output_dir=output_dir,
    )

    summary_path = output_dir / EVALUATION_FILENAME
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert [row["path"] for row in summary] == [str(prediction_path)]
    assert [row["event_count"] for row in summary] == [2]
    assert [row["detected_event_count"] for row in summary] == [1]
    assert summary[0]["alert_precision_14d"] == 1.0
    assert metrics["evaluation/val/detected_event_count"] == 1


def test_saved_prediction_eval_hierarchical_thresholding_resolves_split_vote() -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 2],
            "date": [date(2020, 1, 1), date(2020, 1, 1)],
            "proba_clear_cut": [0.35, 0.25],
            "proba_thinning": [0.25, 0.15],
            "proba_no_disturbance": [0.40, 0.60],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [211],
            "start": [date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 1)],
            "end_validity": [date(2020, 1, 1)],
            "is_event": [True],
        }
    )
    label_mapping = LabelMappingConfig(
        disturbance_label_id_map={211: 0, 212: 1},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=2,
        disturbance_class_name_map={0: "Clear Cut", 1: "Thinning", 2: "No Disturbance"},
        ignored_label_codes=frozenset(),
        filtered_label_codes=frozenset(),
    )

    result_05 = evaluate_prediction_frame(
        predictions,
        labels=labels,
        label_mapping=label_mapping,
        binary_probability_threshold=0.5,
        horizons_days=(14,),
    )
    assert result_05.detected_event_count == 1
    assert result_05.positive_alert_count == 1

    result_07 = evaluate_prediction_frame(
        predictions,
        labels=labels,
        label_mapping=label_mapping,
        binary_probability_threshold=0.7,
        horizons_days=(14,),
    )
    assert result_07.detected_event_count == 0
    assert result_07.positive_alert_count == 0


def test_saved_prediction_eval_hierarchical_thresholding_supports_logits() -> None:
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 2],
            "date": [date(2020, 1, 1), date(2020, 1, 1)],
            "logit_clear_cut": [1.0, -1.0],
            "logit_thinning": [0.0, -2.0],
            "logit_no_disturbance": [0.0, 2.0],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [211],
            "start": [date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 1)],
            "end_validity": [date(2020, 1, 1)],
            "is_event": [True],
        }
    )
    label_mapping = LabelMappingConfig(
        disturbance_label_id_map={211: 0, 212: 1},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=2,
        disturbance_class_name_map={0: "Clear Cut", 1: "Thinning", 2: "No Disturbance"},
        ignored_label_codes=frozenset(),
        filtered_label_codes=frozenset(),
    )

    result = evaluate_prediction_frame(
        predictions,
        labels=labels,
        label_mapping=label_mapping,
        binary_probability_threshold=0.5,
        horizons_days=(14,),
    )
    assert result.detected_event_count == 1
    assert result.positive_alert_count == 1


def test_overlapping_windows_only_score_the_most_recent_event() -> None:
    """The newer event owns its start date for detection, classification and AP."""
    predictions = pl.DataFrame(
        {
            "sample_id": [1, 1, 1],
            "date": [date(2020, 5, 1), date(2020, 6, 8), date(2020, 6, 10)],
            "proba_no_disturbance": [0.9, 0.1, 0.2],
            "proba_clear_cut": [0.05, 0.1, 0.1],
            "proba_wind": [0.05, 0.8, 0.7],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1, 1],
            "period_idx": [0, 1],
            "label": [211, 243],
            "start": [date(2020, 6, 1), date(2020, 6, 8)],
            "end_evidence": [date(2020, 6, 1), date(2020, 6, 8)],
            "is_event": [True, True],
        }
    )
    mapping = LabelMappingConfig(
        disturbance_label_id_map={211: 1, 243: 2},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=0,
        disturbance_class_name_map={0: "no_disturbance", 1: "clear_cut", 2: "wind"},
        ignored_label_codes=frozenset(),
        filtered_label_codes=frozenset(),
    )
    result = evaluate_prediction_frame(
        predictions,
        labels=labels,
        label_mapping=mapping,
        horizons_days=(14,),
    )
    metrics = result.horizon_metrics[14]
    assert result.event_count == 2
    assert result.detected_event_count == 1
    assert result.average_detection_delay_days == 0
    assert metrics["binary_recall"] == 0.5
    assert metrics["first_alert_agent_accuracy"] == 0.5
    assert metrics["max_window_agent_accuracy"] == 0.5
    assert metrics["window_agent_support_per_class"] == [0, 1]
    assert metrics["matched_alert_count"] == 2
    assert metrics["PR_AUC"] == 0.5
    assert metrics["forgiving_PR_AUC"] == 0.5
    assert metrics["TV_bin"] == pytest.approx(0.1)


def test_older_evidence_window_cannot_override_newer_event_horizon() -> None:
    labels = pl.DataFrame(
        {
            "sample_id": [1, 1],
            "period_idx": [0, 1],
            "label": [211, 211],
            "start": [date(2020, 6, 1), date(2020, 6, 8)],
            "end_evidence": [date(2020, 6, 20), date(2020, 6, 8)],
            "is_event": [True, True],
        }
    )
    result = evaluate_prediction_frame(
        pl.DataFrame(
            {
                "sample_id": [1],
                "date": [date(2020, 6, 10)],
                "proba_no_disturbance": [0.1],
                "proba_disturbance": [0.9],
            }
        ),
        labels=labels,
        label_mapping=BINARY_MAPPING,
        horizons_days=(0,),
    )
    assert result.horizon_metrics[0]["binary_recall"] == 0
    assert result.horizon_metrics[0]["matched_alert_count"] == 0
    assert result.horizon_metrics[0]["post_horizon_ignored_alert_count"] == 1


def test_csv_preserves_nested_metric_values(capsys: pytest.CaptureFixture[str]) -> None:
    import csv
    import io

    from scripts.evaluate_saved_predictions import print_summary

    summary = pl.DataFrame(
        {
            "path": ["predictions.parquet", "baseline.parquet"],
            "PR_curve_precision_14d": [[1.0, 0.5], None],
            "window_agent_confusion_matrix_14d": [[[1, 2], [3, 4]], None],
        }
    )
    print_summary(summary, print_format="csv")
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert json.loads(rows[0]["PR_curve_precision_14d"]) == [1.0, 0.5]
    assert json.loads(rows[0]["window_agent_confusion_matrix_14d"]) == [[1, 2], [3, 4]]
    assert json.loads(rows[1]["PR_curve_precision_14d"]) is None


def test_ignored_interval_includes_boundaries_and_does_not_hide_later_alerts() -> None:
    from dataclasses import replace

    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [241],
            "start": [date(2020, 6, 5)],
            "end_evidence": [date(2020, 6, 7)],
            "is_event": [True],
        }
    )
    result = evaluate_prediction_frame(
        pl.DataFrame(
            {
                "sample_id": [1] * 5,
                "date": [date(2020, 6, day) for day in range(4, 9)],
                "proba_no_disturbance": [0.1] * 5,
                "proba_disturbance": [0.9] * 5,
            }
        ),
        labels=labels,
        label_mapping=replace(BINARY_MAPPING, ignored_label_codes=frozenset({241})),
        horizons_days=(14,),
    )
    metrics = result.horizon_metrics[14]
    assert result.positive_alert_count == 5
    assert metrics["label_ignored_alert_count"] == 3
    assert metrics["ignored_alert_count"] == 3
    assert metrics["false_alert_count"] == 2
    assert metrics["forgiving_ignored_alert_count"] == 3
    assert metrics["forgiving_false_alert_count"] == 2


def test_ignored_interval_excludes_detection_classification_and_pr_scores() -> None:
    from dataclasses import replace

    labels = pl.DataFrame(
        {
            "sample_id": [1, 1],
            "period_idx": [0, 1],
            "label": [211, 241],
            "start": [date(2020, 6, 1), date(2020, 6, 5)],
            "end_evidence": [date(2020, 6, 1), date(2020, 6, 7)],
            "is_event": [True, True],
        }
    )
    result = evaluate_prediction_frame(
        pl.DataFrame(
            {
                "sample_id": [1, 1, 1],
                "date": [date(2020, 5, 1), date(2020, 6, 1), date(2020, 6, 5)],
                "proba_no_disturbance": [0.8, 0.9, 0.0],
                "proba_1": [0.2, 0.1, 1.0],
            }
        ),
        labels=labels,
        label_mapping=replace(BINARY_MAPPING, ignored_label_codes=frozenset({241})),
        horizons_days=(14,),
    )
    metrics = result.horizon_metrics[14]
    assert result.detected_event_count == 0
    assert metrics["first_alert_agent_accuracy"] == 0
    assert metrics["matched_alert_count"] == 0
    assert metrics["label_ignored_alert_count"] == 1
    assert metrics["PR_AUC"] == 0.5
    assert metrics["TV"] is None
