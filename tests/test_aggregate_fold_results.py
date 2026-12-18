"""Count pooling and event-weighted lag aggregation."""

import pytest
from scripts.aggregate_fold_results import aggregate, aggregate_baselines


def _fold(tp: int, fp: int, fn: int, lags: list[int]) -> dict:
    metrics = {"tp": tp, "fp": fp, "fn": fn}
    result = {
        "binary_metrics": metrics,
        "class_metrics": {"Wind": metrics},
        "alerts": [
            {"matched_event_id": str(index), "lag_days": lag} for index, lag in enumerate(lags)
        ],
        "lag_metrics": {"event_count": len(lags)},
    }
    # Duplicate alerts must not count twice or replace an earlier detection.
    if lags:
        result["alerts"].append({"matched_event_id": "0", "lag_days": lags[0] + 5})
    result["alerts"].append({"matched_event_id": "undefined", "lag_days": None})
    return {
        "val_evaluation": {**result, "negative_binary": result},
        "val_evaluation_1y": {**result, "negative_binary": result},
    }


def test_pool_counts_and_lags() -> None:
    """Unequal fold sizes require pooled counts and event-weighted lags."""
    first, second = _fold(1, 1, 0, [0]), _fold(3, 0, 6, [10, 20, 30])
    second["val_evaluation_1y"] = _fold(6, 0, 3, [10, 20, 30])["val_evaluation_1y"]
    summary = aggregate([first, second])
    short, long = summary["60"], summary["365"]
    assert short["negative_binary"]["tp"] == 4
    assert short["negative_binary"]["fp"] == 1
    assert short["negative_binary"]["fn"] == 6
    assert short["negative_binary"]["f1"] == pytest.approx(8 / 15)
    assert short["macro_f1"] == pytest.approx(8 / 15)
    assert long["negative_binary"]["f1"] == pytest.approx(14 / 18)
    assert short["lag_metrics"] == {"event_count": 4, "mean_days": 15, "median_days": 15}
    assert short["negative_binary"]["lag_metrics"] == short["lag_metrics"]


def test_empty_detections() -> None:
    """Undefined lag summaries remain null when no events are detected."""
    result = aggregate([_fold(0, 0, 0, [])])["60"]
    assert result["negative_binary"]["f1"] == 0
    assert result["lag_metrics"] == {"event_count": 0, "mean_days": None, "median_days": None}


def test_baseline_counts_and_saved_lag_weights() -> None:
    """Saved lag counts, rather than TP or fold counts, weight baseline means."""
    first, second = {}, {}
    for horizon in (60, 365):
        first[f"val_{horizon}d"] = {
            "binary_metrics": {"tp": 2, "fp": 1, "fn": 0},
            "lag_metrics": {"event_count": 1, "mean_days": 0},
        }
        second[f"val_{horizon}d"] = {
            "binary_metrics": {"tp": 4, "fp": 0, "fn": 6},
            "lag_metrics": {"event_count": 3, "mean_days": 20},
        }
    summary = aggregate_baselines([first, second])
    assert summary["60"]["binary_metrics"]["f1"] == pytest.approx(12 / 19)
    assert summary["60"]["lag_metrics"] == {"event_count": 4, "mean_days": 15}
    first["val_365d"]["lag_metrics"] = {"event_count": 0, "mean_days": None}
    second["val_365d"]["lag_metrics"] = {"event_count": 0, "mean_days": None}
    assert aggregate_baselines([first, second])["365"]["lag_metrics"] == {
        "event_count": 0,
        "mean_days": None,
    }


def test_baseline_pools_event_lags_for_current_results() -> None:
    folds = [
        {f"val_{horizon}d": _fold(1, 0, 0, [lag])["val_evaluation"] for horizon in (60, 365)}
        for lag in (3, 9, 24)
    ]
    assert aggregate_baselines(folds)["365"]["lag_metrics"] == {
        "event_count": 3,
        "mean_days": 12,
        "median_days": 9,
    }
