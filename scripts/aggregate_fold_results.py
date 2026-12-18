"""Pool saved operational validation results across a training launch's folds."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, median
from typing import Any

from omegaconf import OmegaConf


def _counts(metrics: Sequence[dict[str, Any]]) -> dict[str, int | float]:
    totals = {key: sum(row[key] for row in metrics) for key in ("tp", "fp", "fn")}
    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    return {
        **totals,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def _lags(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    lags = []
    for result in results:
        # Event IDs may recur across folds. Deduplicate only within each fold.
        events: dict[str, int] = {}
        for alert in result["alerts"]:
            event, lag = alert["matched_event_id"], alert["lag_days"]
            if event is not None and lag is not None:
                events[event] = min(events.get(event, lag), lag)
        assert len(events) == result["lag_metrics"]["event_count"], "Saved lag count mismatch."
        lags.extend(events.values())
    return {
        "event_count": len(lags),
        "mean_days": mean(lags) if lags else None,
        "median_days": median(lags) if lags else None,
    }


def aggregate(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool fold counts and defined detection lags at 60 and 365 days.

    Args:
        results: Saved optimized_binary_filter.json documents, one per fold.

    Returns:
        Pooled binary and class metrics, including macro F1 and detection lags.
    """
    assert results, "No fold results supplied."
    pooled = {}
    for horizon, key in ((60, "val_evaluation"), (365, "val_evaluation_1y")):
        folds = [result[key] for result in results]
        classes = set(folds[0]["class_metrics"])
        assert all(set(fold["class_metrics"]) == classes for fold in folds), (
            "Class sets differ between folds."
        )
        class_metrics = {
            name: _counts([fold["class_metrics"][name] for fold in folds])
            for name in sorted(classes)
        }
        pooled[str(horizon)] = {
            "negative_binary": {
                **_counts([fold["negative_binary"]["binary_metrics"] for fold in folds]),
                "lag_metrics": _lags([fold["negative_binary"] for fold in folds]),
            },
            "class_metrics": class_metrics,
            "macro_f1": mean(row["f1"] for row in class_metrics.values()),
            "lag_metrics": _lags(folds),
        }
    return pooled


def aggregate_baselines(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool baseline counts and event-weighted mean lags from saved fold metrics.

    Args:
        results: Baseline search_results.json documents, one per fold.

    Returns:
        Binary metrics and detection lags at 60 and 365 days.
    """
    assert results, "No fold results supplied."
    pooled = {}
    for horizon in (60, 365):
        folds = [result[f"val_{horizon}d"] for result in results]
        if all("alerts" in fold for fold in folds):
            lags = _lags(folds)
        else:
            lag_count = sum(fold["lag_metrics"]["event_count"] for fold in folds)
            lag_sum = sum(
                fold["lag_metrics"]["mean_days"] * fold["lag_metrics"]["event_count"]
                for fold in folds
                if fold["lag_metrics"]["event_count"]
            )
            lags = {
                "event_count": lag_count,
                "mean_days": lag_sum / lag_count if lag_count else None,
            }
        pooled[str(horizon)] = {
            "binary_metrics": _counts([fold["binary_metrics"] for fold in folds]),
            "lag_metrics": lags,
        }
    return pooled


def main() -> None:
    """Aggregate a launch directory's saved folds without rerunning evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path, help="Launch directory containing fold runs.")
    parser.add_argument("--output", type=Path, help="Default: RUN_ROOT/pooled_operational.json")
    args = parser.parse_args()
    paths = sorted(args.run_root.glob("*/search_results.json"))
    if paths:
        results = [json.loads(path.read_text()) for path in paths]
        fold_ids = [int(result["fold_id"]) for result in results]
        assert len({result["method"] for result in results}) == 1, "Baseline methods differ."
        data_roots = {result["data_root"] for result in results}
        split_paths = {result["splits_path"] for result in results}
        pooled = aggregate_baselines(results)
    else:
        paths = sorted(args.run_root.glob("*/binary_filter/optimized_binary_filter.json"))
        configs = [OmegaConf.load(path.parents[1] / ".hydra/config.yaml") for path in paths]
        fold_ids = [int(cfg.data.fold_id) for cfg in configs]
        data_roots = {str(cfg.data.data_root) for cfg in configs}
        split_paths = {str(cfg.data.splits_path) for cfg in configs}
        pooled = aggregate([json.loads(path.read_text()) for path in paths])
    assert sorted(fold_ids) == list(range(5)), "Expected one result for each fold 0–4."
    assert len(data_roots) == 1, "Dataset roots differ."
    assert len(split_paths) == 1, "Split paths differ."
    summary = {
        "fold_ids": fold_ids,
        "sources": [str(path.resolve()) for path in paths],
        "horizons_days": pooled,
    }
    output = args.output or args.run_root / "pooled_operational.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {len(paths)} pooled folds to {output}")


if __name__ == "__main__":
    main()
