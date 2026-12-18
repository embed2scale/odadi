"""Select k on the next fold, refit the bank, and pool held-out fold counts."""

import gc
import json
from pathlib import Path
from typing import Any

import hydra
import rootutils
import torch
from omegaconf import DictConfig, OmegaConf

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.aggregate_fold_results import aggregate

from src.models.baseline.change_knn.folds import _run_fold


@hydra.main(
    version_base="1.3",
    config_path="../../../../configs",
    config_name="baseline/change_knn_rotating",
)
def main(cfg: DictConfig) -> None:
    """Tune on (n + 1) mod 5 without fold-n labels, then refit on four folds."""
    torch.set_num_threads(8)
    assert list(cfg.change_knn_cv.folds) == [0, 1, 2, 3, 4]
    k_values = sorted(int(k) for k in cfg.change_knn_cv.k_values)
    assert k_values == [1, 3, 5, 10, 25, 50]
    selection_horizon = int(cfg.change_knn_cv.selection_horizon_days)
    assert selection_horizon in (60, 365)
    output = Path(cfg.change_knn_cv.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    documents: list[dict[str, Any]] = []
    sources = []
    for fold in range(5):
        tuning_fold = (fold + 1) % 5
        directory = output / f"fold{fold}"
        tuned = _run_fold(
            cfg,
            tuning_fold,
            k_values,
            directory / "tuning",
            reference_excluded_fold=fold,
        )
        scores = {k: tuned[k][str(selection_horizon)]["macro_metrics"]["f1"] for k in k_values}
        selected_k = max(k_values, key=lambda k: (scores[k], -k))
        selection = {
            "evaluation_fold": fold,
            "tuning_fold": tuning_fold,
            "selected_k": selected_k,
            "selection_horizon_days": selection_horizon,
            "disturbance_days": float(cfg.change_knn.disturbance_days),
            f"tuning_{selection_horizon}d_macro_class_f1": scores,
            "tie_break": "smaller k",
            "tuning_reference_folds": [i for i in range(5) if i not in (fold, tuning_fold)],
            "evaluation_reference_folds": [i for i in range(5) if i != fold],
            "accumulator_threshold": 3,
        }
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
        print(json.dumps(selection), flush=True)
        del tuned
        gc.collect()
        evaluated = _run_fold(cfg, fold, [selected_k], directory / "evaluation")[selected_k]
        document = {
            "selection": selection,
            "val_evaluation": evaluated["60"],
            "val_evaluation_1y": evaluated["365"],
        }
        result_dir = directory / "binary_filter"
        result_dir.mkdir(parents=True, exist_ok=True)
        path = result_dir / "optimized_binary_filter.json"
        path.write_text(json.dumps(document, indent=2) + "\n")
        fold_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        fold_cfg.data.fold_id = fold
        (directory / ".hydra").mkdir(exist_ok=True)
        OmegaConf.save(fold_cfg, directory / ".hydra" / "config.yaml")
        documents.append(document)
        sources.append(str(path.resolve()))
        pooled = {
            "fold_ids": list(range(fold + 1)),
            "sources": sources,
            "selections": [item["selection"] for item in documents],
            "horizons_days": aggregate(documents),
        }
        (output / "pooled_operational.json").write_text(json.dumps(pooled, indent=2) + "\n")
        gc.collect()
    print(json.dumps(pooled), flush=True)


if __name__ == "__main__":
    main()
