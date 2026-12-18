"""Evaluate frozen embedding changes using the standard DISFOR datamodule."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, cast

import hydra
import lightning as L
import polars as pl
import rootutils
import torch
from omegaconf import DictConfig
from tqdm import tqdm

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.components.labels import IGNORE_TARGET
from src.data.components.sample import DisforBatch
from src.data.disfor_datamodule import DISFORDataModule
from src.models.baseline.change_knn.engine import (
    ChangeKNN,
    change_embeddings,
    recent_event_targets,
)
from src.models.baseline.change_knn.evaluation import fit_and_evaluate_operational
from src.models.components.types import DisforPrediction
from src.models.disfor_module import (
    _class_names_from_mapping,
    _validation_prediction_rows,
    _validation_prediction_schema,
)
from src.utils import RankedLogger, register_resolvers

register_resolvers()
log = RankedLogger(__name__, rank_zero_only=True)


@torch.inference_mode()
def run_baseline(cfg: DictConfig) -> dict[str, float | int]:
    """Build an unsampled training bank and save class probabilities and metrics."""
    L.seed_everything(int(cfg.seed), workers=True)
    settings = cfg.change_knn
    assert list(settings.splits) == ["val"], "Filter fitting and reporting use validation only."
    datamodule: DISFORDataModule = hydra.utils.instantiate(cfg.data, importance_sampling_alpha=0.0)
    assert datamodule.dataset_kind == "windowed", "Change k-NN requires windowed inputs."
    datamodule.prepare_data()
    datamodule.setup(None)
    class_count = datamodule.num_disturbance_classes
    assert class_count is not None, "Configure num_disturbance_classes."
    class_names = _class_names_from_mapping(
        num_classes=class_count, class_name_map=datamodule.disturbance_class_name_map
    )
    changes, labels = [], []
    for batch in tqdm(datamodule.train_dataloader(), desc="Build change bank"):
        assert isinstance(batch, DisforBatch)
        targets = recent_event_targets(
            batch.targets,
            no_disturbance_class_id=datamodule.no_disturbance_class_id,
            disturbance_days=float(settings.disturbance_days),
        )
        valid = targets.disturbance_ids != IGNORE_TARGET
        changes.append(change_embeddings(batch.samples)[valid].cpu())
        labels.append(targets.disturbance_ids[valid].cpu())
    assert changes, "The training split is empty."
    bank, bank_labels = torch.cat(changes), torch.cat(labels)
    del changes, labels
    results: dict[str, float | int] = {
        "reference_entries": len(bank),
        "reference_positive_entries": int(
            (bank_labels != datamodule.no_disturbance_class_id).sum()
        ),
        "reference_negative_entries": int(
            (bank_labels == datamodule.no_disturbance_class_id).sum()
        ),
        "disturbance_days": float(settings.disturbance_days),
        "zero_reference_changes": int((bank.norm(dim=1) == 0).sum()),
    }
    results.update(
        {
            f"reference_class_{index}_entries": int((bank_labels == index).sum())
            for index in range(class_count)
        }
    )
    output_dir = Path(settings.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"Reference bank: {len(bank)} entries, {bank.shape[1]} features")
    for metric in settings.metrics:
        knn = ChangeKNN(
            bank,
            bank_labels,
            num_classes=class_count,
            k=int(settings.k),
            metric=cast(Literal["cosine", "euclidean"], metric),
            reference_chunk_size=int(settings.reference_chunk_size),
            device=str(settings.device),
        )
        for split in settings.splits:
            loader = datamodule.val_dataloader() if split == "val" else datamodule.test_dataloader()
            output_path = output_dir / f"{split}_{metric}_k{settings.k}.parquet"
            zero_changes = 0
            # Merge temporary batches with streaming execution into the usual single file.
            with TemporaryDirectory(dir=output_dir) as temporary:
                batch_count = 0
                for index, batch in enumerate(
                    tqdm(loader, desc=f"{split} {metric} k={settings.k}")
                ):
                    batch = replace(
                        batch,
                        targets=recent_event_targets(
                            batch.targets,
                            no_disturbance_class_id=datamodule.no_disturbance_class_id,
                            disturbance_days=float(settings.disturbance_days),
                        ),
                    )
                    query = change_embeddings(batch.samples)
                    zero_changes += int((query.norm(dim=1) == 0).sum())
                    prediction = DisforPrediction(knn.predict_proba(query).log())
                    frame = pl.DataFrame(
                        _validation_prediction_rows(
                            batch=batch, prediction=prediction, class_names=class_names
                        ),
                        schema=_validation_prediction_schema(class_names),
                    )
                    frame.write_parquet(Path(temporary) / f"{index:08d}.parquet")
                    batch_count += 1
                assert batch_count > 0, f"The {split} split is empty."
                pl.scan_parquet(str(Path(temporary) / "*.parquet")).sink_parquet(output_path)
            prefix = f"{split}/{metric}"
            operational = fit_and_evaluate_operational(
                output_path,
                datamodule=datamodule,
                split=str(split),
                config_path=Path(settings.operational_config),
                search_config_path=Path(settings.filter_search_config),
                output_dir=output_dir,
            )
            results.update(
                {f"{prefix}/operational/{key}": value for key, value in operational.items()}
            )
            results[f"{prefix}/zero_changes"] = zero_changes
        del knn
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


@hydra.main(
    version_base="1.3", config_path="../../../../configs", config_name="baseline/change_knn"
)
def main(cfg: DictConfig) -> None:
    """Run the change k-NN baseline from Hydra configuration."""
    run_baseline(cfg)


if __name__ == "__main__":
    main()
