"""Fit and evaluate a change-direction kNN reference bank for one fold."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import hydra
import lightning as L
import polars as pl
import rootutils
import torch
from jaxtyping import Float
from omegaconf import DictConfig
from torch.utils.data import Subset
from tqdm import tqdm

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.components.disfor_dataset import DisforDataset
from src.data.components.labels import IGNORE_TARGET, targets_for_dates
from src.data.components.sample import DisforBatch, SampleBatch
from src.data.disfor_datamodule import DISFORDataModule
from src.models.baseline.change_knn.engine import ChangeKNN, change_embeddings, recent_event_targets
from src.models.baseline.change_knn.evaluation import evaluate_argmax_operational
from src.models.components.image_processors import NDVIImageProcessor
from src.models.components.types import DisforPrediction
from src.models.disfor_module import (
    _class_names_from_mapping,
    _probability_columns,
    _validation_prediction_rows,
    _validation_prediction_schema,
)
from src.utils import register_resolvers
from src.utils.saved_prediction_eval import load_official_labels, load_split_sample_ids

register_resolvers()


def _changes(
    samples: SampleBatch,
    processor: NDVIImageProcessor | None,
    context_std_floor: float | None = None,
) -> Float[torch.Tensor, "batch feature"]:  # noqa: F722
    if processor is not None:
        assert set(samples.sensors) == {"s2"}, "Raw indices require S2-only inputs."
        sensor = samples.sensors["s2"]
        samples = replace(
            samples,
            sensors={
                "s2": replace(
                    sensor,
                    recent=replace(sensor.recent, values=processor(sensor.recent.values)),
                    yearly=[
                        replace(window, values=processor(window.values)) for window in sensor.yearly
                    ],
                )
            },
        )
    return change_embeddings(samples, context_std_floor=context_std_floor)


@torch.inference_mode()
def _run_fold(
    cfg: DictConfig,
    fold: int,
    k_values: list[int],
    output: Path,
    *,
    reference_excluded_fold: int | None = None,
) -> dict[int, Any]:
    L.seed_everything(int(cfg.seed), workers=True)
    settings = cfg.change_knn
    datamodule: DISFORDataModule = hydra.utils.instantiate(
        cfg.data, fold_id=fold, importance_sampling_alpha=0.0
    )
    assert datamodule.dataset_kind == "windowed"
    assert datamodule.sensors == ["s2"]
    assert reference_excluded_fold != fold
    if cfg.change_knn_cv.window_embedding_root is not None:
        return _run_cached_fold(
            cfg,
            datamodule,
            fold,
            k_values,
            output,
            reference_excluded_fold=reference_excluded_fold,
        )
    assert datamodule.image_size == 1
    datamodule.prepare_data()
    datamodule.setup("fit")
    if reference_excluded_fold is None:
        reference_loader = datamodule.train_dataloader()
    else:
        excluded_ids = load_split_sample_ids(
            datamodule.data_root,
            split="val",
            fold_id=reference_excluded_fold,
            splits_path=datamodule.splits_path,
        )
        dataset = datamodule.data_train
        assert isinstance(dataset, DisforDataset)
        excluded = set(excluded_ids)
        sample_ids = dataset.target_metadata["sample_id"].to_list()
        rows = [row for row, sample_id in enumerate(sample_ids) if sample_id not in excluded]
        assert rows, "Empty reference bank after excluding the held-out fold."
        indices = [
            view * len(sample_ids) + row for view in range(dataset.num_views) for row in rows
        ]
        reference_loader = datamodule._build_dataloader(Subset(dataset, indices), shuffle=True)
    processor = NDVIImageProcessor(output_dim=None) if cfg.change_knn_cv.raw_s2_indices else None
    class_count = datamodule.num_disturbance_classes
    assert class_count is not None
    class_names = _class_names_from_mapping(
        num_classes=class_count, class_name_map=datamodule.disturbance_class_name_map
    )
    changes, labels = [], []
    for batch in tqdm(reference_loader, desc=f"Fold {fold} reference bank"):
        assert isinstance(batch, DisforBatch)
        targets = recent_event_targets(
            batch.targets,
            no_disturbance_class_id=datamodule.no_disturbance_class_id,
            disturbance_days=float(settings.disturbance_days),
        )
        valid = targets.disturbance_ids != IGNORE_TARGET
        changes.append(
            _changes(batch.samples, processor, cfg.change_knn_cv.context_std_floor)[valid].cpu()
        )
        labels.append(targets.disturbance_ids[valid].cpu())
    assert changes, "Empty training split."
    bank, bank_labels = torch.cat(changes), torch.cat(labels)
    del changes, labels
    output.mkdir(parents=True, exist_ok=True)
    (output / "reference_bank.json").write_text(
        json.dumps(
            {
                "fold": fold,
                "reference_excluded_fold": reference_excluded_fold,
                "entries": len(bank),
                "dimensions": bank.shape[1],
                "class_entries": {
                    name: int((bank_labels == i).sum()) for i, name in enumerate(class_names)
                },
                "zero_changes": int((bank.norm(dim=1) == 0).sum()),
            },
            indent=2,
        )
        + "\n"
    )
    knn = ChangeKNN(
        bank,
        bank_labels,
        num_classes=class_count,
        k=max(k_values),
        metric="cosine",
        reference_chunk_size=int(settings.reference_chunk_size),
        device=str(settings.device),
    )
    del bank, bank_labels
    # Each query is searched once; all k values use prefixes of the same sorted neighbors.
    with TemporaryDirectory(dir=output) as temporary:
        for k in k_values:
            (Path(temporary) / str(k)).mkdir()
        batch_count = 0
        for index, batch in enumerate(
            tqdm(datamodule.val_dataloader(), desc=f"Fold {fold} queries")
        ):
            batch = replace(
                batch,
                targets=recent_event_targets(
                    batch.targets,
                    no_disturbance_class_id=datamodule.no_disturbance_class_id,
                    disturbance_days=float(settings.disturbance_days),
                ),
            )
            probabilities = knn.predict_proba_for_k(
                _changes(batch.samples, processor, cfg.change_knn_cv.context_std_floor), k_values
            )
            for k, votes in probabilities.items():
                frame = pl.DataFrame(
                    _validation_prediction_rows(
                        batch=batch,
                        prediction=DisforPrediction(votes.log()),
                        class_names=class_names,
                    ),
                    schema=_validation_prediction_schema(class_names),
                )
                frame.write_parquet(Path(temporary) / str(k) / f"{index:08d}.parquet")
            batch_count += 1
        assert batch_count, "Empty validation split."
        for k in k_values:
            pl.scan_parquet(str(Path(temporary) / str(k) / "*.parquet")).sink_parquet(
                output / f"val_cosine_k{k}.parquet"
            )
    del knn
    return _evaluate_fold(datamodule, k_values, output, Path(settings.operational_config))


@torch.inference_mode()
def _run_cached_fold(
    cfg: DictConfig,
    datamodule: DISFORDataModule,
    fold: int,
    k_values: list[int],
    output: Path,
    *,
    reference_excluded_fold: int | None = None,
) -> dict[int, Any]:
    assert cfg.change_knn_cv.context_std_floor is None
    cache = Path(cfg.change_knn_cv.window_embedding_root)
    manifest = json.loads((cache / "manifest.json").read_text())
    assert manifest["complete"], "Native temporal cache is incomplete."
    frames = pl.scan_parquet(str(cache / "sites" / "*.parquet"))
    datamodule.labels = load_official_labels(datamodule.data_root)
    class_count = datamodule.num_disturbance_classes
    assert class_count is not None
    names = _class_names_from_mapping(
        num_classes=class_count, class_name_map=datamodule.disturbance_class_name_map
    )
    disturbance_days = float(cfg.change_knn.disturbance_days)
    if disturbance_days != float(manifest["provenance"]["disturbance_days"]):
        frames = _relabel_cached_windows(frames, datamodule, names, disturbance_days)
    train_ids = load_split_sample_ids(
        datamodule.data_root, split="train", fold_id=fold, splits_path=datamodule.splits_path
    )
    if reference_excluded_fold is not None:
        assert reference_excluded_fold != fold
        excluded_ids = load_split_sample_ids(
            datamodule.data_root,
            split="val",
            fold_id=reference_excluded_fold,
            splits_path=datamodule.splits_path,
        )
        train_ids = tuple(sorted(set(train_ids) - set(excluded_ids)))
    train = (
        frames.filter(pl.col("sample_id").is_in(train_ids) & (pl.col("target_id") != IGNORE_TARGET))
        .select("target_id", "recent_embedding", "context_embedding")
        .collect()
    )
    bank = torch.from_numpy(
        train["recent_embedding"].to_numpy() - train["context_embedding"].to_numpy()
    )
    labels = torch.tensor(train["target_id"].to_list(), dtype=torch.long)
    del train
    output.mkdir(parents=True, exist_ok=True)
    (output / "reference_bank.json").write_text(
        json.dumps(
            {
                "fold": fold,
                "reference_excluded_fold": reference_excluded_fold,
                "entries": len(bank),
                "dimensions": bank.shape[1],
                "class_entries": {name: int((labels == i).sum()) for i, name in enumerate(names)},
                "zero_changes": int((bank.norm(dim=1) == 0).sum()),
                "window_embedding_root": str(cache),
                "disturbance_days": disturbance_days,
            },
            indent=2,
        )
        + "\n"
    )
    knn = ChangeKNN(
        bank,
        labels,
        num_classes=class_count,
        k=max(k_values),
        metric="cosine",
        reference_chunk_size=int(cfg.change_knn.reference_chunk_size),
        device=str(cfg.change_knn.device),
    )
    del bank, labels
    val_ids = load_split_sample_ids(
        datamodule.data_root, split="val", fold_id=fold, splits_path=datamodule.splits_path
    )
    validation = frames.filter(pl.col("sample_id").is_in(val_ids)).collect()
    assert len(validation) > 0
    assert not validation.select("sample_id", "date", "sensor").is_duplicated().any()
    columns = _probability_columns(names)
    with TemporaryDirectory(dir=output) as temporary:
        for k in k_values:
            (Path(temporary) / str(k)).mkdir()
        batch_size = int(cfg.data.batch_size)
        for index, batch in enumerate(
            tqdm(
                validation.iter_slices(batch_size),
                total=(len(validation) + batch_size - 1) // batch_size,
                desc=f"Fold {fold} temporal queries",
            )
        ):
            query = torch.from_numpy(
                batch["recent_embedding"].to_numpy() - batch["context_embedding"].to_numpy()
            )
            probabilities = knn.predict_proba_for_k(query, k_values)
            metadata = batch.select(
                "sample_id", "date", "sensor", "target_id", "target", "target_time"
            )
            for k, votes in probabilities.items():
                metadata.with_columns(
                    [
                        pl.Series(column, votes[:, i].numpy().astype("float64"))
                        for i, column in enumerate(columns)
                    ]
                ).write_parquet(Path(temporary) / str(k) / f"{index:08d}.parquet")
        for k in k_values:
            pl.scan_parquet(str(Path(temporary) / str(k) / "*.parquet")).sink_parquet(
                output / f"val_cosine_k{k}.parquet"
            )
    del knn, validation
    return _evaluate_fold(datamodule, k_values, output, Path(cfg.change_knn.operational_config))


def _relabel_cached_windows(
    frames: pl.LazyFrame,
    datamodule: DISFORDataModule,
    names: list[str],
    disturbance_days: float,
) -> pl.LazyFrame:
    """Resolve cached window labels from annotations without recomputing features."""
    assert disturbance_days > 0
    keys = ["sample_id", "date", "sensor"]
    targets = targets_for_dates(
        datamodule.labels,
        frames.select(keys).collect(),
        disturbance_label_id_map=datamodule.disturbance_label_id_map,
        revegetalisation_label_id_map=datamodule.revegetalisation_label_id_map,
        no_disturbance_class_id=datamodule.no_disturbance_class_id,
        ignored_label_codes=datamodule.ignored_label_codes,
        filtered_label_codes=datamodule.filtered_label_codes,
    )
    age = pl.col("time_since_last_event")
    targets = targets.with_columns(
        pl.when(pl.col("disturbance_id") == IGNORE_TARGET)
        .then(IGNORE_TARGET)
        .when(age.is_finite() & (age >= 0) & (age < disturbance_days))
        .then(pl.col("disturbance_id"))
        .otherwise(datamodule.no_disturbance_class_id)
        .alias("target_id")
    ).select(
        *keys,
        "target_id",
        pl.col("target_id")
        .replace_strict({**dict(enumerate(names)), IGNORE_TARGET: "-100"})
        .alias("target"),
        age.alias("target_time"),
    )
    return frames.drop("target_id", "target", "target_time").join(
        targets.lazy(), on=keys, how="left", validate="1:1"
    )


def _evaluate_fold(
    datamodule: DISFORDataModule,
    k_values: list[int],
    output: Path,
    config_path: Path,
) -> dict[int, Any]:
    reports = {}
    for k in k_values:
        path = output / f"val_cosine_k{k}.parquet"
        evaluate_argmax_operational(
            path,
            datamodule=datamodule,
            split="val",
            config_path=config_path,
            output_dir=output,
            accumulator_threshold=3,
        )
        reports[k] = {
            str(horizon): json.loads(
                (output / f"{path.stem}_argmax_acc3_operational_{horizon}d.json").read_text()
            )
            for horizon in (60, 365)
        }
    return reports
