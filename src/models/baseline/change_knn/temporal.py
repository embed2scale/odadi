"""Cache native temporal window embeddings before five-fold change kNN evaluation."""

import hashlib
import json
import time
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import hydra
import polars as pl
import rootutils
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.components.collate import collate_disfor
from src.data.components.disfor_dataset import (
    DisforDataset,
    _subtract_years,
    _target_from_row,
    load_sensor_arrays,
)
from src.data.components.layout import TIMELINE_FILENAME, is_release_root
from src.data.components.patch_store import open_patch_group
from src.data.components.sample import Sample
from src.data.components.sensors import SensorType
from src.data.disfor_datamodule import DISFORDataModule
from src.data.embeddings.olmoearth import OlmoEarthEmbeddingExtractor
from src.data.embeddings.universat import UniverSatEmbeddingExtractor
from src.models.baseline.change_knn.engine import recent_event_targets
from src.models.components.types import DisforPrediction
from src.models.disfor_module import _class_names_from_mapping, _validation_prediction_rows
from src.utils import register_resolvers

register_resolvers()
type TemporalExtractor = OlmoEarthEmbeddingExtractor | UniverSatEmbeddingExtractor


def window_indices(
    dates: list[int], target: date, *, days_before: int, days_context: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the standard inclusive recent and previous-calendar-year windows."""
    center = _subtract_years(target, 1)
    recent = tuple(
        range(
            bisect_left(dates, (target - timedelta(days=days_before)).toordinal()),
            bisect_right(dates, target.toordinal()),
        )
    )
    context = tuple(
        range(
            bisect_left(dates, (center - timedelta(days=days_context)).toordinal()),
            bisect_right(dates, (center + timedelta(days=days_context)).toordinal()),
        )
    )
    assert recent and context, "Selectable targets must have valid recent and context windows."
    return recent, context


class _Sites(Dataset[dict[str, Any]]):
    def __init__(self, datasets: list[DisforDataset], cache: Path, limit: int | None) -> None:
        self.datasets = datasets
        self.targets = [
            {
                int(key[0]): value
                for key, value in dataset.target_metadata.partition_by(
                    "sample_id", as_dict=True, maintain_order=True
                ).items()
            }
            for dataset in datasets
        ]
        self.records = [
            (index, sample_id)
            for index, targets in enumerate(self.targets)
            for sample_id in targets
        ]
        ids = [sample_id for _, sample_id in self.records]
        assert len(ids) == len(set(ids)), "Fold-zero train/validation sites must be disjoint."
        self.expected_ids = sorted(ids)
        self.records = [
            (index, sample_id)
            for index, sample_id in self.records
            if not (cache / f"{sample_id}.parquet").exists()
        ]
        if limit is not None:
            assert limit > 0
            self.records = self.records[:limit]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        dataset_index, sample_id = self.records[index]
        dataset = self.datasets[dataset_index]
        frames = dataset.frames_by_sample[sample_id].sort("date")
        assert set(frames["sensor"]) == {"s2"}
        assert not dataset.normalization_stats
        with open_patch_group(dataset.data_root, sample_id) as group:
            values = load_sensor_arrays(
                patch_store=group,
                sensor=SensorType.S2,
                time_indices=frames["t"].to_list(),
                image_size=dataset.image_size,
                s2_interpolation_mode=dataset.s2_interpolation_mode,
                view_index=0,
            )
        return {
            "sample_id": sample_id,
            "values": values,
            "dates": [value.toordinal() for value in frames["date"]],
            "targets": self.targets[dataset_index][sample_id],
        }


@torch.inference_mode()
def encode_site(
    site: dict[str, Any],
    extractor: TemporalExtractor,
    *,
    cfg: DictConfig,
    class_names: list[str],
    no_disturbance_class_id: int,
) -> tuple[pl.DataFrame, int]:
    """Encode each unique acquisition window once, without temporal padding."""
    windows = [
        window_indices(
            site["dates"],
            target,
            days_before=int(cfg.data.days_before),
            days_context=int(cfg.data.days_context),
        )
        for target in site["targets"]["date"]
    ]
    groups: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    for indices in dict.fromkeys(window for pair in windows for window in pair):
        groups[len(indices)].append(indices)
    embeddings = {}
    batch_size = int(cfg.temporal_embeddings.batch_size)
    assert batch_size > 0
    for timesteps, indices in sorted(groups.items()):
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            images = torch.stack([site["values"][list(window)] for window in batch])
            dates = torch.tensor([[site["dates"][index] for index in window] for window in batch])
            assert images.shape[1] == timesteps
            output = extractor.forward_series(
                images.to(cfg.change_knn.device), sensor="s2", dates=dates
            )
            center = output[:, :, output.shape[-2] // 2, output.shape[-1] // 2].float().cpu()
            assert torch.isfinite(center).all(), "Native temporal embeddings must be finite."
            embeddings.update(zip(batch, center, strict=True))
    batch = collate_disfor(
        [
            {
                "sample": Sample(
                    sample_id=site["sample_id"],
                    target_date=row["date"],
                    sensors={},
                    target_sensor="s2",
                ),
                "target": _target_from_row(row),
            }
            for row in site["targets"].iter_rows(named=True)
        ]
    )
    batch = replace(
        batch,
        targets=recent_event_targets(
            batch.targets,
            no_disturbance_class_id=no_disturbance_class_id,
            disturbance_days=float(cfg.change_knn.disturbance_days),
        ),
    )
    rows = _validation_prediction_rows(
        batch=batch,
        prediction=DisforPrediction(torch.zeros(len(windows), len(class_names))),
        class_names=class_names,
    )
    frame = pl.DataFrame(rows).select(
        "sample_id", "date", "sensor", "target_id", "target", "target_time"
    )
    recent = torch.stack([embeddings[pair[0]] for pair in windows]).numpy()
    context = torch.stack([embeddings[pair[1]] for pair in windows]).numpy()
    return frame.with_columns(
        pl.Series("recent_embedding", recent),
        pl.Series("context_embedding", context),
        pl.Series("recent_frames", [len(pair[0]) for pair in windows]),
        pl.Series("context_frames", [len(pair[1]) for pair in windows]),
    ), len(embeddings)


def _frame_index_name(datamodule: DISFORDataModule) -> str:
    """Name of the frame index file the cache provenance hashes."""
    if is_release_root(datamodule.data_root):
        return TIMELINE_FILENAME
    return "zarr_frames.parquet"


def precompute(cfg: DictConfig) -> bool:
    """Write atomic per-site caches, reusing completed sites after interruption."""
    assert list(cfg.data.sensors) == ["s2"] and int(cfg.data.years_context) == 1
    assert cfg.data.yearly_window_closed == "both"
    assert cfg.data.days_context_before is None and cfg.data.days_context_after is None
    assert cfg.data.normalization_stats is None and not cfg.data.cache_sensor_timelines
    datamodule: DISFORDataModule = hydra.utils.instantiate(
        cfg.data, fold_id=0, importance_sampling_alpha=0.0
    )
    datamodule.prepare_data()
    datamodule.setup("fit")
    assert isinstance(datamodule.data_train, DisforDataset) and isinstance(
        datamodule.data_val, DisforDataset
    )
    extractor = hydra.utils.instantiate(cfg.extractor)
    assert isinstance(extractor, OlmoEarthEmbeddingExtractor | UniverSatEmbeddingExtractor)
    extractor.eval().to(cfg.change_knn.device)
    cache = Path(cfg.temporal_embeddings.cache_dir)
    sites_dir = cache / "sites"
    sites_dir.mkdir(parents=True, exist_ok=True)
    provenance = json.loads(
        json.dumps(
            {
                "extractor": {
                    **dict(extractor.configuration()),
                    "temporal_mode": "joint_window",
                    "token_pooling": "mean_joint_temporal_band_set_tokens"
                    if isinstance(extractor, OlmoEarthEmbeddingExtractor)
                    else "native_temporal_aggregation",
                },
                "encoding": "joint_temporal_window_center_feature",
                "olmo_pooling": "mean over jointly encoded temporal and band-set tokens",
                "universat_dates": "one-based day of year, matching official training loaders",
                "data": OmegaConf.to_container(cfg.data, resolve=True),
                "disturbance_days": float(cfg.change_knn.disturbance_days),
                "source_hashes": {
                    name: hashlib.sha256((datamodule.data_root / name).read_bytes()).hexdigest()
                    for name in ("labels.parquet", "splits.parquet", _frame_index_name(datamodule))
                },
            },
            default=str,
        )
    )
    manifest_path = cache / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        assert previous["provenance"] == provenance, "Cached window configuration differs."
    sites = _Sites(
        [datamodule.data_train, datamodule.data_val], sites_dir, cfg.temporal_embeddings.max_sites
    )
    manifest = {
        "provenance": provenance,
        "expected_sample_ids": sites.expected_ids,
        "complete": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    class_count = datamodule.num_disturbance_classes
    assert class_count is not None
    names = _class_names_from_mapping(
        num_classes=class_count, class_name_map=datamodule.disturbance_class_name_map
    )
    workers = int(cfg.data.num_workers)
    loader = DataLoader(
        sites,
        batch_size=None,
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
        prefetch_factor=1 if workers else None,
    )
    start = time.monotonic()
    for index, site in enumerate(tqdm(loader, desc="Joint temporal window embeddings")):
        frame, unique_windows = encode_site(
            site,
            extractor,
            cfg=cfg,
            class_names=names,
            no_disturbance_class_id=datamodule.no_disturbance_class_id,
        )
        path = sites_dir / f"{site['sample_id']}.parquet"
        temporary = path.with_suffix(".tmp")
        frame.write_parquet(temporary)
        temporary.replace(path)
        print(
            json.dumps(
                {
                    "sample_id": site["sample_id"],
                    "target_rows": len(frame),
                    "unique_windows": unique_windows,
                    "completed_this_run": index + 1,
                    "elapsed_seconds": time.monotonic() - start,
                }
            ),
            flush=True,
        )
    manifest["complete"] = all(
        (sites_dir / f"{sample_id}.parquet").exists() for sample_id in sites.expected_ids
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return bool(manifest["complete"])


@hydra.main(
    version_base="1.3",
    config_path="../../../../configs",
    config_name="baseline/change_knn_temporal",
)
def main(cfg: DictConfig) -> None:
    """Precompute frozen native temporal features, then run rotating cross-validation."""
    torch.set_num_threads(8)
    complete = precompute(cfg)
    if cfg.temporal_embeddings.evaluate:
        assert complete, "Complete all sites before five-fold evaluation."
        from src.models.baseline.change_knn.rotating import main as evaluate

        evaluate.__wrapped__(cfg)


if __name__ == "__main__":
    main()
