import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import polars as pl
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.components.collate import (
    collate_dense_timeseries,
    collate_disfor,
    collate_full_timeseries,
    collate_single_image,
)
from src.data.components.dense_dataset import DenseTimeSeriesDataset
from src.data.components.disfor_dataset import DisforDataset, filter_frames_by_split
from src.data.components.labels import load_labels
from src.data.components.layout import (
    LABELS_FILENAME,
    SPLITS_FILENAME,
    is_release_root,
    load_frame_index,
    load_splits,
    resolve_patch_root,
)
from src.data.components.rumi_store import (
    CpuRumiDataLoader,
    CudaStreamPrefetchLoader,
    is_rumi_dataset,
    load_optional_rumi_patch_store,
)
from src.data.components.sample import Sample
from src.data.components.sensors import SENSOR_ARRAYS, SensorType
from src.data.components.timeline_dataset import FullTimeSeriesDataset, SingleImageDataset
from src.data.embeddings.metadata import load_embedding_manifest


def _is_empty(dataset: object) -> bool:
    """Return ``True`` for a sized dataset without items."""
    return hasattr(dataset, "__len__") and len(dataset) == 0  # type: ignore[arg-type]


class DISFORDataModule(LightningDataModule):
    def __init__(
        self,
        data_root: str | Path | None,
        patch_size: int | None = None,
        splits_path: str | Path | None = None,
        fold_id: int = 0,
        test_split: Literal["train", "val", "test"] = "test",
        batch_size: int = 128,
        num_workers: int = 4,
        prefetch_factor: int | None = 2,
        persistent_workers: bool = True,
        pin_memory: bool = True,
        sensors: list[str] | None = None,
        dataset_kind: Literal[
            "windowed", "single_image", "full_timeseries", "dense_timeseries"
        ] = "windowed",
        window_years: float = 2.5,
        warmup_years: float = 1.5,
        t_end: int = 200,
        epoch_multiplier: int = 10,
        rebuild_frames: bool = False,
        s2_legacy_cloud_filter: bool = False,
        days_before: int = 15,
        years_context: int = 1,
        days_context: int = 15,
        days_context_before: int | None = None,
        days_context_after: int | None = None,
        yearly_window_closed: Literal["both", "left", "right", "none"] = "both",
        target_sensors: list[str] | None = None,
        match_target_orbit: bool = False,
        image_size: int | None = None,
        s2_interpolation_mode: Literal["bilinear", "bicubic"] = "bilinear",
        cache_sensor_timelines: bool = False,
        shared_embedding_cache: bool = False,
        disturbance_label_id_map: Mapping[int, int] | None = None,
        disturbance_class_name_map: Mapping[int | str, str] | None = None,
        num_disturbance_classes: int | None = None,
        revegetalisation_label_id_map: Mapping[int, int] | None = None,
        no_disturbance_class_id: int | None = None,
        ignored_label_codes: list[int] | None = None,
        filtered_label_codes: list[int] | None = None,
        importance_sampling_alpha: float = 0.0,
        normalization_stats: Mapping[str, Mapping[str, float | Sequence[float]]] | None = None,
        data_transforms: Callable[[Sample], Sample] | None = None,
        rumi_device: str | None = "auto",
    ) -> None:

        super().__init__()
        if no_disturbance_class_id is None:
            raise ValueError("no_disturbance_class_id must be configured.")
        if num_disturbance_classes is not None and num_disturbance_classes <= 0:
            raise ValueError(
                f"num_disturbance_classes must be positive, got {num_disturbance_classes}."
            )
        if (
            num_disturbance_classes is not None
            and no_disturbance_class_id >= num_disturbance_classes
        ):
            raise ValueError(
                "no_disturbance_class_id must be smaller than num_disturbance_classes, "
                f"got {no_disturbance_class_id} and {num_disturbance_classes}."
            )
        if importance_sampling_alpha < 0:
            raise ValueError("importance_sampling_alpha must be non-negative.")

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=True)

        if data_root is None:
            raise ValueError("data_root must point at a dataset root (see docs/data.md).")
        # data transformations
        self.data_root = Path(data_root)
        self.patch_size = patch_size
        # Directory holding the arrays: patches/<patch_size> for the released dataset,
        # the root itself for embedding datasets and legacy Zarr roots.
        self.store_root = resolve_patch_root(self.data_root, patch_size)
        self.s2_legacy_cloud_filter = s2_legacy_cloud_filter
        self.splits_path = (
            Path(splits_path) if splits_path is not None else self.data_root / SPLITS_FILENAME
        )
        self.fold_id = fold_id
        self.test_split = test_split
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers
        self.pin_memory = pin_memory
        configured_sensors = list(SensorType) if sensors is None else sensors
        if "s2_scl" in configured_sensors:
            raise ValueError("s2_scl provides acquisition metadata and cannot be loaded as input.")
        self.sensors = [SensorType(sensor) for sensor in configured_sensors]
        if dataset_kind == "single_image" and len(set(self.sensors)) > 1:
            raise ValueError("dataset_kind='single_image' requires exactly one input sensor.")
        self.dataset_kind = dataset_kind
        self.window_years = window_years
        self.warmup_years = warmup_years
        self.t_end = t_end
        self.epoch_multiplier = epoch_multiplier
        self.rebuild_frames = rebuild_frames
        self.days_before = days_before
        self.years_context = years_context
        self.days_context = days_context
        self.days_context_before = days_context_before
        self.days_context_after = days_context_after
        self.yearly_window_closed = yearly_window_closed
        self.target_sensors = (
            None if target_sensors is None else [SensorType(sensor) for sensor in target_sensors]
        )
        self.match_target_orbit = match_target_orbit
        self.image_size = image_size
        self.s2_interpolation_mode = s2_interpolation_mode
        self.cache_sensor_timelines = cache_sensor_timelines
        self.shared_embedding_cache = shared_embedding_cache
        self.disturbance_label_id_map = (
            None
            if disturbance_label_id_map is None
            else {int(label): int(label_id) for label, label_id in disturbance_label_id_map.items()}
        )
        self.disturbance_class_name_map = (
            {}
            if disturbance_class_name_map is None
            else {int(label_id): str(name) for label_id, name in disturbance_class_name_map.items()}
        )
        self.num_disturbance_classes = num_disturbance_classes
        self.revegetalisation_label_id_map = (
            {}
            if revegetalisation_label_id_map is None
            else {
                int(label): int(label_id)
                for label, label_id in revegetalisation_label_id_map.items()
            }
        )
        self.no_disturbance_class_id = no_disturbance_class_id
        self.ignored_label_codes = frozenset(ignored_label_codes or ())
        self.filtered_label_codes = frozenset(filtered_label_codes or ())
        self.importance_sampling_alpha = importance_sampling_alpha
        self.normalization_stats = normalization_stats
        self.transforms = data_transforms
        self.rumi_device = rumi_device
        self._warned_gpu_workers = False
        if self.rumi_device not in (None, "auto", "cpu") and not is_rumi_dataset(self.store_root):
            raise ValueError(
                f"rumi_device={self.rumi_device!r} requires a Rumi dataset, "
                f"but {self.data_root} is not a Rumi directory."
            )
        self.embedding_manifest = load_embedding_manifest(self.data_root)
        if self.embedding_manifest is not None:
            embedded_sensors = set(self.embedding_manifest["sensors"])
            missing_sensors = {str(sensor) for sensor in self.sensors} - embedded_sensors
            if missing_sensors:
                raise ValueError(
                    f"Embedding dataset does not contain sensors {sorted(missing_sensors)}."
                )
            if normalization_stats is not None:
                raise ValueError("Physical normalization must be disabled for embedding datasets.")
            if rebuild_frames:
                raise ValueError("Embedding datasets cannot rebuild physical frame metadata.")
        self.labels: pl.DataFrame | None = None
        self.frames: pl.DataFrame | None = None
        self.splits: pl.DataFrame | None = None
        self.data_train: (
            DisforDataset
            | SingleImageDataset
            | FullTimeSeriesDataset
            | DenseTimeSeriesDataset
            | None
        ) = None
        self.data_val: (
            DisforDataset
            | SingleImageDataset
            | FullTimeSeriesDataset
            | DenseTimeSeriesDataset
            | None
        ) = None
        self.data_test: (
            DisforDataset
            | SingleImageDataset
            | FullTimeSeriesDataset
            | DenseTimeSeriesDataset
            | None
        ) = None

        self.batch_size_per_device = batch_size

    def prepare_data(self) -> None:
        """Check the dataset root, or rebuild the frame index of a legacy Zarr root."""
        trainer = getattr(self, "_trainer", None)
        if trainer is not None and not trainer.is_global_zero:
            return

        if not (self.data_root / LABELS_FILENAME).is_file():
            raise FileNotFoundError(
                f"{self.data_root / LABELS_FILENAME} is missing. Fetch the DISFOR labels with "
                f"`python scripts/prepare_labels.py --data-root {self.data_root}`."
            )
        if is_release_root(self.data_root) or is_rumi_dataset(self.store_root):
            if self.rebuild_frames:
                raise ValueError("Only legacy Zarr roots can rebuild their frame index.")
            if not is_release_root(self.data_root):
                # Older RUMI roots still carry the legacy frame index.
                load_frame_index(self.data_root)
            return

        from src.data.components.legacy_zarr import ensure_legacy_frame_index

        sample_ids = load_splits(self.splits_path)["sample_id"].unique().sort().to_list()
        ensure_legacy_frame_index(self.data_root, sample_ids, rebuild=self.rebuild_frames)

    def setup(self, stage: str | None = None) -> None:
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by Lightning before `trainer.fit()`, `trainer.validate()`, `trainer.test()`, and
        `trainer.predict()`, so be careful not to execute things like random split twice! Also, it is called after
        `self.prepare_data()` and there is a barrier in between which ensures that all the processes proceed to
        `self.setup()` once the data is prepared and available for use.

        :param stage: The stage to setup. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`. Defaults to ``None``.
        """
        # Divide batch size by the number of devices.
        if self.trainer is not None:
            if self.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.batch_size // self.trainer.world_size

        # load and split datasets only if not loaded already
        if self.labels is None or self.frames is None or self.splits is None:
            self.labels = load_labels(self.data_root / LABELS_FILENAME)
            if self.disturbance_label_id_map is None:
                raise ValueError(
                    "disturbance_label_id_map must be configured so disturbance labels "
                    "resolve to classifier IDs."
                )
            physical_sensors = {str(sensor) for sensor in self.sensors}
            self.frames = load_frame_index(
                self.data_root, legacy_cloud_filter=self.s2_legacy_cloud_filter
            ).filter(pl.col("sensor").is_in(physical_sensors))
            self.frames = self._restrict_to_stored_samples(self.frames)
            self.splits = load_splits(self.splits_path)

        folds = sorted(self.splits["fold_id"].unique().to_list())
        if self.fold_id not in folds:
            raise ValueError(
                f"fold_id={self.fold_id} is not a fold of {self.splits_path}: {folds}."
            )
        if stage in (None, "fit") and self.data_train is None:
            self.data_train = self._make_dataset("train", training=True)
            if _is_empty(self.data_train):
                raise ValueError(self._empty_split_message("train"))
        if stage in (None, "fit", "validate") and self.data_val is None:
            self.data_val = self._make_dataset("val")
            if _is_empty(self.data_val):
                warnings.warn(self._empty_split_message("val"), stacklevel=2)
        if stage in (None, "test", "predict") and self.data_test is None:
            self.data_test = self._make_dataset(self.test_split)
            if stage == "test" and _is_empty(self.data_test):
                warnings.warn(
                    f"The {self.test_split!r} split of fold {self.fold_id} is empty: the split "
                    "table assigns only train and val. Set test_split=val to test on the "
                    "validation fold.",
                    stacklevel=2,
                )

    def _empty_split_message(self, split: str) -> str:
        return (
            f"The {split} split of fold {self.fold_id} has no sample with data under "
            f"{self.store_root}. Download samples of that split, or choose another fold_id."
        )

    def _restrict_to_stored_samples(self, frames: pl.DataFrame) -> pl.DataFrame:
        """Drop samples whose arrays are not on disk (partial downloads)."""
        store = load_optional_rumi_patch_store(self.store_root)
        if store is None:
            return frames
        if self.embedding_manifest is not None:
            array_names = [str(sensor) for sensor in self.sensors]
        else:
            array_names = [str(array) for sensor in self.sensors for array in SENSOR_ARRAYS[sensor]]
        stored = store.sample_ids_with(array_names)
        restricted = frames.filter(pl.col("sample_id").is_in(stored))
        expected = frames["sample_id"].n_unique()
        found = restricted["sample_id"].n_unique()
        if found == 0:
            raise FileNotFoundError(
                f"No sample under {self.store_root} holds the arrays {array_names}."
            )
        if found < expected:
            warnings.warn(
                f"Using {found} of {expected} samples: the others have no "
                f"{', '.join(array_names)} files under {self.store_root}.",
                stacklevel=2,
            )
        return restricted

    def _make_dataset(
        self, split: str, *, training: bool = False
    ) -> DisforDataset | SingleImageDataset | FullTimeSeriesDataset | DenseTimeSeriesDataset:
        if (
            self.frames is None
            or self.labels is None
            or self.disturbance_label_id_map is None
            or self.splits is None
        ):
            raise RuntimeError("DISFOR metadata must be loaded before creating datasets.")

        split_frames = filter_frames_by_split(
            self.frames,
            self.splits,
            fold_id=self.fold_id,
            split=split,
        )
        if self.dataset_kind == "dense_timeseries":
            return DenseTimeSeriesDataset(
                data_root=self.store_root,
                frames=split_frames,
                labels=self.labels,
                sensors=self.sensors,
                disturbance_label_id_map=self.disturbance_label_id_map,
                revegetalisation_label_id_map=self.revegetalisation_label_id_map,
                no_disturbance_class_id=self.no_disturbance_class_id,
                ignored_label_codes=list(self.ignored_label_codes),
                filtered_label_codes=list(self.filtered_label_codes),
                training=training,
                window_years=self.window_years,
                warmup_years=self.warmup_years,
                t_end=self.t_end,
                epoch_multiplier=self.epoch_multiplier,
                image_size=self.image_size,
                normalization_stats=self.normalization_stats,
                transform=self.transforms,
                s2_interpolation_mode=self.s2_interpolation_mode,
            )
        if self.dataset_kind == "single_image":
            return SingleImageDataset(
                data_root=self.store_root,
                frames=split_frames,
                labels=self.labels,
                disturbance_label_id_map=self.disturbance_label_id_map,
                revegetalisation_label_id_map=self.revegetalisation_label_id_map,
                no_disturbance_class_id=self.no_disturbance_class_id,
                ignored_label_codes=list(self.ignored_label_codes),
                filtered_label_codes=list(self.filtered_label_codes),
                sensors=self.sensors,
                image_size=self.image_size,
                s2_interpolation_mode=self.s2_interpolation_mode,
                normalization_stats=self.normalization_stats,
                transform=self.transforms,
            )
        if self.dataset_kind == "full_timeseries":
            return FullTimeSeriesDataset(
                data_root=self.store_root,
                frames=split_frames,
                labels=self.labels,
                sensors=self.sensors,
                image_size=self.image_size,
                s2_interpolation_mode=self.s2_interpolation_mode,
                normalization_stats=self.normalization_stats,
            )
        if self.dataset_kind != "windowed":
            raise ValueError(f"Unsupported dataset_kind={self.dataset_kind!r}.")

        dataset = DisforDataset(
            data_root=self.store_root,
            frames=split_frames,
            labels=self.labels,
            disturbance_label_id_map=self.disturbance_label_id_map,
            revegetalisation_label_id_map=self.revegetalisation_label_id_map,
            no_disturbance_class_id=self.no_disturbance_class_id,
            ignored_label_codes=list(self.ignored_label_codes),
            filtered_label_codes=list(self.filtered_label_codes),
            sensors=self.sensors,
            days_before=self.days_before,
            years_context=self.years_context,
            days_context=self.days_context,
            days_context_before=self.days_context_before,
            days_context_after=self.days_context_after,
            yearly_window_closed=self.yearly_window_closed,
            target_sensors=self.target_sensors,
            match_target_orbit=self.match_target_orbit,
            image_size=self.image_size,
            s2_interpolation_mode=self.s2_interpolation_mode,
            cache_sensor_timelines=self.cache_sensor_timelines and not self.shared_embedding_cache,
            normalization_stats=self.normalization_stats,
            transform=self.transforms,
        )
        if self.shared_embedding_cache and len(dataset):
            dataset.prepare_shared_embedding_cache()
        return dataset

    def _resolve_rumi_device(self) -> str | None:
        is_rumi = is_rumi_dataset(self.store_root)
        requested = self.rumi_device
        if requested is None or requested == "cpu":
            return None
        if requested == "auto":
            if not is_rumi:
                return None
            trainer = getattr(self, "trainer", None) or getattr(self, "_trainer", None)
            if trainer is not None:
                root_device = getattr(getattr(trainer, "strategy", None), "root_device", None)
                if root_device is not None:
                    return str(root_device) if root_device.type == "cuda" else None
            if not torch.cuda.is_available():
                return None
            return f"cuda:{torch.cuda.current_device()}"
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"rumi_device={requested!r} requested, but CUDA is not available. "
                "Use rumi_device='cpu' or 'auto' for CPU fallback."
            )
        return requested

    def _build_dataloader(
        self,
        dataset: Any,
        *,
        shuffle: bool,
        sampler: WeightedRandomSampler | None = None,
    ) -> DataLoader[Any]:
        effective_device = self._resolve_rumi_device()
        if effective_device is not None:
            if self.num_workers > 4 and not self._warned_gpu_workers:
                warnings.warn(
                    f"Using num_workers={self.num_workers} fetch threads with Rumi GPU decoding "
                    f"({effective_device}); more than 4 threads can hurt throughput due to "
                    "Python GIL and CUDA stream contention.",
                    stacklevel=3,
                )
                self._warned_gpu_workers = True
            return CudaStreamPrefetchLoader(
                dataset=dataset,
                device=effective_device,
                prefetch_batches=max(1, self.prefetch_factor or 1),
                fetch_workers=max(1, self.num_workers),
                batch_size=self.batch_size_per_device,
                collate_fn=self._collate_fn(),
                shuffle=shuffle,
                sampler=sampler,
            )
        loader_cls: type[DataLoader[Any]] = (
            CpuRumiDataLoader if is_rumi_dataset(self.store_root) else DataLoader
        )
        return loader_cls(
            dataset=dataset,
            batch_size=self.batch_size_per_device,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            pin_memory=self.pin_memory,
            collate_fn=self._collate_fn(),
            multiprocessing_context="spawn" if self.num_workers > 0 else None,
            shuffle=shuffle,
            sampler=sampler,
        )

    def train_dataloader(self) -> DataLoader[Any] | CudaStreamPrefetchLoader[Any]:
        """Create and return the train dataloader.

        :return: The train dataloader.
        """
        sampler = self._train_sampler()
        if self.dataset_kind == "dense_timeseries" and (
            self.data_train is None or len(self.data_train) == 0
        ):
            raise RuntimeError(
                "No eligible dense training windows; check duration, t_end, and annotations."
            )
        return self._build_dataloader(
            self.data_train,
            shuffle=sampler is None,
            sampler=sampler,
        )

    def val_dataloader(self) -> DataLoader[Any] | CudaStreamPrefetchLoader[Any]:
        """Create and return the validation dataloader.

        :return: The validation dataloader.
        """
        return self._build_dataloader(self.data_val, shuffle=False)

    def test_dataloader(self) -> DataLoader[Any] | CudaStreamPrefetchLoader[Any]:
        """Create and return the test dataloader.

        :return: The test dataloader.
        """
        return self._build_dataloader(self.data_test, shuffle=False)

    def predict_dataloader(self) -> DataLoader[Any] | CudaStreamPrefetchLoader[Any]:
        """Create and return the prediction dataloader using the test split."""
        return self.test_dataloader()

    def _train_sampler(self) -> WeightedRandomSampler | None:
        if self.importance_sampling_alpha == 0:
            return None
        if self.dataset_kind == "full_timeseries":
            raise RuntimeError(
                "importance_sampling_alpha is only supported by target-frame datasets."
            )
        trainer = getattr(self, "trainer", None) or getattr(self, "_trainer", None)
        if trainer is not None and trainer.world_size > 1:
            raise RuntimeError(
                "importance_sampling_alpha must be 0 when using DDP or multiple devices."
            )
        if self.data_train is None:
            raise RuntimeError("Train dataset must be initialized before creating a sampler.")
        if len(self.data_train) == 0:
            return None
        weights = self.data_train.sampling_weights(self.importance_sampling_alpha)
        return WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True,
        )

    def _collate_fn(self) -> Any:
        if self.dataset_kind == "dense_timeseries":
            return collate_dense_timeseries
        if self.dataset_kind == "full_timeseries":
            return collate_full_timeseries
        if self.dataset_kind == "single_image":
            return collate_single_image
        return collate_disfor
