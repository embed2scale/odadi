from __future__ import annotations

import os
import queue
import threading
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import polars as pl
import rumi
import torch
from jaxtyping import Float
from torch import Tensor
from torch.utils.data import DataLoader

from src.data.components.layout import RUMI_HEADERS_FILENAME
from src.data.components.sensors import SensorType, SensorWithGSD
from src.data.embeddings.metadata import (
    EMBEDDING_DATASET_FORMAT,
    load_embedding_manifest,
)

RUMI_FRAME_PATTERN = "t b (row h) (col w) -> row col t b (h w)"
RUMI_EMBEDDING_FRAME_PATTERN = "t b (row h) (col w) -> row col (h w t b)"
DEFAULT_RUMI_RECIPE = "planar>zigzag>pfor"
DEFAULT_RUMI_EMBEDDING_RECIPE = "planar>zigzag>lanes"
DEFAULT_RUMI_TILE_SIZE = 64

_THREAD_LOCAL_DEVICE = threading.local()
_THREAD_LOCAL_GENERATOR = threading.local()
_BatchT = TypeVar("_BatchT")


@contextmanager
def use_rumi_device(device: str | torch.device | None) -> Iterator[None]:
    """Temporarily set the default Rumi decode device for the current thread."""
    previous = getattr(_THREAD_LOCAL_DEVICE, "device", None)
    _THREAD_LOCAL_DEVICE.device = None if device is None else str(device)
    try:
        yield
    finally:
        _THREAD_LOCAL_DEVICE.device = previous


@contextmanager
def use_fetch_generator(generator: torch.Generator | None) -> Iterator[None]:
    """Temporarily set the deterministic CPU RNG generator for the current fetch thread."""
    previous = getattr(_THREAD_LOCAL_GENERATOR, "generator", None)
    _THREAD_LOCAL_GENERATOR.generator = generator
    try:
        yield
    finally:
        _THREAD_LOCAL_GENERATOR.generator = previous


def current_fetch_generator() -> torch.Generator | None:
    """Return the active per-item fetch RNG generator, if any."""
    return getattr(_THREAD_LOCAL_GENERATOR, "generator", None)


def _resolve_rumi_device(device: str | None) -> str | None:
    if device is not None:
        return None if device == "cpu" else device
    thread_device = getattr(_THREAD_LOCAL_DEVICE, "device", None)
    if thread_device:
        return None if thread_device == "cpu" else str(thread_device)
    env_device = os.environ.get("RUMI_DEVICE") or None
    return None if env_device == "cpu" else env_device


def _force_cpu_rumi_worker_init(_worker_id: int) -> None:
    """Force spawned CPU DataLoader workers to ignore any inherited GPU RUMI_DEVICE."""
    os.environ["RUMI_DEVICE"] = "cpu"


class _ChainedCpuRumiWorkerInit:
    """Picklable worker init wrapper that forces CPU Rumi before running a user hook."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def __call__(self, worker_id: int) -> None:
        _force_cpu_rumi_worker_init(worker_id)
        self.inner(worker_id)


class CpuRumiDataLoader(DataLoader[_BatchT]):
    """DataLoader subclass that enforces CPU Rumi decoding even if ``RUMI_DEVICE`` is set."""

    def __init__(self, dataset: Any, **dataloader_kwargs: Any) -> None:
        if dataloader_kwargs.get("num_workers", 0) > 0:
            existing_init = dataloader_kwargs.get("worker_init_fn")
            dataloader_kwargs["worker_init_fn"] = (
                _force_cpu_rumi_worker_init
                if existing_init is None
                else _ChainedCpuRumiWorkerInit(existing_init)
            )
        super().__init__(dataset, **dataloader_kwargs)

    def __iter__(self) -> Iterator[_BatchT]:
        with use_rumi_device("cpu"):
            base_iter = super().__iter__()
        while True:
            try:
                with use_rumi_device("cpu"):
                    batch = next(base_iter)
            except StopIteration:
                return
            yield batch


def _record_stream_tree(obj: Any, stream: torch.cuda.Stream) -> None:
    """Call ``record_stream`` on every CUDA tensor inside a nested batch."""
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
        return
    if is_dataclass(obj) and not isinstance(obj, type):
        for field in fields(obj):
            _record_stream_tree(getattr(obj, field.name), stream)
        return
    if isinstance(obj, Mapping):
        for value in obj.values():
            _record_stream_tree(value, stream)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _record_stream_tree(item, stream)


def _move_batch_to_device(obj: Any, device: torch.device) -> Any:
    """Asynchronously move any remaining CPU tensors in a nested batch to ``device``.

    Pins pageable CPU tensors before ``non_blocking=True`` so CUDA H2D copies
    stay asynchronous on the prefetch stream instead of stalling the default stream.
    """
    if isinstance(obj, torch.Tensor):
        if obj.device == device:
            return obj
        if obj.device.type == "cpu" and not obj.is_pinned():
            obj = obj.pin_memory()
        return obj.to(device, non_blocking=True)
    if is_dataclass(obj) and not isinstance(obj, type):
        updates: dict[str, Any] = {}
        changed = False
        for field in fields(obj):
            value = getattr(obj, field.name)
            moved = _move_batch_to_device(value, device)
            if moved is not value:
                updates[field.name] = moved
                changed = True
        return replace(obj, **updates) if changed else obj
    if isinstance(obj, dict):
        return {k: _move_batch_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_batch_to_device(item, device) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_move_batch_to_device(item, device) for item in obj)
    return obj


class CudaStreamPrefetchLoader(DataLoader[_BatchT]):
    """Lightning-compatible ``DataLoader`` with CUDA-stream prefetching for Rumi.

    Subclasses ``torch.utils.data.DataLoader`` so PyTorch Lightning injects
    ``DistributedSampler`` and prediction index tracking normally. Runs batch
    fetching, GPU decompression, S2 upsampling, collation, and pinned async
    metadata H2D transfer on a background thread inside a dedicated
    ``torch.cuda.Stream`` so data preparation overlaps with model compute.
    """

    def __init__(
        self,
        dataset: Any,
        *,
        device: str | torch.device = "cuda:0",
        prefetch_batches: int = 1,
        fetch_workers: int = 4,
        **dataloader_kwargs: Any,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CudaStreamPrefetchLoader requires CUDA to be available.")
        if prefetch_batches <= 0:
            raise ValueError(f"prefetch_batches must be positive, got {prefetch_batches}.")
        if fetch_workers <= 0:
            raise ValueError(f"fetch_workers must be positive, got {fetch_workers}.")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"Expected a CUDA device, got {device!r}.")
        self.prefetch_batches = prefetch_batches
        self.fetch_workers = fetch_workers
        dataloader_kwargs["num_workers"] = 0
        dataloader_kwargs["pin_memory"] = False
        dataloader_kwargs.pop("prefetch_factor", None)
        dataloader_kwargs.pop("persistent_workers", None)
        dataloader_kwargs.pop("multiprocessing_context", None)
        super().__init__(dataset, **dataloader_kwargs)

    def __iter__(self) -> Iterator[_BatchT]:
        batch_queue: queue.Queue[tuple[_BatchT, torch.cuda.Event] | BaseException | None] = (
            queue.Queue(maxsize=self.prefetch_batches)
        )
        stop_event = threading.Event()
        prefetch_stream = torch.cuda.Stream(device=self.device)
        # Snapshot one seed on the consumer thread so background threads never
        # touch the global CPU RNG used by the model and stay deterministic.
        iter_seed = int(torch.randint(0, 2**63 - 1, ()).item())
        batch_sampler = self.batch_sampler
        use_thread_pool = (
            batch_sampler is not None
            and self.fetch_workers > 1
            and (self.batch_size is None or self.batch_size > 1)
        )

        def _put(item: tuple[_BatchT, torch.cuda.Event] | BaseException | None) -> bool:
            while not stop_event.is_set():
                try:
                    batch_queue.put(item, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def _fetch_item(args: tuple[int, int]) -> Any:
            index, item_seed = args
            gen = torch.Generator()
            gen.manual_seed(item_seed)
            with (
                torch.cuda.device(self.device),
                torch.cuda.stream(prefetch_stream),
                use_rumi_device(self.device),
                use_fetch_generator(gen),
            ):
                return self.dataset[index]

        def _iter_batches() -> Iterator[_BatchT]:
            seed_gen = torch.Generator()
            seed_gen.manual_seed(iter_seed)
            if not use_thread_pool:
                with use_fetch_generator(seed_gen):
                    yield from super(CudaStreamPrefetchLoader, self).__iter__()
                return
            assert batch_sampler is not None
            collate_fn = self.collate_fn
            assert collate_fn is not None
            max_workers = (
                min(self.fetch_workers, self.batch_size)
                if self.batch_size is not None
                else self.fetch_workers
            )
            with ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="rumi-fetch"
            ) as pool:
                for indices in batch_sampler:
                    if stop_event.is_set():
                        break
                    item_seeds = torch.randint(
                        0, 2**63 - 1, (len(indices),), generator=seed_gen
                    ).tolist()
                    tasks = list(zip(indices, item_seeds, strict=True))
                    if len(tasks) <= 1:
                        items = [_fetch_item(t) for t in tasks]
                    else:
                        items = list(pool.map(_fetch_item, tasks))
                    yield collate_fn(items)

        def _producer() -> None:
            try:
                with (
                    torch.cuda.device(self.device),
                    torch.cuda.stream(prefetch_stream),
                    use_rumi_device(self.device),
                ):
                    for batch in _iter_batches():
                        if stop_event.is_set():
                            break
                        gpu_batch = _move_batch_to_device(batch, self.device)
                        ready_event = torch.cuda.Event()
                        ready_event.record(prefetch_stream)
                        if not _put((gpu_batch, ready_event)):
                            break
            except BaseException as exc:  # pragma: no cover - propagated to consumer
                _put(exc)
            finally:
                _put(None)

        worker = threading.Thread(target=_producer, daemon=True, name="rumi-cuda-prefetch")
        worker.start()
        try:
            while True:
                item = batch_queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                batch, ready_event = item
                consumer_stream = torch.cuda.current_stream(self.device)
                consumer_stream.wait_event(ready_event)
                _record_stream_tree(batch, consumer_stream)
                yield batch
        finally:
            stop_event.set()
            while True:
                try:
                    batch_queue.get_nowait()
                except queue.Empty:
                    break
            worker.join(timeout=5.0)


RUMI_HEADERS_SCHEMA: dict[str, pl.DataType] = {
    "sample_id": pl.Int64,
    "array_name": pl.String,
    "rel_path": pl.String,
    "header": pl.Binary,
    "shape_t": pl.Int64,
    "shape_b": pl.Int64,
    "shape_h": pl.Int64,
    "shape_w": pl.Int64,
}


@dataclass(frozen=True, slots=True)
class RumiArrayEntry:
    """In-memory catalog entry for one Rumi temporal cube."""

    path: str
    header: bytes
    shape: tuple[int, int, int, int]


class RumiSampleGroup(Mapping[str, RumiArrayEntry]):
    """Per-sample view over Rumi arrays with a mapping lookup interface."""

    def __init__(
        self,
        arrays: Mapping[str, RumiArrayEntry],
        *,
        attrs: Mapping[str, Any] | None = None,
    ) -> None:
        self._arrays = dict(arrays)
        self.attrs: dict[str, Any] = dict(attrs) if attrs is not None else {}

    def __getitem__(self, key: str) -> RumiArrayEntry:
        return self._arrays[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._arrays)

    def __len__(self) -> int:
        return len(self._arrays)


class RumiPatchStore:
    """In-memory catalog of Rumi headers for one patch store directory.

    The directory holds ``rumi_headers.parquet`` whose ``rel_path`` entries are
    relative to it: ``<data_root>/patches/<size>`` for the released dataset, or the
    root of a precomputed embedding dataset. Arrays whose file is absent (a partial
    download) are left out of the catalog.

    Stores only file paths, compact binary headers, and array shapes so no file
    handles are held and instances pickle cheaply across DataLoader workers.
    """

    def __init__(self, data_root: str | Path) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        headers_path = self.data_root / RUMI_HEADERS_FILENAME
        if not headers_path.is_file():
            raise FileNotFoundError(f"Rumi header catalog not found: {headers_path}")

        table = pl.read_parquet(headers_path)
        missing = set(RUMI_HEADERS_SCHEMA) - set(table.columns)
        if missing:
            raise ValueError(
                f"Rumi header catalog {headers_path} is missing columns: {sorted(missing)}."
            )

        group_attrs: dict[str, Any] = {}
        if load_embedding_manifest(self.data_root) is not None:
            group_attrs["data_kind"] = EMBEDDING_DATASET_FORMAT

        grouped: dict[int, dict[str, RumiArrayEntry]] = {}
        self.missing_files = 0
        for row in table.iter_rows(named=True):
            sample_id = int(row["sample_id"])
            array_name = str(row["array_name"])
            rel_path = str(row["rel_path"])
            path = self.data_root / rel_path
            if rel_path and not path.is_file():
                self.missing_files += 1
                continue
            entry = RumiArrayEntry(
                path=str(path),
                header=bytes(row["header"]),
                shape=(
                    int(row["shape_t"]),
                    int(row["shape_b"]),
                    int(row["shape_h"]),
                    int(row["shape_w"]),
                ),
            )
            grouped.setdefault(sample_id, {})[array_name] = entry

        self._samples: dict[int, RumiSampleGroup] = {
            sample_id: RumiSampleGroup(arrays, attrs=group_attrs)
            for sample_id, arrays in grouped.items()
        }

    def sample_group(self, sample_id: int) -> RumiSampleGroup:
        """Return the ``RumiSampleGroup`` for ``sample_id``."""
        try:
            return self._samples[int(sample_id)]
        except KeyError as error:
            raise KeyError(
                f"Sample {sample_id} not found in Rumi catalog at {self.data_root}."
            ) from error

    @property
    def sample_ids(self) -> list[int]:
        """Return sorted sample identifiers stored in this catalog."""
        return sorted(self._samples)

    def sample_ids_with(self, array_names: Sequence[str]) -> list[int]:
        """Return sorted sample identifiers whose files hold every array in ``array_names``."""
        wanted = [str(name) for name in array_names]
        return sorted(
            sample_id
            for sample_id, group in self._samples.items()
            if all(name in group for name in wanted)
        )


def is_rumi_dataset(data_root: str | Path) -> bool:
    """Return ``True`` when ``data_root`` contains a Rumi header catalog."""
    return (Path(data_root) / RUMI_HEADERS_FILENAME).is_file()


@lru_cache(maxsize=32)
def _cached_rumi_patch_store(resolved_root: str) -> RumiPatchStore | None:
    root = Path(resolved_root)
    if not (root / RUMI_HEADERS_FILENAME).is_file():
        return None
    return RumiPatchStore(root)


def load_optional_rumi_patch_store(data_root: str | Path) -> RumiPatchStore | None:
    """Return a cached ``RumiPatchStore`` if ``data_root`` is a Rumi dataset."""
    return _cached_rumi_patch_store(str(Path(data_root).expanduser().resolve()))


def clear_rumi_store_cache() -> None:
    """Clear the process-local cache of loaded Rumi header catalogs."""
    _cached_rumi_patch_store.cache_clear()


def load_rumi_array(
    patch_store: RumiSampleGroup,
    *,
    array_name: SensorWithGSD | SensorType | str,
    time_indices: list[int] | None,
    image_size: int | None = None,
    device: str | None = None,
    dtype: torch.dtype | None = torch.float32,
) -> Float[Tensor, "t c h w"]:  # noqa: F722
    """Load selected time steps and optional center crop from one Rumi cube.

    Args:
        patch_store: Sample Rumi group holding array headers and paths.
        array_name: Concrete sensor or embedding array to read.
        time_indices: Time step indices to read from the Rumi cube, or ``None`` to
            read the entire timeline.
        image_size: Optional native-resolution center crop size.
        device: Optional Rumi target device (e.g. ``"cuda:0"`` or ``"cpu"``).
            When omitted, resolves the active thread-local device from
            ``use_rumi_device`` and then ``RUMI_DEVICE`` (defaulting to CPU).
        dtype: Output tensor dtype. Pass ``None`` to preserve the stored dtype
            (e.g. ``float16`` for precomputed embeddings).

    Returns:
        Tensor with shape ``(time, channel, height, width)``.
    """
    name = str(array_name)
    if name not in patch_store:
        raise KeyError(f"Sample Rumi store is missing required sensor array {name!r}.")
    entry = patch_store[name]
    _, channels, height, width = entry.shape

    if image_size is None:
        window: tuple[int, int, int, int] | None = None
        crop_h, crop_w = height, width
    else:
        if image_size <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}.")
        if image_size > height or image_size > width:
            raise ValueError(
                f"image_size {image_size} exceeds spatial shape {(height, width)!r} "
                f"for sensor array {name!r}."
            )
        top = height // 2 - image_size // 2
        left = width // 2 - image_size // 2
        window = (top, left, image_size, image_size)
        crop_h = crop_w = image_size

    resolved_device = _resolve_rumi_device(device)

    if time_indices is not None and not time_indices:
        return torch.empty(
            (0, channels, crop_h, crop_w),
            dtype=torch.float32 if dtype is None else dtype,
            device=resolved_device,
        )

    if entry.shape[0] == 0 or not entry.header:
        if time_indices is None:
            return torch.empty(
                (0, channels, crop_h, crop_w),
                dtype=torch.float32 if dtype is None else dtype,
                device=resolved_device,
            )
        raise IndexError(
            f"Requested frame indices {time_indices!r} from empty Rumi array {name!r}."
        )

    tensor = rumi.read(
        entry.path,
        entry.header,
        time=time_indices,
        window=window,
        pattern="t b y x",
        framework="torch",
        device=resolved_device,
    )
    return tensor if dtype is None else tensor.to(dtype)


def write_rumi_embedding_cube(
    path: Path,
    *,
    cube: np.ndarray,
    dates: Sequence[date],
    tile_size: int = DEFAULT_RUMI_TILE_SIZE,
    recipe: str = DEFAULT_RUMI_EMBEDDING_RECIPE,
    pool: ThreadPoolExecutor | None = None,
) -> bytes:
    """Compress and write one ``(T, C, H, W)`` embedding cube to a Rumi file.

    Uses ``t b (row h) (col w) -> row col (h w t b)`` so center-token (``1x1``)
    and small spatial-neighborhood embeddings pack into a single GeoZL frame per
    spatial tile instead of one frame per ``(time, channel)`` slice.

    Args:
        path: Output ``.rumi`` file path.
        cube: Contiguous 4-D floating-point array with shape ``(T, C, H, W)``.
        dates: Non-decreasing acquisition dates aligned with axis 0 of ``cube``.
        tile_size: Spatial tile size in embedding-grid cells.
        recipe: GeoZL compression recipe.
        pool: Optional thread pool for compressing multi-tile frames.

    Returns:
        Compact binary Rumi header for catalog indexing.
    """
    if cube.ndim != 4:
        raise ValueError(f"Embedding cube must be 4-D (T, C, H, W), got shape {cube.shape!r}.")
    if cube.shape[0] == 0:
        raise ValueError("Cannot write an empty embedding cube to Rumi.")
    if len(dates) != cube.shape[0]:
        raise ValueError(f"Expected {cube.shape[0]} dates for embedding cube, got {len(dates)}.")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}.")

    contiguous = np.ascontiguousarray(cube)
    frames = rumi.frames(contiguous, RUMI_EMBEDDING_FRAME_PATTERN, tile_size=tile_size)

    if pool is None or len(frames) <= 1:
        graphs: dict[tuple[int, ...], rumi.geozl.Graph] = {}
        for frame in frames:
            graph = graphs.get(frame.shape)
            if graph is None:
                graph = graphs[frame.shape] = rumi.geozl.graph(frame.data, recipe)
            frame.compressed = rumi.geozl.compress(frame.data, graph=graph)
    else:
        thread_local = threading.local()

        def _compress(index: int) -> tuple[int, bytes]:
            frame = frames[index]
            local_graphs: dict[tuple[int, ...], rumi.geozl.Graph] = (
                thread_local.__dict__.setdefault("graphs", {})
            )
            graph = local_graphs.get(frame.shape)
            if graph is None:
                graph = local_graphs[frame.shape] = rumi.geozl.graph(frame.data, recipe)
            return index, rumi.geozl.compress(frame.data, graph=graph)

        for index, payload in pool.map(_compress, range(len(frames))):
            frames[index].compressed = payload

    return rumi.write(
        path,
        frames,
        bands=[f"e{i}" for i in range(contiguous.shape[1])],
        time=list(dates),
    )


def write_rumi_cube(
    path: Path,
    *,
    cube: np.ndarray,
    bands: Sequence[str],
    dates: Sequence[date],
    crs: str | int | None = None,
    transform: Sequence[float] | None = None,
    tile_size: int = DEFAULT_RUMI_TILE_SIZE,
    recipe: str = DEFAULT_RUMI_RECIPE,
    pool: ThreadPoolExecutor | None = None,
) -> bytes:
    """Compress and write one physical ``(T, B, H, W)`` cube to a Rumi file.

    Frames follow ``t b (row h) (col w) -> row col t b (h w)``: one GeoZL frame per
    time step, band and spatial tile, so time and window reads touch only the
    needed frames.

    Returns:
        Compact binary Rumi header for catalog indexing.
    """
    if cube.ndim != 4:
        raise ValueError(f"Cube must be 4-D (T, B, H, W), got shape {cube.shape!r}.")
    if cube.shape[0] == 0:
        raise ValueError("Cannot write an empty cube to Rumi.")
    if len(dates) != cube.shape[0]:
        raise ValueError(f"Expected {cube.shape[0]} dates, got {len(dates)}.")
    if len(bands) != cube.shape[1]:
        raise ValueError(f"Expected {cube.shape[1]} band names, got {len(bands)}.")
    if (crs is None) != (transform is None):
        raise ValueError("crs and transform must be given together.")

    frames = rumi.frames(np.ascontiguousarray(cube), RUMI_FRAME_PATTERN, tile_size=tile_size)
    thread_local = threading.local()

    def _compress(index: int) -> tuple[int, bytes]:
        frame = frames[index]
        graphs: dict[tuple[int, ...], rumi.geozl.Graph] = thread_local.__dict__.setdefault(
            "graphs", {}
        )
        graph = graphs.get(frame.shape)
        if graph is None:
            graph = graphs[frame.shape] = rumi.geozl.graph(frame.data, recipe)
        return index, rumi.geozl.compress(frame.data, graph=graph)

    results = (
        map(_compress, range(len(frames)))
        if pool is None
        else pool.map(_compress, range(len(frames)))
    )
    for index, payload in results:
        frames[index].compressed = payload

    write_kwargs: dict[str, Any] = {"bands": list(bands), "time": list(dates)}
    if crs is not None and transform is not None:
        write_kwargs["crs"] = crs
        write_kwargs["transform"] = tuple(float(value) for value in transform)
    return rumi.write(path, frames, **write_kwargs)
