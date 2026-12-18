from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from src.data.components.rumi_store import RumiSampleGroup, load_optional_rumi_patch_store

if TYPE_CHECKING:
    import zarr

type PatchGroup = RumiSampleGroup | zarr.Group


@contextmanager
def open_patch_group(
    store_root: str | Path,
    sample_id: int,
) -> Iterator[PatchGroup]:
    """Open one sample's arrays from a patch store root.

    ``store_root`` holds either a RUMI header catalog (``rumi_headers.parquet``,
    e.g. ``<data_root>/patches/<size>``) or, for older roots, Zarr stores under
    ``patches/``. Zarr is imported only in the second case.
    """
    rumi_store = load_optional_rumi_patch_store(store_root)
    if rumi_store is not None:
        yield rumi_store.sample_group(sample_id)
        return
    from src.data.components.legacy_zarr import open_zarr_group

    with open_zarr_group(store_root, sample_id) as group:
        yield group
