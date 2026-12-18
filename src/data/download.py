"""Partial downloads of the ODADi dataset from Hugging Face.

Users choose the crop sizes, the sensors and the samples; this module turns the
choice into ``allow_patterns`` for ``huggingface_hub.snapshot_download`` and then
fetches the DISFOR labels with ``prepare_labels``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from src.data.components.layout import (
    PATCH_GEOMETRY_FILENAME,
    PATCHES_DIRNAME,
    RELEASE_ARRAYS,
    RUMI_HEADERS_FILENAME,
    SPLITS_FILENAME,
    TIMELINE_FILENAME,
    validate_patch_size,
)
from src.data.components.sensors import SensorType

DATASET_REPO_ID = "embed2scale/odadi"
# Tables every download includes, whatever the selection.
ROOT_FILES: tuple[str, ...] = (
    "README.md",
    "LICENSE",
    SPLITS_FILENAME,
    PATCH_GEOMETRY_FILENAME,
    TIMELINE_FILENAME,
)


def read_sample_ids(path: str | Path) -> list[int]:
    """Read sample IDs from a text file: one per line or separated by commas or spaces.

    Lines starting with ``#`` are ignored.
    """
    ids: list[int] = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0]
        ids.extend(int(token) for token in line.replace(",", " ").split())
    return ids


def build_allow_patterns(
    sizes: Sequence[int],
    sensors: Iterable[str] = ("s1", "s2"),
    sample_ids: Iterable[int] | None = None,
) -> list[str]:
    """Return the ``allow_patterns`` for one download.

    Args:
        sizes: Crop sizes to fetch (``patches/<size>/...``).
        sensors: ``s1`` and/or ``s2``. ``s2`` covers ``s2_10m``, ``s2_20m``, ``s2_60m``
            and the ``s2_scl`` cloud mask.
        sample_ids: Samples to fetch; ``None`` fetches every sample.

    Returns:
        Patterns for the root tables, each size's header catalog and the arrays.
    """
    parsed_sizes = sorted({validate_patch_size(int(size)) for size in sizes}, reverse=True)
    if not parsed_sizes:
        raise ValueError("Choose at least one patch size.")
    parsed_sensors = [SensorType(sensor) for sensor in dict.fromkeys(sensors)]
    if not parsed_sensors:
        raise ValueError("Choose at least one sensor.")
    ids = None if sample_ids is None else sorted({int(sample_id) for sample_id in sample_ids})
    if ids is not None and not ids:
        raise ValueError("The sample list is empty.")

    arrays = [str(array) for sensor in parsed_sensors for array in RELEASE_ARRAYS[sensor]]
    patterns = list(ROOT_FILES)
    for size in parsed_sizes:
        prefix = f"{PATCHES_DIRNAME}/{size}"
        patterns.append(f"{prefix}/{RUMI_HEADERS_FILENAME}")
        if ids is None:
            patterns.extend(f"{prefix}/*/{array}.rumi" for array in arrays)
        else:
            patterns.extend(
                f"{prefix}/{sample_id}/{array}.rumi" for sample_id in ids for array in arrays
            )
    return patterns


def download(
    data_root: str | Path,
    *,
    sizes: Sequence[int],
    sensors: Iterable[str] = ("s1", "s2"),
    sample_ids: Iterable[int] | None = None,
    revision: str | None = None,
    token: str | bool | None = None,
    max_workers: int = 8,
    labels: bool = True,
) -> Path:
    """Download the selected part of the dataset into ``data_root`` and prepare labels.

    Returns:
        The dataset root.
    """
    from huggingface_hub import snapshot_download

    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
        revision=revision,
        local_dir=root,
        allow_patterns=build_allow_patterns(sizes, sensors, sample_ids),
        token=token,
        max_workers=max_workers,
    )
    if labels:
        from src.data.disfor_labels import prepare_labels

        prepare_labels(root, token=token)
    return root
