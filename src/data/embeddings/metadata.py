from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EMBEDDING_DATASET_FORMAT = "disfor-embeddings"
EMBEDDING_FORMAT_VERSION = 2
EMBEDDING_MANIFEST_NAME = "embedding_manifest.json"


def load_embedding_manifest(dataset_root: str | Path) -> dict[str, Any] | None:
    """Load an embedding manifest when ``dataset_root`` is a derived dataset."""
    path = Path(dataset_root) / EMBEDDING_MANIFEST_NAME
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict):
        raise TypeError(f"Embedding manifest must contain a mapping: {path}.")
    if manifest.get("format") != EMBEDDING_DATASET_FORMAT:
        raise ValueError(f"Unsupported embedding dataset format in {path}.")
    if manifest.get("format_version") != EMBEDDING_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported embedding format version {manifest.get('format_version')!r} in {path}."
        )
    return manifest
