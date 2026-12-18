"""Fetch the DISFOR annotations and write them into an ODADi dataset root.

Downloads only ``labels.parquet``, ``samples.parquet`` and ``classes.json`` from the
DISFOR Hugging Face repository at a pinned commit (tag 0.2.1), checks their SHA-256,
converts the labels to the flat schema the loaders read and writes the three files
into the dataset root. The ODADi dataset does not redistribute these annotations.

Example:
    python scripts/prepare_labels.py --data-root data/odadi
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.disfor_labels import DISFOR_REPO_ID, DISFOR_REVISION, prepare_labels


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and write the label files."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, required=True, help="ODADi dataset root.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Directory already holding the three DISFOR files (skips the download).",
    )
    parser.add_argument("--cache-dir", type=Path, default=None, help="Hugging Face cache.")
    args = parser.parse_args(argv)
    outputs = prepare_labels(args.data_root, source_dir=args.source_dir, cache_dir=args.cache_dir)
    print(f"DISFOR annotations from {DISFOR_REPO_ID}@{DISFOR_REVISION}:")
    for path in outputs.values():
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
