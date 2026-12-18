"""Download part or all of the ODADi dataset, then fetch the DISFOR labels.

Choose the crop sizes (252, 132 or 1 pixels around the annotated pixel), the
sensors (s1; s2 = the 10/20/60 m bands plus the scene classification) and the
samples. The root tables (splits, patch geometry, timeline) are always fetched.

Examples:
    # Everything at 132 px
    python scripts/download_data.py --data-root data/odadi --size 132
    # Sentinel-2 only, single annotated pixel, three samples
    python scripts/download_data.py --data-root data/odadi --size 1 --sensors s2 --samples 0 1 2
    # Samples listed in a file, both sensors, two sizes
    python scripts/download_data.py --data-root data/odadi --size 252 132 --samples-file ids.txt
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.download import DATASET_REPO_ID, build_allow_patterns, download, read_sample_ids


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, required=True, help="Local dataset root.")
    parser.add_argument(
        "--size", type=int, nargs="+", required=True, help="Crop size(s): 252, 132 or 1."
    )
    parser.add_argument(
        "--sensors", nargs="+", default=["s1", "s2"], choices=["s1", "s2"], help="Sensors."
    )
    samples = parser.add_mutually_exclusive_group()
    samples.add_argument("--samples", type=int, nargs="+", default=None, help="Sample IDs.")
    samples.add_argument(
        "--samples-file", type=Path, default=None, help="File of sample IDs, one per line."
    )
    parser.add_argument("--revision", default=None, help=f"Revision of {DATASET_REPO_ID}.")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument(
        "--skip-labels", action="store_true", help="Do not fetch the DISFOR labels."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the download patterns and exit."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the download."""
    args = parse_args(argv)
    sample_ids = (
        read_sample_ids(args.samples_file) if args.samples_file is not None else args.samples
    )
    if args.dry_run:
        print("\n".join(build_allow_patterns(args.size, args.sensors, sample_ids)))
        return 0
    root = download(
        args.data_root,
        sizes=args.size,
        sensors=args.sensors,
        sample_ids=sample_ids,
        revision=args.revision,
        max_workers=args.max_workers,
        labels=not args.skip_labels,
    )
    print(f"Dataset ready in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
