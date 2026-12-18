"""Convert the per-sample Zarr stores into the released RUMI dataset layout.

Three steps, each restartable:

1. Convert (default). Reads each store once and writes every size. Run as a SLURM
   array with ``--shard $SLURM_ARRAY_TASK_ID --num-shards $SLURM_ARRAY_TASK_COUNT``.
   Samples already converted for every size are skipped.
2. ``--finalize``. Merges the per-sample records into ``timeline.parquet``,
   ``patch_geometry.parquet``, ``splits.parquet`` and ``patches/<size>/rumi_headers.parquet``.
3. ``--verify``. Decodes every written file and compares it bit for bit with the
   Zarr crop (shardable like step 1).

The source root holds ``patches/<sample_id>.zarr``, ``samples.parquet`` (read only to
check the sample IDs) and ``splits.parquet``. Labels and DISFOR sample metadata are
never copied. Needs the optional zarr group: ``uv sync --group zarr``.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.components.layout import DEFAULT_PATCH_SIZES
from src.data.components.release_convert import (
    ConvertConfig,
    check_input_ids,
    convert,
    default_work_dir,
    finalize,
    shard_sample_ids,
    verify_sample,
)
from src.data.components.rumi_store import DEFAULT_RUMI_RECIPE, DEFAULT_RUMI_TILE_SIZE
from src.data.disfor_labels import disfor_sample_ids


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", type=Path, required=True, help="Zarr dataset root.")
    parser.add_argument("--output", type=Path, required=True, help="Release dataset root.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Per-sample records (default: <output>.convert_state, beside the output).",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_PATCH_SIZES),
        help="Crop sizes in 10 m pixels: 1 or multiples of 12 up to 252 (default: 252 132 1).",
    )
    parser.add_argument(
        "--disfor-dir",
        type=Path,
        default=None,
        help="Directory with the pinned DISFOR files; downloaded from Hugging Face if omitted.",
    )
    parser.add_argument(
        "--only",
        type=int,
        nargs="+",
        default=None,
        help="Convert only these sample IDs (trials). Finalize then covers only them.",
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_RUMI_TILE_SIZE)
    parser.add_argument("--recipe", default=DEFAULT_RUMI_RECIPE)
    parser.add_argument(
        "--overwrite", action="store_true", help="Convert samples again even if done."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--finalize", action="store_true", help="Write the root tables.")
    mode.add_argument("--verify", action="store_true", help="Compare outputs with Zarr.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run one step and return the process exit code."""
    args = parse_args(argv)
    config = ConvertConfig(
        source_root=args.source.expanduser().resolve(),
        output_root=args.output.expanduser().resolve(),
        work_dir=(args.work_dir or default_work_dir(args.output)).expanduser().resolve(),
        sizes=tuple(args.sizes),
        tile_size=args.tile_size,
        recipe=args.recipe,
        num_threads=args.num_threads,
    )
    expected = disfor_sample_ids(source_dir=args.disfor_dir)
    sample_ids = check_input_ids(config.source_root, expected, only=args.only)

    if args.finalize:
        report = finalize(config, sample_ids)
        print(json.dumps(report, indent=2))
        return 0

    shard = shard_sample_ids(sample_ids, args.shard, args.num_shards)
    start = time.perf_counter()
    if args.verify:
        errors: list[str] = []
        for index, sample_id in enumerate(shard, start=1):
            sample_errors = verify_sample(config, sample_id)
            errors.extend(sample_errors)
            status = "ok" if not sample_errors else f"{len(sample_errors)} errors"
            print(f"[{index}/{len(shard)}] verify {sample_id}: {status}", flush=True)
        report_path = config.work_dir / "verify" / f"shard_{args.shard:03d}.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps({"samples": shard, "errors": errors}, indent=2) + "\n")
        print(f"Verified {len(shard)} samples, {len(errors)} errors -> {report_path}")
        return 1 if errors else 0

    def _progress(sample_id: int, record: dict[str, object]) -> None:
        elapsed = time.perf_counter() - start
        print(f"converted {sample_id} {record['frames']} ({elapsed:.0f} s)", flush=True)

    convert(config, shard, overwrite=args.overwrite, progress=_progress)
    print(f"Converted {len(shard)} samples into {config.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
