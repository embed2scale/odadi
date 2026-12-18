from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.saved_prediction_eval import (
    DEFAULT_HORIZONS_DAYS,
    DEFAULT_LABEL_MAPPING_CONFIG,
    evaluation_rows_for_files,
    load_label_mapping_config,
    load_official_labels,
    load_official_s2_frames,
    load_split_sample_ids,
)


def main() -> None:
    """Evaluate saved prediction parquet files from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Saved prediction parquet files to evaluate.",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=list(DEFAULT_HORIZONS_DAYS),
        help="Detection horizons in days. Default: 14 30 60 365.",
    )
    parser.add_argument(
        "--binary-threshold",
        type=float,
        default=0.5,
        help="Decision threshold for disturbance predictions (binary and hierarchical multiclass) when detection flags are not used.",
    )
    parser.add_argument(
        "--no-prefer-detection-flag",
        action="store_false",
        dest="prefer_detection_flag",
        help="Use probability thresholding even when a known baseline detection flag column exists.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "odadi",
        help="Dataset root containing official labels.parquet.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="val",
        help="Dataset split defining the full evaluation cohort. Default: val.",
    )
    parser.add_argument(
        "--fold-id",
        type=int,
        default=0,
        help="Cross-validation fold used to resolve the evaluation cohort. Default: 0.",
    )
    parser.add_argument(
        "--label-mapping-config",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_LABEL_MAPPING_CONFIG,
        help="Label mapping config used to resolve official labels.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional .json or .parquet path for the evaluation summary.",
    )
    parser.add_argument(
        "--print-format",
        choices=("records", "table", "csv"),
        default="records",
        help=(
            "Console output format. 'records' prints every metric in readable per-file blocks; "
            "'csv' is complete and machine-readable."
        ),
    )
    args = parser.parse_args()
    labels = load_official_labels(args.data_root)
    s2_frames = load_official_s2_frames(args.data_root)
    label_mapping = load_label_mapping_config(args.label_mapping_config)
    evaluation_sample_ids = load_split_sample_ids(
        args.data_root,
        split=args.split,
        fold_id=args.fold_id,
    )

    summary = evaluation_rows_for_files(
        tuple(args.paths),
        labels=labels,
        s2_frames=s2_frames,
        label_mapping=label_mapping,
        horizons_days=tuple(args.horizons),
        binary_probability_threshold=args.binary_threshold,
        prefer_detection_flag=args.prefer_detection_flag,
        evaluation_sample_ids=evaluation_sample_ids,
    )
    print_summary(summary, print_format=args.print_format)
    if args.output is not None:
        write_summary(summary, args.output)


def write_summary(summary: pl.DataFrame, output: Path) -> None:
    """Write an evaluation summary as JSON or Parquet based on its suffix."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".json":
        output.write_text(
            json.dumps(summary.to_dicts(), indent=2),
            encoding="utf-8",
        )
    elif output.suffix == ".parquet":
        summary.write_parquet(output)
    else:
        raise ValueError(f"Evaluation output must end in .json or .parquet: {output}")


def print_summary(summary: pl.DataFrame, *, print_format: str = "records") -> None:
    """Print an evaluation summary without silently truncating result columns."""
    if print_format == "records":
        for row_index, row in enumerate(summary.iter_rows(named=True), start=1):
            path = row.get("path", f"row_{row_index}")
            print(f"[{row_index}] {path}")
            for name, value in row.items():
                if name == "path":
                    continue
                print(f"  {name}: {_format_value(value)}")
            if row_index < summary.height:
                print()
        return
    if print_format == "csv":
        nested_columns = [name for name, dtype in summary.schema.items() if dtype.is_nested()]
        csv_summary = summary.with_columns(
            pl.Series(
                name, [json.dumps(value) for value in summary[name].to_list()], dtype=pl.String
            )
            for name in nested_columns
        )
        csv_summary.write_csv(sys.stdout)
        return
    if print_format != "table":
        raise ValueError(f"Unsupported print format: {print_format!r}.")

    with pl.Config(
        tbl_cols=-1,
        tbl_rows=-1,
        tbl_width_chars=240,
        fmt_str_lengths=120,
    ):
        print(summary)


def _format_value(value: object) -> str:
    if value is None:
        return "null"
    return str(value)


if __name__ == "__main__":
    main()
