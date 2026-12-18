from typing import Literal

import polars as pl

from src.data.components.layout import FRAME_COLUMNS, FRAME_SCHEMA

__all__ = [
    "CORE_FRAME_COLUMNS",
    "FRAME_COLUMNS",
    "FRAME_SCHEMA",
    "ensure_frame_columns",
    "get_selectable_frames",
]

CORE_FRAME_COLUMNS = ("sample_id", "sensor", "date", "t")


def ensure_frame_columns(frames: pl.DataFrame) -> pl.DataFrame:
    """Add nullable acquisition metadata to a frame index and order its columns."""
    missing_core = set(CORE_FRAME_COLUMNS) - set(frames.columns)
    if missing_core:
        names = ", ".join(sorted(missing_core))
        raise ValueError(f"Frame index is missing required columns: {names}.")

    additions: list[pl.Expr] = []
    if "orbit" not in frames.columns:
        additions.append(pl.lit(None, dtype=pl.Int64).alias("orbit"))
    if "direction" not in frames.columns:
        additions.append(pl.lit(None, dtype=pl.String).alias("direction"))
    if additions:
        frames = frames.with_columns(additions)
    return frames.select(list(FRAME_COLUMNS))


def get_selectable_frames(
    frames: pl.DataFrame,
    labels: pl.DataFrame,
    *,
    days_before: int,
    years_context: int,
    days_context_before: int,
    days_context_after: int,
    yearly_window_closed: Literal["both", "left", "right", "none"],
) -> pl.DataFrame:
    """Filter frames to target dates whose loaded context windows contain images.

    A frame is selectable when:
    - its date is inside the sample annotation range and, when ``days_before``
      is positive, its recent window ``[date - days_before, date]`` contains
      at least one frame other than the target frame itself;
    - for every ``i`` in ``1..years_context``, the yearly context window
      ``[center - days_context_before, center + days_context_after]`` with
      ``center = date - i years`` contains at least one frame of the sample.
      Window membership uses ``yearly_window_closed`` and is evaluated on the
      union of all sensor timelines so that no loaded yearly context series is
      empty.

    Args:
        frames: Cleaned frame metadata with ``sample_id``, ``sensor``, and ``date``.
        labels: Cleaned label metadata with annotation evidence ranges.
        days_before: Width of the loaded recent window in days. When positive,
            the window must contain at least one frame other than the target
            frame itself.
        years_context: Number of prior-year context windows that must each
            contain a frame. Set to zero to disable this criterion.
        days_context_before: Days before each yearly center included in the window.
        days_context_after: Days after each yearly center included in the window.
        yearly_window_closed: Which yearly window boundaries are inclusive.

    Returns:
        Frame rows satisfying all selection criteria.
    """
    if days_before < 0:
        raise ValueError("days_before must be non-negative.")
    if years_context < 0:
        raise ValueError("years_context must be non-negative.")
    if days_context_before < 0:
        raise ValueError("days_context_before must be non-negative.")
    if days_context_after < 0:
        raise ValueError("days_context_after must be non-negative.")

    candidates = _filter_annotation_range(frames, labels)
    if candidates.is_empty():
        return candidates

    selected = candidates.select(["sample_id", "date"]).unique().sort(["sample_id", "date"])
    timeline = frames.select(["sample_id", pl.col("date").alias("__frame_date")]).sort(
        ["sample_id", "__frame_date"]
    )
    if days_before > 0:
        selected = _require_other_recent_frame(selected, timeline, days_before=days_before)
    for years in range(1, years_context + 1):
        center = pl.col("date").dt.offset_by(f"-{years}y")
        selected = _require_frame_in_window(
            selected,
            timeline,
            start=center.dt.offset_by(f"-{days_context_before}d"),
            end=center.dt.offset_by(f"{days_context_after}d"),
            closed=yearly_window_closed,
        )

    return candidates.join(selected, on=["sample_id", "date"], how="semi")


def _require_frame_in_window(
    targets: pl.DataFrame,
    timeline: pl.DataFrame,
    *,
    start: pl.Expr,
    end: pl.Expr,
    closed: Literal["both", "left", "right", "none"] = "both",
) -> pl.DataFrame:
    """Drop target dates whose window contains no timeline frame."""
    left = targets.with_columns(
        start.alias("__window_start"),
        end.alias("__window_end"),
    ).sort(["sample_id", "__window_end"])
    return (
        left.join_asof(
            timeline,
            left_on="__window_end",
            right_on="__frame_date",
            by="sample_id",
            strategy="backward",
            allow_exact_matches=closed in {"both", "right"},
            check_sortedness=False,
        )
        .filter(
            pl.col("__frame_date") >= pl.col("__window_start")
            if closed in {"both", "left"}
            else pl.col("__frame_date") > pl.col("__window_start")
        )
        .drop(["__window_start", "__window_end", "__frame_date"])
    )


def _require_other_recent_frame(
    targets: pl.DataFrame,
    timeline: pl.DataFrame,
    *,
    days_before: int,
) -> pl.DataFrame:
    """Drop target dates whose recent window contains only the target frame.

    A target survives when its window ``[date - days_before, date]`` holds at
    least one timeline frame besides the target row: either a frame strictly
    before the target date inside the window, or another frame on the same
    date (i.e. a second sensor timeline row for that date).
    """
    earlier = _require_frame_in_window(
        targets,
        timeline,
        start=pl.col("date").dt.offset_by(f"-{days_before}d"),
        end=pl.col("date").dt.offset_by("-1d"),
    ).select(["sample_id", "date"])
    same_date = (
        timeline.group_by(["sample_id", "__frame_date"])
        .agg(pl.len().alias("__rows_on_date"))
        .filter(pl.col("__rows_on_date") >= 2)
        .select(["sample_id", pl.col("__frame_date").alias("date")])
    )
    keep = pl.concat([earlier, same_date])
    return targets.join(keep, on=["sample_id", "date"], how="semi")


def _filter_annotation_range(frames: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    annotation_ranges = labels.group_by("sample_id").agg(
        pl.col("start").min().alias("__annotation_start"),
        pl.col("end_evidence").max().alias("__annotation_end"),
    )

    return (
        frames.join(annotation_ranges, on="sample_id", how="inner")
        .filter(
            (pl.col("date") >= pl.col("__annotation_start"))
            & (pl.col("date") <= pl.col("__annotation_end"))
        )
        .drop(["__annotation_start", "__annotation_end"])
    )
