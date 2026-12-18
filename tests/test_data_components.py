from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import pytest
import zarr

from src.data.components.frames import get_selectable_frames
from src.data.components.labels import (
    IGNORE_TARGET,
    label_context_for_date,
    load_labels,
    target_for_date,
    targets_for_dates,
)
from src.data.components.legacy_zarr import load_frames_from_zarr


def _write_timeline(group: zarr.Group, name: str, dates: list[str]) -> None:
    array = group.create_array(name, shape=(len(dates), 1), dtype="u1")
    array.attrs["dates"] = dates


def _write_s2_60m(group: zarr.Group, values: list[int]) -> None:
    array = group.create_array("s2_60m", shape=(len(values), 1), dtype="u1")
    array[:] = np.array(values, dtype=np.uint8).reshape(len(values), 1)


def test_load_frames_from_zarr_sorts_dates_without_changing_store_indices(tmp_path: Path) -> None:
    group = zarr.open_group(tmp_path / "1.zarr", mode="w")
    _write_timeline(group, "s1", ["2020-01-03", "2020-01-01"])
    group["s1"].attrs["orbits"] = [81, 52]
    group["s1"].attrs["directions"] = ["ASCENDING", "DESCENDING"]
    _write_timeline(group, "s2_scl", ["2020-02-02", "2020-02-04", "2020-02-01"])
    _write_s2_60m(group, [1, 1, 1])

    frames = load_frames_from_zarr(tmp_path, [1])

    assert frames.to_dicts() == [
        {
            "sample_id": 1,
            "sensor": "s1",
            "date": date(2020, 1, 1),
            "t": 1,
            "orbit": 52,
            "direction": "DESCENDING",
        },
        {
            "sample_id": 1,
            "sensor": "s1",
            "date": date(2020, 1, 3),
            "t": 0,
            "orbit": 81,
            "direction": "ASCENDING",
        },
        {
            "sample_id": 1,
            "sensor": "s2",
            "date": date(2020, 2, 1),
            "t": 2,
            "orbit": None,
            "direction": None,
        },
        {
            "sample_id": 1,
            "sensor": "s2",
            "date": date(2020, 2, 2),
            "t": 0,
            "orbit": None,
            "direction": None,
        },
        {
            "sample_id": 1,
            "sensor": "s2",
            "date": date(2020, 2, 4),
            "t": 1,
            "orbit": None,
            "direction": None,
        },
    ]


def test_load_frames_from_zarr_excludes_zero_filled_s2_observations(tmp_path: Path) -> None:
    group = zarr.open_group(tmp_path / "1.zarr", mode="w")
    _write_timeline(group, "s1", [])
    _write_timeline(group, "s2_scl", ["2020-02-01", "2020-02-02", "2020-02-03"])
    _write_s2_60m(group, [1, 0, 1])

    frames = load_frames_from_zarr(tmp_path, [1])

    assert frames.to_dicts() == [
        {
            "sample_id": 1,
            "sensor": "s2",
            "date": date(2020, 2, 1),
            "t": 0,
            "orbit": None,
            "direction": None,
        },
        {
            "sample_id": 1,
            "sensor": "s2",
            "date": date(2020, 2, 3),
            "t": 2,
            "orbit": None,
            "direction": None,
        },
    ]


def test_load_frames_from_zarr_keeps_smallest_orbit_for_duplicate_date(
    tmp_path: Path,
) -> None:
    group = zarr.open_group(tmp_path / "1.zarr", mode="w")
    _write_timeline(group, "s1", ["2020-01-02", "2020-01-01", "2020-01-01"])
    group["s1"].attrs["orbits"] = [50, 81, 1]
    group["s1"].attrs["orbit_directions"] = ["ASCENDING", "DESCENDING", "ASCENDING"]
    _write_timeline(group, "s2_scl", [])

    frames = load_frames_from_zarr(tmp_path, [1])

    assert frames.to_dicts() == [
        {
            "sample_id": 1,
            "sensor": "s1",
            "date": date(2020, 1, 1),
            "t": 2,
            "orbit": 1,
            "direction": "ASCENDING",
        },
        {
            "sample_id": 1,
            "sensor": "s1",
            "date": date(2020, 1, 2),
            "t": 0,
            "orbit": 50,
            "direction": "ASCENDING",
        },
    ]

    group_without_orbits = zarr.open_group(tmp_path / "2.zarr", mode="w")
    _write_timeline(group_without_orbits, "s1", ["2020-01-01", "2020-01-01"])
    _write_timeline(group_without_orbits, "s2_scl", [])

    with pytest.raises(ValueError, match="duplicate dates but no 'orbits' attribute"):
        load_frames_from_zarr(tmp_path, [2])


def test_get_selectable_frames_filters_by_annotation_range() -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 1, 1, 2],
            "sensor": ["s1", "s1", "s1", "s1", "s1", "s1"],
            "date": [
                date(2019, 12, 31),
                date(2020, 1, 1),
                date(2020, 1, 10),
                date(2020, 1, 20),
                date(2020, 2, 1),
                date(2020, 1, 20),
            ],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1, 2],
            "period_idx": [0, 0],
            "label": [10, 20],
            "start": [date(2020, 1, 1), date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 31), date(2020, 1, 31)],
            "end_validity": [None, date(2021, 12, 31)],
            "is_event": [False, False],
        }
    )

    selectable = get_selectable_frames(
        frames,
        labels,
        days_before=10,
        years_context=0,
        days_context_before=0,
        days_context_after=0,
        yearly_window_closed="both",
    )

    # Sample 2's lone 2020-01-20 frame has no other frame in its 10-day window.
    assert selectable.sort(["sample_id", "date"]).to_dicts() == [
        {"sample_id": 1, "sensor": "s1", "date": date(2020, 1, 1)},
        {"sample_id": 1, "sensor": "s1", "date": date(2020, 1, 10)},
        {"sample_id": 1, "sensor": "s1", "date": date(2020, 1, 20)},
    ]


def test_get_selectable_frames_requires_other_recent_frame() -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1, 2, 2, 3, 3],
            "sensor": ["s2", "s2", "s1", "s1", "s2"],
            "date": [
                date(2020, 1, 20),
                date(2020, 1, 20),
                date(2020, 1, 25),
                date(2020, 3, 20),
                date(2020, 3, 20),
            ],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1, 2, 3],
            "period_idx": [0, 0, 0],
            "label": [10, 20, 30],
            "start": [date(2020, 1, 1)] * 3,
            "end_evidence": [date(2020, 3, 31)] * 3,
            "end_validity": [date(2020, 3, 31)] * 3,
            "is_event": [False, False, False],
        }
    )

    selectable = get_selectable_frames(
        frames,
        labels,
        days_before=30,
        years_context=0,
        days_context_before=0,
        days_context_after=0,
        yearly_window_closed="both",
    )

    # Sample 1's lone frame has no recent neighbor; sample 2's earlier S2 frame
    # qualifies its later S1 target but not the reverse, since later frames stay
    # outside the window; sample 3's same-date pair satisfies each other.
    assert selectable.sort(["sample_id", "sensor", "date"]).to_dicts() == [
        {"sample_id": 2, "sensor": "s1", "date": date(2020, 1, 25)},
        {"sample_id": 3, "sensor": "s1", "date": date(2020, 3, 20)},
        {"sample_id": 3, "sensor": "s2", "date": date(2020, 3, 20)},
    ]


def test_get_selectable_frames_requires_image_in_yearly_window() -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 1],
            "sensor": ["s1", "s1", "s2", "s2"],
            "date": [
                date(2020, 3, 5),
                date(2021, 3, 1),
                date(2021, 3, 10),
                date(2021, 6, 10),
            ],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [10],
            "start": [date(2019, 1, 1)],
            "end_evidence": [date(2021, 12, 31)],
            "end_validity": [date(2021, 12, 31)],
            "is_event": [False],
        }
    )

    selectable = get_selectable_frames(
        frames,
        labels,
        days_before=30,
        years_context=1,
        days_context_before=15,
        days_context_after=15,
        yearly_window_closed="both",
    )

    # The 2021-03-10 target has an S1 image inside its anniversary window and
    # the S1 2021-03-01 image in its recent window, even though S2 itself is
    # absent from both; the 2021-06-10 anniversary is empty.
    assert selectable["date"].to_list() == [date(2021, 3, 10)]


@pytest.mark.parametrize(
    ("context_date", "closed", "expected"),
    [
        (date(2020, 3, 9), "both", True),
        (date(2020, 3, 9), "left", True),
        (date(2020, 3, 9), "right", False),
        (date(2020, 3, 9), "none", False),
        (date(2020, 3, 11), "both", True),
        (date(2020, 3, 11), "left", False),
        (date(2020, 3, 11), "right", True),
        (date(2020, 3, 11), "none", False),
    ],
)
def test_get_selectable_frames_respects_yearly_window_closed(
    context_date: date,
    closed: Literal["both", "left", "right", "none"],
    expected: bool,
) -> None:
    frames = pl.DataFrame(
        {
            "sample_id": [1, 1],
            "sensor": ["s1", "s1"],
            "date": [context_date, date(2021, 3, 10)],
        }
    )
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "start": [date(2021, 3, 10)],
            "end_evidence": [date(2021, 3, 10)],
        }
    )

    selectable = get_selectable_frames(
        frames,
        labels,
        days_before=0,
        years_context=1,
        days_context_before=1,
        days_context_after=1,
        yearly_window_closed=closed,
    )

    assert (not selectable.is_empty()) is expected


def test_load_labels_and_label_context_for_date(tmp_path: Path) -> None:
    path = tmp_path / "labels.parquet"
    pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 2],
            "period_idx": [0, 1, 2, 0],
            "label": [10, 20, 30, 99],
            "start": [
                date(2020, 1, 1),
                date(2020, 4, 1),
                date(2020, 6, 1),
                date(2020, 1, 1),
            ],
            "end_evidence": [
                date(2020, 3, 31),
                date(2020, 5, 31),
                date(2020, 8, 31),
                date(2020, 12, 31),
            ],
            "end_validity": [
                date(2020, 3, 31),
                date(2020, 6, 15),
                date(2020, 8, 31),
                date(2020, 12, 31),
            ],
            "is_event": [False, True, False, True],
            "has_overlap_with_next": [False, True, False, False],
            "overlap_days": [0, 15, 0, 0],
        }
    ).write_parquet(path)

    labels = load_labels(path)
    context = label_context_for_date(labels, sample_id=1, target_date="2020-06-10")

    assert labels.columns == [
        "sample_id",
        "period_idx",
        "label",
        "start",
        "end_evidence",
        "end_validity",
        "is_event",
    ]
    assert context.current_period is not None
    assert context.current_period["period_idx"] == 2
    assert context.closest_past_event is not None
    assert context.closest_past_event["period_idx"] == 1


def test_label_context_for_date_uses_evidence_end() -> None:
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [10],
            "start": [date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 31)],
            "end_validity": [date(2020, 12, 31)],
            "is_event": [False],
        }
    )

    within_evidence = label_context_for_date(
        labels,
        sample_id=1,
        target_date=date(2020, 1, 31),
    )
    after_evidence = label_context_for_date(
        labels,
        sample_id=1,
        target_date=date(2020, 2, 1),
    )

    assert within_evidence.current_period is not None
    assert after_evidence.current_period is None


def test_target_for_date_returns_disturbance_metadata_and_revegetalisation() -> None:
    labels = pl.DataFrame(
        {
            "sample_id": [1, 1],
            "period_idx": [0, 1],
            "label": [211, 121],
            "start": [date(2020, 1, 1), date(2020, 2, 1)],
            "end_evidence": [date(2020, 1, 31), date(2020, 2, 29)],
            "end_validity": [date(2020, 1, 31), date(2020, 3, 31)],
            "is_event": [True, False],
        }
    )

    target = target_for_date(
        labels,
        disturbance_label_id_map={211: 0},
        revegetalisation_label_id_map={121: 2},
        no_disturbance_class_id=5,
        sample_id=1,
        target_date=date(2020, 2, 10),
    )

    assert target == {
        "disturbance_id": 0,
        "time_since_last_event": 10.0,
        "last_event_start": -40.0,
        "last_event_end": -10.0,
        "revegetalisation_state": 2,
        "is_period": False,
    }


def test_target_for_date_uses_no_disturbance_for_missing_event_history() -> None:
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [10],
            "start": [date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 31)],
            "end_validity": [date(2020, 1, 31)],
            "is_event": [False],
        }
    )

    target = target_for_date(
        labels,
        disturbance_label_id_map={211: 0},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=5,
        sample_id=1,
        target_date=date(2019, 12, 31),
    )

    assert target["disturbance_id"] == 5
    assert target["time_since_last_event"] == float("inf")
    assert target["last_event_start"] == float("inf")
    assert target["last_event_end"] == float("inf")
    assert target["revegetalisation_state"] == 0
    assert target["is_period"] is False


def test_target_for_date_ignores_configured_disturbance_without_no_disturbance_loss() -> None:
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [241],
            "start": [date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 31)],
            "end_validity": [date(2020, 1, 31)],
            "is_event": [True],
        }
    )

    target = target_for_date(
        labels,
        disturbance_label_id_map={211: 0},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=5,
        ignored_label_codes=frozenset({241}),
        sample_id=1,
        target_date=date(2020, 1, 15),
    )

    assert target["disturbance_id"] == IGNORE_TARGET
    assert target["time_since_last_event"] == float(IGNORE_TARGET)


def test_forestry_mulching_does_not_mask_other_annotations() -> None:
    labels = pl.DataFrame(
        {
            "sample_id": [1, 1, 1],
            "period_idx": [0, 1, 2],
            "label": [110, 211, 213],
            "start": [date(2020, 1, 1), date(2020, 2, 1), date(2020, 2, 5)],
            "end_evidence": [date(2020, 3, 31), date(2020, 2, 2), date(2020, 2, 6)],
            "end_validity": [date(2020, 3, 31), date(2020, 2, 10), date(2020, 2, 10)],
            "is_event": [False, True, True],
        }
    )

    target = target_for_date(
        labels,
        disturbance_label_id_map={211: 0},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=5,
        filtered_label_codes=frozenset({213}),
        sample_id=1,
        target_date=date(2020, 2, 7),
    )

    assert target == {
        "disturbance_id": 0,
        "time_since_last_event": 5.0,
        "last_event_start": -6.0,
        "last_event_end": -5.0,
        "revegetalisation_state": 0,
        "is_period": False,
    }

    filtered_only_target = target_for_date(
        labels.filter(pl.col("label") == 213),
        disturbance_label_id_map={211: 0},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=5,
        filtered_label_codes=frozenset({213}),
        sample_id=1,
        target_date=date(2020, 2, 7),
    )
    assert filtered_only_target["disturbance_id"] == 5
    assert filtered_only_target["time_since_last_event"] == float("inf")


def test_target_for_date_uses_biotic_period_as_disturbance() -> None:
    labels = pl.DataFrame(
        {
            "sample_id": [1],
            "period_idx": [0],
            "label": [231],
            "start": [date(2020, 1, 1)],
            "end_evidence": [date(2020, 1, 31)],
            "end_validity": [date(2020, 1, 31)],
            "is_event": [False],
        }
    )

    target = target_for_date(
        labels,
        disturbance_label_id_map={231: 5},
        revegetalisation_label_id_map={},
        no_disturbance_class_id=6,
        sample_id=1,
        target_date=date(2020, 1, 15),
    )

    assert target == {
        "disturbance_id": 5,
        "time_since_last_event": 0.0,
        "last_event_start": -14.0,
        "last_event_end": 16.0,
        "revegetalisation_state": 0,
        "is_period": True,
    }


def test_targets_for_dates_matches_scalar_target_resolution() -> None:
    labels = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 2, 2, 3],
            "period_idx": [0, 1, 2, 0, 1, 0],
            "label": [110, 211, 241, 231, 121, 213],
            "start": [
                date(2020, 1, 1),
                date(2020, 2, 1),
                date(2020, 3, 1),
                date(2020, 1, 1),
                date(2020, 2, 1),
                date(2020, 1, 1),
            ],
            "end_evidence": [
                date(2020, 4, 30),
                date(2020, 2, 2),
                date(2020, 3, 31),
                date(2020, 1, 31),
                date(2020, 3, 31),
                date(2020, 1, 31),
            ],
            "end_validity": [
                date(2020, 4, 30),
                date(2020, 2, 10),
                date(2020, 3, 31),
                date(2020, 1, 31),
                date(2020, 3, 31),
                date(2020, 2, 29),
            ],
            "is_event": [False, True, True, False, False, True],
        }
    )
    queries = pl.DataFrame(
        {
            "sample_id": [1, 1, 1, 2, 2, 3, 4],
            "date": [
                date(2020, 1, 15),
                date(2020, 2, 7),
                date(2020, 3, 15),
                date(2020, 1, 15),
                date(2020, 2, 10),
                date(2020, 2, 1),
                date(2020, 1, 1),
            ],
            "sensor": ["s1", "s1", "s2", "s1", "s2", "s1", "s1"],
        }
    )
    disturbance_map = {211: 0, 231: 1}
    revegetalisation_map = {121: 2}
    ignored_codes = frozenset({241})
    filtered_codes = frozenset({213})

    vectorized = targets_for_dates(
        labels,
        queries,
        disturbance_label_id_map=disturbance_map,
        revegetalisation_label_id_map=revegetalisation_map,
        no_disturbance_class_id=5,
        ignored_label_codes=ignored_codes,
        filtered_label_codes=filtered_codes,
    )

    for query, target in zip(queries.to_dicts(), vectorized.to_dicts(), strict=True):
        expected = target_for_date(
            labels,
            disturbance_label_id_map=disturbance_map,
            revegetalisation_label_id_map=revegetalisation_map,
            no_disturbance_class_id=5,
            ignored_label_codes=ignored_codes,
            filtered_label_codes=filtered_codes,
            sample_id=query["sample_id"],
            target_date=query["date"],
        )
        assert {key: target[key] for key in expected} == expected
