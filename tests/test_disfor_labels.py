from __future__ import annotations

import json
import os
import struct
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from src.data import disfor_labels
from src.data.disfor_labels import (
    LABELS_SCHEMA,
    SAMPLES_SCHEMA,
    check_sha256,
    convert_labels,
    convert_samples,
    prepare_labels,
    sha256_file,
)

# The six sample IDs renamed to the official DISFOR 0.2.1 IDs on 2026-12-15.
RENAMED_IDS = {269: 298, 279: 308, 281: 310, 283: 312, 284: 313, 288: 318}


def _utc(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def _raw_labels() -> pl.DataFrame:
    rows = [
        (1, 110, date(2017, 1, 1), date(2020, 5, 1), date(2020, 4, 1)),
        (1, 211, date(2020, 4, 1), date(2020, 4, 1), date(2021, 1, 1)),
        (1, 121, date(2021, 1, 1), date(2024, 1, 1), None),
        (2, 231, date(2018, 1, 1), date(2019, 1, 1), None),
    ]
    return pl.DataFrame(
        {
            "original_sample_id": [10, 10, 10, 20],
            "dataset": [1, 1, 1, 2],
            "label": [row[1] for row in rows],
            "original_label": ["a", "b", "c", "d"],
            "start": [_utc(row[2]) for row in rows],
            "end": [_utc(row[3]) for row in rows],
            "sample_id": [row[0] for row in rows],
            "start_next_label": [None if row[4] is None else _utc(row[4]) for row in rows],
        },
        schema_overrides={
            "label": pl.UInt16,
            "sample_id": pl.UInt16,
            "dataset": pl.UInt8,
            "start": pl.Datetime("ms", "UTC"),
            "end": pl.Datetime("ms", "UTC"),
            "start_next_label": pl.Datetime("ms", "UTC"),
        },
    )


def _wkb(lon: float, lat: float, little_endian: bool = True) -> bytes:
    order = "<" if little_endian else ">"
    return bytes([1 if little_endian else 0]) + struct.pack(f"{order}Idd", 1, lon, lat)


def _raw_samples() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "sample_id": [2, 1],
            "original_sample_id": [20, 10],
            "interpreter": ["x", "y"],
            "dataset": [2, 1],
            "source": ["s", "t"],
            "source_description": ["sd", "td"],
            "s2_tile": ["33UVP", "30SUF"],
            "cluster_id": ["1.0", "0.0"],
            "cluster_description": ["c", "d"],
            "comment": [None, "edge"],
            "confidence": ["high", "medium"],
            "geometry": [_wkb(14.5, 48.25, little_endian=False), _wkb(-4.1, 36.7)],
        },
        schema_overrides={"sample_id": pl.UInt16, "dataset": pl.UInt8},
    )


def test_convert_labels_builds_flat_schema() -> None:
    labels = convert_labels(_raw_labels())
    assert labels.schema == pl.Schema(LABELS_SCHEMA)
    assert labels.rows() == [
        (1, 0, 110, date(2017, 1, 1), date(2020, 5, 1), date(2020, 4, 1), False, True, 30),
        (1, 1, 211, date(2020, 4, 1), date(2020, 4, 1), date(2021, 1, 1), True, False, 0),
        (1, 2, 121, date(2021, 1, 1), date(2024, 1, 1), None, False, False, 0),
        (2, 0, 231, date(2018, 1, 1), date(2019, 1, 1), None, False, False, 0),
    ]


def test_convert_labels_rejects_unknown_codes_and_broken_chains() -> None:
    raw = _raw_labels()
    with pytest.raises(ValueError, match="without an event flag"):
        convert_labels(raw.with_columns(pl.lit(244, dtype=pl.UInt16).alias("label")))
    with pytest.raises(ValueError, match="start_next_label"):
        convert_labels(
            raw.with_columns(
                pl.lit(None).cast(raw.schema["start_next_label"]).alias("start_next_label")
            )
        )


def test_convert_samples_reads_wkb_points_and_windows() -> None:
    labels = convert_labels(_raw_labels())
    samples = convert_samples(_raw_samples(), labels)
    assert samples.schema == pl.Schema(SAMPLES_SCHEMA)
    assert samples.select("sample_id", "lon", "lat", "mgrs_tile").rows() == [
        (1, -4.1, 36.7, "30SUF"),
        (2, 14.5, 48.25, "33UVP"),
    ]
    assert samples.select("window_start", "window_end").rows() == [
        (date(2017, 1, 1), date(2024, 1, 1)),
        (date(2018, 1, 1), date(2019, 1, 1)),
    ]


def test_prepare_labels_checks_hashes_and_writes_three_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "disfor"
    source.mkdir()
    _raw_labels().write_parquet(source / "labels.parquet")
    _raw_samples().write_parquet(source / "samples.parquet")
    (source / "classes.json").write_text(json.dumps({"110": "Undisturbed Forest"}))
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_labels(tmp_path / "root", source_dir=source)

    hashes = {name: sha256_file(source / name) for name in disfor_labels.DISFOR_SHA256}
    monkeypatch.setattr(disfor_labels, "DISFOR_SHA256", hashes)
    outputs = prepare_labels(tmp_path / "root", source_dir=source)
    assert sorted(path.name for path in (tmp_path / "root").iterdir()) == [
        "classes.json",
        "labels.parquet",
        "samples.parquet",
    ]
    assert pl.read_parquet(outputs["labels.parquet"]).height == 4
    assert json.loads(outputs["classes.json"].read_text()) == {"110": "Undisturbed Forest"}
    check_sha256({"classes.json": outputs["classes.json"]})


@pytest.mark.skipif(
    not (os.environ.get("ODADI_TEST_DISFOR_DIR") and os.environ.get("ODADI_TEST_MIRROR_ROOT")),
    reason="needs ODADI_TEST_DISFOR_DIR (pinned DISFOR files) and ODADI_TEST_MIRROR_ROOT",
)
def test_prepared_labels_equal_benchmark_labels(tmp_path: Path) -> None:
    """The pinned DISFOR 0.2.1 labels reproduce the scored labels after the ID rename."""
    outputs = prepare_labels(tmp_path, source_dir=os.environ["ODADI_TEST_DISFOR_DIR"])
    mirror = Path(os.environ["ODADI_TEST_MIRROR_ROOT"])
    expected = (
        pl.read_parquet(mirror / "labels.parquet")
        .with_columns(pl.col("sample_id").replace(RENAMED_IDS))
        .sort(["sample_id", "period_idx"])
    )
    assert_frame_equal(pl.read_parquet(outputs["labels.parquet"]), expected)
    samples = pl.read_parquet(outputs["samples.parquet"])
    expected_samples = (
        pl.read_parquet(mirror / "samples.parquet")
        .with_columns(pl.col("sample_id").replace(RENAMED_IDS))
        .sort("sample_id")
    )
    # Before the ID migration our table kept other original_sample_id values for the
    # six renamed samples; DISFOR's values are used here.
    assert_frame_equal(
        samples.drop("original_sample_id"), expected_samples.drop("original_sample_id")
    )
    differs = samples.join(expected_samples, on="sample_id", suffix="_m").filter(
        pl.col("original_sample_id") != pl.col("original_sample_id_m")
    )
    assert set(differs["sample_id"].to_list()) <= set(RENAMED_IDS.values())
