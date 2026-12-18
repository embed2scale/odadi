from __future__ import annotations

from pathlib import Path

import pytest
from huggingface_hub.utils import filter_repo_objects
from scripts import download_data

from src.data import download as download_module
from src.data.download import ROOT_FILES, build_allow_patterns, read_sample_ids

ARRAYS = ("s1", "s2_10m", "s2_20m", "s2_60m", "s2_scl")


def _repo_listing(sample_ids: list[int], sizes: list[int]) -> list[str]:
    files = [*ROOT_FILES, ".gitattributes", "docs/figure.png"]
    for size in sizes:
        files.append(f"patches/{size}/rumi_headers.parquet")
        files.extend(
            f"patches/{size}/{sample_id}/{array}.rumi"
            for sample_id in sample_ids
            for array in ARRAYS
        )
    return files


def _selected(patterns: list[str]) -> set[str]:
    listing = _repo_listing([0, 1, 12, 132, 3776], [252, 132, 1])
    return set(filter_repo_objects(listing, allow_patterns=patterns))


def test_everything_at_one_size() -> None:
    selected = _selected(build_allow_patterns([132]))
    assert set(ROOT_FILES) <= selected
    assert "patches/132/rumi_headers.parquet" in selected
    assert {path for path in selected if path.endswith(".rumi")} == {
        f"patches/132/{sample_id}/{array}.rumi"
        for sample_id in (0, 1, 12, 132, 3776)
        for array in ARRAYS
    }
    assert ".gitattributes" not in selected and "docs/figure.png" not in selected


def test_sensor_and_sample_selection() -> None:
    selected = _selected(build_allow_patterns([1, 252], sensors=["s2"], sample_ids=[12, 1, 12]))
    rumi = {path for path in selected if path.endswith(".rumi")}
    assert rumi == {
        f"patches/{size}/{sample_id}/{array}.rumi"
        for size in (1, 252)
        for sample_id in (1, 12)
        for array in ("s2_10m", "s2_20m", "s2_60m", "s2_scl")
    }
    # Sample 1 must not pull sample 12 or 132 in through a prefix match.
    assert "patches/1/132/s2_10m.rumi" not in selected
    assert {"patches/1/rumi_headers.parquet", "patches/252/rumi_headers.parquet"} <= selected
    assert "patches/132/rumi_headers.parquet" not in selected


def test_s1_only() -> None:
    rumi = {
        path
        for path in _selected(build_allow_patterns([252], sensors=["s1"]))
        if path.endswith(".rumi")
    }
    assert rumi and all(path.endswith("/s1.rumi") for path in rumi)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"sizes": [126]}, ValueError),
        ({"sizes": []}, ValueError),
        ({"sizes": [252], "sensors": ["s3"]}, ValueError),
        ({"sizes": [252], "sensors": []}, ValueError),
        ({"sizes": [252], "sample_ids": []}, ValueError),
    ],
)
def test_invalid_selection(kwargs: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        build_allow_patterns(**kwargs)  # type: ignore[arg-type]


def test_read_sample_ids(tmp_path: Path) -> None:
    path = tmp_path / "ids.txt"
    path.write_text("# my samples\n3, 5\n7 9\n\n11  # last\n")
    assert read_sample_ids(path) == [3, 5, 7, 9, 11]


def test_download_calls_snapshot_then_prepares_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    def _snapshot(**kwargs: object) -> str:
        calls.append(("snapshot", kwargs))
        return str(kwargs["local_dir"])

    monkeypatch.setattr("huggingface_hub.snapshot_download", _snapshot)
    monkeypatch.setattr(
        "src.data.disfor_labels.prepare_labels",
        lambda root, **kwargs: calls.append(("labels", {"root": root, **kwargs})),
    )
    root = download_module.download(tmp_path / "odadi", sizes=[1], sensors=["s1"], sample_ids=[4])
    assert root == tmp_path / "odadi"
    assert [name for name, _ in calls] == ["snapshot", "labels"]
    snapshot = calls[0][1]
    assert snapshot["repo_id"] == "embed2scale/odadi"
    assert snapshot["repo_type"] == "dataset"
    assert snapshot["local_dir"] == tmp_path / "odadi"
    assert snapshot["allow_patterns"] == [
        *ROOT_FILES,
        "patches/1/rumi_headers.parquet",
        "patches/1/4/s1.rumi",
    ]
    assert calls[1][1]["root"] == tmp_path / "odadi"


def test_cli_dry_run(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    ids = tmp_path / "ids.txt"
    ids.write_text("8\n9\n")
    assert (
        download_data.main(
            ["--data-root", str(tmp_path), "--size", "132", "--samples-file", str(ids), "--dry-run"]
        )
        == 0
    )
    printed = capsys.readouterr().out.split()
    assert printed[: len(ROOT_FILES)] == list(ROOT_FILES)
    assert "patches/132/9/s2_scl.rumi" in printed and "patches/132/8/s1.rumi" in printed
