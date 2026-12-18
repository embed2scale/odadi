"""Export the trained GRU models of the paper's main results table to the release layout.

Input: a local copy of one training launch, with per fold the Lightning ``last.ckpt``,
the resolved wandb ``config.yaml`` and ``binary_filter/optimized_binary_filter.json``.
Output, per model and fold: ``model.safetensors`` (the checkpoint ``state_dict``, keys and
tensors unchanged), ``config.yaml`` (the resolved training config without machine-specific
values) and ``binary_filter.json`` (the fitted alert-filter parameters), plus one
``manifest.json``. Every export is reloaded from the written files and checked against its
source checkpoint before the manifest is written.

The source checkpoints are pickled training checkpoints and are loaded with
``weights_only=False``. Run this only on the project's own training outputs.

Usage:
    uv run python scripts/export_release_weights.py SOURCE_LAUNCH_DIR OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import rootutils
import torch
import yaml
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from safetensors.torch import load_file, save_file

PROJECT_ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.components.collate import collate_dense_timeseries  # noqa: E402
from src.data.components.sample import (  # noqa: E402
    DenseTimeSeriesBatch,
    DenseTimeSeriesSample,
    TimeSeries,
)

LAUNCH = "20261105-rnn-hard335"
RUN_SUFFIX = "-cv-20ep-swa5-hard335"
FOLDS = range(5)

# Release name: (source run prefix, Table 1 model, Table 1 input, embedding extractor).
# The extractor names a profile in configs/extractor/; None means raw bands.
MODELS: dict[str, tuple[str, str, str, str | None]] = {
    "gru-mlp-raw-s1": ("gru-s1-bands-t140", "MLP on raw", "S1", None),
    "gru-terramind-s1": ("gru-terramind-s1-t140", "TerraMind", "S1", "terramind"),
    "gru-universat-s1": ("gru-universat-s1-t140", "UniverSat", "S1", "universat"),
    "gru-olmoearth-s1": ("gru-olmoearth-s1-t140", "OlmoEarth", "S1", "olmoearth"),
    "gru-terramind-s1s2": ("gru-terramind-s1s2", "TerraMind", "S1+S2", "terramind"),
    "gru-universat-s1s2": ("gru-universat-s1s2", "UniverSat", "S1+S2", "universat"),
    "gru-olmoearth-s1s2": ("gru-olmoearth-s1s2", "OlmoEarth", "S1+S2", "olmoearth"),
    "gru-ssl4eo-s12-s2": ("gru-ssl4eo_s12-s2", "SSL4EO-S12", "S2", "ssl4eo_s12"),
    "gru-dofa-s2": ("gru-dofa-s2", "DOFA", "S2", "dofa"),
    "gru-betaearth-s2": ("gru-betaearth-s2", "BetaEarth", "S2", "betaearth"),
    "gru-terramind-s2": ("gru-terramind-s2", "TerraMind", "S2", "terramind"),
    "gru-mlp-raw-s2": ("gru-s2-bands", "MLP on raw", "S2", None),
    "gru-gchm-s2": ("gru-global_canopy_height-s2", "GCHM", "S2", "global_canopy_height"),
    "gru-satmae-s2": ("gru-satmae-s2", "SatMAE", "S2", "satmae"),
    "gru-olmoearth-s2": ("gru-olmoearth-s2", "OlmoEarth", "S2", "olmoearth"),
    "gru-universat-s2": ("gru-universat-s2", "UniverSat", "S2", "universat"),
}
TABLE_SENSORS = {"S1": ["s1"], "S2": ["s2"], "S1+S2": ["s1", "s2"]}

HYDRA_KEYS = ("task_name", "tags", "seed", "ckpt_path", "data", "model", "trainer", "callbacks")
# wandb writes integer mapping keys as strings; the Hydra source configs use integers.
INTEGER_KEY_MAPS = {
    "data": (
        "disturbance_label_id_map",
        "revegetalisation_label_id_map",
        "disturbance_class_name_map",
    ),
    "model": ("disturbance_class_name_map",),
}
FILTER_KEYS = (
    "objective",
    "filter_type",
    "start_offset_years",
    "t_before_days",
    "t_after_days",
    "rest_period_days",
)


def release_config(wandb_config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the resolved Hydra training config without wandb or machine-specific values.

    Args:
        wandb_config: Parsed wandb ``config.yaml``, one ``{"value": ...}`` entry per key.

    Returns:
        The Hydra config, with ``data.data_root`` and the output locations cleared.
    """
    config = {key: copy.deepcopy(wandb_config[key]["value"]) for key in HYDRA_KEYS}
    for section, names in INTEGER_KEY_MAPS.items():
        for name in names:
            config[section][name] = {
                int(key): value for key, value in config[section][name].items()
            }
    config["data"]["data_root"] = None
    config["model"]["validation_predictions_dir"] = None
    del config["trainer"]["default_root_dir"]
    paths = [value for value in _leaves(config) if isinstance(value, str) and "/" in value]
    assert not paths, f"Config still holds path-like values: {paths}."
    return config


def release_filter(fitted: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the fitted alert-filter parameters of an ``optimized_binary_filter.json``.

    The source also holds the prediction path, the search grid, metrics and per-sample alert
    records with annotated classes. None of them is needed to apply the filter.

    Args:
        fitted: Parsed ``optimized_binary_filter.json``.

    Returns:
        A subset of the source document, with unchanged keys and values.
    """
    parameters = fitted["final_class_evaluation"]["parameters"]
    per_class = {
        name: {key: item[key] for key in ("alpha", "accumulator_threshold")}
        for name, item in fitted["best_per_class"].items()
    }
    best_binary = {key: fitted["best_binary"][key] for key in ("alpha", "accumulator_threshold")}
    assert parameters["alpha"] == {name: item["alpha"] for name, item in per_class.items()}
    assert parameters["accumulator_threshold"] == {
        name: item["accumulator_threshold"] for name, item in per_class.items()
    }
    assert {
        key: parameters["negative_binary"][key] for key in ("alpha", "accumulator_threshold")
    } == best_binary
    return {
        **{key: fitted[key] for key in FILTER_KEYS},
        "best_binary": best_binary,
        "best_per_class": per_class,
        "final_class_evaluation": {"parameters": copy.deepcopy(parameters)},
    }


def check_export(fold_dir: Path, source_state: Mapping[str, torch.Tensor]) -> None:
    """Rebuild one exported model from its files and compare it with the source checkpoint.

    Args:
        fold_dir: Directory holding ``config.yaml`` and ``model.safetensors``.
        source_state: The ``state_dict`` of the source Lightning checkpoint.
    """
    config = OmegaConf.load(fold_dir / "config.yaml")
    module = instantiate(config.model)
    module.load_state_dict(load_file(fold_dir / "model.safetensors"), strict=True)
    loaded = module.state_dict()
    assert loaded.keys() == source_state.keys(), "State dict keys differ from the checkpoint."
    for key, tensor in source_state.items():
        assert loaded[key].dtype == tensor.dtype and torch.equal(loaded[key], tensor), key
    batch = _random_batch(config)
    module.eval()
    with torch.no_grad():
        logits = module(batch).disturbance_logits
    expected = (int(batch.supervision_mask.sum()), int(config.model.disturbance_classes))
    assert logits.shape == expected and torch.isfinite(logits).all(), fold_dir


def _random_batch(config: DictConfig, length: int = 48) -> DenseTimeSeriesBatch:
    """Build one random timeline with the sensors, channels and crop size of a config."""
    generator = torch.Generator().manual_seed(0)
    sensors = list(config.data.sensors)
    size = int(config.data.image_size)
    start = date(2018, 1, 1).toordinal()
    days = torch.randperm(4 * 365, generator=generator)[:length].sort().values + start
    sensor_ids = torch.arange(length) % len(sensors)
    sensor_indices = torch.zeros(length, dtype=torch.long)
    timelines = {}
    for sensor_id, name in enumerate(sensors):
        belongs = sensor_ids == sensor_id
        sensor_indices[belongs] = torch.arange(int(belongs.sum()))
        channels = int(config.model.network.image_processors[name].input_channels)
        timelines[name] = TimeSeries(
            dates=[date.fromordinal(day) for day in days[belongs].tolist()],
            values=torch.randn(int(belongs.sum()), channels, size, size, generator=generator),
        )
    # Partner = latest acquisition at least one year earlier, -1 when none exists.
    prior = torch.searchsorted(days, days - 365, right=True) - 1
    supervision = prior >= 0
    target = {
        "disturbance_id": 0,
        "time_since_last_event": -1.0,
        "last_event_start": -1.0,
        "last_event_end": -1.0,
        "revegetalisation_state": 0,
        "is_period": False,
    }
    sample = DenseTimeSeriesSample(
        sample_id=0,
        sensors=timelines,
        dates=days,
        sensor_ids=sensor_ids,
        sensor_indices=sensor_indices,
        prior_year_indices=prior,
        supervision_mask=supervision,
        targets=[dict(target) for _ in range(int(supervision.sum()))],
    )
    return collate_dense_timeseries([sample])


def export_fold(
    fold_src: Path, fold_dir: Path, fold: int, sensors: list[str]
) -> tuple[dict[str, dict[str, Any]], str]:
    """Write and check the three release files of one fold.

    Returns:
        The sha256 and size of each written file, and the source checkpoint sha256.
    """
    checkpoint_path = _single(fold_src.glob("Disfor/*/checkpoints/last.ckpt"))
    config_path = _single(fold_src.glob("wandb/run-*/files/config.yaml"))
    filter_path = fold_src / "binary_filter" / "optimized_binary_filter.json"

    config = release_config(yaml.safe_load(config_path.read_text()))
    assert config["data"]["fold_id"] == fold, f"{config_path} is not fold {fold}."
    assert list(config["data"]["sensors"]) == sensors, f"{config_path} sensors differ."
    assert sorted(config["model"]["network"]["image_processors"]) == sorted(sensors)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    assert state and all(key.startswith("network.") for key in state), "Unexpected state keys."

    fold_dir.mkdir(parents=True, exist_ok=True)
    save_file(dict(state), fold_dir / "model.safetensors", metadata={"format": "pt"})
    OmegaConf.save(OmegaConf.create(config), fold_dir / "config.yaml")
    filtered = release_filter(json.loads(filter_path.read_text()))
    (fold_dir / "binary_filter.json").write_text(json.dumps(filtered, indent=2) + "\n")
    check_export(fold_dir, state)

    names = ("model.safetensors", "config.yaml", "binary_filter.json")
    files = {name: _file_record(fold_dir / name) for name in names}
    return files, _file_record(checkpoint_path)["sha256"]


def main() -> None:
    """Export all models and folds, then write ``manifest.json``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help=f"Local copy of the {LAUNCH} launch.")
    parser.add_argument("output", type=Path, help="Release weights directory.")
    args = parser.parse_args()

    manifest: dict[str, Any] = {"source_launch": LAUNCH, "folds": list(FOLDS), "models": {}}
    for name, (run, table_model, table_input, extractor) in MODELS.items():
        run_dir = f"{run}{RUN_SUFFIX}"
        sensors = TABLE_SENSORS[table_input]
        entry: dict[str, Any] = {
            "table1_model": table_model,
            "table1_input": table_input,
            "inputs": "raw bands" if extractor is None else "embeddings",
            "extractor": extractor,
            "sensors": sensors,
            "source_run": f"{LAUNCH}/{run_dir}",
            "folds": {},
        }
        for fold in FOLDS:
            files, checkpoint_sha256 = export_fold(
                args.source / run_dir / f"fold_{fold}",
                args.output / name / f"fold_{fold}",
                fold,
                sensors,
            )
            entry["folds"][str(fold)] = {
                "source_checkpoint_sha256": checkpoint_sha256,
                "files": files,
            }
            print(f"{name} fold {fold}: exported and checked")
        config = OmegaConf.load(args.output / name / "fold_0" / "config.yaml")
        entry["input_channels"] = {
            sensor: int(config.model.network.image_processors[sensor].input_channels)
            for sensor in sensors
        }
        manifest["models"][name] = entry
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(MODELS)} models x {len(FOLDS)} folds to {args.output}")


def _single(paths: Iterable[Path]) -> Path:
    matches = list(paths)
    assert len(matches) == 1, f"Expected one match, found {matches}."
    return matches[0]


def _file_record(path: Path) -> dict[str, Any]:
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size": path.stat().st_size}


def _leaves(value: Any) -> Iterable[Any]:
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


if __name__ == "__main__":
    main()
