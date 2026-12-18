"""Load model weights safely, and pretrained ODADi models from the Hugging Face Hub.

The weights repository stores one folder per model and fold::

    <model_name>/fold_<k>/model.safetensors   LightningModule state_dict tensors
    <model_name>/fold_<k>/config.yaml         resolved training configuration
    <model_name>/fold_<k>/binary_filter.json  alert-filter thresholds fitted on train
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, NamedTuple

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from src.models.disfor_module import DisforLitModule

DEFAULT_REPO_ID = "embed2scale/odadi"
WEIGHTS_FILENAME = "model.safetensors"
CONFIG_FILENAME = "config.yaml"
BINARY_FILTER_FILENAME = "binary_filter.json"
_COMPILED_PREFIX = "network._orig_mod."


class PretrainedModel(NamedTuple):
    """A pretrained model with the alert-filter thresholds fitted for it.

    Attributes:
        model: Lightning module with the released weights, in eval mode.
        binary_filter: Contents of ``binary_filter.json``. Pass it to
            ``scripts.optimize_binary_filter.binary_filter_config`` to build the
            operational evaluation settings.
        config: Resolved training configuration of the model.
    """

    model: DisforLitModule
    binary_filter: dict[str, Any]
    config: DictConfig


def read_state_dict(path: str | Path, *, weights_only: bool = True) -> dict[str, torch.Tensor]:
    """Read model tensors from a ``.safetensors`` file or a PyTorch checkpoint.

    Args:
        path: ``.safetensors`` file, or a ``.ckpt``/``.pt`` file holding a
            ``state_dict`` entry or a bare state dict.
        weights_only: Refuse pickled Python objects in PyTorch checkpoints.
            Lightning checkpoints written by training contain optimizer
            factories, so they load only with ``weights_only=False``. Unpickling
            can run arbitrary code: disable this only for files you trust.

    Returns:
        State dict with any ``torch.compile`` prefix removed from its keys.
    """
    path = Path(path).expanduser()
    assert path.is_file(), f"Checkpoint not found: {path}."
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(path, device="cpu")
    else:
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=weights_only)
        except pickle.UnpicklingError as error:
            raise ValueError(
                f"{path} contains pickled Python objects and was not loaded. Use a "
                "model.safetensors file, or set checkpoint_weights_only=false if you "
                "trust this checkpoint."
            ) from error
        state_dict = checkpoint.get("state_dict", checkpoint)
    assert state_dict and all(isinstance(value, torch.Tensor) for value in state_dict.values()), (
        f"{path} does not hold a tensor state dict."
    )
    return {
        key.replace(_COMPILED_PREFIX, "network.", 1): value for key, value in state_dict.items()
    }


def load_pretrained(
    model_name: str,
    fold: int,
    revision: str | None = None,
    *,
    repo_id: str = DEFAULT_REPO_ID,
) -> PretrainedModel:
    """Build a released model and load its weights and alert-filter thresholds.

    Args:
        model_name: Model folder in the weights repository.
        fold: Cross-validation fold, 0 to 4. Evaluate a fold's model on that
            fold's validation split only; the other folds were used to train it.
        revision: Hub branch, tag or commit. Pin a commit for reproducible runs.
        repo_id: Hub model repository, or a local directory with the same layout.

    Returns:
        The model in eval mode on CPU, its filter thresholds and its config.
    """
    folder = f"{model_name}/fold_{fold}"
    files = {
        filename: _fetch(repo_id, f"{folder}/{filename}", revision)
        for filename in (WEIGHTS_FILENAME, CONFIG_FILENAME, BINARY_FILTER_FILENAME)
    }
    config = OmegaConf.load(files[CONFIG_FILENAME])
    assert isinstance(config, DictConfig) and "model" in config, (
        f"{folder}/{CONFIG_FILENAME} has no model section."
    )
    model = hydra.utils.instantiate(config.model, validation_predictions_dir=None)
    assert isinstance(model, DisforLitModule), (
        f"{folder} does not build a DisforLitModule, got {type(model).__name__}."
    )
    model.load_state_dict(read_state_dict(files[WEIGHTS_FILENAME]))
    model.eval()
    binary_filter = json.loads(files[BINARY_FILTER_FILENAME].read_text(encoding="utf-8"))
    return PretrainedModel(model=model, binary_filter=binary_filter, config=config)


def _fetch(repo_id: str, filename: str, revision: str | None) -> Path:
    local_root = Path(repo_id).expanduser()
    if local_root.is_dir():
        assert revision is None, "revision applies to Hub repositories, not local directories."
        path = local_root / filename
        assert path.is_file(), f"Missing pretrained file: {path}."
        return path
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))
