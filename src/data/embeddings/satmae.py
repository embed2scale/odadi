from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch
from jaxtyping import Float
from torch import nn

from src.data.embeddings.base import ImageEmbeddingExtractor

SATMAE_IMAGE_SIZE = 96
SATMAE_PATCH_SIZE = 8
SATMAE_MODELS = frozenset({"mae_vit_base_patch16", "mae_vit_large_patch16"})
SATMAE_CHANNEL_GROUPS = ((0, 1, 2, 6), (3, 4, 5, 7), (8, 9))

# The released multispectral checkpoint drops B01, B09, and B10. DISFOR does
# not contain B10, so its 12-band assembly drops B01 and B09 here.
SATMAE_S2_INDICES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11)
SATMAE_S2_BANDS = (
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B11",
    "B12",
)
SATMAE_S2_MEAN = (
    1184.3824625,
    1120.77120066,
    1136.26026392,
    1263.73947144,
    1645.40315151,
    1846.87040806,
    1762.59530783,
    1972.62420416,
    1732.16362238,
    1247.91870117,
)
SATMAE_S2_STD = (
    650.2842772,
    712.12507725,
    965.23119807,
    948.9819932,
    1108.06650639,
    1258.36394548,
    1233.1492281,
    1364.38688993,
    1310.36996126,
    1087.6020813,
)


class SatMAEEmbeddingExtractor(ImageEmbeddingExtractor):
    """Extract spatial multispectral SatMAE tokens from DISFOR Sentinel-2 frames.

    TerraTorch's SatMAE integration intentionally loads the official model
    source from a user-provided checkout. This extractor follows that contract,
    applies compatibility shims for current NumPy/timm, and uses TerraTorch's
    SatMAE model wrapper around the official encoder.

    Args:
        model_name: Official multispectral SatMAE MAE constructor name.
        checkpoint_path: Official SatMAE pretraining checkpoint.
        model_sys_path: Checkout of the official SatMAE source repository.
        compile_model: Compile the wrapped encoder with dynamic batch size.
        backbone: Optional compatible wrapped encoder for focused tests.
    """

    def __init__(
        self,
        model_name: str = "mae_vit_base_patch16",
        checkpoint_path: str | Path | None = None,
        model_sys_path: str | Path | None = None,
        compile_model: bool = False,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__(SATMAE_IMAGE_SIZE)
        if model_name not in SATMAE_MODELS:
            raise ValueError(
                f"Unsupported SatMAE backbone {model_name!r}; expected one of "
                f"{sorted(SATMAE_MODELS)}."
            )
        self.model_name = model_name
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.model_sys_path = None if model_sys_path is None else Path(model_sys_path)
        self.compile_model = compile_model
        self.backbone = (
            _build_satmae_backbone(
                model_name=model_name,
                checkpoint_path=self.checkpoint_path,
                model_sys_path=self.model_sys_path,
            )
            if backbone is None
            else backbone
        )
        self.backbone.requires_grad_(False)
        if compile_model:
            self.backbone = torch.compile(self.backbone, dynamic=True)

        mean = torch.tensor(SATMAE_S2_MEAN, dtype=torch.float32)[None, :, None, None]
        std = torch.tensor(SATMAE_S2_STD, dtype=torch.float32)[None, :, None, None]
        self.register_buffer("_minimum", mean - 2.0 * std, persistent=False)
        self.register_buffer("_range", 4.0 * std, persistent=False)

    def forward(
        self,
        images: Float[torch.Tensor, "batch channel height width"],  # noqa: F722
        *,
        sensor: str,
        dates: tuple[date, ...] | None = None,
        location: tuple[float, float] | None = None,
    ) -> Float[torch.Tensor, "batch embedding token_y token_x"]:  # noqa: F722
        """Preprocess Sentinel-2 frames and merge spatial channel-group tokens."""
        del dates, location
        if sensor != "s2":
            raise ValueError("SatMAE extraction supports only sensor='s2'.")
        selected = images[:, SATMAE_S2_INDICES].to(dtype=torch.float32)
        selected = ((selected - self._minimum) / self._range).clamp_(0.0, 1.0)
        selected = torch.floor(selected * 255.0) / 255.0

        tokens, _ = self.backbone(selected, mask_ratio=0.0)
        grid_size = self.input_size // SATMAE_PATCH_SIZE
        num_groups = len(SATMAE_CHANNEL_GROUPS)
        grouped = tokens[:, 1:].reshape(
            images.shape[0], num_groups, grid_size, grid_size, tokens.shape[-1]
        )
        merged = grouped.mean(dim=1)
        return merged.permute(0, 3, 1, 2)

    def configuration(self) -> Mapping[str, Any]:
        """Return model, checkpoint, preprocessing, and spatial provenance."""
        return {
            **super().configuration(),
            "model_name": self.model_name,
            "sensors": ["s2"],
            "checkpoint_path": self.checkpoint_path,
            "model_sys_path": self.model_sys_path,
            "compile_model": self.compile_model,
            "s2_band_indices": list(SATMAE_S2_INDICES),
            "model_bands": list(SATMAE_S2_BANDS),
            "channel_groups": [list(group) for group in SATMAE_CHANNEL_GROUPS],
            "normalization": "clip_mean_plus_minus_2std_then_uint8",
        }


def _build_satmae_backbone(
    *,
    model_name: str,
    checkpoint_path: Path | None,
    model_sys_path: Path | None,
) -> nn.Module:
    if model_sys_path is None:
        raise ValueError(
            "SatMAE requires model_sys_path pointing to an official SatMAE source checkout."
        )
    if checkpoint_path is None:
        raise ValueError("SatMAE requires checkpoint_path.")

    model = _build_satmae_model(model_name, model_sys_path)
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(
            checkpoint_path.expanduser().resolve(), map_location="cpu", weights_only=True, mmap=True
        )
    if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("model"), Mapping):
        raise ValueError("SatMAE checkpoint must contain a 'model' state dictionary.")
    model.load_state_dict(checkpoint["model"], strict=True)
    return _prepare_satmae_encoder(model)


def _build_satmae_model(model_name: str, source_root: Path) -> nn.Module:
    """Construct the official SatMAE architecture without loading weights."""
    source_root = source_root.expanduser().resolve()
    model_file = source_root / "models_mae_group_channels.py"
    if not model_file.is_file():
        raise FileNotFoundError(f"SatMAE source file does not exist: {model_file}.")
    module = _import_satmae_module(source_root)
    constructor = getattr(module, model_name, None)
    if not callable(constructor):
        raise AttributeError(f"SatMAE source does not define callable {model_name!r}.")

    from timm.models.vision_transformer import Block

    def compatible_block(*args: Any, **kwargs: Any) -> nn.Module:
        qk_scale = kwargs.pop("qk_scale", None)
        if qk_scale is not None:
            raise ValueError("Current timm cannot reproduce a non-default SatMAE qk_scale.")
        return Block(*args, **kwargs)

    original_block = module.Block
    had_numpy_float = hasattr(np, "float")
    original_numpy_float = getattr(np, "float", None)
    module.Block = compatible_block
    if not had_numpy_float:
        np.float = float  # type: ignore[attr-defined]
    try:
        model = constructor(
            img_size=SATMAE_IMAGE_SIZE,
            patch_size=SATMAE_PATCH_SIZE,
            in_chans=len(SATMAE_S2_INDICES),
            channel_groups=SATMAE_CHANNEL_GROUPS,
            spatial_mask=False,
        )
    finally:
        module.Block = original_block
        if had_numpy_float:
            np.float = original_numpy_float  # type: ignore[attr-defined]
        else:
            del np.float  # type: ignore[attr-defined]

    return model


def _prepare_satmae_encoder(model: nn.Module) -> nn.Module:
    """Remove decoder state and wrap the official model as an encoder."""
    # The official zero-mask path still shuffles every token randomly and returns
    # restore indices. Preserve original order directly for deterministic embedding.
    model.random_masking = MethodType(_satmae_no_masking, model)
    _remove_satmae_decoder(model)
    try:
        from terratorch.models.satmae_model_factory import ModelWrapper
    except ModuleNotFoundError as error:
        if error.name is not None and not error.name.startswith("terratorch"):
            raise
        raise ModuleNotFoundError(
            "SatMAE extraction requires TerraTorch. Install project dependencies with `uv sync`."
        ) from error
    return ModelWrapper(model=model, kind="vit-mae")


def _satmae_no_masking(
    _model: nn.Module, tokens: torch.Tensor, mask_ratio: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if mask_ratio != 0.0:
        raise ValueError("The embedding-only SatMAE wrapper requires mask_ratio=0.0.")
    batch_size, token_count, _ = tokens.shape
    mask = torch.zeros(batch_size, token_count, device=tokens.device)
    restore_indices = torch.arange(token_count, device=tokens.device).expand(batch_size, -1)
    return tokens, mask, restore_indices


def _import_satmae_module(source_root: Path) -> Any:
    sys.path.insert(0, str(source_root))
    try:
        module = importlib.import_module("models_mae_group_channels")
    finally:
        sys.path.remove(str(source_root))
    module_path = Path(module.__file__).resolve()
    expected_path = (source_root / "models_mae_group_channels.py").resolve()
    if module_path != expected_path:
        raise ImportError(f"Imported SatMAE source from {module_path}, expected {expected_path}.")
    return module


def _remove_satmae_decoder(model: nn.Module) -> None:
    decoder_attributes = (
        "decoder_embed",
        "mask_token",
        "decoder_pos_embed",
        "decoder_channel_embed",
        "decoder_blocks",
        "decoder_norm",
        "decoder_pred",
    )
    for attribute in decoder_attributes:
        if hasattr(model, attribute):
            delattr(model, attribute)
