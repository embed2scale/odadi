from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import torch
from jaxtyping import Float
from torch import nn

from src.data.embeddings.base import ImageEmbeddingExtractor

DOFA_IMAGE_SIZE = 224
DOFA_PATCH_SIZE = 16
DOFA_MODELS = frozenset({"dofa_base_patch16_224", "dofa_large_patch16_224"})

# Treat DISFOR Sentinel-2 as its own 12-band sensor representation. DOFA uses
# the wavelengths below to condition its dynamic patch embedding, while these
# dataset statistics standardize the stored DISFOR DNs without Satlas/TCI
# quantization.
DOFA_S2_BANDS = (
    "COASTAL_AEROSOL",
    "BLUE",
    "GREEN",
    "RED",
    "RED_EDGE_1",
    "RED_EDGE_2",
    "RED_EDGE_3",
    "NIR_BROAD",
    "NIR_NARROW",
    "WATER_VAPOR",
    "SWIR_1",
    "SWIR_2",
)
DOFA_S2_MEAN = (
    1010.8735447597,
    1093.3086177963,
    1289.6035569794,
    1340.7699710590,
    1645.4377741540,
    2368.7261355742,
    2671.8687861584,
    2762.8462405191,
    2840.0254448152,
    2863.3941478852,
    2205.1463368467,
    1680.7167213788,
)
DOFA_S2_STD = (
    873.9902819452,
    963.0792344802,
    1061.2905101019,
    1123.5722430587,
    1272.1517323939,
    1747.5030033989,
    1985.6876428553,
    2077.8530579460,
    2107.7630428183,
    2117.2821840175,
    1625.0559398761,
    1263.0591176602,
)


class DOFAEmbeddingExtractor(ImageEmbeddingExtractor):
    """Extract spatial DOFA tokens from independent DISFOR Sentinel-2 frames.

    Args:
        model_name: TerraTorch DOFA backbone registry name.
        checkpoint_path: Optional local DOFA backbone checkpoint.
        layer: Transformer block to extract, using normal Python indexing.
        compile_model: Compile the backbone with a dynamic batch dimension.
        backbone: Optional compatible TerraTorch backbone for focused tests.
    """

    def __init__(
        self,
        model_name: str = "dofa_base_patch16_224",
        checkpoint_path: str | Path | None = None,
        layer: int = -1,
        compile_model: bool = False,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__(DOFA_IMAGE_SIZE)
        if model_name not in DOFA_MODELS:
            raise ValueError(
                f"Unsupported DOFA backbone {model_name!r}; expected one of {sorted(DOFA_MODELS)}."
            )
        self.model_name = model_name
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.layer = layer
        self.compile_model = compile_model
        self.backbone = (
            _build_dofa_backbone(
                model_name=model_name,
                checkpoint_path=self.checkpoint_path,
                layer=layer,
            )
            if backbone is None
            else backbone
        )
        self.backbone.requires_grad_(False)
        if compile_model:
            self.backbone = torch.compile(self.backbone, dynamic=True)

        self.register_buffer(
            "_mean",
            torch.tensor(DOFA_S2_MEAN, dtype=torch.float32)[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "_std",
            torch.tensor(DOFA_S2_STD, dtype=torch.float32)[None, :, None, None],
            persistent=False,
        )

    def forward(
        self,
        images: Float[torch.Tensor, "batch channel height width"],  # noqa: F722
        *,
        sensor: str,
        dates: tuple[date, ...] | None = None,
        location: tuple[float, float] | None = None,
    ) -> Float[torch.Tensor, "batch embedding token_y token_x"]:  # noqa: F722
        """Preprocess Sentinel-2 frames and reshape DOFA patch tokens."""
        del dates, location
        if sensor != "s2":
            raise ValueError("DOFA extraction supports only sensor='s2'.")
        selected = (images.to(dtype=torch.float32) - self._mean) / self._std

        (tokens,) = self.backbone(selected)
        grid_size = self.input_size // DOFA_PATCH_SIZE
        patch_tokens = tokens[:, 1:]
        return patch_tokens.reshape(
            images.shape[0], grid_size, grid_size, patch_tokens.shape[-1]
        ).permute(0, 3, 1, 2)

    def configuration(self) -> Mapping[str, Any]:
        """Return model, band preprocessing, and spatial provenance."""
        return {
            **super().configuration(),
            "model_name": self.model_name,
            "sensors": ["s2"],
            "checkpoint_path": self.checkpoint_path,
            "layer": self.layer,
            "compile_model": self.compile_model,
            "model_bands": list(DOFA_S2_BANDS),
            "normalization": "disfor_10_per_band_zscore",
            "normalization_mean": list(DOFA_S2_MEAN),
            "normalization_std": list(DOFA_S2_STD),
        }


def _build_dofa_backbone(
    *,
    model_name: str,
    checkpoint_path: Path | None,
    layer: int,
    pretrained: bool = True,
) -> nn.Module:
    try:
        from terratorch.registry import BACKBONE_REGISTRY
    except ModuleNotFoundError as error:
        if error.name is not None and not error.name.startswith("terratorch"):
            raise
        raise ModuleNotFoundError(
            "DOFA extraction requires TerraTorch. Install project dependencies with `uv sync`."
        ) from error

    return BACKBONE_REGISTRY.build(
        model_name,
        model_bands=list(DOFA_S2_BANDS),
        pretrained=pretrained,
        ckpt_data=None if checkpoint_path is None else str(checkpoint_path),
        out_indices=[layer],
        img_size=DOFA_IMAGE_SIZE,
        patch_size=DOFA_PATCH_SIZE,
    )
