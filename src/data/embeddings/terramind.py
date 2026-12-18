from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import torch
from jaxtyping import Float
from torch import nn

from src.data.embeddings.base import ImageEmbeddingExtractor

TERRAMIND_IMAGE_SIZE = 224
TERRAMIND_PATCH_SIZE = 16
TERRAMIND_MODELS = frozenset(
    {
        "terramind_v1_tiny",
        "terramind_v1_small",
        "terramind_v1_base",
        "terramind_v1_large",
    }
)
SENSOR_MODALITIES = {"s1": "S1GRD", "s2": "S2L2A"}

# TerraMind v1 raw-modality statistics in its documented band order. DISFOR's
# S2 assembly has the same order; its S1 values need conversion from dB x 100.
TERRAMIND_V1_MEAN = {
    "s1": (-12.599, -20.293),
    "s2": (
        1390.458,
        1503.317,
        1718.197,
        1853.91,
        2199.1,
        2779.975,
        2987.011,
        3083.234,
        3132.22,
        3162.988,
        2424.884,
        1857.648,
    ),
}
TERRAMIND_V1_STD = {
    "s1": (5.195, 5.890),
    "s2": (
        2106.761,
        2141.107,
        2038.973,
        2134.138,
        2085.321,
        1889.926,
        1820.257,
        1871.918,
        1753.829,
        1797.379,
        1434.261,
        1334.311,
    ),
}


class TerraMindEmbeddingExtractor(ImageEmbeddingExtractor):
    """Extract spatial TerraMind tokens from independent DISFOR frames.

    The default pretrained geometry is a 224 x 224 image split into 16 x 16
    pixel patches, producing a 14 x 14 token grid. The returned tensor is
    ``batch, embedding, token_y, token_x``; the generic preprocessor later
    retains the token patch aligned with the original geographic center.

    Args:
        model_name: TerraTorch TerraMind v1 backbone registry name.
        sensors: DISFOR sensors whose TerraMind patch embeddings are loaded.
        checkpoint_path: Optional local TerraMind backbone checkpoint.
        layer: Transformer layer to extract, using normal Python indexing.
        compile_model: Compile the backbone with a dynamic batch dimension.
        backbone: Optional compatible backbone, primarily for focused tests.
    """

    def __init__(
        self,
        model_name: str = "terramind_v1_small",
        sensors: Sequence[str] = ("s1", "s2"),
        checkpoint_path: str | Path | None = None,
        layer: int = -1,
        compile_model: bool = False,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__(TERRAMIND_IMAGE_SIZE)
        if model_name not in TERRAMIND_MODELS:
            raise ValueError(
                f"Unsupported TerraMind backbone {model_name!r}; expected one of "
                f"{sorted(TERRAMIND_MODELS)}."
            )
        parsed_sensors = tuple(str(sensor) for sensor in sensors)
        if not parsed_sensors or len(parsed_sensors) != len(set(parsed_sensors)):
            raise ValueError("sensors must contain at least one unique DISFOR sensor.")
        unsupported = set(parsed_sensors) - SENSOR_MODALITIES.keys()
        if unsupported:
            raise ValueError(f"Unsupported TerraMind DISFOR sensors: {sorted(unsupported)}.")

        self.model_name = model_name
        self.sensors = parsed_sensors
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.layer = layer
        self.compile_model = compile_model
        modalities = [SENSOR_MODALITIES[sensor] for sensor in self.sensors]
        self.backbone = (
            _build_terramind_backbone(
                model_name=model_name,
                modalities=modalities,
                checkpoint_path=self.checkpoint_path,
            )
            if backbone is None
            else backbone
        )
        self.backbone.requires_grad_(False)
        if compile_model:
            self.backbone = torch.compile(self.backbone, dynamic=True)

        for sensor in self.sensors:
            self.register_buffer(
                f"_{sensor}_mean",
                torch.tensor(TERRAMIND_V1_MEAN[sensor], dtype=torch.float32)[None, :, None, None],
                persistent=False,
            )
            self.register_buffer(
                f"_{sensor}_std",
                torch.tensor(TERRAMIND_V1_STD[sensor], dtype=torch.float32)[None, :, None, None],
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
        """Normalize frames, run TerraMind, and reshape tokens to a spatial grid."""
        del dates, location
        if sensor not in self.sensors:
            raise ValueError(
                f"Sensor {sensor!r} was not loaded into this extractor; configured: {self.sensors}."
            )
        normalized = images.to(dtype=torch.float32)
        if sensor == "s1":
            normalized = normalized / 100.0
        mean = getattr(self, f"_{sensor}_mean")
        std = getattr(self, f"_{sensor}_std")
        normalized = (normalized - mean) / std

        tokens = self.backbone({SENSOR_MODALITIES[sensor]: normalized})[self.layer]
        grid_size = self.input_size // TERRAMIND_PATCH_SIZE
        return tokens.reshape(images.shape[0], grid_size, grid_size, tokens.shape[-1]).permute(
            0, 3, 1, 2
        )

    def configuration(self) -> Mapping[str, Any]:
        """Return model, normalization, and spatial provenance."""
        return {
            **super().configuration(),
            "model_name": self.model_name,
            "sensors": list(self.sensors),
            "modalities": [SENSOR_MODALITIES[sensor] for sensor in self.sensors],
            "checkpoint_path": self.checkpoint_path,
            "layer": self.layer,
            "compile_model": self.compile_model,
            "s1_source_scale": 100.0,
        }


def _build_terramind_backbone(
    *,
    model_name: str,
    modalities: list[str],
    checkpoint_path: Path | None,
    pretrained: bool = True,
) -> nn.Module:
    try:
        from terratorch.registry import BACKBONE_REGISTRY
    except ModuleNotFoundError as error:
        if error.name is not None and not error.name.startswith("terratorch"):
            raise
        raise ModuleNotFoundError(
            "TerraMind extraction requires TerraTorch. Install project dependencies with `uv sync`."
        ) from error

    return BACKBONE_REGISTRY.build(
        model_name,
        pretrained=pretrained,
        ckpt_path=None if checkpoint_path is None else str(checkpoint_path),
        modalities=modalities,
        merge_method="mean",
        img_size=TERRAMIND_IMAGE_SIZE,
        patch_size=TERRAMIND_PATCH_SIZE,
    )
