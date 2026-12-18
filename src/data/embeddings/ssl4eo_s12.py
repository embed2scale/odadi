from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

import torch
from jaxtyping import Float
from torch import nn

from src.data.components.sensors import S2_BANDS
from src.data.embeddings.base import ImageEmbeddingExtractor

SSL4EO_S12_IMAGE_SIZE = 224
SSL4EO_S12_MODEL = "terratorch_ssl4eos12_resnet50_sentinel2_all_softcon"

# TerraTorch's SoftCon weights use the SSL4EO-S12 L1C per-channel statistics.
# DISFOR contains the same order after its multiresolution arrays are assembled,
# except that its L2A product omits B10. TerraTorch selects the corresponding 12
# pretrained conv1 channels when given this model-band list.
SSL4EO_S12_MODEL_BANDS = (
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
SSL4EO_S12_MEAN = (
    1612.9,
    1397.6,
    1322.3,
    1373.1,
    1561.0,
    2108.4,
    2390.7,
    2318.7,
    2581.0,
    837.7,
    2195.2,
    1537.4,
)
SSL4EO_S12_STD = (
    791.0,
    854.3,
    878.7,
    1144.9,
    1127.5,
    1164.2,
    1276.0,
    1249.5,
    1345.9,
    577.5,
    1340.0,
    1142.9,
)


class SSL4EOS12EmbeddingExtractor(ImageEmbeddingExtractor):
    """Extract spatial SoftCon ResNet-50 features from DISFOR Sentinel-2 frames.

    The pretrained checkpoint consumes 13-band Sentinel-2 L1C imagery. DISFOR
    supplies 12-band L2A digital numbers in the same order but without B10.
    TerraTorch therefore drops the B10 weights from the first convolution. The
    remaining inputs receive the checkpoint's L1C per-band standardization;
    the unavoidable L1C/L2A domain mismatch is recorded in ``configuration``.

    Args:
        checkpoint_path: Optional local SoftCon backbone checkpoint.
        layer: ResNet feature stage to extract, using normal Python indexing.
        compile_model: Compile the backbone with a dynamic batch dimension.
        backbone: Optional compatible TerraTorch backbone for focused tests.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        layer: int = -1,
        compile_model: bool = False,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__(SSL4EO_S12_IMAGE_SIZE)
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.layer = layer
        self.compile_model = compile_model
        self.backbone = (
            _build_ssl4eo_s12_backbone(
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
            torch.tensor(SSL4EO_S12_MEAN, dtype=torch.float32)[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "_std",
            torch.tensor(SSL4EO_S12_STD, dtype=torch.float32)[None, :, None, None],
            persistent=False,
        )

    def forward(
        self,
        images: Float[torch.Tensor, "batch channel height width"],  # noqa: F722
        *,
        sensor: str,
        dates: tuple[date, ...] | None = None,
        location: tuple[float, float] | None = None,
    ) -> Float[torch.Tensor, "batch embedding feature_y feature_x"]:  # noqa: F722
        """Standardize Sentinel-2 DNs and return one spatial ResNet feature map."""
        del dates, location
        if sensor != "s2":
            raise ValueError("SSL4EO-S12 extraction supports only sensor='s2'.")
        expected_shape = (len(S2_BANDS), self.input_size, self.input_size)
        if tuple(images.shape[1:]) != expected_shape:
            raise ValueError(
                "SSL4EO-S12 expects DISFOR Sentinel-2 frames with shape "
                f"(batch, {expected_shape[0]}, {expected_shape[1]}, {expected_shape[2]}) in "
                f"band order {S2_BANDS}, got {tuple(images.shape)}."
            )

        normalized = (images.to(dtype=torch.float32) - self._mean) / self._std
        features = self.backbone(normalized)
        if not isinstance(features, list | tuple) or len(features) != 1:
            raise TypeError(
                "The SSL4EO-S12 backbone must return exactly one feature map; "
                f"got {type(features).__name__}."
            )
        return features[0]

    def configuration(self) -> Mapping[str, Any]:
        """Return checkpoint, preprocessing, band, and product provenance."""
        return {
            **super().configuration(),
            "model_name": SSL4EO_S12_MODEL,
            "sensors": ["s2"],
            "checkpoint_path": self.checkpoint_path,
            "layer": self.layer,
            "compile_model": self.compile_model,
            "source_bands": list(S2_BANDS),
            "model_bands": list(SSL4EO_S12_MODEL_BANDS),
            "omitted_pretraining_bands": ["B10"],
            "normalization": "ssl4eo_s12_l1c_per_band_zscore",
            "normalization_mean": list(SSL4EO_S12_MEAN),
            "normalization_std": list(SSL4EO_S12_STD),
            "pretraining_product": "Sentinel-2 L1C TOA",
            "source_product": "Sentinel-2 L2A surface reflectance",
        }


def _build_ssl4eo_s12_backbone(
    *,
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
            "SSL4EO-S12 extraction requires TerraTorch. "
            "Install project dependencies with `uv sync --group embeddings`."
        ) from error

    return BACKBONE_REGISTRY.build(
        SSL4EO_S12_MODEL,
        model_bands=list(SSL4EO_S12_MODEL_BANDS),
        pretrained=pretrained,
        ckpt_data=None if checkpoint_path is None else str(checkpoint_path),
        out_indices=[layer],
    )
