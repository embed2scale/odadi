from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import nn

from src.data.embeddings.base import ImageEmbeddingExtractor

BETAEARTH_IMAGE_SIZE = 224
BETAEARTH_EMBEDDING_DIM = 64
BETAEARTH_DEFAULT_MODEL = "asterisk-labs/betaearth-segformer-film-robust"
BETAEARTH_S2_INDICES = (1, 2, 3, 7, 4, 5, 6, 10, 11)
BETAEARTH_S2_BANDS = ("B02", "B03", "B04", "B08", "B05", "B06", "B07", "B11", "B12")
BETAEARTH_MODALITIES = {"s1": "s1_rtc", "s2": "s2_l2a"}


class BetaEarthEmbeddingExtractor(ImageEmbeddingExtractor):
    """Extract dense BetaEarth embeddings from independent DISFOR frames.

    The robust curriculum checkpoint is evaluated with exactly one modality at
    a time. DISFOR Sentinel-2 is supplied as L2A after selecting BetaEarth's
    nine bands and dividing raw digital numbers by 10,000. DISFOR Sentinel-1
    dB x 100 values are mapped to the same [0, 1] values produced by
    BetaEarth's official linear-power normalizer.

    Args:
        model_name: Hugging Face model ID or local checkpoint path.
        sensors: DISFOR sensors to enable.
        backbone: Optional compatible BetaEarth encoder for focused tests.
    """

    def __init__(
        self,
        model_name: str | Path = BETAEARTH_DEFAULT_MODEL,
        sensors: Sequence[str] = ("s1", "s2"),
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__(BETAEARTH_IMAGE_SIZE)
        parsed_sensors = tuple(str(sensor) for sensor in sensors)
        if not parsed_sensors or len(parsed_sensors) != len(set(parsed_sensors)):
            raise ValueError("sensors must contain at least one unique DISFOR sensor.")
        unsupported = set(parsed_sensors) - BETAEARTH_MODALITIES.keys()
        if unsupported:
            raise ValueError(f"Unsupported BetaEarth DISFOR sensors: {sorted(unsupported)}.")

        self.model_name = str(model_name)
        self.sensors = parsed_sensors
        self.backbone = _build_betaearth_backbone(self.model_name) if backbone is None else backbone
        self.backbone.requires_grad_(False)

    def forward(
        self,
        images: Float[torch.Tensor, "batch channel height width"],  # noqa: F722
        *,
        sensor: str,
        dates: tuple[date, ...] | None = None,
        location: tuple[float, float] | None = None,
    ) -> Float[torch.Tensor, "batch embedding height width"]:  # noqa: F722
        """Normalize and embed one batch of independent S1 or S2 frames."""
        del location
        if sensor not in self.sensors:
            raise ValueError(
                f"Sensor {sensor!r} was not loaded into this extractor; configured: {self.sensors}."
            )
        if dates is None or len(dates) != images.shape[0]:
            raise ValueError("BetaEarth requires one acquisition date per frame.")
        day_of_year = torch.tensor(
            [value.timetuple().tm_yday for value in dates],
            dtype=torch.long,
            device=images.device,
        )

        normalized = _normalize_disfor(images, sensor=sensor)
        modality = BETAEARTH_MODALITIES[sensor]
        amp_enabled = (
            images.device.type == "cuda" and torch.cuda.get_device_capability(images.device)[0] >= 8
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            output = self.backbone(
                {modality: normalized, "timestamp": day_of_year},
                modalities=[modality],
            )
        if output.ndim != 4 or output.shape[-1] != BETAEARTH_EMBEDDING_DIM:
            raise ValueError(
                "BetaEarth encoder must return (batch, height, width, 64), got "
                f"{tuple(output.shape)}."
            )
        output = F.normalize(output.to(dtype=torch.float32), p=2, dim=-1)
        return output.permute(0, 3, 1, 2)

    def configuration(self) -> Mapping[str, Any]:
        """Return checkpoint, modality, band, and normalization provenance."""
        return {
            **super().configuration(),
            "model_name": self.model_name,
            "sensors": list(self.sensors),
            "modalities": [BETAEARTH_MODALITIES[sensor] for sensor in self.sensors],
            "s2_band_indices": list(BETAEARTH_S2_INDICES),
            "s2_model_bands": list(BETAEARTH_S2_BANDS),
            "s2_normalization": "raw_l2a_dn_divide_10000",
            "s1_source": "calibrated_db_x100",
            "s1_normalization": "clip((db + 25) / 25, 0, 1)",
            "output_normalization": "per_pixel_l2",
        }


def _normalize_disfor(images: torch.Tensor, *, sensor: str) -> torch.Tensor:
    values = images.to(dtype=torch.float32)
    if sensor == "s2":
        return values[:, BETAEARTH_S2_INDICES] / 10_000.0
    if sensor == "s1":
        decibels = values / 100.0
        return ((decibels + 25.0) / 25.0).clamp_(0.0, 1.0)
    raise ValueError(f"Unsupported BetaEarth DISFOR sensor {sensor!r}.")


def _build_betaearth_backbone(model_name: str) -> nn.Module:
    try:
        from betaearth import BetaEarth
    except ModuleNotFoundError as error:
        if error.name is not None and not error.name.startswith(
            ("betaearth", "segmentation_models_pytorch")
        ):
            raise
        raise ModuleNotFoundError(
            "BetaEarth extraction requires the embeddings dependency group. "
            "Install it with `uv sync --group embeddings`."
        ) from error

    return BetaEarth.from_pretrained(model_name, device="cpu").encoder
