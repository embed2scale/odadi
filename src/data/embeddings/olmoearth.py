from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import torch
from jaxtyping import Float, Int
from torch import nn

from src.data.embeddings.base import ImageEmbeddingExtractor

OLMOEARTH_MODEL_ID = "OLMOEARTH_V1_2_BASE"
OLMOEARTH_INPUT_SIZE = 128
OLMOEARTH_PATCH_SIZE = 4
OLMOEARTH_INPUT_RESOLUTION_METERS = 10

# DISFOR assembles S2 in B01, B02, ..., B12 order. OLMoEarth tokenizes the
# native-resolution band sets consecutively: 10 m, then 20 m, then 60 m.
OLMOEARTH_S2_BANDS = (
    "B02",
    "B03",
    "B04",
    "B08",
    "B05",
    "B06",
    "B07",
    "B8A",
    "B11",
    "B12",
    "B01",
    "B09",
)
OLMOEARTH_S2_INDICES = (1, 2, 3, 7, 4, 5, 6, 8, 10, 11, 0, 9)
OLMOEARTH_S1_BANDS = ("vv", "vh")

# Official computed pretraining statistics, in the model band orders above.
# Normalizer(std_multiplier=2) maps mean +/- 2 std to 0/1 without clipping.
OLMOEARTH_COMPUTED_MEAN = {
    "s1": (-11.648990747328444, -17.745436133270044),
    "s2": (
        1188.9412572078477,
        1407.7739105458452,
        1513.0573882432757,
        2755.481305028308,
        1890.9893042634167,
        2483.7812315422448,
        2722.728248756412,
        2885.570263047681,
        2562.852607796968,
        1914.1383249044113,
        1115.8494388252218,
        3269.812554170875,
    ),
}
OLMOEARTH_COMPUTED_STD = {
    "s1": (10.840350299936597, 10.216274681392647),
    "s2": (
        1859.1923971769581,
        1727.7387413631088,
        1740.7757298757895,
        1612.2565699990187,
        1754.7320388511766,
        1622.1172720635755,
        1621.8226170190276,
        1611.3587521042082,
        1441.5471830655151,
        1328.8914382756407,
        1955.6991794280914,
        2651.088425085525,
    ),
}
SENSOR_MODALITIES = {"s1": "sentinel1", "s2": "sentinel2_l2a"}
# v1.2 Base's checkpoint tokenization config jointly embeds all bands of each
# satellite modality. This intentionally differs from earlier three-set S2 configs.
SENSOR_BAND_SET_COUNTS = {"s1": 1, "s2": 1}


class OlmoEarthEmbeddingExtractor(ImageEmbeddingExtractor):
    """Extract OLMoEarth v1.2 Base features from independent DISFOR frames.

    Each acquisition is presented as a one-timestep sample with its real date.
    v1.2 Base jointly tokenizes all bands of each modality, so every frame has
    one temporal slot and one band-set slot in the encoder output.

    Args:
        input_size: Square input size at 10 m/pixel, at most 128 pixels.
        patch_size: FlexiViT patch size from 1 through 8.
        model_path: Optional local directory containing ``config.json`` and
            ``weights.pth``. By default, v1.2 Base is loaded from Hugging Face.
        model: Optional compatible pretrained model, primarily for focused tests.
        compile_model: Compile the encoder with a dynamic batch dimension.
        sample_factory: Optional compatible ``MaskedOlmoEarthSample`` constructor.
    """

    def __init__(
        self,
        input_size: int = OLMOEARTH_INPUT_SIZE,
        patch_size: int = OLMOEARTH_PATCH_SIZE,
        model_path: str | Path | None = None,
        model: nn.Module | None = None,
        compile_model: bool = False,
        sample_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(input_size)
        if input_size > OLMOEARTH_INPUT_SIZE:
            raise ValueError("OLMoEarth input_size must not exceed 128 pixels.")
        if not 1 <= patch_size <= 8:
            raise ValueError("OLMoEarth patch_size must be between 1 and 8.")
        if input_size % patch_size != 0:
            raise ValueError("OLMoEarth input_size must be divisible by patch_size.")

        self.patch_size = patch_size
        self.model_path = None if model_path is None else Path(model_path)
        self.model = _build_olmoearth_model(self.model_path) if model is None else model
        self.model.requires_grad_(False)
        self.compile_model = compile_model
        if compile_model:
            self.model.encoder = torch.compile(self.model.encoder, dynamic=True)
        self.sample_factory = sample_factory or _load_sample_factory()

        for sensor in SENSOR_MODALITIES:
            mean = torch.tensor(OLMOEARTH_COMPUTED_MEAN[sensor], dtype=torch.float32)
            std = torch.tensor(OLMOEARTH_COMPUTED_STD[sensor], dtype=torch.float32)
            self.register_buffer(
                f"_{sensor}_minimum",
                (mean - 2.0 * std)[None, :, None, None],
                persistent=False,
            )
            self.register_buffer(
                f"_{sensor}_range",
                (4.0 * std)[None, :, None, None],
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
        """Normalize one-timestep samples and return spatial encoder features."""
        del location
        if sensor not in SENSOR_MODALITIES:
            raise ValueError(f"Unsupported OLMoEarth DISFOR sensor {sensor!r}.")
        if dates is None:
            raise ValueError("OLMoEarth extraction requires each frame's acquisition date.")
        if len(dates) != images.shape[0]:
            raise ValueError(f"Received {images.shape[0]} images but {len(dates)} dates.")

        ordinals = torch.tensor([[value.toordinal()] for value in dates])
        return self.forward_series(images[:, None], sensor=sensor, dates=ordinals)

    def forward_series(
        self,
        images: Float[torch.Tensor, "batch time channel height width"],  # noqa: F722
        *,
        sensor: str,
        dates: Int[torch.Tensor, "batch time"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch embedding token_y token_x"]:  # noqa: F722
        """Jointly encode valid acquisitions, then pool temporal and band-set tokens.

        Dates use Gregorian ordinals. Every supplied acquisition must be valid;
        callers batch equal-length windows rather than passing padded images.
        """
        assert sensor in SENSOR_MODALITIES
        assert images.ndim == 5 and dates.shape == images.shape[:2]
        batch, timesteps, channels, height, width = images.shape
        assert timesteps > 0 and (dates > 0).all()
        expected_channels = 2 if sensor == "s1" else 12
        assert channels == expected_channels
        assert height == width == self.input_size
        ordered = images.to(dtype=torch.float32)
        if sensor == "s1":
            ordered = ordered / 100.0
        else:
            ordered = ordered[:, :, OLMOEARTH_S2_INDICES]
        normalized = (ordered - getattr(self, f"_{sensor}_minimum")[:, None]) / getattr(
            self, f"_{sensor}_range"
        )[:, None]
        timestamps = _timestamps(
            [date.fromordinal(value) for value in dates.flatten().tolist()], device=images.device
        ).reshape(batch, timesteps, 3)
        modality = SENSOR_MODALITIES[sensor]
        sample = self.sample_factory(
            timestamps=timestamps,
            **{
                modality: normalized.permute(0, 3, 4, 1, 2),
                f"{modality}_mask": torch.zeros(
                    (batch, height, width, timesteps, SENSOR_BAND_SET_COUNTS[sensor]),
                    dtype=torch.float32,
                    device=images.device,
                ),
            },
        )
        encoded = self.model.encoder(
            sample,
            patch_size=self.patch_size,
            input_res=OLMOEARTH_INPUT_RESOLUTION_METERS,
            fast_pass=True,
        )["tokens_and_masks"]
        tokens = getattr(encoded, modality)
        assert isinstance(tokens, torch.Tensor) and tokens.ndim == 6
        assert tokens.shape[3:5] == (timesteps, SENSOR_BAND_SET_COUNTS[sensor])
        return tokens.mean(dim=(3, 4)).permute(0, 3, 1, 2)

    def configuration(self) -> Mapping[str, Any]:
        """Return model, geometry, band order, and normalization provenance."""
        return {
            **super().configuration(),
            "model_id": OLMOEARTH_MODEL_ID,
            "model_path": self.model_path,
            "sensors": list(SENSOR_MODALITIES),
            "modalities": list(SENSOR_MODALITIES.values()),
            "input_size": self.input_size,
            "patch_size": self.patch_size,
            "input_resolution_meters": OLMOEARTH_INPUT_RESOLUTION_METERS,
            "compile_model": self.compile_model,
            "s1_source_scale": 100.0,
            "s1_model_bands": list(OLMOEARTH_S1_BANDS),
            "s2_source_indices": list(OLMOEARTH_S2_INDICES),
            "s2_model_bands": list(OLMOEARTH_S2_BANDS),
            "normalization": "official_computed_mean_plus_minus_2std_unclipped",
            "normalization_mean": {
                sensor: list(values) for sensor, values in OLMOEARTH_COMPUTED_MEAN.items()
            },
            "normalization_std": {
                sensor: list(values) for sensor, values in OLMOEARTH_COMPUTED_STD.items()
            },
            "temporal_mode": "independent_frame_with_acquisition_date",
            "checkpoint_band_set_counts": dict(SENSOR_BAND_SET_COUNTS),
            "token_pooling": "mean_over_single_timestep_and_single_band_set",
        }


def _timestamps(dates: Sequence[date], *, device: torch.device) -> torch.Tensor:
    """Convert dates to OLMoEarth's day, zero-indexed month, year format."""
    return torch.tensor(
        [(value.day, value.month - 1, value.year) for value in dates],
        dtype=torch.long,
        device=device,
    ).unsqueeze(1)


def _load_sample_factory() -> Callable[..., Any]:
    try:
        from olmoearth_pretrain_minimal.olmoearth_pretrain_v1.utils.datatypes import (
            MaskedOlmoEarthSample,
        )
    except ModuleNotFoundError as error:
        if error.name is not None and not error.name.startswith("olmoearth_pretrain_minimal"):
            raise
        raise ModuleNotFoundError(
            "OLMoEarth extraction requires the embedding dependencies. "
            "Install them with `uv sync --group embeddings`."
        ) from error
    return MaskedOlmoEarthSample


def _build_olmoearth_model(model_path: Path | None) -> nn.Module:
    try:
        from olmoearth_pretrain_minimal import ModelID, load_model_from_id, load_model_from_path
    except ModuleNotFoundError as error:
        if error.name is not None and not error.name.startswith("olmoearth_pretrain_minimal"):
            raise
        raise ModuleNotFoundError(
            "OLMoEarth extraction requires the embedding dependencies. "
            "Install them with `uv sync --group embeddings`."
        ) from error

    if model_path is not None:
        return load_model_from_path(model_path.expanduser().resolve(), load_weights=True)
    return load_model_from_id(ModelID[OLMOEARTH_MODEL_ID], load_weights=True)
