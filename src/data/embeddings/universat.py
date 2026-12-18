from __future__ import annotations

import importlib.util
import sys
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from jaxtyping import Float, Int
from torch import nn

from src.data.embeddings.base import ImageEmbeddingExtractor

UNIVERSAT_DEFAULT_IMAGE_SIZE = 64
UNIVERSAT_DEFAULT_PATCH_SIZE_METERS = 40
UNIVERSAT_REPO_ID = "g-astruc/UniverSat"
UNIVERSAT_INPUT_RESOLUTION_METERS = 10.0

UNIVERSAT_BANDS = {
    "s1": ("VV", "VH"),
    "s2": ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"),
}
UNIVERSAT_WAVELENGTHS = {
    "s1": ("VV", "VH"),
    "s2": (0.49, 0.56, 0.665, 0.705, 0.74, 0.783, 0.833, 0.865, 1.61, 2.19),
}

# DISFOR stores S1 as dB x 100 and S2 as reflectance DNs. These statistics
# were computed in those exact representations. UniverSat does not normalize
# inputs internally, so unseen DISFOR data is standardized before encoding.
UNIVERSAT_MEAN = {
    "s1": (-984.0296118079, -1657.8049014931),
    "s2": (
        1093.3086177963,
        1289.6035569794,
        1340.7699710590,
        1645.4377741540,
        2368.7261355742,
        2671.8687861584,
        2762.8462405191,
        2840.0254448152,
        2205.1463368467,
        1680.7167213788,
    ),
}
UNIVERSAT_STD = {
    "s1": (301.1186437582, 301.7831801576),
    "s2": (
        963.0792344802,
        1061.2905101019,
        1123.5722430587,
        1272.1517323939,
        1747.5030033989,
        1985.6876428553,
        2077.8530579460,
        2107.7630428183,
        1625.0559398761,
        1263.0591176602,
    ),
}

# DISFOR S2 order is B01, B02, ..., B8A, B09, B11, B12. UniverSat's registered
# S2 representation omits B01 and B09.
DISFOR_S2_CHANNELS = 12
UNIVERSAT_S2_INDICES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11)


class UniverSatEmbeddingExtractor(ImageEmbeddingExtractor):
    """Extract dense UniverSat features from independent DISFOR frames.

    Args:
        input_size: Square input window side in 10 m DISFOR pixels.
        patch_size_meters: UniverSat latent patch side in metres.
        model_sys_path: Checkout of the official UniverSat repository.
        repo_id: Hugging Face model ID or local pretrained-model directory.
        sensors: DISFOR sensors to support.
        compile_model: Official UniverSat compilation mode: False for eager,
            True or "fast" for default torch.compile, "max" for max-autotune.
        backbone: Optional compatible pretrained model for focused tests.
    """

    def __init__(
        self,
        input_size: int = UNIVERSAT_DEFAULT_IMAGE_SIZE,
        patch_size_meters: int = UNIVERSAT_DEFAULT_PATCH_SIZE_METERS,
        model_sys_path: str | Path | None = None,
        repo_id: str = UNIVERSAT_REPO_ID,
        sensors: Sequence[str] = ("s1", "s2"),
        compile_model: bool | str = False,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__(input_size)
        if patch_size_meters <= 0 or patch_size_meters % 10 != 0:
            raise ValueError("patch_size_meters must be a positive multiple of 10.")
        patch_pixels = patch_size_meters // 10
        if input_size % patch_pixels != 0:
            raise ValueError(
                f"input_size={input_size} must be divisible by the "
                f"{patch_pixels}-pixel UniverSat patch."
            )
        parsed_sensors = tuple(str(sensor) for sensor in sensors)
        if not parsed_sensors or len(parsed_sensors) != len(set(parsed_sensors)):
            raise ValueError("sensors must contain at least one unique DISFOR sensor.")
        unsupported = set(parsed_sensors) - UNIVERSAT_BANDS.keys()
        if unsupported:
            raise ValueError(f"Unsupported UniverSat DISFOR sensors: {sorted(unsupported)}.")

        self.patch_size_meters = patch_size_meters
        self.model_sys_path = None if model_sys_path is None else Path(model_sys_path)
        self.repo_id = repo_id
        self.sensors = parsed_sensors
        self.compile_model = compile_model
        self.backbone = (
            _build_universat_backbone(
                model_sys_path=self.model_sys_path,
                repo_id=repo_id,
                compile_model=compile_model,
            )
            if backbone is None
            else backbone
        )
        self.backbone.requires_grad_(False)

        for sensor in self.sensors:
            self.register_buffer(
                f"_{sensor}_mean",
                torch.tensor(UNIVERSAT_MEAN[sensor], dtype=torch.float32)[None, :, None, None],
                persistent=False,
            )
            self.register_buffer(
                f"_{sensor}_std",
                torch.tensor(UNIVERSAT_STD[sensor], dtype=torch.float32)[None, :, None, None],
                persistent=False,
            )

    def forward(
        self,
        images: Float[torch.Tensor, "batch channel height width"],  # noqa: F722
        *,
        sensor: str,
        dates: tuple[date, ...] | None = None,
        location: tuple[float, float] | None = None,
    ) -> Float[torch.Tensor, "batch embedding height width"]:  # noqa: F722
        """Normalize a snapshot and return one dense feature per input pixel."""
        del dates, location
        if sensor not in self.sensors:
            raise ValueError(
                f"Sensor {sensor!r} was not loaded into this extractor; configured: {self.sensors}."
            )
        expected_channels = 2 if sensor == "s1" else DISFOR_S2_CHANNELS
        if images.ndim != 4 or images.shape[1] != expected_channels:
            raise ValueError(
                f"DISFOR {sensor} input must have shape (batch, {expected_channels}, height, width), "
                f"got {tuple(images.shape)}."
            )
        if images.shape[-2:] != (self.input_size, self.input_size):
            raise ValueError(
                f"UniverSat input must be {self.input_size}x{self.input_size}, "
                f"got {tuple(images.shape[-2:])}."
            )

        selected = images if sensor == "s1" else images[:, UNIVERSAT_S2_INDICES]
        normalized = selected.to(dtype=torch.float32)
        normalized = (normalized - getattr(self, f"_{sensor}_mean")) / getattr(
            self, f"_{sensor}_std"
        )
        tokens, _ = self.backbone.encode(
            {sensor: normalized},
            patch_size=self.patch_size_meters,
            output_grid=self.input_size,
            wavelengths={sensor: list(UNIVERSAT_WAVELENGTHS[sensor])},
            input_res={sensor: UNIVERSAT_INPUT_RESOLUTION_METERS},
            subpatches={sensor: 1},
        )
        expected_tokens = self.input_size**2
        if tokens.ndim != 3 or tokens.shape[:2] != (images.shape[0], expected_tokens):
            raise ValueError(
                "UniverSat returned an unexpected dense token shape: "
                f"{tuple(tokens.shape)}; expected (batch, {expected_tokens}, embedding)."
            )
        # UniverSat emits spatial tokens in row-major order over the G x G grid.
        return tokens.reshape(
            images.shape[0], self.input_size, self.input_size, tokens.shape[-1]
        ).permute(0, 3, 1, 2)

    def forward_series(
        self,
        images: Float[torch.Tensor, "batch time channel height width"],  # noqa: F722
        *,
        sensor: str,
        dates: Int[torch.Tensor, "batch time"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch embedding height width"]:  # noqa: F722
        """Jointly encode an unpadded window using official day-of-year timestamps."""
        assert sensor in self.sensors
        assert images.ndim == 5 and dates.shape == images.shape[:2]
        assert images.shape[1] > 0 and (dates > 0).all()
        assert images.shape[-2:] == (self.input_size, self.input_size)
        assert images.shape[2] == (2 if sensor == "s1" else DISFOR_S2_CHANNELS)
        selected = images if sensor == "s1" else images[:, :, UNIVERSAT_S2_INDICES]
        normalized = (selected.float() - getattr(self, f"_{sensor}_mean")[:, None]) / getattr(
            self, f"_{sensor}_std"
        )[:, None]
        day_of_year = torch.tensor(
            [date.fromordinal(value).timetuple().tm_yday for value in dates.flatten().tolist()],
            device=images.device,
            dtype=torch.long,
        ).reshape(dates.shape)
        tokens, _ = self.backbone.encode(
            {sensor: normalized, f"{sensor}_dates": day_of_year},
            patch_size=self.patch_size_meters,
            output_grid=self.input_size,
            wavelengths={sensor: list(UNIVERSAT_WAVELENGTHS[sensor])},
            input_res={sensor: UNIVERSAT_INPUT_RESOLUTION_METERS},
            subpatches={sensor: 1},
        )
        assert tokens.ndim == 3 and tokens.shape[:2] == (len(images), self.input_size**2)
        return tokens.reshape(
            len(images), self.input_size, self.input_size, tokens.shape[-1]
        ).permute(0, 3, 1, 2)

    def configuration(self) -> Mapping[str, Any]:
        """Return model, geometry, sensor metadata, and normalization provenance."""
        return {
            **super().configuration(),
            "repo_id": self.repo_id,
            "model_sys_path": self.model_sys_path,
            "sensors": list(self.sensors),
            "patch_size_meters": self.patch_size_meters,
            "output_grid": self.input_size,
            "input_resolution_meters": UNIVERSAT_INPUT_RESOLUTION_METERS,
            "bands": {sensor: list(UNIVERSAT_BANDS[sensor]) for sensor in self.sensors},
            "wavelengths": {sensor: list(UNIVERSAT_WAVELENGTHS[sensor]) for sensor in self.sensors},
            "normalization": "disfor_10_per_band_zscore",
            "normalization_mean": {sensor: list(UNIVERSAT_MEAN[sensor]) for sensor in self.sensors},
            "normalization_std": {sensor: list(UNIVERSAT_STD[sensor]) for sensor in self.sensors},
            "compile_model": self.compile_model,
        }


def _build_universat_backbone(
    *,
    model_sys_path: Path | None,
    repo_id: str,
    compile_model: bool | str,
) -> nn.Module:
    if model_sys_path is None:
        raise ValueError(
            "UniverSat requires model_sys_path pointing to an official UniverSat checkout."
        )
    hub = _load_universat_hub(model_sys_path)
    # hubconf.py inserts the UniverSat root and src/ into sys.path at import
    # time, and from_pretrained imports the repo's models package lazily during
    # construction. Restore sys.path only once the backbone is fully built.
    path_snapshot = list(sys.path)
    try:
        model = hub.UniverSat.from_pretrained(repo_id, compile=compile_model)
    finally:
        sys.path[:] = path_snapshot
    if not isinstance(model, nn.Module):
        raise TypeError("UniverSat.from_pretrained() must return a torch.nn.Module.")
    return model


def _load_universat_hub(source_root: Path) -> ModuleType:
    source_root = source_root.expanduser().resolve()
    hub_path = source_root / "hubconf.py"
    registry_path = source_root / "modality_registry.py"
    if not hub_path.is_file() or not registry_path.is_file():
        raise FileNotFoundError(
            f"UniverSat source must contain hubconf.py and modality_registry.py: {source_root}."
        )

    module_name = f"_disfor_universat_hubconf_{abs(hash(source_root))}"
    existing = sys.modules.get(module_name)
    if isinstance(existing, ModuleType):
        return existing
    spec = importlib.util.spec_from_file_location(module_name, hub_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load UniverSat hub module from {hub_path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[module_name]
        raise
    return module
