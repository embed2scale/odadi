from __future__ import annotations

import shutil
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import torch
from jaxtyping import Float
from torch import nn
from torch.hub import download_url_to_file

from src.data.components.sensors import S2_BANDS
from src.data.embeddings.base import ImageEmbeddingExtractor

GCHM_INPUT_SIZE = 15
GCHM_EMBEDDING_DIM = 256
GCHM_MODEL_ID = 0
GCHM_FINETUNE_STRATEGY = "FT_Lm_SRCB"
GCHM_RELEASE_URL = (
    "https://github.com/langnico/global-canopy-height-model/releases/download/"
    "v1.0-trained-model-weights/trained_models_GLOBAL_GEDI_2019_2020.zip"
)
GCHM_RELEASE_SHA256 = "e817c6eff824acb8e414956517462c411d2326ef729ad076d0859adaa67bdc8b"
GCHM_SOURCE_REVISION = "f952ed241a23b7e01283dcb76627de985f7597f8"
GCHM_MODEL_ROOT = f"GLOBAL_GEDI_2019_2020/model_{GCHM_MODEL_ID}/{GCHM_FINETUNE_STRATEGY}"
GCHM_REQUIRED_FILES = (
    "checkpoint.pt",
    "train_input_mean.npy",
    "train_input_std.npy",
)


class GlobalCanopyHeightEmbeddingExtractor(ImageEmbeddingExtractor):
    """Extract the last dense feature map from one global canopy-height model.

    This uses only the released ``model_0/FT_Lm_SRCB`` ensemble member. The
    model was trained with 15-pixel patches and 15 channels: the twelve DISFOR
    Sentinel-2 bands, latitude, sine longitude, and cosine longitude.

    Args:
        download_dir: Directory used to cache the official model checkpoint.
        backbone: Optional compatible Xception model for focused tests.
        input_mean: Optional 15-channel normalization mean for focused tests.
        input_std: Optional 15-channel normalization standard deviation for tests.
    """

    def __init__(
        self,
        download_dir: str | Path,
        backbone: nn.Module | None = None,
        input_mean: Sequence[float] | None = None,
        input_std: Sequence[float] | None = None,
    ) -> None:
        super().__init__(GCHM_INPUT_SIZE)
        self.download_dir = str(Path(download_dir).expanduser().resolve())

        if backbone is None:
            model_dir = _ensure_model_files(Path(self.download_dir))
            backbone = _build_backbone(model_dir / "checkpoint.pt")
            input_mean = np.load(model_dir / "train_input_mean.npy").tolist()
            input_std = np.load(model_dir / "train_input_std.npy").tolist()
        if input_mean is None or input_std is None:
            raise ValueError("input_mean and input_std are required with an injected backbone.")
        if len(input_mean) != 15 or len(input_std) != 15:
            raise ValueError("Global canopy-height normalization must contain 15 channels.")

        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.register_buffer(
            "_mean",
            torch.tensor(input_mean, dtype=torch.float32)[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "_std",
            torch.tensor(input_std, dtype=torch.float32)[None, :, None, None],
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
        """Normalize Sentinel-2 and return the final 256-channel feature map."""
        del dates
        if sensor != "s2":
            raise ValueError("Global canopy-height extraction supports only sensor='s2'.")
        expected_shape = (len(S2_BANDS), self.input_size, self.input_size)
        if tuple(images.shape[1:]) != expected_shape:
            raise ValueError(
                "Global canopy-height input must have shape "
                f"(batch, {expected_shape[0]}, {expected_shape[1]}, {expected_shape[2]}), "
                f"got {tuple(images.shape)}."
            )
        if location is None:
            raise ValueError("Global canopy-height extraction requires a sample location.")

        latitude, longitude = location
        spatial_shape = (images.shape[0], 1, images.shape[2], images.shape[3])
        latitude_channel = images.new_full(spatial_shape, latitude, dtype=torch.float32)
        longitude_radians = torch.deg2rad(images.new_tensor(longitude, dtype=torch.float32))
        longitude_sin = torch.sin(longitude_radians).expand(spatial_shape)
        longitude_cos = torch.cos(longitude_radians).expand(spatial_shape)
        model_input = torch.cat(
            (
                images.to(dtype=torch.float32),
                latitude_channel,
                longitude_sin,
                longitude_cos,
            ),
            dim=1,
        )
        normalized = (model_input - self._mean) / self._std

        features = self.backbone.entry_block(normalized)
        return self.backbone.sepconv_blocks(features) + features

    def configuration(self) -> Mapping[str, Any]:
        """Return model, checkpoint, input, and output provenance."""
        return {
            **super().configuration(),
            "source_repository": "https://github.com/langnico/global-canopy-height-model",
            "source_revision": GCHM_SOURCE_REVISION,
            "release_url": GCHM_RELEASE_URL,
            "release_sha256": GCHM_RELEASE_SHA256,
            "model_id": GCHM_MODEL_ID,
            "finetune_strategy": GCHM_FINETUNE_STRATEGY,
            "source_bands": list(S2_BANDS),
            "location_channels": ["latitude", "sin(longitude)", "cos(longitude)"],
            "location_geometry": "sample_center_constant_over_patch",
            "normalization": "released_model_0_input_statistics",
            "feature_layer": "long_skip_output_before_prediction_heads",
            "embedding_dim": GCHM_EMBEDDING_DIM,
        }


def _build_backbone(checkpoint_path: Path) -> nn.Module:
    try:
        from gchm.models.xception_sentinel2 import XceptionS2
    except ModuleNotFoundError as error:
        if error.name is not None and not error.name.startswith("gchm"):
            raise
        raise ModuleNotFoundError(
            "Global canopy-height extraction requires the embeddings dependency group. "
            "Install it with `uv sync --group embeddings`."
        ) from error

    model = XceptionS2(
        in_channels=15,
        out_channels=1,
        num_sepconv_blocks=8,
        num_sepconv_filters=GCHM_EMBEDDING_DIM,
        returns="variances_exp",
        long_skip=True,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def _ensure_model_files(download_dir: Path) -> Path:
    model_dir = download_dir / GCHM_MODEL_ROOT
    targets = [model_dir / filename for filename in GCHM_REQUIRED_FILES]
    if all(target.is_file() for target in targets):
        return model_dir

    download_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=download_dir,
        prefix="gchm-release-",
        suffix=".zip",
        delete=False,
    ) as temporary:
        archive_path = Path(temporary.name)
    try:
        download_url_to_file(
            GCHM_RELEASE_URL,
            archive_path,
            hash_prefix=GCHM_RELEASE_SHA256,
            progress=True,
        )
        model_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as archive:
            for filename, target in zip(GCHM_REQUIRED_FILES, targets, strict=True):
                member = f"{GCHM_MODEL_ROOT}/{filename}"
                with (
                    archive.open(member) as source,
                    tempfile.NamedTemporaryFile(
                        dir=model_dir,
                        prefix=f".{filename}.",
                        delete=False,
                    ) as output,
                ):
                    temporary_target = Path(output.name)
                    shutil.copyfileobj(source, output)
                temporary_target.replace(target)
    finally:
        archive_path.unlink(missing_ok=True)
    return model_dir
