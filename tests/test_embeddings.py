from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from src.data.embeddings.betaearth import (
    BETAEARTH_EMBEDDING_DIM,
    BETAEARTH_IMAGE_SIZE,
    BetaEarthEmbeddingExtractor,
)
from src.data.embeddings.global_canopy_height import (
    GCHM_EMBEDDING_DIM,
    GCHM_INPUT_SIZE,
    GlobalCanopyHeightEmbeddingExtractor,
)
from src.data.embeddings.olmoearth import (
    OLMOEARTH_COMPUTED_MEAN,
    OlmoEarthEmbeddingExtractor,
)
from src.data.embeddings.terramind import (
    TERRAMIND_IMAGE_SIZE,
    TERRAMIND_V1_MEAN,
    TerraMindEmbeddingExtractor,
)


class _DummyBetaEarth(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_batch: dict[str, torch.Tensor] = {}

    def forward(self, batch: dict[str, torch.Tensor], modalities: list[str]) -> torch.Tensor:
        self.last_batch = batch
        image = batch[modalities[0]]
        return torch.ones(
            image.shape[0],
            image.shape[2],
            image.shape[3],
            BETAEARTH_EMBEDDING_DIM,
            device=image.device,
        )


class _RecordingGCHMEntryBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_input: torch.Tensor | None = None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.last_input = images
        return images[:, :1].expand(-1, GCHM_EMBEDDING_DIM, -1, -1)


class _DummyGCHM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.entry_block = _RecordingGCHMEntryBlock()
        self.sepconv_blocks = nn.Identity()


class _DummyTerraMind(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_batch: dict[str, torch.Tensor] = {}

    def forward(self, batch: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        self.last_batch = batch
        b = next(iter(batch.values())).shape[0]
        grid = TERRAMIND_IMAGE_SIZE // 16
        return [torch.ones(b, grid * grid, 32)]


class _DummyOlmoEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.sample: Any = None

    def forward(self, sample: Any, **kwargs: Any) -> dict[str, Any]:
        self.sample = sample
        modality = "sentinel1" if sample.sentinel1 is not None else "sentinel2_l2a"
        values = getattr(sample, modality)
        tokens = torch.zeros(values.shape[0], 2, 2, 1, 1, 32)
        return {"tokens_and_masks": SimpleNamespace(**{modality: tokens})}


def _olmo_sample_factory(**kwargs: Any) -> SimpleNamespace:
    values = {
        "sentinel1": None,
        "sentinel1_mask": None,
        "sentinel2_l2a": None,
        "sentinel2_l2a_mask": None,
        **kwargs,
    }
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("sensor", "channels", "expected_modality"),
    [("s1", 2, "s1_rtc"), ("s2", 12, "s2_l2a")],
)
def test_betaearth_extractor_forward_and_norm(
    sensor: str, channels: int, expected_modality: str
) -> None:
    backbone = _DummyBetaEarth()
    extractor = BetaEarthEmbeddingExtractor(backbone=backbone)
    images = torch.zeros(1, channels, BETAEARTH_IMAGE_SIZE, BETAEARTH_IMAGE_SIZE)
    output = extractor(images, sensor=sensor, dates=(date(2020, 2, 29),))

    assert output.shape == (1, BETAEARTH_EMBEDDING_DIM, BETAEARTH_IMAGE_SIZE, BETAEARTH_IMAGE_SIZE)
    assert torch.allclose(torch.linalg.vector_norm(output, dim=1), torch.ones_like(output[:, 0]))
    assert not any(p.requires_grad for p in extractor.parameters())
    assert expected_modality in backbone.last_batch
    assert torch.equal(backbone.last_batch["timestamp"], torch.tensor([60]))


def test_global_canopy_height_extractor_uses_one_model_and_location() -> None:
    backbone = _DummyGCHM()
    extractor = GlobalCanopyHeightEmbeddingExtractor(
        download_dir="unused",
        backbone=backbone,
        input_mean=[0.0] * 15,
        input_std=[1.0] * 15,
    )
    images = torch.full((1, 12, GCHM_INPUT_SIZE, GCHM_INPUT_SIZE), 2.0)

    output = extractor(images, sensor="s2", location=(60.0, 90.0))

    assert output.shape == (1, GCHM_EMBEDDING_DIM, GCHM_INPUT_SIZE, GCHM_INPUT_SIZE)
    assert backbone.entry_block.last_input is not None
    location_channels = backbone.entry_block.last_input[0, 12:, 0, 0]
    torch.testing.assert_close(location_channels, torch.tensor([60.0, 1.0, 0.0]), atol=1e-6, rtol=0)
    assert extractor.configuration()["model_id"] == 0
    assert not any(parameter.requires_grad for parameter in extractor.parameters())

    with pytest.raises(ValueError, match="requires a sample location"):
        extractor(images, sensor="s2")
    with pytest.raises(ValueError, match="supports only sensor='s2'"):
        extractor(images, sensor="s1", location=(60.0, 90.0))


def test_terramind_extractor_forward_and_normalization() -> None:
    backbone = _DummyTerraMind()
    extractor = TerraMindEmbeddingExtractor(
        model_name="terramind_v1_tiny",
        sensors=["s1", "s2"],
        backbone=backbone,
    )
    s1_mean = torch.tensor(TERRAMIND_V1_MEAN["s1"])[None, :, None, None]
    images = (s1_mean * 100).expand(1, 2, TERRAMIND_IMAGE_SIZE, TERRAMIND_IMAGE_SIZE)

    output = extractor(images, sensor="s1")

    assert output.shape == (1, 32, 14, 14)
    assert not any(p.requires_grad for p in extractor.parameters())
    assert torch.count_nonzero(backbone.last_batch["S1GRD"]) == 0


def test_olmoearth_extractor_s2_and_s1() -> None:
    model = nn.Module()
    model.encoder = _DummyOlmoEncoder()
    extractor = OlmoEarthEmbeddingExtractor(
        input_size=8,
        patch_size=4,
        model=model,
        sample_factory=_olmo_sample_factory,
    )

    s2_images = torch.zeros(1, 12, 8, 8)
    s2_out = extractor(s2_images, sensor="s2", dates=(date(2024, 6, 15),))
    assert s2_out.shape == (1, 32, 2, 2)
    assert model.encoder.sample.timestamps.tolist() == [[[15, 5, 2024]]]

    mean = torch.tensor(OLMOEARTH_COMPUTED_MEAN["s1"])
    s1_images = (mean * 100)[None, :, None, None].expand(1, 2, 8, 8)
    s1_out = extractor(s1_images, sensor="s1", dates=(date(2020, 1, 2),))
    assert s1_out.shape == (1, 32, 2, 2)
    torch.testing.assert_close(model.encoder.sample.sentinel1[0, 0, 0, 0], torch.full((2,), 0.5))
