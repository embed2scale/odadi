# Original SITS-BERT: Copyright (c) 2024 linlei1214, MIT license.
# https://github.com/linlei1214/SITS-BERT
# See LICENSE.SITS-BERT in this directory for the upstream notice and terms.

"""Paper-compatible SITS-BERT components for binary forest disturbance detection."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path

import torch
from jaxtyping import Bool, Float, Int
from torch import nn
from torch.nn import functional as F

from src.data.components.sensors import S2_BANDS
from src.models.components.aggregators import DisforAggregator
from src.models.components.disfor_model import DisforModel
from src.models.components.heads.predictors import PaperBinaryPredictor
from src.models.components.image_processors import ImageProcessor
from src.models.components.types import EncodedSampleBatch, EncodedTimeSeriesBatch

PAPER_S2_BANDS: tuple[str, ...] = (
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


class PaperS2ImageProcessor(ImageProcessor):
    """Select the paper's ten Sentinel-2 bands at the center pixel."""

    def __init__(self, sensor: str = "s2") -> None:
        """Initialize the fixed Sentinel-2 band selector.

        Args:
            sensor: Physical sensor name. The paper model requires ``s2``.
        """
        if sensor != "s2":
            raise ValueError(f"PaperS2ImageProcessor requires sensor='s2', got {sensor!r}.")
        super().__init__(sensor=sensor, center_pixel_only=True)
        self.band_indices = tuple(S2_BANDS.index(band) for band in PAPER_S2_BANDS)

    def forward(
        self,
        values: Float[torch.Tensor, "batch time channel height width"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch time paper_band 1 1"]:  # noqa: F722
        """Return the center pixel in the paper's exact spectral order."""
        if values.shape[2] != len(S2_BANDS):
            raise ValueError(f"Expected {len(S2_BANDS)} S2 channels, got {values.shape[2]}.")
        centered = self.select_spatial_output(values)
        return centered[:, :, self.band_indices]


class PaperPositionalEncoding(nn.Module):
    """Exact elapsed-day sinusoidal encoding stored by published checkpoints."""

    def __init__(self, embedding_dim: int, max_position: int = 1825) -> None:
        """Initialize the fixed positional table.

        Args:
            embedding_dim: Positional embedding dimension.
            max_position: Largest supported elapsed-day index.
        """
        super().__init__()
        if embedding_dim <= 0 or embedding_dim % 2 != 0:
            raise ValueError(f"embedding_dim must be a positive even integer, got {embedding_dim}.")
        if max_position <= 0:
            raise ValueError(f"max_position must be positive, got {max_position}.")

        encoding = torch.zeros(max_position + 1, embedding_dim)
        positions = torch.arange(max_position, dtype=torch.float32).unsqueeze(1)
        divisors = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float32)
            * -(math.log(10000.0) / embedding_dim)
        )
        encoding[1:, 0::2] = torch.sin(positions * divisors)
        encoding[1:, 1::2] = torch.cos(positions * divisors)
        self.register_buffer("pe", encoding)

    def forward(
        self,
        positions: Int[torch.Tensor, "batch time"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch time embedding"]:  # noqa: F722
        """Look up positional encodings for elapsed-day indices."""
        if positions.numel() > 0:
            minimum = int(positions.min())
            maximum = int(positions.max())
            if minimum < 0 or maximum >= self.pe.shape[0]:
                raise ValueError(
                    f"Elapsed-day positions must be in [0, {self.pe.shape[0] - 1}], "
                    f"got [{minimum}, {maximum}]."
                )
        return self.pe[positions]


class PaperBERTEmbedding(nn.Module):
    """Concatenate learned spectral and fixed elapsed-day embeddings."""

    def __init__(
        self,
        num_features: int,
        embedding_dim: int,
        max_position: int = 1825,
        dropout: float = 0.2,
    ) -> None:
        """Initialize the paper-compatible input embedding."""
        super().__init__()
        self.input = nn.Linear(num_features, embedding_dim)
        self.position = PaperPositionalEncoding(embedding_dim, max_position=max_position)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        values: Float[torch.Tensor, "batch time feature"],  # noqa: F722
        positions: Int[torch.Tensor, "batch time"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch time hidden"]:  # noqa: F722
        """Embed spectral observations and their elapsed-day positions."""
        return self.dropout(torch.cat((self.input(values), self.position(positions)), dim=-1))


class PaperAttention(nn.Module):
    """Scaled dot-product attention matching the published implementation."""

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Bool[torch.Tensor, "batch 1 query key"] | None = None,  # noqa: F722
        dropout: nn.Module | None = None,
    ) -> torch.Tensor:
        """Apply masked scaled dot-product attention."""
        scores = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        probabilities = F.softmax(scores, dim=-1)
        if dropout is not None:
            probabilities = dropout(probabilities)
        return probabilities @ value


class PaperMultiHeadedAttention(nn.Module):
    """Multi-headed self-attention with published parameter names."""

    def __init__(self, heads: int, hidden_size: int, dropout: float = 0.1) -> None:
        """Initialize multi-headed attention."""
        super().__init__()
        if heads <= 0 or hidden_size % heads != 0:
            raise ValueError(
                f"hidden_size must be divisible by positive heads, got {hidden_size} and {heads}."
            )
        self.d_k = hidden_size // heads
        self.h = heads
        self.linear_layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(3)])
        self.output_linear = nn.Linear(hidden_size, hidden_size)
        self.attention = PaperAttention()
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply self-attention to a sequence."""
        batch_size = values.shape[0]
        query, key, value = (
            layer(values).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
            for layer in self.linear_layers
        )
        attended = self.attention(query, key, value, mask=mask, dropout=self.dropout)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, -1, self.h * self.d_k)
        return self.output_linear(attended)


class PaperGELU(nn.Module):
    """Tanh-approximated GELU used by the published model."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Apply the original BERT GELU approximation."""
        return (
            0.5
            * values
            * (
                1.0
                + torch.tanh(math.sqrt(2.0 / math.pi) * (values + 0.044715 * torch.pow(values, 3)))
            )
        )


class PaperPositionwiseFeedForward(nn.Module):
    """Position-wise feed-forward block with published parameter names."""

    def __init__(self, hidden_size: int, feed_forward_size: int, dropout: float) -> None:
        """Initialize the feed-forward block."""
        super().__init__()
        self.w_1 = nn.Linear(hidden_size, feed_forward_size)
        self.w_2 = nn.Linear(feed_forward_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.activation = PaperGELU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Apply the position-wise transformation."""
        return self.w_2(self.dropout(self.activation(self.w_1(values))))


class PaperSublayerConnection(nn.Module):
    """Residual connection without layer normalization, as published."""

    def __init__(self, dropout: float) -> None:
        """Initialize the residual dropout."""
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        values: torch.Tensor,
        sublayer: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Apply a residual sublayer."""
        return values + self.dropout(sublayer(values))


class PaperTransformerBlock(nn.Module):
    """One Transformer block from the published forest-disturbance model."""

    def __init__(self, hidden_size: int, heads: int, dropout: float) -> None:
        """Initialize attention, feed-forward, and residual sublayers."""
        super().__init__()
        self.attention = PaperMultiHeadedAttention(heads=heads, hidden_size=hidden_size)
        self.feed_forward = PaperPositionwiseFeedForward(
            hidden_size=hidden_size,
            feed_forward_size=hidden_size * 4,
            dropout=dropout,
        )
        self.input_sublayer = PaperSublayerConnection(dropout)
        self.output_sublayer = PaperSublayerConnection(dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply self-attention and feed-forward transformations."""
        values = self.input_sublayer(values, lambda x: self.attention(x, mask))
        values = self.output_sublayer(values, self.feed_forward)
        return self.dropout(values)


class PaperSITSBERTAggregator(DisforAggregator):
    """Apply paper-compatible preprocessing, SITS-BERT, and temporal max pooling."""

    def __init__(
        self,
        sensor: str = "s2",
        num_features: int = len(PAPER_S2_BANDS),
        hidden_size: int = 128,
        n_layers: int = 3,
        attention_heads: int = 8,
        dropout: float = 0.3,
        embedding_dropout: float = 0.2,
        sequence_length: int = 256,
        max_position: int = 1825,
        normalization_epsilon: float = 1e-6,
    ) -> None:
        """Initialize the paper-compatible temporal model."""
        super().__init__()
        if sensor != "s2":
            raise ValueError(f"PaperSITSBERTAggregator requires sensor='s2', got {sensor!r}.")
        if num_features != len(PAPER_S2_BANDS):
            raise ValueError(
                f"Paper model requires {len(PAPER_S2_BANDS)} features, got {num_features}."
            )
        if hidden_size <= 0 or hidden_size % 2 != 0:
            raise ValueError(f"hidden_size must be a positive even integer, got {hidden_size}.")
        if n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {n_layers}.")
        if sequence_length <= 0:
            raise ValueError(f"sequence_length must be positive, got {sequence_length}.")
        if normalization_epsilon <= 0.0:
            raise ValueError(
                f"normalization_epsilon must be positive, got {normalization_epsilon}."
            )

        self.sensor = sensor
        self.num_features = num_features
        self.hidden_size = hidden_size
        self.sequence_length = sequence_length
        self.max_position = max_position
        self.normalization_epsilon = normalization_epsilon
        self.embedding = PaperBERTEmbedding(
            num_features=num_features,
            embedding_dim=hidden_size // 2,
            max_position=max_position,
            dropout=embedding_dropout,
        )
        self.transformer_blocks = nn.ModuleList(
            [
                PaperTransformerBlock(
                    hidden_size=hidden_size,
                    heads=attention_heads,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(
        self,
        samples: EncodedSampleBatch,
    ) -> Float[torch.Tensor, "batch hidden"]:  # noqa: F722
        """Encode the paper-layout Sentinel-2 sequence into one sample embedding."""
        if set(samples.sensors) != {self.sensor}:
            raise ValueError(
                f"Paper model requires only sensor {self.sensor!r}, got {sorted(samples.sensors)}."
            )
        sensor_series = samples.sensors[self.sensor]
        if sensor_series.yearly:
            raise ValueError("Paper model requires years_context=0 and no yearly series.")

        values, positions, valid_mask = self.prepare_sequence(sensor_series.recent)
        attention_mask = valid_mask[:, None, None, :].expand(-1, 1, self.sequence_length, -1)
        encoded = self.embedding(values, positions)
        for transformer in self.transformer_blocks:
            encoded = transformer(encoded, attention_mask)

        # The paper implementation pools all fixed-length positions, including padding.
        return encoded.amax(dim=1)

    def prepare_sequence(
        self,
        series: EncodedTimeSeriesBatch,
    ) -> tuple[
        Float[torch.Tensor, "batch paper_time feature"],  # noqa: F722
        Int[torch.Tensor, "batch paper_time"],  # noqa: F722
        Bool[torch.Tensor, "batch paper_time"],  # noqa: F722
    ]:
        """Filter dates, uniformly subsample observations, pad, and z-normalize."""
        if series.values.ndim != 5 or series.values.shape[2:] != (self.num_features, 1, 1):
            raise ValueError(
                "Paper model expects encoded values with shape "
                f"[batch, time, {self.num_features}, 1, 1], got {tuple(series.values.shape)}."
            )
        if series.dates.shape != series.valid_mask.shape:
            raise ValueError("Series dates and valid_mask must have identical shapes.")
        if series.dates.shape[:2] != series.values.shape[:2]:
            raise ValueError("Series dates, mask, and values must share batch/time dimensions.")
        expected_prefix_mask = torch.arange(
            series.valid_mask.shape[1], device=series.valid_mask.device
        )[None, :] < series.valid_mask.sum(dim=1, keepdim=True)
        if not torch.equal(series.valid_mask, expected_prefix_mask):
            raise ValueError("Paper preprocessing requires valid observations before padding.")
        if not series.valid_mask.any(dim=1).all():
            raise ValueError("Paper preprocessing requires at least one observation per sample.")

        year_starts = torch.tensor(
            [
                date(date.fromordinal(int(row[0])).year, 1, 1).toordinal()
                for row in series.dates.detach().cpu()
            ],
            device=series.dates.device,
            dtype=series.dates.dtype,
        )
        positions = series.dates - year_starts[:, None] + 1
        valid_mask = series.valid_mask & (positions <= self.max_position)
        expected_filtered_prefix = torch.arange(valid_mask.shape[1], device=valid_mask.device)[
            None, :
        ] < valid_mask.sum(dim=1, keepdim=True)
        if not torch.equal(valid_mask, expected_filtered_prefix):
            raise ValueError("Paper preprocessing requires dates in chronological order.")

        lengths = valid_mask.sum(dim=1, keepdim=True)
        output_length = min(series.values.shape[1], self.sequence_length)
        retained_lengths = lengths.clamp(max=output_length)
        slots = torch.arange(output_length, device=series.values.device)[None, :]
        indices = (
            (slots * (lengths - 1).clamp_min(0) / (retained_lengths - 1).clamp_min(1))
            .round()
            .long()
            .clamp(max=series.values.shape[1] - 1)
        )
        values = series.values[:, :, :, 0, 0].gather(
            1, indices[:, :, None].expand(-1, -1, self.num_features)
        )
        positions = positions.gather(1, indices)
        valid_mask = slots < retained_lengths
        padding = self.sequence_length - values.shape[1]
        if padding > 0:
            values = F.pad(values, (0, 0, 0, padding))
            positions = F.pad(positions, (0, padding))
            valid_mask = F.pad(valid_mask, (0, padding), value=False)

        valid = valid_mask[:, :, None]
        count = valid.sum(dim=1, keepdim=True).clamp_min(1)
        mean = values.masked_fill(~valid, 0.0).sum(dim=1, keepdim=True) / count
        centered = (values - mean).masked_fill(~valid, 0.0)
        variance = centered.square().sum(dim=1, keepdim=True) / count
        std = variance.sqrt()
        normalized = (centered / (std + self.normalization_epsilon)).masked_fill(~valid, 0.0)

        positions = positions.masked_fill(~valid_mask, 0)
        return normalized, positions, valid_mask


class PaperSITSBERTModel(DisforModel):
    """Complete paper model with optional initialization from an upstream checkpoint."""

    def __init__(
        self,
        image_processor: PaperS2ImageProcessor,
        aggregator: PaperSITSBERTAggregator,
        predictor: PaperBinaryPredictor,
        reference_checkpoint_path: str | Path | None = None,
    ) -> None:
        """Initialize the complete paper model.

        Args:
            image_processor: Fixed ten-band center-pixel selector.
            aggregator: Paper-compatible SITS-BERT temporal aggregator.
            predictor: Paper-compatible scalar binary classifier.
            reference_checkpoint_path: Optional upstream ``.tar`` checkpoint used
                to initialize the SITS-BERT and binary head.
        """
        super().__init__(
            image_processors={"s2": image_processor},
            aggregator=aggregator,
            predictor=predictor,
        )
        if reference_checkpoint_path is not None:
            self.load_reference_checkpoint(reference_checkpoint_path)

    def load_reference_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Load a published raw PyTorch checkpoint without its optimizer state."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Reference checkpoint does not exist: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise ValueError(
                f"Reference checkpoint must contain a mapping, got {type(checkpoint)}."
            )
        raw_state = checkpoint.get("model_state_dict", checkpoint)
        if not isinstance(raw_state, Mapping):
            raise ValueError("Reference checkpoint model_state_dict must be a mapping.")
        state = {
            (str(key)[len("module.") :] if str(key).startswith("module.") else str(key)): value
            for key, value in raw_state.items()
        }

        aggregator_prefix = "sbert."
        aggregator_state = {
            key[len(aggregator_prefix) :]: value
            for key, value in state.items()
            if key.startswith(aggregator_prefix)
        }
        classifier_state = {
            key[len("classification.linear.") :]: value
            for key, value in state.items()
            if key.startswith("classification.linear.")
        }
        recognized = {
            key
            for key in state
            if key.startswith(aggregator_prefix) or key.startswith("classification.linear.")
        }
        unexpected = sorted(set(state) - recognized)
        if unexpected:
            raise ValueError(f"Unsupported reference checkpoint parameters: {unexpected}")
        if not aggregator_state:
            raise ValueError("Reference checkpoint contains no 'sbert.' parameters.")
        if not classifier_state:
            raise ValueError(
                "Reference checkpoint contains no 'classification.linear.' parameters."
            )

        try:
            self.aggregator.load_state_dict(aggregator_state, strict=True)
            self.predictor.linear.load_state_dict(classifier_state, strict=True)
        except RuntimeError as error:
            raise ValueError(
                f"Reference checkpoint is incompatible with the paper model: {error}"
            ) from error
