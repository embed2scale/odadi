from abc import ABC, abstractmethod

import torch
from jaxtyping import Float
from torch import nn

from src.data.components.sensors import S2_BANDS
from src.models.components.dl_blocks import MLP


class ImageProcessor(nn.Module, ABC):
    """Encode image frames independently of temporal aggregation."""

    def __init__(self, sensor: str, center_pixel_only: bool = False) -> None:
        """Initialize the image processor.

        Args:
            sensor: Sensor name handled by this image processor.
            center_pixel_only: If true, subclasses should return only the label
                pixel at the spatial center.
        """
        super().__init__()
        self.sensor = sensor
        self.center_pixel_only = center_pixel_only

    @abstractmethod
    def forward(
        self,
        values: Float[torch.Tensor, "batch time channel height width"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch time embedding height width"]:  # noqa: F722
        """Encode every valid or padded image frame into a frame feature map.

        Args:
            values: Padded image time series.

        Returns:
            Frame feature maps with the same batch and time dimensions.
        """

    def select_spatial_output(
        self,
        feature_maps: Float[torch.Tensor, "batch time embedding height width"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch time embedding height_out width_out"]:  # noqa: F722
        """Optionally crop frame feature maps to their center pixel.

        Args:
            feature_maps: Per-frame spatial feature maps.

        Returns:
            Unchanged feature maps or one center pixel. For even dimensions this
            selects the bottom-right pixel of the central four-pixel block.
        """
        if not self.center_pixel_only:
            return feature_maps

        height = feature_maps.shape[-2]
        width = feature_maps.shape[-1]
        center_height = height // 2
        center_width = width // 2
        return feature_maps[
            ...,
            center_height : center_height + 1,
            center_width : center_width + 1,
        ]


class MLPImageProcessor(ImageProcessor):
    """Apply an independent per-pixel MLP to one sensor's frame features."""

    def __init__(
        self,
        input_channels: int | None,
        output_dim: int,
        hidden_dims: list[int] | tuple[int, ...] = (),
        sensor: str = "s2",
        center_pixel_only: bool = True,
        dropout: float = 0.0,
    ) -> None:
        """Initialize the sensor-specific MLP image processor.

        Args:
            input_channels: Number of stored feature channels per pixel. None
                infers the embedding width on the first forward pass.
            output_dim: Per-pixel output embedding size.
            hidden_dims: Hidden layer sizes in the per-pixel MLP.
            sensor: Sensor name handled by this processor.
            center_pixel_only: Whether to retain only the spatial center pixel.
            dropout: Dropout probability in the MLP hidden layers.
        """
        super().__init__(sensor=sensor, center_pixel_only=center_pixel_only)
        if input_channels is not None and input_channels <= 0:
            raise ValueError("input_channels must be positive.")
        self.input_channels = input_channels
        self.mlp = MLP(
            input_dim=input_channels,
            hidden_dims=hidden_dims,
            output_dim=output_dim,
            dropout=dropout,
        )

    def forward(
        self,
        values: Float[torch.Tensor, "batch time channel height width"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch time embedding height width"]:  # noqa: F722
        """Encode each pixel independently after optional center selection."""
        if self.input_channels is not None and values.shape[2] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} channels for {self.sensor}, got {values.shape[2]}."
            )
        centered = self.select_spatial_output(values)
        embedded = self.mlp(centered.movedim(2, -1))
        return embedded.movedim(-1, 2)


class NDVIImageProcessor(ImageProcessor):
    """Append Sentinel-2 spectral indices after center-pixel extraction."""

    def __init__(
        self,
        output_dim: int | None,
        hidden_dims: list[int] | tuple[int, ...] = (),
        input_channels: int = len(S2_BANDS),
        sensor: str = "s2",
        center_pixel_only: bool = True,
        eps: float = 1e-6,
        dropout: float = 0.0,
    ) -> None:
        """Initialize the Sentinel-2 index processor.

        Args:
            output_dim: Per-pixel output embedding size. If omitted, skip the
                per-pixel MLP and return input bands plus spectral indices.
            hidden_dims: Hidden layer sizes for the per-pixel MLP.
            input_channels: Number of Sentinel-2 input bands.
            sensor: Sensor name handled by this processor.
            center_pixel_only: Whether to crop to the center spatial block before
                computing indices.
            eps: Numerical stability term for normalized differences.
            dropout: Dropout probability in the MLP hidden layers.
        """
        super().__init__(sensor=sensor, center_pixel_only=center_pixel_only)
        self.eps = eps
        self.input_channels = input_channels
        self.band_indices = {band: idx for idx, band in enumerate(S2_BANDS)}
        self.mlp = (
            nn.Identity()
            if output_dim is None
            else MLP(
                input_dim=input_channels + 3,
                hidden_dims=hidden_dims,
                output_dim=output_dim,
                dropout=dropout,
            )
        )

    def forward(
        self,
        values: Float[torch.Tensor, "batch time channel height width"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch time embedding height width"]:  # noqa: F722
        """Append NDVI, NDMI, and NDWI to centered Sentinel-2 pixels."""
        if values.shape[2] != self.input_channels:
            msg = f"Expected {self.input_channels} S2 channels, got {values.shape[2]}."
            raise ValueError(msg)

        centered = self.select_spatial_output(values)
        indexed = torch.cat((centered, self._spectral_indices(centered)), dim=2)
        channels_last = indexed.movedim(2, -1)
        embedded = self.mlp(channels_last)
        return embedded.movedim(-1, 2)

    def _spectral_indices(
        self,
        values: Float[torch.Tensor, "batch time channel height width"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch time index height width"]:  # noqa: F722
        red = values[:, :, self.band_indices["B04"]]
        green = values[:, :, self.band_indices["B03"]]
        nir = values[:, :, self.band_indices["B08"]]
        swir = values[:, :, self.band_indices["B11"]]

        ndvi = self._normalized_difference(nir, red)
        ndmi = self._normalized_difference(nir, swir)
        ndwi = self._normalized_difference(green, nir)
        return torch.stack((ndvi, ndmi, ndwi), dim=2)

    def _normalized_difference(
        self,
        left: Float[torch.Tensor, "batch time height width"],  # noqa: F722
        right: Float[torch.Tensor, "batch time height width"],  # noqa: F722
    ) -> Float[torch.Tensor, "batch time height width"]:  # noqa: F722
        return (left - right) / (left + right).clamp_min(self.eps)
