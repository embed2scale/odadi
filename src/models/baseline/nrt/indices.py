from __future__ import annotations

import numpy as np
from jaxtyping import Float

SENTINEL2_NORMALIZED_DIFFERENCE_INDICES: dict[str, tuple[str, str]] = {
    "NDVI": ("B08", "B04"),
    "NDRE": ("B8A", "B05"),
    "NBR": ("B08", "B12"),
    "NDMI": ("B08", "B11"),
    "NDWI": ("B03", "B08"),
    "MNDWI": ("B03", "B11"),
}


def compute_nrt_signal(
    values: Float[np.ndarray, "time band"],  # noqa: F722, F821
    *,
    band_names: tuple[str, ...],
    input_name: str,
) -> Float[np.ndarray, "time"]:  # noqa: F722, F821
    """Compute a direct sensor band or supported Sentinel-2 index time series.

    Args:
        values: Sensor values with axis order ``time, band``.
        band_names: Band names matching the second ``values`` axis.
        input_name: Either a direct band name such as ``"B02"`` or a supported
            normalized-difference index name such as ``"NDVI"``.

    Returns:
        Float64 vector with one value per acquisition.

    Raises:
        ValueError: If the input name or required bands are not available.
    """
    name = _canonical_input_name(input_name)
    band_lookup = {_canonical_input_name(band): index for index, band in enumerate(band_names)}
    validate_nrt_signal_input(band_names=band_names, input_name=input_name)
    if name in band_lookup:
        return values[:, band_lookup[name]].astype(np.float64, copy=True)

    numerator_band, denominator_band = SENTINEL2_NORMALIZED_DIFFERENCE_INDICES[name]
    first = values[:, band_lookup[_canonical_input_name(numerator_band)]].astype(np.float64)
    second = values[:, band_lookup[_canonical_input_name(denominator_band)]].astype(np.float64)
    denominator = first + second
    signal = np.full(values.shape[0], np.nan, dtype=np.float64)
    np.divide(first - second, denominator, out=signal, where=np.abs(denominator) > 0.0)
    return signal


def validate_nrt_signal_input(*, band_names: tuple[str, ...], input_name: str) -> None:
    """Validate an NRT input against direct bands and supported S2 indices."""
    name = _canonical_input_name(input_name)
    band_lookup = {_canonical_input_name(band): index for index, band in enumerate(band_names)}
    if name in band_lookup:
        return

    if name not in SENTINEL2_NORMALIZED_DIFFERENCE_INDICES:
        supported = sorted((*band_names, *SENTINEL2_NORMALIZED_DIFFERENCE_INDICES))
        raise ValueError(f"Unsupported NRT input {input_name!r}; supported: {supported}.")

    missing = [
        band
        for band in SENTINEL2_NORMALIZED_DIFFERENCE_INDICES[name]
        if _canonical_input_name(band) not in band_lookup
    ]
    if missing:
        raise ValueError(f"Sentinel-2 input {name} requires missing bands: {missing}.")


def _canonical_input_name(name: str) -> str:
    return name.strip().upper()
