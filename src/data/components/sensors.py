from enum import StrEnum


class SensorType(StrEnum):
    """Physical acquisition timeline."""

    S1 = "s1"
    S2 = "s2"


class SensorWithGSD(StrEnum):
    """Concrete Zarr array loaded as model input."""

    S1 = "s1"
    S2_10M = "s2_10m"
    S2_20M = "s2_20m"
    S2_60M = "s2_60m"
    S2_SCL = "s2_scl"


SENSOR_TYPE: dict[SensorWithGSD, SensorType] = {
    SensorWithGSD.S1: SensorType.S1,
    SensorWithGSD.S2_10M: SensorType.S2,
    SensorWithGSD.S2_20M: SensorType.S2,
    SensorWithGSD.S2_60M: SensorType.S2,
    SensorWithGSD.S2_SCL: SensorType.S2,
}

SENSOR_ARRAYS: dict[SensorType, tuple[SensorWithGSD, ...]] = {
    SensorType.S1: (SensorWithGSD.S1,),
    SensorType.S2: (
        SensorWithGSD.S2_10M,
        SensorWithGSD.S2_20M,
        SensorWithGSD.S2_60M,
    ),
}

S1_BANDS: tuple[str, ...] = ("VV", "VH")

S2_BANDS: tuple[str, ...] = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B11",
    "B12",
)

DATE_SOURCE: dict[SensorType, str] = {
    SensorType.S1: "s1",
    SensorType.S2: "s2_scl",
}
