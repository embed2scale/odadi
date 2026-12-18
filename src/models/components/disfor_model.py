from collections.abc import Mapping

from torch import nn

from src.data.components.sample import SampleBatch, TimeSeriesBatch
from src.models.components.aggregators import DisforAggregator
from src.models.components.heads.predictors import DisforPredictor
from src.models.components.image_processors import ImageProcessor
from src.models.components.types import (
    DisforPrediction,
    EncodedSampleBatch,
    EncodedSensorTimeSeriesBatch,
    EncodedTimeSeriesBatch,
)


class DisforModel(nn.Module):
    """DISFOR model with one aggregation stage after image encoding."""

    def __init__(
        self,
        image_processors: Mapping[str, ImageProcessor],
        aggregator: DisforAggregator,
        predictor: DisforPredictor,
    ) -> None:
        """Initialize the model.

        Args:
            image_processors: Sensor-specific image encoders keyed by sensor name.
            aggregator: Single aggregation stage over encoded inputs.
            predictor: Final multitask prediction head.
        """
        super().__init__()
        self.image_processors = nn.ModuleDict(image_processors)
        self.aggregator = aggregator
        self.predictor = predictor

    def forward(self, samples: SampleBatch) -> DisforPrediction:
        """Predict targets for a DISFOR sample batch."""
        encoded_samples = EncodedSampleBatch(
            sample_ids=samples.sample_ids,
            target_dates=samples.target_dates,
            target_sensors=samples.target_sensors,
            sensors={
                sensor_name: EncodedSensorTimeSeriesBatch(
                    recent=self._encode_timeseries(sensor_name, series.recent),
                    yearly=[
                        self._encode_timeseries(sensor_name, yearly_series)
                        for yearly_series in series.yearly
                    ],
                )
                for sensor_name, series in samples.sensors.items()
            },
        )
        embedding = self.aggregator(encoded_samples)
        return self.predictor(embedding, target_dates=samples.target_dates)

    def _encode_timeseries(
        self,
        sensor_name: str,
        series: TimeSeriesBatch,
    ) -> EncodedTimeSeriesBatch:
        values = self.image_processors[sensor_name](series.values)
        return EncodedTimeSeriesBatch(
            dates=series.dates,
            values=values,
            valid_mask=series.valid_mask,
        )
