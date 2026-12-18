from collections.abc import Mapping

import torch
from torch import nn

from src.data.components.sample import DenseTimeSeriesBatch
from src.models.components.dl_blocks import OneDPositionalEmbedding
from src.models.components.heads.predictors import DisforPredictor
from src.models.components.image_processors import ImageProcessor
from src.models.components.types import DisforPrediction


class RnnDenseModel(nn.Module):
    """Encode acquisitions, run a causal RNN, and compare current/prior-year states."""

    def __init__(
        self,
        image_processors: Mapping[str, ImageProcessor],
        rnn: nn.GRU | nn.LSTM,
        predictor: DisforPredictor,
        use_prior_year_state: bool = True,
        annual_embedding: OneDPositionalEmbedding | None = None,
    ) -> None:
        """Initialize the dense model.

        Args:
            image_processors: Sensor-specific encoders with equal output dimensions.
            rnn: Forward-only, batch-first GRU or LSTM, with image and time features.
            predictor: MLP applied to concatenated current and prior-year RNN outputs.
            use_prior_year_state: Whether to append the prior-year output to the current output.
            annual_embedding: Date embedding. Defaults to one annual sine/cosine pair.
        """
        super().__init__()
        if not isinstance(rnn, nn.GRU | nn.LSTM) or rnn.bidirectional or not rnn.batch_first:
            raise ValueError("Dense recurrence requires a forward-only, batch-first GRU or LSTM.")
        if annual_embedding is None:
            annual_embedding = OneDPositionalEmbedding(
                output_dim=2,
                min_period=365.2425,
                max_period=365.2425,
                clamp_positions=False,
                wrap_above_period=True,
            )
        if not image_processors or rnn.input_size <= annual_embedding.output_dim:
            raise ValueError("Configure sensor encoders and image features plus date features.")
        self.image_processors = nn.ModuleDict(image_processors)
        self.rnn = rnn
        self.predictor = predictor
        self.use_prior_year_state = use_prior_year_state
        self.annual_embedding = annual_embedding

    def forward(self, batch: DenseTimeSeriesBatch) -> DisforPrediction:
        """Predict supervised dates in sequence/date order, retaining warmup gradients."""
        if set(batch.sensors) != set(self.image_processors):
            raise ValueError("Dense batch sensors must match the configured image processors.")
        image_dim = self.rnn.input_size - self.annual_embedding.output_dim
        images = self.rnn.weight_ih_l0.new_zeros(*batch.dates.shape, image_dim)
        for sensor_id, (name, series) in enumerate(batch.sensors.items()):
            if series.values.shape[1] == 0:
                continue
            values = self.image_processors[name](series.values)
            if values.shape[2:] != (image_dim, 1, 1):
                raise ValueError(
                    f"Dense sensor encoder {name!r} must return {image_dim} features at 1x1."
                )
            values = values[..., 0, 0]
            # Other sensors' local indices can exceed this sensor's timeline.
            belongs = batch.valid_mask & (batch.sensor_ids == sensor_id)
            indices = torch.where(belongs, batch.sensor_indices, 0)
            gathered = values.gather(1, indices[..., None].expand(-1, -1, image_dim))
            images = images + gathered * belongs[..., None]

        phase = batch.dates.to(torch.float32) - 730120.0  # 2000-01-01
        annual = self.annual_embedding(phase, batch.valid_mask).to(images.dtype)
        inputs = torch.cat((images, annual), dim=-1)
        # Trailing padding cannot affect preceding outputs in a causal RNN.
        # A fresh implicit zero state resets recurrence for every sequence.
        states, _ = self.rnn(inputs)
        sequences, times = batch.supervision_mask.nonzero(as_tuple=True)
        features = states[sequences, times]
        if self.use_prior_year_state:
            partners = batch.prior_year_indices[sequences, times]
            features = torch.cat((features, states[sequences, partners]), dim=-1)
        return self.predictor(features, target_dates=batch.dates[sequences, times])
