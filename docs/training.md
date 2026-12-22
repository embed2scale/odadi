# Training

[← Back to the README](../README.md)

Start with the dense RNN (GRU) on one fold, reading the 12 Sentinel-2 bands plus the NDVI,
NDMI and NDWI indices.

```bash
uv run python src/train.py \
  model=rnn_dense data=rnn_dense \
  data.data_root=/path/to/odadi data.fold_id=0 \
  'data.sensors=[s2]' data.t_end=60
```

The data loader decodes the Rumi files on the GPU with a CUDA trainer and on the CPU with a CPU
trainer. Set `data.rumi_device=cpu` to force CPU decoding.

| Model | Hydra preset | Data preset |
| --- | --- | --- |
| Dense GRU | `model=rnn_dense` | `data=rnn_dense` |
| CA2 Perceiver | `model=PerceiverMLP` | `data=disfor` or `data=disfor_embeddings` |
| Temporal MLP | `model=StatisticalMLP_temporal` | `data=disfor` or `data=disfor_embeddings` |

## On GFM embeddings

For S2 embeddings, keep the same GRU preset, disable band normalization, and select the
embedding processor. Use the width from the [extractor table](embeddings.md).

```bash
uv run python src/train.py model=rnn_dense data=rnn_dense data/normalization=None \
  data.data_root=/path/to/embeddings/terramind data.fold_id=0 \
  'data.sensors=[s2]' data.t_end=60 \
  model.network.image_processors.s2._target_=src.models.components.image_processors.MLPImageProcessor \
  +model.network.image_processors.s2.input_channels=384
```

The released models were trained with `model.loss.forget_period=335` added to these commands.
The raw-band S2 model, `gru-mlp-raw-s2`, uses the MLP processor of the embedding command with
`+model.network.image_processors.s2.input_channels=12`, and keeps band normalization. The
`config.yaml` of each released model holds its full resolved configuration.

For CA2 or temporal MLP on S2 embeddings, use the model preset above and select the embedding
processor.

```bash
uv run python src/train.py model=PerceiverMLP data=disfor_embeddings \
  data.data_root=/path/to/embeddings/terramind data.fold_id=0 \
  'data.sensors=[s2]' \
  model.network.image_processors.s2._target_=src.models.components.image_processors.MLPImageProcessor \
  +model.network.image_processors.s2.input_channels=384
```

## All five folds

Training uses a GPU and writes results under `logs/`. For all five folds, replace
`data.fold_id=0` with `-m data.fold_id=0,1,2,3,4`. At the end of training, the code predicts
the training and validation splits with `last.ckpt`, fits the alert filter on the training
predictions and scores the validation split. To pool the five folds, see
[Evaluation](evaluation.md#pool-the-five-folds).
