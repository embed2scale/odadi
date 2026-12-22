# Pretrained models

[← Back to the README](../README.md)

The [model repository](https://huggingface.co/embed2scale/odadi) holds the 16 recurrent models
of the paper's results table, trained on each of the five cross-validation folds. Every model
folder holds `model.safetensors`, the resolved training `config.yaml` and `binary_filter.json`,
the alert-filter thresholds fitted on the training split. `manifest.json` in that repository
lists the model names and the input each model expects.

## Load a model in Python

```python
from scripts.optimize_binary_filter import binary_filter_config
from src.models.pretrained import load_pretrained

model, binary_filter, config = load_pretrained("gru-mlp-raw-s2", fold=0)
filter_config = binary_filter_config(binary_filter)
```

`filter_config` is the `config` argument of `evaluate_operational_predictions` in
`scripts/operational_eval.py`, which turns dated predictions into alerts and scores them.

`load_pretrained` downloads the three files with `huggingface_hub`, builds the model from
`config.yaml`, loads the weights and returns the model in eval mode. Pass `revision=` a commit
of the model repository to pin the weights, or `repo_id=` a local folder with the same layout.
A fold's model was trained on the other four folds, so evaluate it only on its own fold's
validation split.

## Evaluate a model on its fold

Use the same entry point as for your own checkpoints. The data settings must match those in the
model's `config.yaml`; for `gru-mlp-raw-s2` they are:

```bash
uv run python src/eval.py model=rnn_dense data=rnn_dense trainer=gpu \
  data.data_root=/path/to/odadi data.fold_id=0 'data.sensors=[s2]' data.t_end=60 \
  pretrained.name=gru-mlp-raw-s2
```

With `pretrained.name` set, the validation split is scored with the shipped thresholds. Add
`binary_filter=refit` to predict the training split and fit new thresholds on it instead, as
the end of a training run does. Add `pretrained.repo_id=/path/to/weights` to read a local copy
of the model repository, and `trainer=cpu` to run without a GPU. If your dataset folder holds
several crop sizes, add `data.patch_size=<size>`.

The two `gru-mlp-raw-*` models read only the annotated pixel, so the 1 px version of the
dataset (about 2.4 GB) gives them the same predictions as the larger versions.

The run ends by logging the score, for example `Validation score with alert thresholds loaded
from pretrained_binary_filter.json`, at 60 and 365 days; the full results are in
`binary_filter/optimized_binary_filter.json` (`val_evaluation`, `val_evaluation_1y`) in the run
directory. The validation tables that Lightning prints while predicting use alert filters fitted
on the predicted split itself. They monitor training and are not the score.

## Reproduce a row of the results table

Evaluate the five folds into one folder per model, then pool them:

```bash
for fold in 0 1 2 3 4; do
  uv run python src/eval.py model=rnn_dense data=rnn_dense trainer=gpu \
    data.data_root=/path/to/odadi data.fold_id=$fold 'data.sensors=[s2]' data.t_end=60 \
    pretrained.name=gru-mlp-raw-s2 hydra.run.dir=runs/gru-mlp-raw-s2/fold_$fold
done
uv run python scripts/aggregate_fold_results.py runs/gru-mlp-raw-s2
```

`runs/gru-mlp-raw-s2/pooled_operational.json` sums the event counts of the five folds before
computing the scores. For each horizon, the table's Detection F1 is `negative_binary.f1`, its
attribution macro F1 is `macro_f1`, and its lag is `negative_binary.lag_metrics.median_days`.
With the released weights and dataset, both `gru-mlp-raw-*` models reproduce their rows of the
table exactly.

## Models that read embeddings

Fourteen of the 16 models read GFM embeddings; the two `gru-mlp-raw-*` models read raw bands.
For an embedding model, [compute the embeddings](embeddings.md) first, point `data.data_root` to
the embedding folder and add `data/normalization=None`. The model architecture always comes
from `config.yaml`, so do not pass model overrides. For example, with OLMoEarth embeddings:

```bash
uv run python src/eval.py model=rnn_dense data=rnn_dense trainer=gpu \
  data.data_root=/path/to/embeddings/olmoearth data.fold_id=0 'data.sensors=[s2]' data.t_end=60 \
  data/normalization=None pretrained.name=gru-olmoearth-s2
```
