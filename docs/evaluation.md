# Evaluation and baselines

[← Back to the README](../README.md)

## Evaluate a checkpoint

Evaluate a checkpoint with `src/eval.py`. Lightning checkpoints from training store pickled
Python objects, and unpickling a file can run arbitrary code, so `src/eval.py` loads them only
with `checkpoint_weights_only=false`. Pass it only for checkpoints you trust, such as your own.
`model.safetensors` files and tensor-only checkpoints load without it. For the released
weights, see [Pretrained models](pretrained.md).

```bash
uv run python src/eval.py model=rnn_dense data=rnn_dense trainer=gpu \
  data.data_root=/path/to/odadi data.fold_id=0 'data.sensors=[s2]' data.t_end=60 \
  ckpt_path=/path/to/last.ckpt checkpoint_weights_only=false
```

## Near-real-time baselines

Tune a baseline on the training split and score the selected configuration on validation.

```bash
uv run python scripts/tune_baseline.py --config-name baseline/radd -m \
  data.data_root=/path/to/odadi data.fold_id=0,1,2,3,4
```

Choose a detector in [configs/baseline](../configs/baseline). For NRT, also select one
algorithm, for example `'nrt.algorithms=[ewma]'`. For COLD and S-CCD, add
`--group pyxccd-baseline` after `uv run`. For SITS-BERT, pass the published checkpoint as
`model.network.reference_checkpoint_path=/path/to/checkpoint.tar`.

## kNN probe of GFM features

Run the five-fold change-direction kNN probe of the paper on precomputed S2
[embeddings](embeddings.md) with:

```bash
uv run python -m src.models.baseline.change_knn.rotating \
  data.data_root=/path/to/embeddings/terramind
```

For each evaluation fold n, it selects the neighbor count on fold (n + 1) mod 5, with a
reference bank built from the three other folds, then rebuilds the bank from the four
non-evaluation folds and scores fold n. It writes one result per fold and
`pooled_operational.json`, with the counts pooled over the five folds. Unlike the models,
the kNN probe scores every location and starts monitoring one year after the first
observation of either sensor. See [the kNN protocol](change_knn_protocol.tex) for the
evaluation procedure.

For the native temporal embeddings of OlmoEarth and UniverSat, `temporal` encodes each
30-day window from the 252 px images, caches the features, then runs the same probe:

```bash
uv run --group embeddings python -m src.models.baseline.change_knn.temporal \
  extractor=olmoearth data.data_root=/path/to/odadi data.patch_size=252 \
  change_knn.device=cuda temporal_embeddings.cache_dir=/path/to/window_cache/olmoearth
```

UniverSat also needs `extractor=universat extractor.model_sys_path=/path/to/UniverSat`.

## Pool the five folds

After a baseline or training sweep, pass the directory containing the five Hydra fold runs to
the aggregator.

```bash
uv run python scripts/aggregate_fold_results.py /path/to/multirun
```

This writes `pooled_operational.json` with F1 at 60 and 365 days and detection lag
statistics. See [model defaults](model_defaults.md) for the scoring protocol and model
settings.
