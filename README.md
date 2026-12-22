# ODADi: Online Detection and Attribution of Forest Disturbances

ODADi is an open benchmark for the joint online detection and attribution of forest
disturbances. It assembles 5.0 million Sentinel-1 and 1.5 million Sentinel-2 images into
expert-annotated, multi-year time series that monitor 3777 sites across Europe for six
disturbance classes: Clear Cut, Thinning, Salvage, Wildfire, Wind and Biotic.

This repository holds the code that goes with the benchmark:

- a recurrent monitoring pipeline that processes satellite images as they arrive and issues
  attributed disturbance alerts;
- feature extraction for geospatial foundation models (GFMs), and the models that probe
  their embeddings;
- the near-real-time baseline detectors we compare against;
- the operational evaluation, which turns per-date predictions into alerts and scores them
  against the annotated disturbances.

| | |
| --- | --- |
| Website | https://embed2scale.github.io/odadi/ |
| Paper | [arXiv:2612.29827](https://arxiv.org/abs/2612.29827) |
| Dataset | https://huggingface.co/datasets/embed2scale/odadi |
| Model weights | https://huggingface.co/embed2scale/odadi |
| Collection | https://huggingface.co/collections/embed2scale/odadi |

## Install

Install Python 3.12 and [uv](https://docs.astral.sh/uv/), then run this from the repository
root.

```bash
uv sync --locked
```

On Linux this installs PyTorch with CUDA 12.8. Training and the GFM feature extractors need a
CUDA GPU. `uv sync` also installs the default `dev` and `baseline` groups (tests, linting, the
Zarr reader for the dataset conversion, and the near-real-time baselines). Two optional
dependency groups add packages: pass `--group embeddings` to `uv sync` or `uv run` for the GFM
feature extractors, and `--group pyxccd-baseline` for the COLD and S-CCD baselines. Run every
command below from the repository root. The code is imported as `src` and is not installed as
a package, so a Python script of yours also needs the repository root as its working directory
or on `PYTHONPATH`.

## Data

[docs/data.md](docs/data.md) explains how to download the dataset, or the part of it you need,
and how the files are laid out. In the commands below, `/path/to/odadi` stands for the
downloaded dataset folder. If it holds a single crop size, the code reads that size; if you
downloaded several, add `data.patch_size=<size>` to the commands.

The disturbance annotations come from DISFOR, an expert-labelled dataset of European forest
disturbances (see [Citation](#citation)). The ODADi dataset repository does not include them;
the code fetches them from the DISFOR Hugging Face repository at a pinned version.

## Pretrained weights

The [model repository](https://huggingface.co/embed2scale/odadi) holds the 16 recurrent models
of the paper's results table, trained on each of the five cross-validation folds. Every model
folder holds `model.safetensors`, the resolved training `config.yaml` and `binary_filter.json`,
the alert-filter thresholds fitted on the training split. `manifest.json` in that repository
lists the model names and the input each model expects.

Load a model and its thresholds in Python:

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

Evaluate a released model on its fold with the same entry point as for your own checkpoints.
The data settings must match those in the model's `config.yaml`; for `gru-mlp-raw-s2` they
are:

```bash
uv run python src/eval.py model=rnn_dense data=rnn_dense trainer=gpu \
  data.data_root=/path/to/odadi data.fold_id=0 'data.sensors=[s2]' data.t_end=60 \
  pretrained.name=gru-mlp-raw-s2
```

With `pretrained.name` set, the validation split is scored with the shipped thresholds. Add
`binary_filter=refit` to predict the training split and fit new thresholds on it instead, as
the end of a training run does. Add `pretrained.repo_id=/path/to/weights` to read a local copy
of the model repository, and `trainer=cpu` to run without a GPU.

The two `gru-mlp-raw-*` models read only the annotated pixel, so the 1 px version of the
dataset (about 2.6 GB) gives them the same predictions as the larger versions.

The run ends by logging the score, for example `Validation score with alert thresholds loaded
from pretrained_binary_filter.json`, at 60 and 365 days; the full results are in
`binary_filter/optimized_binary_filter.json` (`val_evaluation`, `val_evaluation_1y`) in the run
directory. The validation tables that Lightning prints while predicting use alert filters fitted
on the predicted split itself. They monitor training and are not the score.

To reproduce a row of the paper's results table, evaluate the five folds into one folder per
model, then pool them:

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

Fourteen of the 16 models read GFM embeddings; the two `gru-mlp-raw-*` models read raw bands.
For an embedding model, compute the embeddings first (next section), point `data.data_root` to
the embedding folder and add `data/normalization=None`. The model architecture always comes
from `config.yaml`, so do not pass model overrides. For example, with OLMoEarth embeddings:

```bash
uv run python src/eval.py model=rnn_dense data=rnn_dense trainer=gpu \
  data.data_root=/path/to/embeddings/olmoearth data.fold_id=0 'data.sensors=[s2]' data.t_end=60 \
  data/normalization=None pretrained.name=gru-olmoearth-s2
```

## Generate embeddings

The embeddings are not distributed; compute them with the extractors in
[src/data/embeddings](src/data/embeddings). The settings for each extractor live in
[configs/extractor](configs/extractor). The extractors read the 252 px version of the dataset
(`--size 252` when you download it). The default output is a Rumi dataset with one
float16 vector per acquisition, for the acquisitions the models read. Set
`storage_format=zarr` to write Zarr instead. The output folder must not exist yet.

| Extractor | Preset | S2 embedding width | Released models |
| --- | --- | ---: | --- |
| TerraMind | `terramind` | 384 | `gru-terramind-s1`, `-s2`, `-s1s2` |
| OLMoEarth | `olmoearth` | 768 | `gru-olmoearth-s1`, `-s2`, `-s1s2` |
| DOFA | `dofa` | 768 | `gru-dofa-s2` |
| SSL4EO-S12 | `ssl4eo_s12` | 2048 | `gru-ssl4eo-s12-s2` |
| BetaEarth | `betaearth` | 64 | `gru-betaearth-s2` |
| Global Canopy Height | `global_canopy_height` | 256 | `gru-gchm-s2` |
| SatMAE | `satmae` | 768 | `gru-satmae-s2` |
| UniverSat | `universat` | 768 | `gru-universat-s1`, `-s2`, `-s1s2` |

On a GPU with 24 GB of memory, UniverSat needs `batch_size=16` (the default is 64).

Generate the first six embedding datasets with one Hydra sweep. For a single extractor, pass
only its preset and omit `-m`.

```bash
uv run --group embeddings python src/preprocess_embeddings.py -m \
  extractor=terramind,olmoearth,dofa,ssl4eo_s12,betaearth,global_canopy_height \
  device=cuda source_root=/path/to/odadi \
  'output_dir=/path/to/embeddings/${hydra:runtime.choices.extractor}'
```

SatMAE and UniverSat use local source checkouts, at the commits used for the released
models. SatMAE also needs its pretrained checkpoint `pretrain-vit-base-e199.pth`, from
[Zenodo](https://doi.org/10.5281/zenodo.7325338).

```bash
git clone https://github.com/sustainlab-group/SatMAE.git /path/to/SatMAE
git -C /path/to/SatMAE checkout 0b210aceb37a14bbbd897110db5b104b3271d818
git clone https://github.com/gastruc/UniverSat.git /path/to/UniverSat
git -C /path/to/UniverSat checkout 4f55ee696ae384f7a07ae93a016f78e326f7f5eb

uv run --group embeddings python src/preprocess_embeddings.py \
  extractor=satmae device=cuda source_root=/path/to/odadi \
  extractor.model_sys_path=/path/to/SatMAE \
  extractor.checkpoint_path=/path/to/pretrain-vit-base-e199.pth \
  output_dir=/path/to/embeddings/satmae

uv run --group embeddings python src/preprocess_embeddings.py \
  extractor=universat device=cuda source_root=/path/to/odadi \
  extractor.model_sys_path=/path/to/UniverSat \
  output_dir=/path/to/embeddings/universat
```

## Train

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

For S2 embeddings, keep the same GRU preset, disable band normalization, and select the
embedding processor. Use the width from the extractor table.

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

Training uses a GPU and writes results under `logs/`. For all five folds, replace
`data.fold_id=0` with `-m data.fold_id=0,1,2,3,4`. At the end of training, the code predicts
the training and validation splits with `last.ckpt`, fits the alert filter on the training
predictions and scores the validation split.

## Evaluate

Evaluate a checkpoint with `src/eval.py`. Lightning checkpoints from training store pickled
Python objects, and unpickling a file can run arbitrary code, so `src/eval.py` loads them only
with `checkpoint_weights_only=false`. Pass it only for checkpoints you trust, such as your own.
`model.safetensors` files and tensor-only checkpoints load without it.

```bash
uv run python src/eval.py model=rnn_dense data=rnn_dense trainer=gpu \
  data.data_root=/path/to/odadi data.fold_id=0 'data.sensors=[s2]' data.t_end=60 \
  ckpt_path=/path/to/last.ckpt checkpoint_weights_only=false
```

Tune a baseline on the training split and score the selected configuration on validation.

```bash
uv run python scripts/tune_baseline.py --config-name baseline/radd -m \
  data.data_root=/path/to/odadi data.fold_id=0,1,2,3,4
```

Choose a detector in [configs/baseline](configs/baseline). For NRT, also select one algorithm,
for example `'nrt.algorithms=[ewma]'`. For COLD and S-CCD, add `--group pyxccd-baseline` after
`uv run`. For SITS-BERT, pass the published checkpoint as
`model.network.reference_checkpoint_path=/path/to/checkpoint.tar`.

Run the five-fold change-direction kNN probe of the paper on precomputed S2 embeddings with:

```bash
uv run python -m src.models.baseline.change_knn.rotating \
  data.data_root=/path/to/embeddings/terramind
```

For each evaluation fold n, it selects the neighbor count on fold (n + 1) mod 5, with a
reference bank built from the three other folds, then rebuilds the bank from the four
non-evaluation folds and scores fold n. It writes one result per fold and
`pooled_operational.json`, with the counts pooled over the five folds. Unlike the models,
the kNN probe scores every location and starts monitoring one year after the first
observation of either sensor. See [the kNN protocol](docs/change_knn_protocol.tex) for the evaluation procedure.

For the native temporal embeddings of OlmoEarth and UniverSat, `temporal` encodes each
30-day window from the 252 px images, caches the features, then runs the same probe:

```bash
uv run --group embeddings python -m src.models.baseline.change_knn.temporal \
  extractor=olmoearth data.data_root=/path/to/odadi data.patch_size=252 \
  change_knn.device=cuda temporal_embeddings.cache_dir=/path/to/window_cache/olmoearth
```

UniverSat also needs `extractor=universat extractor.model_sys_path=/path/to/UniverSat`.

After a baseline or training sweep, pass the directory containing the five Hydra
fold runs to the aggregator.

```bash
uv run python scripts/aggregate_fold_results.py /path/to/multirun
```

This writes `pooled_operational.json` with F1 at 60 and 365 days and detection lag
statistics. See [model defaults](docs/model_defaults.md) for the scoring protocol and model
settings.

## Scope

This repository does not include the code that scores published disturbance maps against
ODADi, the coverage and applicability analysis of those maps, the DIST-HLS evaluation, or the
U-Net model of the results table.

## Licences

| Part | Licence |
| --- | --- |
| Code | MIT, see [LICENSE](LICENSE), except the two folders below |
| [src/models/baseline/fordead](src/models/baseline/fordead) | GPL-3.0-or-later, see the `LICENSE` and `NOTICE` files in that folder |
| [src/models/baseline/radd](src/models/baseline/radd) | GPL-3.0-or-later. It translates parts of the bfast R package (GPL) and adapts bayts by Johannes Reiche, whose translation `bayts.py` keeps its CC-BY-4.0 licence; see the `LICENSE`, `LICENSE.CC-BY-4.0` and `NOTICE` files in that folder |
| Dataset | EUPL-1.2. Contains modified Copernicus Sentinel data [2014–2026]. |
| Model weights | MIT |
| Annotations | From DISFOR, under EUPL-1.2. ODADi does not redistribute them; the code downloads them from DISFOR. |

`src/models/components/paper_sits_bert.py` includes code from SITS-BERT, which is also MIT
licensed; its notice is in `src/models/components/LICENSE.SITS-BERT`.

## Citation

Cite ODADi when you use the benchmark, the dataset, the code or the model weights. When you
use the disturbance annotations, cite DISFOR as well, since ODADi takes them from it.

```bibtex
@article{perron2026odadi,
  title={{ODADi}: Online Detection and Attribution of Forest Disturbances},
  author={Perron, Yohann and Robert, Damien and Viehweger, Jonas and Hirschmugl, Manuela and Landrieu, Loic and Wegner, Jan Dirk},
  journal={arXiv preprint arXiv:2612.29827},
  year={2026},
}

@article{viehweger2026dense,
  title={Dense labelled time-series for mapping European forest disturbance agents},
  author={Viehweger, Jonas and Hirschmugl, Manuela and Puhm, Martin and Burtscher, Raphael and Gallaun, Heinz and Deutscher, Janik},
  journal={Earth System Science Data Discussions},
  year={2026},
}
```

## Acknowledgement

This project is funded by the EU Horizon Europe program under Grant Agreement No 101131841
(Embed2Scale). Additional funding for Embed2Scale has been provided by the Swiss State
Secretariat for Education, Research and Innovation (SERI) and UK Research and Innovation
(UKRI).
