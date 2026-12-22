<div align="center">

# <img src="media/odadi_icon.svg" height="40" alt=""> ODADi

**Online Detection and Attribution of Forest Disturbances**

[Yohann Perron](https://yohannperron.github.io/WebPage/)<sup>\*,1,2</sup> ·
[Damien Robert](https://drprojects.github.io/)<sup>\*,1</sup> ·
[Jonas Viehweger](https://www.joanneum.at/en/people/jonas-viehweger-msc/)<sup>3,4</sup> ·
[Manuela Hirschmugl](https://online.uni-graz.at/kfu_online/wbForschungsportal.cbShowPortal?pPersonNr=51662)<sup>3,4</sup> ·
[Loic Landrieu](https://loiclandrieu.com/)<sup>2</sup> ·
[Jan Dirk Wegner](https://dm3l.uzh.ch/workgroup/wegner/home)<sup>1</sup>

<sup>1</sup>University of Zurich · <sup>2</sup>Ecole Nationale des Ponts et Chaussées ·
<sup>3</sup>Karl-Franzens-Universität Graz · <sup>4</sup>Joanneum Research · <sup>\*</sup>Equal contribution

[![arXiv](https://img.shields.io/badge/arXiv-2612.29827-b31b1b.svg)](https://arxiv.org/abs/2612.29827)
[![Project page](https://img.shields.io/badge/Project_page-17847F)](https://embed2scale.github.io/odadi/)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97_Dataset-ODADi-FFD21E)](https://huggingface.co/datasets/embed2scale/odadi)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97_Models-ODADi-FFD21E)](https://huggingface.co/embed2scale/odadi)

[![python](https://img.shields.io/badge/Python_3.12-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch_2.11-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![lightning](https://img.shields.io/badge/Lightning_2.6-792ee5?logo=lightning&logoColor=white)](https://lightning.ai/)
[![hydra](https://img.shields.io/badge/Config-Hydra_1.3-89b8cd)](https://hydra.cc/)
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](LICENSE)
[![CI](https://github.com/embed2scale/odadi/actions/workflows/ci.yml/badge.svg)](https://github.com/embed2scale/odadi/actions/workflows/ci.yml)

<img src="media/teaser.png" width="95%" alt="Six disturbance causes: before, after and our prediction">

</div>

## 📌 Description

**ODADi** is an open benchmark for detecting forest disturbances in satellite image time series
as the images arrive, and for naming their cause. A model reads the Sentinel-1 and Sentinel-2
images of a forest location one acquisition at a time, and must raise an alert soon after a
disturbance starts, with the right class:

<p align="center">
<img src="media/icon_ClearCut.png" height="26" align="middle" alt=""> Clear cut &nbsp;&nbsp;
<img src="media/icon_Thinning.png" height="26" align="middle" alt=""> Thinning &nbsp;&nbsp;
<img src="media/icon_Salvage.png" height="26" align="middle" alt=""> Salvage &nbsp;&nbsp;
<img src="media/icon_Wildfire.png" height="26" align="middle" alt=""> Wildfire &nbsp;&nbsp;
<img src="media/icon_Wind.png" height="26" align="middle" alt=""> Wind &nbsp;&nbsp;
<img src="media/icon_Biotic.png" height="26" align="middle" alt=""> Biotic
</p>

<img src="media/wildfire_timelapse.gif" align="right" width="340" hspace="12" alt="Sentinel-2 time-lapse of a wildfire, with the alert raised once the burn shows">

**ODADi in numbers**

🌍 **3777** forest locations across Europe, followed for several years<br>
🛰️ **5.0 M** Sentinel-1 and **1.5 M** Sentinel-2 images<br>
🏷️ **6** disturbance causes, annotated by experts ([DISFOR](https://huggingface.co/datasets/JR-DIGITAL/DISFOR))<br>
🦋 a **350k**-parameter recurrent pipeline<br>
⚡ median alert lag of **13 days** for our best model, against 50 for FORDEAD, the strongest baseline<br>
🤖 **16** released models, each trained on **5** folds

The benchmark also tests geospatial foundation models (GFMs): their frozen features feed our
pipeline and a kNN probe. This repository holds the data loaders, the recurrent pipeline, the
GFM feature extractors, the near-real-time baselines and the evaluation that turns predictions
into alerts and scores them.

<br clear="right">

## 📰 News

- **December 2026**: paper on [arXiv](https://arxiv.org/abs/2612.29827); code, dataset and
  model weights released.

## 🚀 Quick start

Install [uv](https://docs.astral.sh/uv/), then evaluate a released model on fold 0 in three
commands. The 1 px version of the dataset (about 2.4 GB) is all the raw-band models need.

```bash
# Install (Python 3.12, PyTorch with CUDA 12.8)
git clone https://github.com/embed2scale/odadi && cd odadi
uv sync --locked

# Download the 1 px images and the DISFOR labels
uv run python scripts/download_data.py --data-root data/odadi --size 1

# Evaluate the released raw Sentinel-2 model on fold 0
uv run python src/eval.py model=rnn_dense data=rnn_dense trainer=gpu \
  data.data_root=data/odadi data.fold_id=0 'data.sensors=[s2]' data.t_end=60 \
  pretrained.name=gru-mlp-raw-s2
```

The run ends with the detection F1, precision, recall and attribution macro F1 at 60 and 365
days. Use `trainer=cpu` without a GPU.

<details>
<summary><b>More about the install</b></summary>

`uv sync` also installs the default `dev` and `baseline` groups (tests, linting, the Zarr
reader for the dataset conversion, and the near-real-time baselines). Two optional dependency
groups add packages: pass `--group embeddings` to `uv sync` or `uv run` for the GFM feature
extractors, and `--group pyxccd-baseline` for the COLD and S-CCD baselines. Training and the GFM
feature extractors need a CUDA GPU.

Run every command from the repository root. The code is imported as `src` and is not installed
as a package, so a Python script of yours also needs the repository root as its working
directory or on `PYTHONPATH`.

</details>

## 📚 Documentation

- **[Data](docs/data.md)**: download all or part of the dataset, the three crop sizes, the file
  layout, the labels
- **[Pretrained models](docs/pretrained.md)**: load the 16 released models, evaluate them,
  reproduce a row of the results table
- **[GFM embeddings](docs/embeddings.md)**: compute the features of the 8 foundation models
- **[Training](docs/training.md)**: train the recurrent pipeline on bands or embeddings
- **[Evaluation and baselines](docs/evaluation.md)**: score checkpoints, tune the near-real-time
  baselines, run the kNN probe, pool folds
- **[Model defaults](docs/model_defaults.md)**: scoring protocol and default settings

<details>
<summary><b>🧩 Repository layout</b></summary>

```
configs/     Hydra configs: data, models, extractors, baselines, trainer
docs/        the guides above
scripts/     download, labels, evaluation, fold pooling, baseline tuning, dataset conversion
src/
  data/      dataset, data module, Rumi reader, GFM feature extractors
  models/    recurrent pipeline, baselines, released-model loader
  utils/     operational evaluation helpers
  train.py   eval.py   preprocess_embeddings.py
tests/       unit tests, run by CI on every push
```

Not included: the scoring of published disturbance maps against ODADi, the coverage and
applicability analysis of those maps, the DIST-HLS evaluation, and the U-Net model of the
results table.

</details>

<details>
<summary><b>⚖️ Licences</b></summary>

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

</details>

## 📝 Citation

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

## 🙏 Acknowledgement

This project is funded by the EU Horizon Europe program under Grant Agreement No 101131841
(Embed2Scale). Additional funding for Embed2Scale has been provided by the Swiss State
Secretariat for Education, Research and Innovation (SERI) and UK Research and Innovation
(UKRI).
