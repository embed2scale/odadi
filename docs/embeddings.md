# GFM embeddings

[← Back to the README](../README.md)

The embeddings are not distributed; compute them with the extractors in
[src/data/embeddings](../src/data/embeddings). The settings for each extractor live in
[configs/extractor](../configs/extractor). The extractors read the 252 px version of the dataset
(`--size 252` when you [download it](data.md)). The default output is a Rumi dataset with one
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

## Six extractors in one sweep

For a single extractor, pass only its preset and omit `-m`.

```bash
uv run --group embeddings python src/preprocess_embeddings.py -m \
  extractor=terramind,olmoearth,dofa,ssl4eo_s12,betaearth,global_canopy_height \
  device=cuda source_root=/path/to/odadi \
  'output_dir=/path/to/embeddings/${hydra:runtime.choices.extractor}'
```

## SatMAE and UniverSat

Both use local source checkouts, at the commits used for the released models. SatMAE also needs
its pretrained checkpoint `pretrain-vit-base-e199.pth`, from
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
