# Data

[← Back to the README](../README.md)


ODADi pairs the DISFOR forest-disturbance annotations with dense Sentinel-1 and
Sentinel-2 time series around each annotated location. The image data are on
Hugging Face at [`embed2scale/odadi`](https://huggingface.co/datasets/embed2scale/odadi).
The annotations stay with DISFOR: the code downloads them from the DISFOR
repository at a pinned commit (see [Labels](#labels)).

There are 3777 locations. Each has a 252 × 252 pixel patch on the 10 m Sentinel-2
grid (2.52 km) for every Sentinel-1 and Sentinel-2 acquisition that covers it. The
annotated pixel is at row 126, column 126 of the patch.

## Quick start

```bash
# Sentinel-1 and Sentinel-2 at 132 px for every location, then the DISFOR labels
uv run python scripts/download_data.py --data-root data/odadi --size 132
```

```python
from src.data.disfor_datamodule import DISFORDataModule

datamodule = DISFORDataModule(
    data_root="data/odadi",
    patch_size=132,  # optional when data/odadi holds a single size
    fold_id=0,
    no_disturbance_class_id=6,
    disturbance_label_id_map={211: 0, 212: 1},
)
datamodule.prepare_data()
datamodule.setup("fit")
batch = next(iter(datamodule.train_dataloader()))
```

Run Python from the repository root (`uv run python`), or put the root on
`PYTHONPATH`: the code is imported as `src`, not installed as a package.

The Hydra configs set the same options in `configs/data/disfor.yaml`
(`data_root`, `patch_size`, `fold_id`). With `patch_size: null`, the default, the
data module reads the only size under `data_root/patches` and asks you to choose
when there are several.

## Layout

```
README.md                         dataset card
LICENSE                           EUPL-1.2
splits.parquet                    sample_id, fold_id
patch_geometry.parquet            sample_id, crs, transform, mgrs_tile
timeline.parquet                  one row per (sample_id, sensor, t)
patches/<size>/rumi_headers.parquet
patches/<size>/<sample_id>/s1.rumi       (T_s1, 2, n, n)          int16
patches/<size>/<sample_id>/s2_10m.rumi   (T_s2, 4, n, n)          uint16
patches/<size>/<sample_id>/s2_20m.rumi   (T_s2, 6, n/2, n/2)      uint16
patches/<size>/<sample_id>/s2_60m.rumi   (T_s2, 2, n/6, n/6)      uint16
patches/<size>/<sample_id>/s2_scl.rumi   (T_s2, 1, n/2, n/2)      uint8
```

`n` is the size in 10 m pixels. The size-1 version stores one pixel per array.
`labels.parquet`, `samples.parquet` and `classes.json` appear in the same root
after [label preparation](#labels); they are not part of the download.

### Arrays

The `.rumi` files are [RUMI](https://pypi.org/project/rumi-eo/) rasters (package
`rumi-eo`, BSD-3-Clause). Each file holds one array of one location for all
acquisition dates, with its band names, dates, CRS and affine transform in the
file header. Read one directly with:

```python
import rumi

info = rumi.info(source="data/odadi/patches/132/1000/s2_20m.rumi")
cube = rumi.read("data/odadi/patches/132/1000/s2_20m.rumi", info.header)  # (T, B, H, W)
```

`rumi_headers.parquet` caches the headers of a size (`sample_id`, `array_name`,
`rel_path` relative to `patches/<size>/`, `header`, `shape_t`, `shape_b`,
`shape_h`, `shape_w`), so a loader does not open every file to learn its shape.

| Array | Bands | Pixel | Type | No data |
|---|---|---|---|---|
| `s1` | VV, VH | 10 m | int16, dB × 100 | -32768 |
| `s2_10m` | B02, B03, B04, B08 | 10 m | uint16 | 0 |
| `s2_20m` | B05, B06, B07, B8A, B11, B12 | 20 m | uint16 | 0 |
| `s2_60m` | B01, B09 | 60 m | uint16 | 0 |
| `s2_scl` | Sen2Cor scene classification | 20 m | uint8 | 0 |

Sentinel-1 is terrain-corrected GRD backscatter resampled onto the Sentinel-2
grid. Sentinel-2 is Level-2A surface reflectance. The four Sentinel-2 arrays
share one time axis. The scene classification is stored for every acquisition;
the spectral bands are stored only when the patch was clear enough at download
time and are zero otherwise (`has_spectral` in the timeline says which).

### Time axis and `timeline.parquet`

Index `t` along the first axis of an array is chronological: `t = 0` is the
earliest acquisition. `timeline.parquet` has one row per acquisition and sensor
with the same `t`, so a row locates its frame in the arrays of every size.

| Column | Sensors | Meaning |
|---|---|---|
| `sample_id`, `sensor`, `t` | both | location, `s1` or `s2`, index into the arrays |
| `date`, `datetime` | both | acquisition date and UTC time |
| `platform` | both | e.g. `sentinel-1a`, `sentinel-2b` |
| `orbit`, `direction`, `incidence_angle` | S1 | relative orbit, `ASCENDING`/`DESCENDING`, degrees (may be null) |
| `cloud_frac` | S2 | percentage of the 126 × 126 scene-classification pixels in classes 8, 9 or 10 (cloud, cirrus) |
| `centre_cloud_frac` | S2 | the same over the central 3 × 3 scene-classification pixels (rows and columns 62 to 64) |
| `is_clear` | S2 | `cloud_frac` at most 50 % |
| `has_spectral` | S2 | the spectral bands hold data for this frame |
| `processing_baseline`, `boa_offset_applied` | S2 | Sen2Cor baseline and offset flag recorded at download |
| `sun_azimuth`, `sun_elevation` | S2 | degrees |

A Sentinel-1 date can have several acquisitions (different orbits). Sentinel-2
dates are unique per location.

`has_spectral` is false for the frames stored with the scene classification only,
and also for the 137 frames across the dataset whose downloaded bands are all
zero (no data at the source).

### Frames the models read

The data module reads a subset of the timeline (`select_model_frames` in
`src/data/components/layout.py`):

- Sentinel-1: one acquisition per date, the one with the smallest relative orbit.
- Sentinel-2: the frames with `has_spectral`.

`s2_legacy_cloud_filter=True` additionally keeps only Sentinel-2 frames with
`cloud_frac < 50` or `is_clear`, the rule in force before October 2026. The same
selection defines the observation dates the evaluators score against.

### Other tables

`patch_geometry.parquet` gives each location's CRS (`EPSG:326xx`, the UTM zone of
its MGRS tile), the rasterio-ordered affine transform of the 252-pixel 10 m patch
and the MGRS tile. It holds nothing derived from the annotations: the annotated
window of each location (`window_start`, `window_end`) is computed from the DISFOR
labels when you [prepare them](#labels).

`splits.parquet` lists, for each location, the cross-validation fold (0 to 4) in
which it is a validation sample. It is a training sample in the four other folds.
The folds group locations spatially.

## Sizes and the crop rule

Each size is a centred crop of the 252-pixel patch, cut at every resolution so
that the annotated pixel sits at index `n // 2` of every array of that size:

| Size | 10 m offset / length | 20 m offset / length | 60 m offset / length | Annotation index (10 / 20 / 60 m) | Patch |
|---|---|---|---|---|---|
| 252 | 0 / 252 | 0 / 126 | 0 / 42 | 126 / 63 / 21 | 2.52 km |
| 132 | 60 / 132 | 30 / 66 | 10 / 22 | 66 / 33 / 11 | 1.32 km |
| 1 | 126 / 1 | 63 / 1 | 21 / 1 | 0 / 0 / 0 | one pixel |

A crop has to start on a 60 m pixel edge, so every size other than 1 is a
multiple of 12. A 126-pixel version, for example, would need resampling. The
size-1 version keeps, at each resolution, the single pixel that contains the
annotated 10 m pixel. The transform in each file header is the 252-pixel
transform shifted by the crop offset and scaled to the array's pixel size, so
every array keeps its exact georeference.

To read a smaller window than the stored size, set `image_size` in the data
module; it crops around the same centre at load time.

## Partial downloads

`scripts/download_data.py` downloads a selection and then prepares the labels.
The root tables (`splits.parquet`, `patch_geometry.parquet`,
`timeline.parquet`) and the card come with every selection.

```bash
# Everything at 252 px
uv run python scripts/download_data.py --data-root data/odadi --size 252

# Sentinel-2 only (s2 = s2_10m, s2_20m, s2_60m and s2_scl), single pixel
uv run python scripts/download_data.py --data-root data/odadi --size 1 --sensors s2

# Three locations, both sensors, two sizes
uv run python scripts/download_data.py --data-root data/odadi --size 252 132 --samples 0 1 2

# Locations listed in a file (one ID per line, or separated by commas or spaces)
uv run python scripts/download_data.py --data-root data/odadi --size 132 --samples-file ids.txt

# Print the download patterns without downloading
uv run python scripts/download_data.py --data-root data/odadi --size 132 --sensors s1 --dry-run
```

The selection becomes the `allow_patterns` of
`huggingface_hub.snapshot_download` (built by `src/data/download.py`). Running
the command again with a larger selection adds the missing files. The data
module uses the locations whose files are present for the configured sensors and
warns when that is fewer than the timeline lists.

| Version | Mean per location | Whole dataset |
|---|---|---|
| 252 px, both sensors | 393 MB | 1.49 TB |
| 132 px, both sensors | 111 MB | 0.42 TB |
| 1 px, both sensors | 0.65 MB | 2.4 GB |

The size of a location varies with its number of acquisitions.

## Labels

The dataset does not redistribute the DISFOR annotations or the DISFOR sample
metadata. `scripts/prepare_labels.py` fetches them:

```bash
uv run python scripts/prepare_labels.py --data-root data/odadi
```

It downloads three files from the Hugging Face repository `JR-DIGITAL/DISFOR` at
commit `61993f10cc89a0052de29576b4fe0edc33fd52cc` (tag `0.2.1`) and nothing else:

| File | SHA-256 |
|---|---|
| `labels.parquet` | `cf742dc08ca91d412a0d5ec7726618042ad43cc87d1d75daa6fb57e972a1130f` |
| `samples.parquet` | `fea12863181d6003df2377e39f21ce2b4b94ae8ca509a385460c340610db5a9f` |
| `classes.json` | `8c0ee798c8e2ba2fc85e98584f35647fd720f7845b2e684ad5ae14d54fc3150e` |

It stops if a hash differs, then writes into the dataset root:

- `labels.parquet`: one row per label period, `sample_id, period_idx, label,
  start, end_evidence, end_validity, is_event, has_overlap_with_next,
  overlap_days`. `end_evidence` is the DISFOR `end`, `end_validity` the start of
  the next period. `is_event` marks the codes scored as dated events (clear cut,
  thinning, mulching, salvage, wildfire, wind, flood and the generic 200); it is
  fixed in `src/data/disfor_labels.py`.
- `samples.parquet`: the DISFOR sample table with `lon`/`lat` read from its point
  geometry, `s2_tile` renamed `mgrs_tile`, and the annotated window of each
  location: `window_start` is the start of its first label period, `window_end`
  the last `end_evidence`.
- `classes.json`: the DISFOR class names, unchanged.

`--source-dir` reads the three files from a local directory instead of
downloading them; the hashes are still checked.

The ODADi sample IDs are the DISFOR 0.2.1 `sample_id` values.

## Converting the Zarr stores (maintainers)

The release was converted from per-location
Zarr stores (`patches/<sample_id>.zarr`, one array per sensor and resolution,
time axis in download order) with `scripts/convert_to_rumi.py`. It needs the
`zarr` dependency group, which the default `dev` group already includes; with
`uv sync --no-dev`, add it explicitly:

```bash
uv sync --group zarr

# 1. Convert: reads each store once and writes every size. One task per shard.
uv run python scripts/convert_to_rumi.py --source /path/to/disfor_extended --output /path/to/odadi \
    --sizes 252 132 1 --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$SLURM_ARRAY_TASK_COUNT"

# 2. Finalize: write timeline.parquet, patch_geometry.parquet, splits.parquet and
#    patches/<size>/rumi_headers.parquet.
uv run python scripts/convert_to_rumi.py --source /path/to/disfor_extended --output /path/to/odadi --finalize

# 3. Verify: decode every file and compare it bit for bit with the Zarr crop.
uv run python scripts/convert_to_rumi.py --source /path/to/disfor_extended --output /path/to/odadi \
    --verify --shard "$SLURM_ARRAY_TASK_ID" --num-shards "$SLURM_ARRAY_TASK_COUNT"
```

The source root holds the stores plus our `samples.parquet` and `splits.parquet`;
the converter reads only their sample IDs and the fold of each sample. The converter checks that their sample IDs equal
the 3777 IDs of the DISFOR 0.2.1 `samples.parquet`. It copies no labels or DISFOR
sample metadata. Per-location records go to `<output>.convert_state/`, beside the
output, so an interrupted run resumes where it stopped and a new size can be
added later without rewriting the others. `--only ID ...` converts a few
locations for a trial. Verification matches each `t` back to its store slot by
acquisition time (S1) or date (S2), and checks pixel values, data type, shape,
dates, band names, CRS and transform of every array and size.

Encoding: tiles of 64 pixels, frame pattern
`t b (row h) (col w) -> row col t b (h w)`, GeoZL graph `planar>zigzag>pfor`.

Older roots that still hold Zarr stores, or a `zarr_frames.parquet` frame index,
load through `src/data/components/legacy_zarr.py` when the `zarr` group is
installed. The released layout never imports Zarr.

## Licences

- Image data: EUPL-1.2. Contains modified Copernicus Sentinel data [2014–2026].
- Labels and sample metadata: EUPL-1.2, from DISFOR (`JR-DIGITAL/DISFOR`),
  downloaded by the user at the pinned commit above.
