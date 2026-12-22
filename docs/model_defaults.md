# Model defaults

[← Back to the README](../README.md)


These are the checked-in Hydra defaults. Command-line overrides can change them.

## Scoring and tuning

- Operational scoring starts one calendar year after the sample's first usable
  **S2 observation**, including when predictions come from S1. This is set in
  `configs/evaluation/operational.yaml` and `configs/optimize_binary_filter.yaml`.
- Baseline tuning separately reads `start_offset_years: 1` from
  `configs/baseline/search.yaml`. S-CCD uses `baseline.initialization_years: 2`.
- The scoring offset does not change a detector's history or initialization
  parameters. RADD, FORDEAD and NRT still have `history_years: 2`.
- The operational evaluator (`scripts/operational_eval.py`) and
  `scripts/tune_baseline.py` exclude whole samples with a disturbance label
  before the scoring start. The check counts scored, ignored and filtered
  disturbance codes. Both also remove the 16 samples listed in
  `EXCLUDED_SAMPLE_IDS`, whose disturbances begin within the first year of S2
  observations, before that check runs. Results list the samples removed by the
  date check under `cohort.excluded_fitting_sample_ids`; the 16 listed samples
  are not repeated there. The evaluator then asserts that no scored disturbance
  starts before the scoring start.
- Baseline candidates are selected by train operational binary F1 at 60 days,
  then lower mean detection delay. Exact ties keep the first candidate. Only the
  selected configuration is run on val, scored at 60 and 365 days.
- The matching window starts up to 14 days before the event, capped by the
  previous strictly earlier S2 observation, and ends at evidence end plus the
  evaluation horizon. Full post-event coverage is not required by default.
- Baselines use a 36,500-day rest period, effectively allowing one alert per
  sample. Trained-model filters use 365 days.

## Baseline detector defaults

Standalone detector entrypoints default to val only, batch size 1, four data
workers and prefetch factor 2. Tuning runs train first and val only after
selection. The grid replaces the listed searched defaults on each candidate.

- **RADD**, `configs/baseline/radd.yaml`: S1 VV and VH, two-year history, first-order
  harmonic fit, minimum three history observations. `pnf_min=0.70`, low-confidence
  threshold `0.85`, confirmation threshold `0.95`, confirmation window 30 days.
  Tune `pnf_min`, confirmation threshold and confirmation window, 32 combinations.
- **FORDEAD**, `configs/baseline/fordead.yaml`: S2 CRSWIR, two-year history, harmonic order
  2, minimum ten history observations. Anomaly threshold `0.28`, three anomalies
  for confirmation, definitive anomaly disabled. Blue cloud/shadow threshold
  `0.07`, valid CRSWIR range `[0.25, 2.0]`. Tune anomaly threshold and anomaly
  count, 16 combinations.
- **EWMA**, `configs/baseline/nrt.yaml`: sensitivity `3.5`, lambda `0.3`, harmonic order 2,
  trend enabled, OLS fit and Shewhart screening. Tune sensitivity, four values.
  The search fixes input to S1 VH.
- **CUSUM**, `configs/baseline/nrt.yaml`: sensitivity `0.01`, harmonic order 2, trend
  enabled, ROC fit with alpha `0.05`. Tune sensitivity, four values. The search
  fixes input to S2 NDMI.
- **MOSUM**, `configs/baseline/nrt.yaml`: sensitivity `0.001`, moving-window fraction
  `h=0.25`, harmonic order 2, trend enabled, ROC fit with alpha `0.05`. Tune
  sensitivity, four values. The search fixes input to S2 NBR.
- **CCDC through NRT**, `configs/baseline/nrt.yaml`: sensitivity `4.0`, boundary `6`,
  harmonic order 2, trend enabled, CCDC-stable fit and CCDC_RIRLS screening.
  Tune sensitivity and boundary, 16 combinations. The search fixes input to S2 B12.
- **IQR**, `configs/baseline/nrt.yaml`: sensitivity `2.0`, boundary `6`, harmonic order 3,
  trend disabled, OLS fit. Tune sensitivity and boundary, 16 combinations. The
  search fixes input to S2 NBR.
- **COLD through pyxccd**, `configs/baseline/pyxccd.yaml`: S2 B02/B03/B04/B08/B11/B12,
  stored DN minus 1000, `p_cg=0.99`, `conse=4`, `lam=20`, gap 365.25 days,
  category threshold `-200`. Classification waits for both break confirmation
  and the following fitted segment. Tune `p_cg` and `conse`, 16 combinations.
- **S-CCD**, `configs/baseline/pyxccd_sccd.yaml`: same six S2 bands and DN offset,
  two-year initialization, `p_cg=0.975`, `conse=6`, `lam=20`, anomaly and
  predictability probabilities `0.90`, angle threshold 45 degrees, trimodal
  disabled. Tune `p_cg` and angle threshold, 16 combinations.
- **DIST-S1**, `configs/baseline/dist_s1.yaml`: released transformer, S1 orbit-matched
  context around the one-, two- and three-year anniversaries, up to `[4,3,3]`
  pre-images, one required. Load a 90-by-90 source patch, spatial downsampling
  factor 3, despeckling enabled, stride 7, patch batch 32, float32, compilation
  disabled. Low/high confidence thresholds are `2.0/4.5`; operational accumulator
  threshold defaults to `4`. Tune low threshold and accumulator threshold,
  16 combinations, reusing inference outputs.
- **Published SITS-BERT**: load the supplied upstream checkpoint without weight
  updates. Binary evidence is `p(disturbance) > p(no disturbance)`. Operational
  accumulator threshold defaults to `2`; search `[2,3,4,6]`, reusing probabilities.

The standalone NRT config defaults to S2 NDVI and runs all five monitors together.
The tuning entrypoint requires one monitor per job and applies the fixed input
choices above. RADD, FORDEAD, NRT, COLD and S-CCD use their detector confirmations
without an extra operational accumulator. DIST-S1 and published SITS-BERT use
the extra accumulator. All grid values are in `configs/baseline/search.yaml`.

## Trained deep learning models

`src/train.py` defaults to `model=StatisticalMLP_temporal`, fold 0, seed 0,
one GPU, bf16 precision, and validation every epoch. Training runs 20 epochs
with weight averaging over the last five and saves `last.ckpt`. Temporal MLP
and CA2 use 25% of training batches. Dense GRU uses all training batches.
The default training batch size is 128 for the windowed models and 16 for dense
GRU. Importance sampling uses alpha `0.5`.

Physical S2 benchmark recipes use the center pixel. Windowed samples use a
recent 30-day window and a yearly context window with a 15-day radius. The
bands-plus-indices processor appends NDVI, NDMI and NDWI to the 12 S2 bands.

- **StatisticalMLP_temporal**: projects observations to width 32, then uses
  relative-time and absolute seasonal-date embeddings, a pre-aggregation MLP,
  mean/std aggregation, and a post-aggregation MLP.
- **PerceiverMLP**: S2 features projected to width 32, current-date cross-attention
  with model width 128, eight heads, depth 2 and feed-forward expansion 1.
  Target-relative time encoding, current observation included in context,
  observation dropout zero and attention dropout zero.
- **rnn_dense**: per-sensor MLP projection to width
  32, a 16-dimensional multiscale date embedding, one 256-unit GRU, and a
  prediction head that concatenates the current and prior-year states.

The default hard-switch loss changes the target to no disturbance 365 days
after evidence end. The released GRU weights were trained with 335 days
(`model.loss.forget_period=335`).
Raw S2 CA2 uses a 215-day forgetting period and a 30-day
smooth transition.
Temporal MLP and CA2 use AdamW with learning rate `1e-4` and weight decay `0.1`. Dense GRU uses learning rate `1e-4` and
weight decay `1e-3`. The benchmark defaults disable compilation and omit a learning-rate scheduler.

Training reloads `last.ckpt` and predicts train and validation timelines and
any available test timelines. It then fits binary and independent class filters
on train F1 at 60 days. The grid is alpha `[0.1,0.3,0.5,0.7,0.9]` and
accumulator threshold `[1,2,4,6,10]`. The selected filters score the other
splits with a 365-day rest period. `src/eval.py` refits the filters the same
way by default for a checkpoint, and reuses the shipped thresholds for released
weights (`pretrained.name`). `binary_filter=refit`, `binary_filter=pretrained` or
`binary_filter=<path>` overrides that choice; the last two skip the train
predictions.

## Foundation-model feature extraction

Embedding preprocessing performs inference without training backbone weights.
Common defaults are batch size 64, float16 output, and one saved center embedding
cell. Set `random_offset` to shift the model input crop by up to that many source
pixels per axis. The seed selects one offset per sample across all sensors and
folds. The saved embeddings stay centered on the original label point.

- TerraMind: `terramind_v1_small`, S1 and S2, last layer, compilation enabled.
- OLMoEarth: S1 and S2, input size 128, patch size 4, compilation enabled.
- DOFA: `dofa_base_patch16_224`, S2, last layer, compilation disabled.
- SSL4EO-S12: S2, last layer, compilation enabled.
- BetaEarth: `asterisk-labs/betaearth-segformer-film-robust`, S1 and S2.
- Global canopy height: S2, automatically downloaded model weights.
- SatMAE: `mae_vit_base_patch16`, S2, explicit checkout and checkpoint paths,
  compilation enabled.
- UniverSat: `g-astruc/UniverSat`, S1 and S2, input size 64, 40-metre patch,
  explicit checkout path, compilation mode `max`.

Extractor profiles are in `configs/extractor/`. Embedding input dimensions in
the downstream model configs must match the chosen extractor's saved features.
