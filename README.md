# HPA-UDE

HPA-UDE estimates daily soil-water storage using a static hypernetwork, a temporal encoder, and a physical storage update with a neural residual.

## Data availability

The public data records are [annual soil-moisture inputs](https://doi.org/10.5281/zenodo.19343205) and [cluster labels](https://doi.org/10.5281/zenodo.21918634). Check that upstream labels and priors are suitable for your intended spatial validation protocol.

## Setup

Install with `conda env create -f environment.yml` or `python -m pip install -r requirements.txt`. The supplied environment targets CUDA. The model includes a fallback when Mamba is unavailable.

Keep the experiment JSON, cluster CSV, input Parquet, and output directories outside the checkout. Set `HPA_UDE_CONFIG` to the JSON path and `HPA_UDE_CLUSTER_CSV` to the cluster file path. The cluster CSV needs `Grid_ID` and one-based `Cluster` labels. For independent spatial evaluation, use cluster labels and priors derived without held-out observations. The code validates label coverage. Provenance is supplied with the inputs.

The external JSON has these sections:

| Section | Keys |
| --- | --- |
| `data` | `year_start`, `year_end` for standard workflows, `sm_to_mm_scale` |
| `model` | `hidden_dim`, `temporal_hidden_dim`, `mask_ratio`, `residual_logit_init`, `physics` |
| `model.physics` | `cluster_physics_bias` with columns for conductivity, capacity, and drainage exponent, `ksat_scale`, `ksat_bounds`, `capacity_bounds`, `exponent_scale`, `exponent_offset`, `exponent_bounds`, `maximum_neural_drainage`, `initial_storage_fraction` |
| `spatial_training` | `batch_size`, `num_workers`, `epochs`, `lr`, `weight_decay`, `spinup_days`, `seed`, `lambda_mass`, `lambda_flux`, `lambda_mono`, `physics_warmup`, `accum_steps` |
| `optimization` | `scheduler_factor`, `scheduler_patience`, `min_lr`, `early_stop_patience`, `huber_beta`, `delta_alpha` |
| `stratified_split` | `test_fraction`, `validation_fraction`, `seed` |

Annual inputs are named `Soil_Moisture_Data_<year>.parquet`. See `dataset_config.py` for the field names. Supply finite, aligned daily sequences and use `sm_to_mm_scale` to convert input soil moisture to millimetres. Precipitation and potential ET are in mm/day.

## Buffered spatial holdout

Inspect the partition first. The example uses shell variables for experiment settings.

```sh
python buffered_spatial_holdout.py --data_dir "$DATA_DIR" --output_root "$OUTPUT_DIR" \
  --year_start "$YEAR_START" --year_end "$YEAR_END" --n_blocks "$BLOCKS" \
  --buffer-km "$BUFFER_KM" --prepare_only
```

For training, replace `--prepare_only` with `--skip_batch_benchmark`, or supply the benchmark sizes and step counts listed by `--help`. Optional `--folds` selects folds. Use a fresh output root when repeating a trained fold.

Each fold reserves one spatial block for testing and the next block for validation. Rows too close to the test block are removed from validation. Rows within the specified spherical distance of the test or retained validation grids are removed from training. The audit CSVs list excluded rows as `Buffer`. Each fold fits both scalers on its training grids and writes checkpoints and metrics under `fold_<n>/`.

## Standard training and evaluation

`python train.py --help` lists the required paths and training flags for the cluster-stratified workflow. `python evaluate.py --help` lists the checkpoint, input, spin-up, batching, and output flags for that workflow. For spatial evaluation use the fold-specific metrics produced by `buffered_spatial_holdout.py`. Retrain old checkpoints before comparing results because the physical update changed.

For optional diagnostics, run `python symbolic_regression.py --help`.

## Daily storage accounting

The physical trajectory satisfies `S_end - S_start = P - actual_ET - total_drainage` for the lagged forcing used in that step. Actual ET is bounded by both PET and available water. Total drainage includes overflow above capacity. Both reported storage series are bounded by zero and the learned capacity. The neural residual adjusts the final prediction, so the returned ET and drainage describe the physical trajectory `pred_phy`.
