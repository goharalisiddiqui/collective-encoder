# Sweep (`collective_encoder.sweep`)

This module integrates Optuna for automated hyperparameter sweeps (`collective-encoder-sweep` / `collective-encoder sweep`) within the Collective Encoder framework.

## Components

- **`SearchSpace`**: Responsible for parsing YAML configurations and defining the parameter distributions (e.g., categorical, float uniform, discrete float `values` automatically cast to `float`) that Optuna will sample from.
- **`OptunaObjective`**: Wraps the framework's training loop (`run_training_experiment`) so it can be evaluated as an objective function by Optuna (locally in-process with stdout/stderr and root-logger handler restoration, or via Slurm). It takes a trial, constructs a model config, runs training, and returns the target metric(s).
- **`OptunaStudyRunner`**: Manages the Optuna study lifecycle, validating `len(directions) == len(metrics)`, resolving sampler/pruner selection, handling creation, database storage, running optimization loops, and saving results.
- **`ConfigResolver`**: A utility class to substitute trial parameters into the base YAML configuration dynamically (including domain aliases such as `latent_dim`, `beta`, `kld_max_value`, `kld_end_value`, `kld_end_epoch`, `capacity_mode`, `seed`, `lrate`, `weight_decay`, `batch_size`, `lag`, `symmetric_lag`).
- **`Visualizer`**: Provides direction-aware (`minimize` / `maximize`) static plots (1D trends, 2D heatmaps, latent elbow curve, Pareto front) and interactive Optuna HTML plots/dashboards.

## Configuration Defaults

Default sweep settings are defined in `collective_encoder/configs/sweep/defaults.yaml` (including non-destructive `overwrite: False` so existing studies resume unless explicitly overwritten, and `mode: null` / `sampler: null` so explicit user `sampler`/`pruner` settings are honored while defaulting to `GridSampler` for grid-compatible spaces and `TPESampler` for continuous spaces).
