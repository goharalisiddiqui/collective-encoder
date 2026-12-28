# Sweep (`collective_encoder.sweep`)

This module integrates Optuna for automated hyperparameter sweeps (`collective-encoder-sweep` / `collective-encoder sweep`) within the Collective Encoder framework.

## Components

- **`SearchSpace`**: Responsible for parsing YAML configurations and defining the parameter distributions (e.g., categorical, float uniform) that Optuna will sample from.
- **`OptunaObjective`**: Wraps the framework's training loop (`Trainer` class or similar) so it can be evaluated as an objective function by Optuna. It takes a trial, constructs a model config, runs training, and returns the target metric (e.g., validation loss).
- **`OptunaStudyRunner`**: Manages the Optuna study lifecycle, handling creation, database storage, running optimization loops, and saving results.
- **`ConfigResolver`**: A utility class to substitute trial parameters into the base YAML configuration dynamically (including domain aliases such as `latent_dim`, `beta`, `kld_max_value`, `kld_end_value`, `kld_end_epoch`, `capacity_mode`, `seed`, `lrate`, `weight_decay`, `batch_size`, `lag`, `symmetric_lag`).
- **`Visualizer`**: Provides functions to generate standard Optuna plots (optimization history, parameter importances) and export them to disk or launch interactive dashboards.

## Configuration Defaults

Default sweep settings are defined in `collective_encoder/configs/sweep/defaults.yaml` (including non-destructive `overwrite: False` by default so existing studies are resumed unless explicitly overwritten).
