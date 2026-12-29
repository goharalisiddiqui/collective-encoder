# Models

This module defines the machine learning models in the Collective Encoder framework, encompassing both deep neural networks (autoencoders, variational autoencoders, graph autoencoders) and classical statistical dimensionality reduction models (PCA, ICA, TICA).

## Interface

All models inherit from `CEModelBase` (`base.py`). Deep learning models trained with PyTorch Lightning further inherit from `CENetBase` (`neural_nets/base.py`), which subclasses both `CEModelBase` and `pytorch_lightning.LightningModule`.

### `CEModelBase` & `CENetBase`

- **`CEModelBase`**: Manages input normalization buffers (`Mean`, `Range`, `normIn`, `normSet`), dynamic parameter dtype inference (`_get_model_dtype()`), encoding/decoding interfaces (`encoder`, `decoder`, `forward`), test plotter lifecycle, and checkpoint serialization (`load_from_checkpoint` accepts explicit `map_location` and `strict` options, invokes `on_load_checkpoint`, and warns on key mismatches).
- **`CENetBase`**: Adds PyTorch Lightning lifecycle methods (`training_step`, `validation_step`, `test_step`, `configure_optimizers`), `nn.ModuleDict`-backed `self.losses` (auto-wrapping dicts of `nn.Module` losses while still permitting plain dicts containing custom non-`nn.Module` callables), loss/metric aggregation, and learning rate scheduling.

## Registration & Resolution

Models are registered under the `"models"` kind in [`__init__.py`](__init__.py) using `collective_encoder.common.registry`:
- **Kind definition**: `define_kind("models", CEModelBase)`
- **Resolution**: `get_module("models", model_type)` from `collective_encoder.common.registry` (there is no `resolver.py` in `models/`).
- **Adding a new Model**: Subclass `CEModelBase` (or `CENetBase`) and register it in `_BUILTINS` inside `models/__init__.py` or from an external package (such as `surrogate_dynamics`) via:
  ```python
  from collective_encoder.common.registry import register
  register("models", "MY_MODEL", "my_package.models", "MyModel")
  ```

## Available Models

### Deep Learning Models (`models/neural_nets/`)

| Registry Key | Class | Description |
| :--- | :--- | :--- |
| `AE` / `sAE` | `AE` / `sAE` | Standard and symmetric Feedforward Autoencoders (`normIn=True` normalizes inputs/MSE while returning raw physical outputs and MAE). |
| `VAE` / `sVAE` | `VAE` / `sVAE` | Standard and symmetric Variational Autoencoders (supports `use_bond_deviation_loss`, `use_steric_loss`, `bond_deviation_weight`, `steric_weight`, `atomic_numbers`, `bond_indices`). |
| `DVAE` / `sDVAE` | `DVAE` / `sDVAE` | Deterministic-decoder and symmetric Deterministic-decoder Variational Autoencoders. |
| `EDVAE` | `EDVAE` | Embedded Deterministic Variational Autoencoder (supports `embedding_type="flatten"` for multi-dimensional structural tensors). |
| `DeepTICA` | `DeepTICA` | Nonlinear Deep Time-lagged Independent Component Analysis encoder (Bonati et al., *PNAS* 2021) trained on time-lagged pairs (`datamodule_args.lag > 0`) with `CELossDeepTICA` and a persistent linear TICA projection head (`project_tica: True`), full checkpoint persistence, and TorchScript/Metatomic export. |
| `VDeepTICA` | `VDeepTICA` | Variational Information-Bottleneck Deep-TICA combining a `VariationalNN` encoder with `CELossDeepTICA` on reparametrized time-lagged pairs `(z_t, z_{t+lag})` and `beta * KLD` bottleneck regularization (`project_tica: False` by default to preserve 1-to-1 per-dimension KLD alignment). |
| `BGE` | `BondGraphEncoderDecoder` | Bond Graph Autoencoder operating on molecular graph representations (supports edge updates via `encoder_args.update_edges: true`, Kendall uncertainty weighting stored cleanly under `losses.encdec` with automatic migration of legacy `encdec_loss.*` checkpoints, and automorphism-invariant alignment). |

#### `DeepTICA` & `VDeepTICA` Configuration Notes

- **Time-lagged DataModule required during training/validation**: Set `datamodule_args: { lag: <frames> }` (`lag > 0`) on a sequential datamodule so batches yield time-lagged pairs `(x_t, labels_t, x_{t+lag})`. Evaluation/testing (`collective-encoder-test`) works on both lagged and static (`lag: 0`) datamodules.
- **Required args**: `encoder_network` (or alias `network`, e.g., `[128, 64, 2]`), `datapoint_shape`, `dataset_type`.
- **Optional args**:
  - `latent_dim` (`None`, defaults to `encoder_network[-1]`; allows a wider nonlinear feature basis `K >= latent_dim` projected to the top `latent_dim` slow modes)
  - `activation` (`"tanh"` default for smooth CVs/forces), `activation_args` (`None`), `batch_norm` (`False`)
  - `tica_mode` (`"tica"` default, or `"vamp2"`), `tica_reversible` (`None` -> `True` for `"tica"`, `False` for `"vamp2"`), `tica_epsilon` (`1e-6`), `tica_center` (`True`), `tica_score_power` (`2.0`)
  - `project_tica` (`True` in `DeepTICA`, `False` in `VDeepTICA`): controls whether outputs apply the exact full-train-split linear TICA head `(h - tica_mean) @ tica_components` refreshed before each validation epoch and at `on_train_end()` (including when `limit_val_batches=0` or `check_val_every_n_epoch > 1`), without dropping tail samples, and saved in `best.ckpt`. When `project_tica: True` on `VDeepTICA`, exported latents are rotated by the TICA head while `meta["mu_latent"]` / `meta["logvar_latent"]` remain in the unrotated encoder basis for diagonal KLD regularization.
  - `VDeepTICA` additionally accepts `beta` (`1e-3`), `kld_type` (`"gaussian"` or `"gaussian_mixture"`), and `kld_args` (`None`), and uses deterministic posterior means (`mu`) during validation and testing.
  - Both `DeepTICA`/`VDeepTICA` and the analytical models (`PCA`, `ICA`, `TICA`) automatically flatten multi-dimensional inputs such as `"POSITIONS"` `(B, N_atoms, 3)` to `(B, 3 * N_atoms)`.
- **`tica_mode: "tica"` vs. `tica_mode: "vamp2"`**:
  - **`"tica"` (default, reversible)** assumes equilibrium time-reversible dynamics (detailed balance), symmetrizing $C_0$ and $C_\tau$ so the whitened matrix $M = L_0^{-1} C_\tau L_0^{-\top}$ has real eigenvalues $\lambda_k$ directly tied to autocorrelation and implied timescales $t_k = -\tau / \ln|\lambda_k|$. Recommended for equilibrium MD simulations.
  - **`"vamp2"` (non-reversible)** estimates separate covariances $C_{00}$, $C_{\tau\tau}$, and cross-covariance $C_{0\tau}$ without symmetrization, maximizing the squared singular values $\sum_k \sigma_k^2$ of $M = L_0^{-1} C_{0\tau} L_\tau^{-\top}$ (Wu & Noe, 2020). Use for non-equilibrium, driven, or short transient trajectories where detailed balance does not hold.

### Classical / Statistical Models

| Registry Key | Class | Description |
| :--- | :--- | :--- |
| `PCA` (or `PCAEncoder`) | `PCAModel` | Principal Component Analysis. |
| `ICA` (or `ICAEncoder`) | `ICAModel` | Independent Component Analysis. |
| `TICA` (or `TICAEncoder`) | `TICAModel` | Time-lagged Independent Component Analysis. |
