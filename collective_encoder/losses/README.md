# Losses

This module defines loss functions used by neural network models during training.

## Interface

All loss functions must inherit from `CELossBase` defined in `base.py`.

### `CELossBase`

Inherits from both `torch.nn.Module` and `CEModule`. Subclasses must implement `forward`:

```python
def forward(
    self,
    inp: torch.Tensor,
    latent: torch.Tensor,
    output: torch.Tensor,
    labels: torch.Tensor,
    meta: Dict[str, torch.Tensor],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
```
It returns a tuple of:
1. The primary scalar loss tensor (`torch.Tensor`) used for backpropagation.
2. A dictionary of auxiliary loss components or diagnostics (`Dict[str, torch.Tensor]`) for logging.

## Registration & Resolution

Losses are registered under the `"losses"` kind in [`__init__.py`](__init__.py) using `collective_encoder.common.registry`:
- **Kind definition**: `define_kind("losses", CELossBase)`
- **Resolution**: `get_module("losses", loss_type)` from `collective_encoder.common.registry` (replacing the legacy `resolver.py`).
- **Adding a new Loss**: Subclass `CELossBase` and register it in `_BUILTINS` inside `losses/__init__.py` or via:
  ```python
  from collective_encoder.common.registry import register
  register("losses", "MY_LOSS", "my_package.losses", "MyLoss")
  ```

## Available Losses

| Registry Key | Class | Description |
| :--- | :--- | :--- |
| `CELossMSE` | `CELossMSE` | Standard Mean Squared Error reconstruction loss (uses `meta["target_norm"]` when training time-lagged models). |
| `CELossMSEDict` | `CELossMSEDict` | Dictionary-based MSE loss for multi-head outputs (e.g., bond lengths, angles, dihedrals in `BGE`). |
| `CELossNLL` | `CELossNLL` | Gaussian Negative Log-Likelihood reconstruction loss (uses `meta["target_norm"]` when training time-lagged models and sums over all non-batch feature dimensions). |
| `CELossLatent` | `CELossLatent` | Supervises the latent space directly against target labels. |
| `CELossSteric` | `CELossSteric` | Physics-informed loss penalizing non-bonded steric clashes on `output` via a smooth $C^1$ quadratic hinge $\max(0, 0.5 R_{\text{cov}} - d)^2$ (optional `bond_indices` excludes bonded pairs; pair indices are cached as buffers). |
| `CELossBondDeviation` | `CELossBondDeviation` | Physics-informed loss penalizing covalent bond length deviations on `output` (bond pair indices are cached as buffers). |
| `CELossKLDUniformGaussian` | `CELossKLDUniformGaussian` | Standard VAE Kullback-Leibler divergence against an isotropic Gaussian prior with optional KLD capacity schedulers (`fixed`, `linear`, `auto` with checkpoint state persistence and NaN-safe updates), configurable `capacity_mode` (`hinge`, `burgess`, `free_bits`), and per-dimension KLD logging (`log_per_dim_kld`). |
| `CELossKLDGaussianMixture` | `CELossKLDGaussianMixture` | Monte-Carlo KLD against a multi-component Gaussian Mixture prior (`n_components >= 1`), reading `meta.get("z_sample", latent)` with clamped `logvar` and fp32-safe precision handling. |
| `CELossDeepTICA` | `CELossDeepTICA` | Differentiable Deep-TICA / VAMP-2 kinetic spectral loss on time-lagged encoder pairs (`meta["h_t"]`, `meta["h_lag"]`). Supports `tica_mode` (`"tica"` or `"vamp2"`), `reversible`, `epsilon`, `center`, `n_components`, `score_power`, `allow_small_batch` (`False` by default; `True` inside `DeepTICA`), and automatic `fp32` linalg upcasting under `bf16`/`fp16`. |

### `CELossDeepTICA`: Reversible `"tica"` vs. Non-Reversible `"vamp2"`

`CELossDeepTICA` operates on time-lagged encoder feature pairs $(H_0, H_\tau)$ (`meta["h_t"]`, `meta["h_lag"]`) and logs `vamp2_score`, `eigval_sum`, and `eigval_0..eigval_{m-1}`:

| Option | `tica_mode: "tica"` (Default) | `tica_mode: "vamp2"` |
| :--- | :--- | :--- |
| **Physical Assumption** | **Time-reversible equilibrium dynamics** (detailed balance; standard for unbiased equilibrium MD trajectories). | **General (possibly non-reversible) Markov dynamics** (e.g., driven/non-equilibrium simulations, short transient trajectories, or asymmetric transition statistics). |
| **Covariance Matrices** | Symmetrized (`reversible: True`): shared mean $\mu = \frac{1}{2}(\bar{H}_0 + \bar{H}_\tau)$, $C_0 = \frac{1}{2N}(\tilde{H}_0^\top \tilde{H}_0 + \tilde{H}_\tau^\top \tilde{H}_\tau) + \epsilon I$, $C_\tau = \frac{1}{2N}(\tilde{H}_0^\top \tilde{H}_\tau + \tilde{H}_\tau^\top \tilde{H}_0)$. | Separate (`reversible: False` by default): separate means $(\bar{H}_0, \bar{H}_\tau)$, $C_{00} = \frac{1}{N}\tilde{H}_0^\top \tilde{H}_0 + \epsilon I$, $C_{\tau\tau} = \frac{1}{N}\tilde{H}_\tau^\top \tilde{H}_\tau + \epsilon I$, $C_{0\tau} = \frac{1}{N}\tilde{H}_0^\top \tilde{H}_\tau$. |
| **Whitened Matrix & Spectrum** | Symmetric $M = L_0^{-1} C_\tau L_0^{-\top}$ with **real eigenvalues** $\lambda_1 \ge \dots \ge \lambda_m$ corresponding directly to autocorrelation functions and implied timescales $t_k = -\tau / \ln|\lambda_k|$. | General $M = L_0^{-1} C_{0\tau} L_\tau^{-\top}$ with **non-negative singular values** $\sigma_1 \ge \dots \ge \sigma_m$ (generalized Koopman modes). |
| **Objective** | Minimizes $-\sum_{k=1}^{m} |\lambda_k|^p$ (Bonati et al., *PNAS* 2021; default $p=2$ uses exact Cholesky Frobenius norm $-\|M\|_F^2$ when $m = K$, avoiding eigensolver gradients). | Minimizes $-\sum_{k=1}^{m} \sigma_k^p$ (Wu & Noe, *J. Nonlinear Sci.* 2020; default $p=2$ gives exact VAMP-2 score $-\|M\|_F^2$ when $m = K$). |
| **When to Use** | Default choice for equilibrium MD collective variable discovery and enhanced sampling. | Use when trajectories are non-equilibrium, biased/transient, or when testing non-reversible VAMP-2 without enforcing detailed balance. |

> **Note**: `CELossKLDFlow` (`kld_flow.py`) is currently experimental/quarantined and unregistered until its normalizing-flow implementation is completed.
