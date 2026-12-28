import logging

import torch
import torch.nn as nn

from collective_encoder import TENSOR_PRECISION

_log = logging.getLogger(__name__)


class PCAModule(nn.Module):
    """PyTorch module implementing Principal Component Analysis (PCA).

    Supports exact SVD-based fitting, low-rank linear projection from data space
    to latent principal component space, and inverse linear reconstruction.
    All fitted parameters are registered as persistent buffers to ensure seamless
    checkpoint serialization and loading.

    Parameters
    ----------
    input_dim : int
        Number of input features (data dimension ``D``).
    latent_dim : int
        Number of principal components to extract (latent dimension ``K``).
    center : bool, optional
        Whether to subtract empirical feature means before SVD, by default
        ``True``.
    dtype : torch.dtype, optional
        Floating-point precision for internal computations and buffers, by
        default ``TENSOR_PRECISION``.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        center: bool = True,
        dtype: torch.dtype = TENSOR_PRECISION,

    ) -> None:
        """
        Initialize the PCA PyTorch module and register persistent buffers.

        Parameters
        ----------
        input_dim : int
            Number of input features (data dimension ``D``).
        latent_dim : int
            Number of principal components to extract (latent dimension ``K``).
        center : bool, optional
            Whether to subtract empirical feature means before SVD, by default
            ``True``.
        dtype : torch.dtype, optional
            Floating-point precision for internal computations and buffers, by
            default ``TENSOR_PRECISION``.

        Raises
        ------
        ValueError
            If ``latent_dim`` exceeds ``input_dim``.
        """
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.center = bool(center)
        self.dtype = dtype

        if self.latent_dim > self.input_dim:
            raise ValueError(
                f"latent_dim ({self.latent_dim}) cannot exceed input_dim ({self.input_dim})"
            )

        # Persistent buffers saved in PyTorch checkpoints
        self.register_buffer("is_fitted", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("mean", torch.zeros(self.input_dim, dtype=self.dtype))
        self.register_buffer(
            "components", torch.zeros((self.input_dim, self.latent_dim), dtype=self.dtype)
        )
        self.register_buffer(
            "explained_variance", torch.zeros(self.latent_dim, dtype=self.dtype)
        )
        self.register_buffer(
            "explained_variance_ratio", torch.zeros(self.latent_dim, dtype=self.dtype)
        )

    def fit(self, X: torch.Tensor) -> "PCAModule":
        """
        Fit PCA on the dataset tensor ``X`` via exact SVD.

        Parameters
        ----------
        X : torch.Tensor
            Input data tensor of shape ``(N, D)``.

        Returns
        -------
        PCAModule
            Fitted ``PCAModule`` instance (``self``).

        Raises
        ------
        ValueError
            If ``X`` is not 2D, its feature dimension does not match
            ``input_dim``, or the number of samples is smaller than
            ``latent_dim``.
        """
        if X.ndim != 2:
            raise ValueError(f"Expected 2D input tensor (N, D), got shape {X.shape}")
        if X.shape[1] != self.input_dim:
            raise ValueError(
                f"Feature dimension mismatch: expected {self.input_dim}, got {X.shape[1]}"
            )

        N = X.shape[0]
        if N < self.latent_dim:
            raise ValueError(
                f"Number of samples ({N}) must be at least latent_dim ({self.latent_dim})"
            )

        buf_dtype = self.components.dtype
        X_float = X.to(dtype=buf_dtype, device=self.components.device)

        if self.center:
            mean_vec = torch.mean(X_float, dim=0)
            X_c = X_float - mean_vec
        else:
            mean_vec = torch.zeros(self.input_dim, device=X_float.device, dtype=buf_dtype)
            X_c = X_float

        # SVD: X_c = U @ diag(S) @ Vh
        # Right singular vectors (columns of V) correspond to principal directions
        _, S, Vh = torch.linalg.svd(X_c, full_matrices=False)
        V = Vh.mH

        W = V[:, : self.latent_dim]
        var_all = (S**2) / max(1, N - 1)
        exp_var = var_all[: self.latent_dim]
        total_var = torch.sum(var_all)
        exp_var_ratio = exp_var / (total_var + 1e-12)

        self.mean.copy_(mean_vec)
        self.components.copy_(W)
        self.explained_variance.copy_(exp_var)
        self.explained_variance_ratio.copy_(exp_var_ratio)
        self.is_fitted.copy_(torch.tensor(True, dtype=torch.bool))

        _log.info(
            "Fitted PCA: input_dim=%d -> latent_dim=%d | Total Explained Variance Ratio: %.4f",
            self.input_dim,
            self.latent_dim,
            float(torch.sum(exp_var_ratio)),
        )
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project input data ``x`` into the principal component latent space.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(..., input_dim)``.

        Returns
        -------
        torch.Tensor
            Latent projection tensor of shape ``(..., latent_dim)``.

        Raises
        ------
        RuntimeError
            If the module has not been fitted prior to calling ``forward``.
        """
        if not self.is_fitted:
            raise RuntimeError(
                "PCAModule is not fitted yet. Fit the module on training data before calling forward."
            )
        x_float = x.to(dtype=self.components.dtype, device=self.components.device)
        if self.center:
            x_float = x_float - self.mean
        return torch.matmul(x_float, self.components)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct input data from a latent principal component representation.

        Parameters
        ----------
        z : torch.Tensor
            Latent tensor of shape ``(..., latent_dim)``.

        Returns
        -------
        torch.Tensor
            Reconstructed data tensor of shape ``(..., input_dim)``.

        Raises
        ------
        RuntimeError
            If the module has not been fitted prior to calling ``inverse``.
        """
        if not self.is_fitted:
            raise RuntimeError(
                "PCAModule is not fitted yet. Fit the module before calling inverse."
            )
        z_float = z.to(dtype=self.components.dtype, device=self.components.device)
        x_rec = torch.matmul(z_float, self.components.t())
        if self.center:
            x_rec = x_rec + self.mean
        return x_rec
