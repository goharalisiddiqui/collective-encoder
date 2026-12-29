"""Differentiable Deep-TICA and VAMP-2 spectral losses for time-lagged encoders."""

from typing import Any, Dict, Optional, Tuple

import torch

from collective_encoder.common.protocols import DataInput
from collective_encoder.losses.base import CELossBase


class CELossDeepTICA(CELossBase):
    """Differentiable Deep-TICA / VAMP-2 kinetic loss on time-lagged feature pairs.

    Maximizes slow time-autocorrelation of nonlinear encoder features
    :math:`(H_0, H_\\tau)` extracted from time-lagged trajectory pairs
    :math:`(x_t, x_{t+\\tau})`. Supports two closely related spectral modes:

    - ``"tica"`` (default, reversible / symmetrized; Bonati et al., *PNAS* 2021):
      Constructs symmetrized instantaneous covariance :math:`C_0` and
      time-lagged cross-covariance :math:`C_\\tau`, whitens via Cholesky
      factorization :math:`M = L_0^{-1} C_\\tau L_0^{-\\top}`, and minimizes
      :math:`-\\sum_{k=1}^{m} |\\lambda_k|^p` (default :math:`p = 2`,
      ``-||M||_F^2`` when :math:`m = K`).
    - ``"vamp2"`` (non-reversible VAMP-2; Wu & Noe, *J. Nonlinear Sci.* 2020):
      Constructs separate covariances :math:`C_{00}`, :math:`C_{\\tau\\tau}`,
      and cross-covariance :math:`C_{0\\tau}`, whitens to
      :math:`M = L_0^{-1} C_{0\\tau} L_\\tau^{-\\top}`, and minimizes the
      negative squared singular-value sum :math:`-\\sum_{k=1}^{m} \\sigma_k^p`.

    When all basis components are scored with ``score_power == 2.0``, the loss
    uses the exact Cholesky Frobenius norm :math:`-\\|M\\|_F^2`, avoiding
    eigendecomposition gradients and guaranteeing finite derivatives even for
    degenerate or zero eigenvalues.

    Parameters
    ----------
    args : dict of str to Any, optional
        Optional configuration keys:
        - ``tica_mode`` (str, default ``"tica"``): ``"tica"`` or ``"vamp2"``.
        - ``reversible`` (bool or None, default ``None``): Whether to symmetrize
          covariances (defaults to ``True`` for ``"tica"`` and ``False`` for
          ``"vamp2"``).
        - ``epsilon`` (float, default ``1e-6``): Diagonal regularization added
          to instantaneous covariance matrices for Cholesky stability.
        - ``center`` (bool, default ``True``): Whether to mean-center features
          prior to covariance estimation.
        - ``n_components`` (int or None, default ``None``): Number of leading
          eigenvalues / singular values included in the objective (``None`` uses
          all feature dimensions).
        - ``score_power`` (float, default ``2.0``): Exponent ``p`` applied to
          eigenvalues / singular values (``2.0`` gives VAMP-2 / Bonati
          Deep-TICA; ``1.0`` gives linear eigenvalue sum).
        - ``allow_small_batch`` (bool, default ``False``): When ``True``,
          returns a differentiable zero loss instead of raising ``ValueError``
          if a trailing batch has fewer than 2 samples.
    **kwargs
        Additional runtime metadata forwarded to :class:`CELossBase`.
    """

    _IDENTIFIER = "CELossDeepTICA"
    _OPTIONAL_ARGS = CELossBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "tica_mode": "tica",
        "reversible": None,
        "epsilon": 1e-6,
        "center": True,
        "n_components": None,
        "score_power": 2.0,
        "allow_small_batch": False,
    })

    def __init__(self, args: Dict[str, Any] = None, **kwargs) -> None:
        super().__init__(args=args, **kwargs)

        self.tica_mode = str(self.tica_mode).strip().lower()
        if self.tica_mode not in ("tica", "vamp2"):
            self.raise_error(
                f"Invalid tica_mode '{self.tica_mode}'. Expected 'tica' or 'vamp2'."
            )

        if self.reversible is None:
            self.reversible = self.tica_mode == "tica"
        else:
            self.reversible = bool(self.reversible)

        if self.tica_mode == "tica" and not self.reversible:
            self.raise_error(
                "tica_mode='tica' requires reversible=True for symmetric "
                "real-eigenvalue TICA. Use tica_mode='vamp2' for non-reversible dynamics."
            )

        self.epsilon = float(self.epsilon)
        if self.epsilon <= 0.0:
            self.raise_error(f"epsilon must be > 0, got {self.epsilon}.")

        self.center = bool(self.center)
        self.allow_small_batch = bool(self.allow_small_batch)
        self.score_power = float(self.score_power)
        if self.score_power <= 0.0:
            self.raise_error(f"score_power must be > 0, got {self.score_power}.")

        if self.n_components is not None:
            self.n_components = int(self.n_components)
            if self.n_components < 1:
                self.raise_error(
                    f"n_components must be >= 1 or None, got {self.n_components}."
                )

    def _cholesky_with_jitter(self, cov: torch.Tensor) -> torch.Tensor:
        """Compute lower-triangular Cholesky factor with progressive jitter fallback.

        Parameters
        ----------
        cov : torch.Tensor
            Symmetric positive-definite covariance matrix of shape ``(K, K)``.

        Returns
        -------
        torch.Tensor
            Lower-triangular Cholesky factor ``L`` satisfying ``L @ L.T == cov``.
        """
        eye = torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
        try:
            return torch.linalg.cholesky(cov)
        except RuntimeError:
            diag_scale = torch.clamp(torch.mean(torch.diagonal(cov)), min=1.0)
            for factor in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
                jitter = max(self.epsilon, factor) * diag_scale
                try:
                    return torch.linalg.cholesky(cov + jitter * eye)
                except RuntimeError:
                    continue
            return torch.linalg.cholesky(cov + diag_scale * eye)

    def _compute_whitened_matrix(
        self, h_t: torch.Tensor, h_lag: torch.Tensor
    ) -> torch.Tensor:
        """Estimate batch covariances and return the Cholesky-whitened Koopman matrix.

        Parameters
        ----------
        h_t : torch.Tensor
            Encoder representations at time ``t``, shape ``(N, K)``.
        h_lag : torch.Tensor
            Encoder representations at time ``t + lag``, shape ``(N, K)``.

        Returns
        -------
        torch.Tensor
            Whitened matrix ``M`` of shape ``(K, K)``. Symmetric when
            ``self.reversible`` is ``True``.

        Raises
        ------
        ValueError
            If inputs are not matching 2D tensors with at least two samples.
        """
        if h_t.ndim != 2 or h_lag.ndim != 2:
            self.raise_error(
                f"CELossDeepTICA expects 2D tensors (N, K) for meta['h_t'] and "
                f"meta['h_lag'], got {tuple(h_t.shape)} and {tuple(h_lag.shape)}."
            )
        if h_t.shape != h_lag.shape:
            self.raise_error(
                f"Shape mismatch between meta['h_t'] {tuple(h_t.shape)} and "
                f"meta['h_lag'] {tuple(h_lag.shape)}."
            )
        n_samples, k_dim = h_t.shape
        if n_samples < 2:
            self.raise_error(
                f"CELossDeepTICA requires batch size >= 2 to estimate covariances, "
                f"got {n_samples}."
            )

        # Upcast low-precision (bf16/fp16) inputs to float32 for linalg ops
        # (cholesky, solve_triangular, eigvalsh, svdvals) which lack 16-bit kernels.
        if h_t.dtype in (torch.bfloat16, torch.float16):
            h_t = h_t.to(dtype=torch.float32)
            h_lag = h_lag.to(dtype=torch.float32)
        elif h_lag.dtype != h_t.dtype:
            h_lag = h_lag.to(dtype=h_t.dtype)

        eye = torch.eye(k_dim, dtype=h_t.dtype, device=h_t.device)

        if self.reversible:
            if self.center:
                mean = 0.5 * (h_t.mean(dim=0, keepdim=True) + h_lag.mean(dim=0, keepdim=True))
                h0 = h_t - mean
                h1 = h_lag - mean
            else:
                h0 = h_t
                h1 = h_lag

            c0 = 0.5 * (h0.T @ h0 + h1.T @ h1) / float(n_samples)
            c0 = 0.5 * (c0 + c0.T) + self.epsilon * eye
            ctau = 0.5 * (h0.T @ h1 + h1.T @ h0) / float(n_samples)

            chol0 = self._cholesky_with_jitter(c0)
            # M = L0^{-1} C_tau L0^{-T}
            tmp = torch.linalg.solve_triangular(chol0, ctau, upper=False)
            whitened = torch.linalg.solve_triangular(chol0, tmp.T, upper=False).T
            return 0.5 * (whitened + whitened.T)

        if self.center:
            h0 = h_t - h_t.mean(dim=0, keepdim=True)
            h1 = h_lag - h_lag.mean(dim=0, keepdim=True)
        else:
            h0 = h_t
            h1 = h_lag

        c00 = (h0.T @ h0) / float(n_samples)
        c00 = 0.5 * (c00 + c00.T) + self.epsilon * eye
        ctt = (h1.T @ h1) / float(n_samples)
        ctt = 0.5 * (ctt + ctt.T) + self.epsilon * eye
        c0t = (h0.T @ h1) / float(n_samples)

        chol0 = self._cholesky_with_jitter(c00)
        cholt = self._cholesky_with_jitter(ctt)
        # M = L0^{-1} C_{0,tau} L_tau^{-T}
        tmp = torch.linalg.solve_triangular(chol0, c0t, upper=False)
        return torch.linalg.solve_triangular(cholt, tmp.T, upper=False).T

    def _score_and_spectrum(
        self, whitened: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute the differentiable spectral score and detached leading spectrum.

        Parameters
        ----------
        whitened : torch.Tensor
            Cholesky-whitened Koopman matrix ``M`` of shape ``(K, K)``.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            ``(score, spectrum)`` where ``score`` is the differentiable scalar
            kinetic score to maximize and ``spectrum`` is a detached 1D tensor
            of the top ``n_comp`` eigenvalues (reversible) or singular values
            (non-reversible) sorted in descending order.
        """
        k_total = whitened.shape[0]
        n_comp = k_total if self.n_components is None else min(self.n_components, k_total)

        if n_comp == k_total and self.score_power == 2.0:
            # Exact sum of squared eigenvalues (symmetric M) or singular values (general M)
            # without differentiating through an eigensolver.
            score = torch.sum(whitened * whitened)
            with torch.no_grad():
                if self.reversible:
                    eigvals = torch.linalg.eigvalsh(whitened).flip(0)
                    spectrum = eigvals[:n_comp].detach()
                else:
                    spectrum = torch.linalg.svdvals(whitened)[:n_comp].detach()
            return score, spectrum

        if self.reversible:
            eigvals = torch.linalg.eigvalsh(whitened).flip(0)
            top = eigvals[:n_comp]
            if self.score_power == 2.0:
                score = torch.sum(top * top)
            elif self.score_power == 1.0:
                score = torch.sum(top)
            else:
                score = torch.sum(torch.abs(top).clamp(min=1e-12).pow(self.score_power))
            return score, top.detach()

        svals = torch.linalg.svdvals(whitened)
        top = svals[:n_comp]
        if self.score_power == 2.0:
            score = torch.sum(top * top)
        elif self.score_power == 1.0:
            score = torch.sum(top)
        else:
            score = torch.sum(top.clamp(min=1e-12).pow(self.score_power))
        return score, top.detach()

    def forward(
        self,
        inp: DataInput,
        latent: Optional[torch.Tensor],
        output: DataInput,
        labels: DataInput,
        meta: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        if "h_t" not in meta or "h_lag" not in meta:
            self.raise_error(
                "CELossDeepTICA requires 'h_t' and 'h_lag' tensors in meta."
            )

        h_t = meta["h_t"]
        h_lag = meta["h_lag"]
        if (
            self.allow_small_batch
            and isinstance(h_t, torch.Tensor)
            and isinstance(h_lag, torch.Tensor)
            and h_t.ndim == 2
            and h_lag.ndim == 2
            and h_t.shape == h_lag.shape
            and h_t.shape[0] < 2
        ):
            out_dtype = (
                torch.float32
                if h_t.dtype in (torch.bfloat16, torch.float16)
                else h_t.dtype
            )
            loss = (h_t.to(dtype=out_dtype).sum() + h_lag.to(dtype=out_dtype).sum()) * 0.0
            k_dim = int(h_t.shape[1])
            n_comp = k_dim if self.n_components is None else min(self.n_components, k_dim)
            zero_val = torch.zeros((), dtype=out_dtype, device=h_t.device)
            loss_meta: Dict[str, Any] = {
                "vamp2_score": zero_val,
                "eigval_sum": zero_val,
            }
            for idx in range(n_comp):
                loss_meta[f"eigval_{idx}"] = zero_val
            return loss, loss_meta

        whitened = self._compute_whitened_matrix(h_t, h_lag)
        score, spectrum = self._score_and_spectrum(whitened)
        loss = -score

        loss_meta: Dict[str, Any] = {
            "vamp2_score": torch.sum(spectrum * spectrum),
            "eigval_sum": torch.sum(spectrum),
        }
        for idx in range(int(spectrum.numel())):
            loss_meta[f"eigval_{idx}"] = spectrum[idx]

        return loss, loss_meta
