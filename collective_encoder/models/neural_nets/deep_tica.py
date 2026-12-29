"""Deep-TICA and Variational IB-Deep-TICA neural collective variable models."""

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch

from collective_encoder import TENSOR_PRECISION
from collective_encoder.losses.deep_tica import CELossDeepTICA
from collective_encoder.losses.kld_resolver import create_kld_loss
from collective_encoder.models.neural_nets.base import CENetBase
from collective_encoder.models.neural_nets.modules.simple_nn import SimpleNN
from collective_encoder.models.neural_nets.modules.variational_nn import VariationalNN

try:
    from metatomic.torch import ModelOutput as _MetatomicModelOutput
except ImportError:
    _MetatomicModelOutput = None


class DeepTICA(CENetBase):
    """Deep Time-lagged Independent Component Analysis (Deep-TICA) model.

    Learns nonlinear collective variables by training a feedforward encoder
    :math:`h_\\theta(x) \\in \\mathbb{R}^K` on time-lagged trajectory pairs
    :math:`(x_t, x_{t+\\tau})` to maximize the Deep-TICA / VAMP-2 spectral
    score (:class:`~collective_encoder.losses.deep_tica.CELossDeepTICA`),
    followed by an exact persistent linear TICA projection head
    :math:`z(x) = (h_\\theta(x) - \\mu_{\\text{TICA}}) W_{\\text{TICA}} \\in
    \\mathbb{R}^d` (Bonati, Piccini & Parrinello, *PNAS* 2021).

    The linear TICA head is refreshed on the full training split at the start
    of each validation epoch so every saved checkpoint (including ``best.ckpt``)
    and Metatomic export contains the exact matched projection buffers.

    Parameters
    ----------
    args : dict of str to Any, optional
        Model configuration dictionary. Required keys:
        - ``encoder_network`` (list of int): Hidden layer widths and output
          basis dimension ``[..., K]`` (``network`` is accepted as an alias).
        - ``datapoint_shape`` (tuple of int): Shape of one input feature vector.
        - ``dataset_type`` (str): Compatible dataset identifier.
        Optional keys (in addition to :class:`CENetBase`):
        - ``latent_dim`` (int or None, default ``None``): Number of output
          collective variables ``d <= K`` (defaults to ``K``).
        - ``batch_norm`` (bool, default ``False``): Enable hidden BatchNorm1d.
        - ``activation`` (str, default ``"tanh"``): Activation function name.
        - ``activation_args`` (dict or None, default ``None``): Extra kwargs
          for the activation layer.
        - ``tica_mode`` (str, default ``"tica"``): ``"tica"`` (reversible) or
          ``"vamp2"`` (non-reversible).
        - ``tica_reversible`` (bool or None, default ``None``): Covariance
          symmetrization flag forwarded to :class:`CELossDeepTICA`.
        - ``tica_epsilon`` (float, default ``1e-6``): Diagonal regularization
          for covariance whitening.
        - ``tica_center`` (bool, default ``True``): Mean-center features before
          covariance estimation.
        - ``tica_score_power`` (float, default ``2.0``): Eigenvalue/singular-value
          exponent ``p`` in the spectral loss.
        - ``project_tica`` (bool, default ``True``): Whether to apply the
          persistent linear TICA projection head in :meth:`forward` and
          :meth:`get_latent`.
    **kwargs
        Additional runtime metadata forwarded to :class:`CENetBase`.
    """

    _IDENTIFIER = "DeepTICA"
    _REQUIRED_ARGS = ["encoder_network", "datapoint_shape", "dataset_type"]
    _COMPATIBLE_DATASETS = [
        "DEFAULT",
        "POSITIONS",
        "DISTANCES",
        "SOAP",
        "SOAP_PS",
        "COLVAR",
    ]
    _OPTIONAL_ARGS = CENetBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "latent_dim": None,
        "batch_norm": False,
        "activation": "tanh",
        "activation_args": None,
        "tica_mode": "tica",
        "tica_reversible": None,
        "tica_epsilon": 1e-6,
        "tica_center": True,
        "tica_score_power": 2.0,
        "project_tica": True,
    })

    @staticmethod
    def extract_args_from_datamodule(datamodule, args) -> dict:
        args["datapoint_shape"] = datamodule.get_datapoint_shape()
        args["dataset_type"] = datamodule.dataset_type
        return args

    def __init__(self, args: Dict[str, Any] = None, **kwargs) -> None:
        args = dict(args) if args is not None else {}
        if "network" in args and "encoder_network" not in args:
            args["encoder_network"] = args.pop("network")

        self.save_hyperparameters()
        super().__init__(args=args, **kwargs)

        if self.dataset_type not in self._COMPATIBLE_DATASETS:
            self.raise_error(
                f"Dataset type '{self.dataset_type}' is not compatible with "
                f"{type(self).__name__}. Compatible types: {self._COMPATIBLE_DATASETS}"
            )

        if not isinstance(self.encoder_network, (list, tuple)) or len(self.encoder_network) < 1:
            self.raise_error(
                "encoder_network must be a non-empty sequence of positive integers."
            )

        self.input_dim = int(np.prod(self.datapoint_shape))
        self.encoder_layers = [self.input_dim] + [
            int(width) for width in self.encoder_network
        ]
        self.n_basis = int(self.encoder_layers[-1])

        if self.latent_dim is None:
            self.latent_dim = self.n_basis
        else:
            self.latent_dim = int(self.latent_dim)
            if self.latent_dim < 1 or self.latent_dim > self.n_basis:
                self.raise_error(
                    f"latent_dim must satisfy 1 <= latent_dim <= encoder_network[-1] "
                    f"({self.n_basis}), got {self.latent_dim}."
                )

        self.project_tica = bool(self.project_tica)
        self.tica_epsilon = float(self.tica_epsilon)
        self.tica_center = bool(self.tica_center)

        self.init_network()

        # Persistent buffers for the exact linear TICA projection head.
        # Initialized to an identity/truncation projection so unfitted models
        # remain well-defined for forward(), get_latent(), and checkpoint checks.
        self.register_buffer(
            "tica_mean", torch.zeros(self.n_basis, dtype=TENSOR_PRECISION)
        )
        self.register_buffer(
            "tica_components",
            torch.eye(self.n_basis, self.latent_dim, dtype=TENSOR_PRECISION),
        )
        self.register_buffer(
            "tica_eigenvalues", torch.zeros(self.latent_dim, dtype=TENSOR_PRECISION)
        )
        self.register_buffer(
            "tica_timescales", torch.zeros(self.latent_dim, dtype=TENSOR_PRECISION)
        )
        self.register_buffer("tica_fitted", torch.tensor(False, dtype=torch.bool))
        self._tica_head_global_step: int = -1

        self.losses = torch.nn.ModuleDict({
            "tica_loss": CELossDeepTICA(
                {
                    "tica_mode": self.tica_mode,
                    "reversible": self.tica_reversible,
                    "epsilon": self.tica_epsilon,
                    "center": self.tica_center,
                    "n_components": self.latent_dim,
                    "score_power": self.tica_score_power,
                    "allow_small_batch": True,
                },
                **kwargs,
            )
        })
        # Encoder-only model (output=None): remove reconstruction MAE metric
        # while preserving any user-configured extra_test_metrics (e.g. KLD).
        self.metrics = {}
        self.test_metrics.pop("mae", None)

    # ------------------------------------------------------------------
    # Network & Normalization
    # ------------------------------------------------------------------

    def init_network(self) -> None:
        """Instantiate the nonlinear encoder neural network."""
        self.encoder_net = SimpleNN(
            layers=self.encoder_layers,
            batch_norm=self.batch_norm,
            activation=self.activation,
            activation_args=self.activation_args,
        )

    def get_norm_len(self) -> int:
        return int(np.prod(self.datapoint_shape))

    @staticmethod
    def _flatten_input(x: torch.Tensor) -> torch.Tensor:
        """Flatten multi-dimensional inputs such as ``(B, N_atoms, 3)`` to ``(B, -1)``.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor with batch dimension first.

        Returns
        -------
        torch.Tensor
            2D feature tensor of shape ``(B, input_dim)``.
        """
        if x.ndim > 2:
            return x.reshape(x.shape[0], -1)
        return x

    def _validate_norm_sizes(self, Mean: torch.Tensor, Range: torch.Tensor) -> None:
        expected_numel = int(np.prod(self.datapoint_shape))
        if Mean.numel() != expected_numel:
            self.raise_error(
                f"Mean and Range buffers must have the same number of elements "
                f"as the input features. Got Mean shape: {Mean.shape}, "
                f"Range shape: {Range.shape}, datapoint_shape: {self.datapoint_shape}"
            )

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean_expanded = (
            self.Mean.to(device=x.device, dtype=x.dtype)
            .reshape(1, *(x.shape[1:]))
            .expand(x.shape)
        )
        range_expanded = (
            self.Range.to(device=x.device, dtype=x.dtype)
            .reshape(1, *(x.shape[1:]))
            .expand(x.shape)
        )
        return (x - mean_expanded) / range_expanded

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        mean_expanded = (
            self.Mean.to(device=x.device, dtype=x.dtype)
            .reshape(1, *(x.shape[1:]))
            .expand(x.shape)
        )
        range_expanded = (
            self.Range.to(device=x.device, dtype=x.dtype)
            .reshape(1, *(x.shape[1:]))
            .expand(x.shape)
        )
        return x * range_expanded + mean_expanded

    # ------------------------------------------------------------------
    # Encoding & TICA Projection
    # ------------------------------------------------------------------

    def _encode_basis(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Map normalized input features to the nonlinear basis tensor ``h``.

        Parameters
        ----------
        x_norm : torch.Tensor
            Normalized input tensor of shape ``(B, D)`` or ``(B, ...)``.

        Returns
        -------
        torch.Tensor
            Deterministic nonlinear basis features of shape ``(B, n_basis)``.
        """
        return self.encoder_net(self._flatten_input(x_norm))

    def project_basis(self, h: torch.Tensor) -> torch.Tensor:
        """Project nonlinear basis features onto the collective variable space.

        When ``self.project_tica`` is ``True``, applies the persistent affine
        TICA transformation ``(h - tica_mean) @ tica_components``; otherwise
        returns ``h[:, :self.latent_dim]``.

        Parameters
        ----------
        h : torch.Tensor
            Basis feature tensor of shape ``(B, n_basis)``.

        Returns
        -------
        torch.Tensor
            Projected latent tensor of shape ``(B, latent_dim)``.
        """
        if not self.project_tica:
            return h[:, : self.latent_dim]
        mean = self.tica_mean.to(dtype=h.dtype, device=h.device)
        comp = self.tica_components.to(dtype=h.dtype, device=h.device)
        return torch.matmul(h - mean, comp)

    def encoder(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        h = self._encode_basis(x)
        z = self.project_basis(h)
        return z, {
            "h_raw": h,
            "eigenvalues": self.tica_eigenvalues,
            "timescales": self.tica_timescales,
        }

    def decoder(self, z: torch.Tensor) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
        return None, {}

    def forward(
        self, data: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, Dict[str, Any]]:
        meta: Dict[str, Any] = {}
        x_norm = self.normalize(data)
        latent, meta_enc = self.encoder(x_norm)
        if self.normIn:
            meta["inp_norm"] = x_norm
        meta.update(meta_enc)
        return None, latent, meta

    def _encode_pair(
        self, data: torch.Tensor, target: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Encode a time-lagged pair ``(x_t, x_{t+lag})`` for kinetic loss evaluation.

        Parameters
        ----------
        data : torch.Tensor
            Input batch ``x_t`` of shape ``(B, D)``.
        target : torch.Tensor
            Time-lagged partner batch ``x_{t+lag}`` of shape ``(B, D)``.

        Returns
        -------
        tuple of (torch.Tensor, dict)
            ``(latent_t, meta)`` where ``meta`` contains ``"h_t"`` and
            ``"h_lag"`` for :class:`CELossDeepTICA`.
        """
        x_t_norm = self.normalize(data)
        x_lag_norm = self.normalize(target)
        h_t = self._encode_basis(x_t_norm)
        h_lag = self._encode_basis(x_lag_norm)
        z_t = self.project_basis(h_t)
        meta: Dict[str, Any] = {
            "h_t": h_t,
            "h_lag": h_lag,
            "h_raw": h_t,
            "eigenvalues": self.tica_eigenvalues,
            "timescales": self.tica_timescales,
        }
        if self.normIn:
            meta["inp_norm"] = x_t_norm
            meta["target_norm"] = x_lag_norm
        return z_t, meta

    # ------------------------------------------------------------------
    # Training / Validation / Test Step & TICA Head Fitting
    # ------------------------------------------------------------------

    def _step(self, batch, stage: str) -> torch.Tensor:
        data, labels, target = self._unpack_batch(batch)
        is_lagged = target is not data
        target_dtype = self._get_model_dtype()
        if isinstance(target_dtype, torch.dtype) and target_dtype.is_floating_point:
            data = self._cast_floating_tensors(data, target_dtype)
            labels = self._cast_floating_tensors(labels, target_dtype)
            target = (
                self._cast_floating_tensors(target, target_dtype)
                if is_lagged
                else data
            )

        trainer = getattr(self, "_trainer", None)
        dm = getattr(trainer, "datamodule", None) if trainer is not None else None
        if dm is not None:
            if stage == "val":
                batch_size = getattr(dm, "val_batch_size", None) or getattr(
                    dm, "batch_size", None
                )
            elif stage == "test":
                batch_size = getattr(dm, "test_batch_size", None) or getattr(
                    dm, "batch_size", None
                )
            else:
                batch_size = getattr(dm, "batch_size", None)
        else:
            batch_size = None

        if stage == "test":
            output, latent, meta = self(data)
            if is_lagged:
                meta["target"] = target
                meta["target_norm"] = self.normalize(target) if self.normIn else target
            labels = self._align_targets(output, labels, meta, stage=stage)
            with torch.no_grad():
                if self.test_metrics:
                    active_metrics = (
                        self.test_metrics
                        if output is not None
                        else {
                            k: fn
                            for k, fn in self.test_metrics.items()
                            if not getattr(fn, "_REQUIRES_OUTPUT", False)
                        }
                    )
                    if active_metrics:
                        self._multiple_calculate(
                            data,
                            latent,
                            output,
                            labels,
                            meta,
                            active_metrics,
                            stage,
                            batch_size,
                        )
            if len(self.test_plotters) > 0:
                self._plot_test_batch(data, latent, output, labels, meta)
            return torch.tensor(0.0, device=self.device, dtype=target_dtype)

        if not is_lagged:
            self.raise_error(
                f"{type(self).__name__} requires time-lagged batches "
                "(datamodule_args.lag > 0) during training and validation."
            )

        latent, meta = self._encode_pair(data, target)
        output = None
        labels = self._align_targets(output, labels, meta, stage=stage)

        with torch.no_grad():
            if self.metrics:
                self._multiple_calculate(
                    data, latent, output, labels, meta, self.metrics, stage, batch_size
                )

        losses = self._multiple_calculate(
            data, latent, output, labels, meta, self.losses, stage, batch_size
        )
        losses = self.extra_training_step(data, latent, output, labels, meta, losses)
        loss = self.aggregate_losses(losses)
        if "loss" not in self.losses and trainer is not None:
            self.log(
                f"{stage}_loss",
                loss.detach(),
                prog_bar=(stage == "train"),
                on_step=(stage == "train"),
                on_epoch=True,
                batch_size=batch_size,
            )
        return loss

    def fit_tica_head(self, datamodule) -> "DeepTICA":
        """Fit the persistent linear TICA projection head on the training split.

        Performs a single ``torch.no_grad()`` pass over
        ``datamodule.train_dataloader()`` in evaluation mode, solves the exact
        symmetrized generalized eigenvalue problem on the nonlinear basis pairs
        ``(h_t, h_{t+lag})``, canonicalizes eigenvector signs, and updates
        ``tica_mean``, ``tica_components``, ``tica_eigenvalues``,
        ``tica_timescales``, and ``tica_fitted``.

        Parameters
        ----------
        datamodule : BaseDataModule
            Prepared datamodule with ``lag > 0`` providing time-lagged training
            batches.

        Returns
        -------
        DeepTICA
            This model instance (``self``) with updated persistent TICA buffers.
        """
        if self.normIn and not self.normSet:
            self.set_norm(datamodule)

        was_training = self.training
        self.eval()
        device = self.tica_mean.device
        buf_dtype = self.tica_mean.dtype
        model_dtype = self._get_model_dtype()

        if (
            hasattr(datamodule, "get_dataloader")
            and getattr(datamodule, "train_data", None) is not None
            and hasattr(datamodule, "batch_size")
        ):
            train_ds = (
                datamodule._wrap_time_lagged(datamodule.train_data, apply_symmetric=True)
                if hasattr(datamodule, "_wrap_time_lagged")
                else datamodule.train_data
            )
            loader = datamodule.get_dataloader(
                train_ds,
                datamodule.batch_size,
                shuffle=False,
                persistent_workers=False,
                drop_last=False,
            )
        else:
            loader = datamodule.train_dataloader()

        h0_chunks = []
        h1_chunks = []
        try:
            with torch.no_grad():
                for batch in loader:
                    data, _, target = self._unpack_batch(batch)
                    if target is data:
                        self.log_warn(
                            "fit_tica_head() received non-lagged batches; skipping TICA head update.",
                            once=True,
                        )
                        return self
                    data = data.to(device=device, dtype=model_dtype)
                    target = target.to(device=device, dtype=model_dtype)
                    h0_chunks.append(self._encode_basis(self.normalize(data)).double().cpu())
                    h1_chunks.append(self._encode_basis(self.normalize(target)).double().cpu())
        finally:
            self.train(was_training)

        if not h0_chunks:
            return self

        h0 = torch.cat(h0_chunks, dim=0)
        h1 = torch.cat(h1_chunks, dim=0)
        n_pairs = int(h0.shape[0])
        if n_pairs < 2:
            return self

        if self.tica_center:
            mean = 0.5 * (h0.mean(dim=0) + h1.mean(dim=0))
            h0_c = h0 - mean
            h1_c = h1 - mean
        else:
            mean = torch.zeros(self.n_basis, dtype=torch.float64)
            h0_c = h0
            h1_c = h1

        c0 = 0.5 * (h0_c.T @ h0_c + h1_c.T @ h1_c) / float(n_pairs)
        c0 = 0.5 * (c0 + c0.T)
        ctau = 0.5 * (h0_c.T @ h1_c + h1_c.T @ h0_c) / float(n_pairs)
        ctau = 0.5 * (ctau + ctau.T)

        u_mat, s_vals, _ = torch.linalg.svd(c0)
        s_clamped = torch.clamp(s_vals, min=self.tica_epsilon)
        whiten = u_mat @ torch.diag(1.0 / torch.sqrt(s_clamped))

        c_whitened = whiten.T @ ctau @ whiten
        c_whitened = 0.5 * (c_whitened + c_whitened.T)
        eigvals, eigvecs = torch.linalg.eigh(c_whitened)

        order = torch.argsort(eigvals, descending=True)
        top_eigvals = eigvals[order[: self.latent_dim]]
        w_mat = whiten @ eigvecs[:, order[: self.latent_dim]]

        # Canonicalize signs to avoid arbitrary sign flips across epochs/runs
        prev_fitted = bool(self.tica_fitted.item())
        prev_w = self.tica_components.detach().double().cpu()
        for col in range(self.latent_dim):
            vec = w_mat[:, col]
            if prev_fitted and float(torch.dot(vec, prev_w[:, col])) < 0.0:
                w_mat[:, col] = -vec
            elif not prev_fitted:
                max_idx = int(torch.argmax(torch.abs(vec)).item())
                if float(vec[max_idx]) < 0.0:
                    w_mat[:, col] = -vec

        lag_frames = max(1, int(getattr(datamodule, "lag", 1) or 1))
        clamped_abs = torch.clamp(torch.abs(top_eigvals), min=1e-8, max=1.0 - 1e-8)
        timescales = -float(lag_frames) / torch.log(clamped_abs)

        self.tica_mean.copy_(mean.to(device=device, dtype=buf_dtype))
        self.tica_components.copy_(w_mat.to(device=device, dtype=buf_dtype))
        self.tica_eigenvalues.copy_(top_eigvals.to(device=device, dtype=buf_dtype))
        self.tica_timescales.copy_(timescales.to(device=device, dtype=buf_dtype))
        self.tica_fitted.copy_(torch.tensor(True, dtype=torch.bool, device=device))
        return self

    def on_validation_epoch_start(self) -> None:
        """Refresh the persistent linear TICA head before validation and checkpointing."""
        trainer = getattr(self, "_trainer", None)
        if getattr(trainer, "sanity_checking", False):
            return
        dm = getattr(trainer, "datamodule", None) if trainer is not None else None
        if dm is not None and int(getattr(dm, "lag", 0) or 0) > 0:
            self.fit_tica_head(dm)
            self._tica_head_global_step = int(getattr(self, "global_step", -1))

    def on_train_end(self) -> None:
        """Ensure the linear TICA head is fitted and up to date at the end of training.

        Handles runs where validation was skipped (``limit_val_batches=0``) or
        ran less frequently than every epoch (``check_val_every_n_epoch > 1``).
        """
        trainer = getattr(self, "_trainer", None)
        dm = getattr(trainer, "datamodule", None) if trainer is not None else None
        if dm is None or int(getattr(dm, "lag", 0) or 0) <= 0:
            return
        cur_step = int(getattr(self, "global_step", -1))
        if not bool(self.tica_fitted.item()) or self._tica_head_global_step != cur_step:
            self.fit_tica_head(dm)
            self._tica_head_global_step = cur_step

    def print_hparams(self) -> None:
        super().print_hparams()
        self.ce_log_dict(f"{type(self).__name__} hparams:", self.args)

    # ------------------------------------------------------------------
    # Inference & Metatomic Export
    # ------------------------------------------------------------------

    def get_latent(self, data: torch.Tensor) -> np.ndarray:
        data_norm = self.normalize(data)
        latent, _ = self.encoder(data_norm)
        return latent.detach().cpu().numpy()

    def get_metad_output(
        self,
        latent: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        meta: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Return the collective variable tensor used for metadynamics biasing.

        Parameters
        ----------
        latent : torch.Tensor or tuple of (torch.Tensor, torch.Tensor)
            Latent output produced by the model.
        meta : dict of str to torch.Tensor
            Auxiliary metadata dictionary from :meth:`forward`.

        Returns
        -------
        torch.Tensor
            Collective variable tensor of shape ``(B, latent_dim)``.
        """
        if isinstance(latent, tuple):
            return latent[0]
        return latent

    def get_latent_names(self) -> str:
        """Return the default latent column prefix (``"tica"``).

        Returns
        -------
        str
            Prefix string ``"tica"``.
        """
        return "tica"

    def get_metatomic_model(self) -> torch.nn.Module:
        """Construct a TorchScript-compatible Metatomic inference wrapper.

        Returns
        -------
        MetatomicModelDeepTICA
            Module encapsulating input normalization, the nonlinear encoder,
            and the persistent linear TICA projection head.
        """
        return MetatomicModelDeepTICA(
            encoder=self.encoder_net,
            normIn=bool(self.normIn.item()) if isinstance(self.normIn, torch.Tensor) else bool(self.normIn),
            dmean=self.Mean.detach().clone(),
            drange=self.Range.detach().clone(),
            project_tica=self.project_tica,
            tica_mean=self.tica_mean.detach().clone(),
            tica_components=self.tica_components.detach().clone(),
            latent_dim=self.latent_dim,
        )


class VDeepTICA(DeepTICA):
    """Variational Information-Bottleneck Deep-TICA (VDeepTICA) model.

    Combines a probabilistic :class:`VariationalNN` encoder with the
    differentiable Deep-TICA / VAMP-2 kinetic objective
    (:class:`CELossDeepTICA`) evaluated on reparametrized time-lagged pairs
    :math:`(z_t, z_{t+\\tau})` and a KL divergence bottleneck regularizer
    weighted by ``beta``:

    .. math::
        \\mathcal{L}(\\theta) = -\\mathcal{S}_{\\text{VAMP-2}}(Z_t, Z_{t+\\tau})
        + \\beta\\, D_{\\mathrm{KL}}\\big(q_\\theta(Z_t \\mid X_t)\\,\\|\\,p(Z)\\big)

    By default ``project_tica`` is ``False`` so the exported posterior mean
    ``mu`` remains 1-to-1 aligned with the diagonal Gaussian ``logvar`` for
    per-dimension KLD pruning and disentanglement diagnostics; exact full-split
    TICA eigenvalues and timescales are still tracked in ``tica_eigenvalues``
    and ``tica_timescales``.

    Parameters
    ----------
    args : dict of str to Any, optional
        All arguments of :class:`DeepTICA`, plus:
        - ``beta`` (float, default ``1e-3``): Weight for the KL divergence term.
        - ``kld_type`` (str, default ``"gaussian"``): Prior distribution family
          resolved by :func:`create_kld_loss`.
        - ``kld_args`` (dict or None, default ``None``): Extra arguments for
          the KLD module (e.g., capacity schedulers, ``log_per_dim_kld``).
        - ``project_tica`` (bool, default ``False``): Whether to rotate
          posterior means via the linear TICA head.
    **kwargs
        Additional runtime metadata forwarded to :class:`DeepTICA`.
    """

    _IDENTIFIER = "VDeepTICA"
    _OPTIONAL_ARGS = DeepTICA._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "project_tica": False,
        "beta": 1e-3,
        "kld_type": "gaussian",
        "kld_args": None,
    })

    def __init__(self, args: Dict[str, Any] = None, **kwargs) -> None:
        super().__init__(args=args, **kwargs)

        if self.kld_type == "nflow":
            if self.kld_args is None:
                self.kld_args = {}
            self.kld_args["latent_dim"] = self.n_basis

        self.beta = float(self.beta)
        self.losses["reg_loss"] = create_kld_loss(
            self.kld_type, self.kld_args, **kwargs
        )
        if self.project_tica:
            self.log_warn(
                "VDeepTICA initialized with project_tica=True: exported latent "
                "outputs are rotated by the linear TICA head, while "
                "meta['mu_latent'] and meta['logvar_latent'] remain in the "
                "unrotated encoder basis for diagonal KLD regularization.",
                once=True,
            )

    def init_network(self) -> None:
        self.encoder_net = VariationalNN(
            layers=self.encoder_layers,
            batch_norm=self.batch_norm,
            activation=self.activation,
            activation_args=self.activation_args,
        )

    def reparametrize(
        self, mu: torch.Tensor, logvar: torch.Tensor
    ) -> torch.Tensor:
        """Draw a diagonal Gaussian reparametrized latent sample.

        Parameters
        ----------
        mu : torch.Tensor
            Posterior mean tensor of shape ``(B, n_basis)``.
        logvar : torch.Tensor
            Posterior log-variance tensor of shape ``(B, n_basis)``.

        Returns
        -------
        torch.Tensor
            Reparametrized sample ``mu + eps * exp(0.5 * logvar)``.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _encode_basis(self, x_norm: torch.Tensor) -> torch.Tensor:
        mu, _ = self.encoder_net(self._flatten_input(x_norm))
        return mu

    def encoder(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        mu, logvar = self.encoder_net(self._flatten_input(x))
        z = self.project_basis(mu)
        return z, {
            "h_raw": mu,
            "mu_latent": mu,
            "logvar_latent": logvar,
            "eigenvalues": self.tica_eigenvalues,
            "timescales": self.tica_timescales,
        }

    def _encode_pair(
        self, data: torch.Tensor, target: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        x_t_norm = self.normalize(data)
        x_lag_norm = self.normalize(target)
        mu_t, logvar_t = self.encoder_net(self._flatten_input(x_t_norm))
        mu_lag, logvar_lag = self.encoder_net(self._flatten_input(x_lag_norm))

        if self.training:
            z_t = self.reparametrize(mu_t, logvar_t)
            z_lag = self.reparametrize(mu_lag, logvar_lag)
        else:
            z_t = mu_t
            z_lag = mu_lag
        latent_out = self.project_basis(mu_t)

        meta: Dict[str, Any] = {
            "h_t": z_t,
            "h_lag": z_lag,
            "h_raw": mu_t,
            "mu_latent": mu_t,
            "logvar_latent": logvar_t,
            "z_sample": z_t,
            "eigenvalues": self.tica_eigenvalues,
            "timescales": self.tica_timescales,
        }
        if self.normIn:
            meta["inp_norm"] = x_t_norm
            meta["target_norm"] = x_lag_norm
        return latent_out, meta

    def aggregate_losses(self, losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        return losses["tica_loss"] + self.beta * losses["reg_loss"]

    def on_validation_epoch_end(self) -> None:
        """Notify KLD schedulers at the end of each validation epoch."""
        if "reg_loss" in self.losses and hasattr(
            self.losses["reg_loss"], "on_validation_epoch_end"
        ):
            self.losses["reg_loss"].on_validation_epoch_end(self)

    def get_latent(
        self, data: torch.Tensor
    ) -> Tuple[np.ndarray, np.ndarray]:
        data_norm = self.normalize(data)
        z, meta = self.encoder(data_norm)
        logvar = meta["logvar_latent"][:, : self.latent_dim]
        return z.detach().cpu().numpy(), logvar.detach().cpu().numpy()

    def get_latent_mean(self, data: torch.Tensor) -> np.ndarray:
        """Return the deterministic posterior latent mean array on CPU.

        Parameters
        ----------
        data : torch.Tensor
            Raw input feature tensor.

        Returns
        -------
        numpy.ndarray
            Latent mean array of shape ``(N, latent_dim)``.
        """
        return self.get_latent(data)[0]

    def get_latent_names(self) -> Tuple[str, str]:
        """Return latent names for posterior mean and log-variance.

        Returns
        -------
        tuple of (str, str)
            ``("mu_latent", "logvar_latent")``.
        """
        return "mu_latent", "logvar_latent"

    def get_metatomic_model(self) -> torch.nn.Module:
        return MetatomicModelVDeepTICA(
            encoder=self.encoder_net,
            normIn=bool(self.normIn.item()) if isinstance(self.normIn, torch.Tensor) else bool(self.normIn),
            dmean=self.Mean.detach().clone(),
            drange=self.Range.detach().clone(),
            project_tica=self.project_tica,
            tica_mean=self.tica_mean.detach().clone(),
            tica_components=self.tica_components.detach().clone(),
            latent_dim=self.latent_dim,
        )


# ------------------------------------------------------------------
# Metatomic / TorchScript Inference Wrappers
# ------------------------------------------------------------------


class MetatomicModelDeepTICA(torch.nn.Module):
    """TorchScript-compatible inference wrapper exposing a trained DeepTICA CV.

    Encapsulates input normalization buffers, the deterministic encoder
    network, and the persistent linear TICA projection head so raw feature
    tensors map directly to collective variables.
    """

    def __init__(
        self,
        encoder: torch.nn.Module,
        normIn: bool = False,
        dmean: Optional[torch.Tensor] = None,
        drange: Optional[torch.Tensor] = None,
        project_tica: bool = True,
        tica_mean: Optional[torch.Tensor] = None,
        tica_components: Optional[torch.Tensor] = None,
        latent_dim: int = 1,
    ) -> None:
        """Initialize the Metatomic Deep-TICA inference wrapper.

        Parameters
        ----------
        encoder : torch.nn.Module
            Deterministic encoder returning a basis tensor of shape ``(B, K)``.
        normIn : bool, default=False
            Whether to normalize inputs before encoding.
        dmean : torch.Tensor, optional
            Input feature mean buffer. Defaults to ``torch.zeros(1)``.
        drange : torch.Tensor, optional
            Input feature scale buffer. Defaults to ``torch.ones(1)``.
        project_tica : bool, default=True
            Whether to apply ``(h - tica_mean) @ tica_components``.
        tica_mean : torch.Tensor, optional
            TICA basis mean buffer of shape ``(K,)``. Defaults to ``torch.zeros(1)``.
        tica_components : torch.Tensor, optional
            TICA projection matrix of shape ``(K, latent_dim)``. Defaults to
            ``torch.ones((1, 1))``.
        latent_dim : int, default=1
            Number of collective variables output by this wrapper.
        """
        super().__init__()
        self.encoder = encoder
        self.latent_dim = int(latent_dim)
        self.project_tica = bool(project_tica)

        enc_dtype: Optional[torch.dtype] = None
        for param in encoder.parameters():
            if param.is_floating_point():
                enc_dtype = param.dtype
                break

        default_dtype = enc_dtype or torch.get_default_dtype()
        mean_buf = (
            dmean.detach().clone()
            if isinstance(dmean, torch.Tensor)
            else torch.zeros(1, dtype=default_dtype)
        )
        range_buf = (
            drange.detach().clone()
            if isinstance(drange, torch.Tensor)
            else torch.ones(1, dtype=default_dtype)
        )
        tmean_buf = (
            tica_mean.detach().clone()
            if isinstance(tica_mean, torch.Tensor)
            else torch.zeros(1, dtype=default_dtype)
        )
        tcomp_buf = (
            tica_components.detach().clone()
            if isinstance(tica_components, torch.Tensor)
            else torch.ones((1, 1), dtype=default_dtype)
        )
        if enc_dtype is not None:
            mean_buf = mean_buf.to(dtype=enc_dtype)
            range_buf = range_buf.to(dtype=enc_dtype)
            tmean_buf = tmean_buf.to(dtype=enc_dtype)
            tcomp_buf = tcomp_buf.to(dtype=enc_dtype)

        self.register_buffer("normIn", torch.tensor(normIn, dtype=torch.bool))
        self.register_buffer("Mean", mean_buf)
        self.register_buffer("Range", range_buf)
        self.register_buffer("tica_mean", tmean_buf)
        self.register_buffer("tica_components", tcomp_buf)

    @torch.jit.unused
    def get_metatomic_outputs(self) -> Dict[str, Any]:
        """Return the Metatomic output specification dictionary.

        Returns
        -------
        dict of str to ModelOutput
            Mapping defining the ``"features"`` per-structure output.

        Raises
        ------
        ImportError
            If ``metatomic.torch`` is not installed.
        """
        if _MetatomicModelOutput is None:
            raise ImportError("metatomic.torch is required for get_metatomic_outputs().")
        return {
            "features": _MetatomicModelOutput(quantity="", unit="none", per_atom=False)
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input features and compute Deep-TICA collective variables.

        Parameters
        ----------
        x : torch.Tensor
            Raw input feature tensor of shape ``(B, D)`` or ``(B, ...)``.

        Returns
        -------
        torch.Tensor
            Collective variable tensor of shape ``(B, latent_dim)``.
        """
        if x.dim() > 2:
            x = x.reshape(x.size(0), -1)
        if x.dtype != self.Mean.dtype:
            x = x.to(dtype=self.Mean.dtype)
        if self.normIn:
            mean_expanded = self.Mean.view(1, -1).expand_as(x)
            range_expanded = self.Range.view(1, -1).expand_as(x)
            x = (x - mean_expanded) / range_expanded
        h = self.encoder(x)
        if self.project_tica:
            return torch.matmul(
                h - self.tica_mean.to(dtype=h.dtype),
                self.tica_components.to(dtype=h.dtype),
            )
        return h[:, : self.latent_dim]


class MetatomicModelVDeepTICA(MetatomicModelDeepTICA):
    """TorchScript-compatible inference wrapper exposing a trained VDeepTICA CV.

    Uses the deterministic posterior mean ``mu`` produced by the
    :class:`VariationalNN` encoder (with optional persistent TICA projection).
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.reshape(x.size(0), -1)
        if x.dtype != self.Mean.dtype:
            x = x.to(dtype=self.Mean.dtype)
        if self.normIn:
            mean_expanded = self.Mean.view(1, -1).expand_as(x)
            range_expanded = self.Range.view(1, -1).expand_as(x)
            x = (x - mean_expanded) / range_expanded
        mu, _ = self.encoder(x)
        if self.project_tica:
            return torch.matmul(
                mu - self.tica_mean.to(dtype=mu.dtype),
                self.tica_components.to(dtype=mu.dtype),
            )
        return mu[:, : self.latent_dim]
