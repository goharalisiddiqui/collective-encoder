"""Shared abstract base class for analytically fitted (non-gradient) models."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from collective_encoder import TENSOR_PRECISION
from collective_encoder.models.base import CEModelBase


class CEAnalyticalModelBase(CEModelBase, ABC):
    """
    Abstract base class for analytically fitted collective-variable models.

    Parallels :class:`~collective_encoder.models.neural_nets.base.CENetBase` for
    non-gradient dimensionality reduction models (such as PCA, FastICA, and TICA)
    that fit directly on training data via :meth:`fit` without a PyTorch Lightning
    training loop.

    Provides shared datamodule argument extraction, dense-tensor normalization
    buffers and transforms, training-tensor extraction from a DataModule, and
    standard encoder/decoder/forward delegation.

    Parameters
    ----------
    args : dict of str to Any, optional
        Model configuration dictionary. Required keys:
        - ``latent_dim`` (int): Target latent dimensionality.
        - ``datapoint_shape`` (tuple of int): Shape of a single input datapoint.
        - ``dataset_type`` (str): Registered dataset identifier.
    **kwargs : Any
        Additional runtime keyword arguments forwarded to :class:`CEModelBase`.
    """

    _COMPATIBLE_DATASETS = [
        "DEFAULT",
        "DISTANCES",
        "SOAP",
        "SOAP_PS",
        "SOAP_POWER_SPECTRUM",
        "POSITIONS",
        "COLVAR",
    ]
    _REQUIRED_ARGS = ["latent_dim", "datapoint_shape", "dataset_type"]
    _OPTIONAL_ARGS = CEModelBase._OPTIONAL_ARGS.copy()

    @staticmethod
    def extract_args_from_datamodule(datamodule, args: dict) -> dict:
        args["datapoint_shape"] = datamodule.get_datapoint_shape()
        args["dataset_type"] = datamodule.dataset_type
        return args

    def __init__(self, args: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        super().__init__(args=args or {}, **kwargs)

        if self.dataset_type not in self._COMPATIBLE_DATASETS:
            self.raise_error(
                f"Dataset type '{self.dataset_type}' is not compatible with "
                f"{type(self).__name__}. Compatible types: {self._COMPATIBLE_DATASETS}"
            )
        self.dtype = TENSOR_PRECISION
        raw_shape: Any = getattr(self, "datapoint_shape")
        shape: Tuple[int, ...] = tuple(raw_shape)
        self.datapoint_shape = shape
        self.input_dim: int = int(np.prod(shape))
        self.latent_dim: int = int(getattr(self, "latent_dim"))
        self.encoder_net: Any = None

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

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.Mean.numel() != int(np.prod(x.shape[1:])):
            self.raise_error(
                f"Mean and Range buffers must have the same number of elements as input. "
                f"Got Mean shape: {self.Mean.shape}, Range shape: {self.Range.shape}, "
                f"input shape: {x.shape}"
            )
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
        if self.Mean.numel() != int(np.prod(x.shape[1:])):
            self.raise_error(
                f"Mean and Range buffers must have the same number of elements as input. "
                f"Got Mean shape: {self.Mean.shape}, Range shape: {self.Range.shape}, "
                f"input shape: {x.shape}"
            )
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

    def _prepare_fit_tensor(
        self,
        datamodule=None,
        X: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extract, cast, and optionally normalize the training tensor for :meth:`fit`.

        Parameters
        ----------
        datamodule : BaseDataModule, optional
            Datamodule providing ``train_dataloader()`` and normalization statistics.
        X : torch.Tensor or array_like, optional
            Direct input matrix of shape ``(N, input_dim)``. Used when provided
            instead of iterating ``datamodule.train_dataloader()``.

        Returns
        -------
        torch.Tensor
            Prepared input tensor of dtype ``self.dtype`` ready for analytical fitting.

        Raises
        ------
        ValueError
            If both ``datamodule`` and ``X`` are ``None``.
        """
        if X is None:
            if datamodule is None:
                raise ValueError(
                    f"Either datamodule or X must be provided to fit {type(self).__name__}."
                )
            if (
                hasattr(datamodule, "get_dataloader")
                and getattr(datamodule, "train_data", None) is not None
                and hasattr(datamodule, "batch_size")
            ):
                # Preserve exact frame order (critical for TICA) and include all samples
                loader = datamodule.get_dataloader(
                    datamodule.train_data,
                    datamodule.batch_size,
                    shuffle=False,
                    drop_last=False,
                )
            else:
                loader = datamodule.train_dataloader()

            batches = []
            for batch in loader:
                data, _, _ = self._unpack_batch(batch)
                batches.append(
                    data.detach().cpu()
                    if isinstance(data, torch.Tensor)
                    else torch.tensor(data)
                )
            X = torch.cat(batches, dim=0)

        model_dtype = self._get_model_dtype()
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=model_dtype)
        else:
            X = X.to(dtype=model_dtype)

        X = self._flatten_input(X)

        if self.normIn:
            if not self.normSet:
                if datamodule is not None:
                    self.set_norm(datamodule)
                else:
                    mean = X.mean(dim=0)
                    std = X.std(dim=0)
                    std = torch.where(std == 0, torch.ones_like(std), std)
                    self.Mean.copy_(mean.to(self.Mean.device, dtype=self.Mean.dtype))
                    self.Range.copy_(std.to(self.Range.device, dtype=self.Range.dtype))
                    self.normSet.fill_(True)
            X = self.normalize(X)

        return X

    @abstractmethod
    def fit(
        self,
        datamodule=None,
        X: Optional[torch.Tensor] = None,
    ) -> "CEAnalyticalModelBase":
        """
        Fit the analytical model parameters on training data.

        Parameters
        ----------
        datamodule : BaseDataModule, optional
            Datamodule providing ``train_dataloader()``.
        X : torch.Tensor, optional
            Direct input tensor (used if ``datamodule`` is not supplied).

        Returns
        -------
        CEAnalyticalModelBase
            The fitted model instance (``self``).
        """
        raise NotImplementedError("Subclasses must implement fit method")

    def encoder(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        z = self.encoder_net(self._flatten_input(x))
        return z, {}

    def decoder(self, z: torch.Tensor) -> Tuple[Optional[torch.Tensor], dict]:
        x_rec = self.encoder_net.inverse(z)
        if len(self.datapoint_shape) > 1:
            x_rec = x_rec.reshape(*z.shape[:-1], *self.datapoint_shape)
        return x_rec, {}

    def forward(
        self, data: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, dict]:
        data_norm = self.normalize(data)
        z, meta_enc = self.encoder(data_norm)
        meta = {
            "latent": z,
            "mu_latent": z,
            "z_sample": z,
        }
        meta.update(meta_enc)
        return None, z, meta
