from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch

from collective_encoder.models.neural_nets.base import CENetBase


class AEBase(CENetBase, ABC):
    """Base class for dense-tensor autoencoder architectures (VAE, AE, DVAE, EDVAE).

    Handles dense-tensor normalization, reparametrization, the generic training
    step, and metric/plotter dispatch. Graph-based networks use
    ``BondGraphEncoderDecoder`` instead.

    Subclasses must implement ``init_network()``, ``encoder(x)``, and
    ``decoder(z)``; they call ``save_hyperparameters()`` before
    ``super().__init__()``.
    """

    _REQUIRED_ARGS = ['encoder_network', 'decoder_network',
                      'datapoint_shape', 'dataset_type']
    _OPTIONAL_ARGS = CENetBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        'batch_norm': False,  # Whether to use batch normalization in the encoder/decoder
        'activation': 'relu',  # Activation function
        'activation_args': None,  # Arguments for the activation function
    })
    _COMPATIBLE_DATASETS = []

    @staticmethod
    def extract_args_from_datamodule(datamodule, args) -> dict:
        args['datapoint_shape'] = datamodule.get_datapoint_shape()
        args['dataset_type'] = datamodule.dataset_type
        return args

    def __init__(self,
                args: Dict[str, Any] = None,
                **kwargs
                ):
        """
        Initialize the dense-tensor autoencoder base model and build layer dimensions.

        Validates ``dataset_type`` against ``_COMPATIBLE_DATASETS``, prepends
        the input feature dimension to ``encoder_network``, derives
        ``self.latent_dim``, wraps ``decoder_network`` with the latent and
        output dimensions, and invokes :meth:`init_network`.

        Parameters
        ----------
        args : dict of str to Any, optional
            Model configuration dictionary. Required keys are
            ``encoder_network``, ``decoder_network``, ``datapoint_shape``, and
            ``dataset_type``; optional keys include ``batch_norm``,
            ``activation``, and ``activation_args``.
        **kwargs
            Additional runtime keyword arguments forwarded to :class:`CENetBase`.

        Raises
        ------
        AssertionError
            If ``self.dataset_type`` is not listed in ``self._COMPATIBLE_DATASETS``.
        """
        super().__init__(args=args, **kwargs)
        self.metatomic_model_cls = MetatomicModelAE

        assert self.dataset_type in self._COMPATIBLE_DATASETS, (
            f"Dataset type '{self.dataset_type}' is not compatible with AE. "
            f"Compatible types: {self._COMPATIBLE_DATASETS}"
        )

        encoder_nodes = [int(x) for x in self.encoder_network]
        encoder_nodes.insert(0, self.datapoint_shape[0])

        self.latent_dim = encoder_nodes[-1]

        decoder_nodes = [int(x) for x in self.decoder_network]
        decoder_nodes.insert(0, self.latent_dim)
        decoder_nodes.append(self.datapoint_shape[0])

        self.encoder_network = encoder_nodes
        self.decoder_network = decoder_nodes
        self.init_network()

    @abstractmethod
    def init_network(self):
        """
        Initialize the encoder and decoder network modules.

        Called by ``__init__()`` after resolving input, latent, and output
        layer dimensions. Subclasses must implement this method to construct
        their network architecture.
        """
        pass

    # ------------------------------------------------------------------
    # Dense-tensor normalization
    # ------------------------------------------------------------------

    def get_norm_len(self) -> int:
        return self.datapoint_shape[0]

    def _validate_norm_sizes(self, Mean, Range):
        expected_numel = int(np.prod(self.datapoint_shape))
        if Mean.numel() != expected_numel:
            self.raise_error(
                f"Mean and Range buffers must have the same number of elements "
                f"as the input features. Got Mean shape: {Mean.shape}, "
                f"Range shape: {Range.shape}, datapoint_shape: {self.datapoint_shape}"
            )

    def forward(self, data):
        meta = {}
        x_norm = self.normalize(data)
        latent, meta_latent = self.encoder(x_norm)
        latent, meta_sample = self.latent_to_decoder_input(latent)
        out_norm, meta_dec = self.decoder(latent)
        output = self.denormalize(out_norm) if out_norm is not None else None
        if self.normIn:
            meta["inp_norm"] = x_norm
            if out_norm is not None:
                meta["output_norm"] = out_norm
        meta.update(meta_latent)
        meta.update(meta_dec)
        meta.update(meta_sample)
        return output, latent, meta

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean_expanded = self.Mean.to(device=x.device, dtype=x.dtype).view(1, *(x.shape[1:])).expand(x.shape)
        range_expanded = self.Range.to(device=x.device, dtype=x.dtype).view(1, *(x.shape[1:])).expand(x.shape)
        return (x - mean_expanded) / range_expanded

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        mean_expanded = self.Mean.to(device=x.device, dtype=x.dtype).view(1, *(x.shape[1:])).expand(x.shape)
        range_expanded = self.Range.to(device=x.device, dtype=x.dtype).view(1, *(x.shape[1:])).expand(x.shape)
        return x * range_expanded + mean_expanded

    # ------------------------------------------------------------------
    # Reparametrization
    # ------------------------------------------------------------------

    def reparametrize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Sample a latent vector using the diagonal Gaussian reparametrization trick.

        Computes ``mu + eps * exp(0.5 * logvar)`` with ``eps ~ N(0, I)``.

        Parameters
        ----------
        mu : torch.Tensor
            Mean tensor of the approximate posterior distribution.
        logvar : torch.Tensor
            Log-variance tensor of the approximate posterior distribution, with
            the same shape as ``mu``.

        Returns
        -------
        torch.Tensor
            Reparametrized latent sample tensor with the same shape as ``mu``.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def reparametrize_multivariate(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Sample a latent vector from an isotropic diagonal multivariate normal distribution.

        Computes ``mu + exp(0.5 * logvar) * eps`` with ``eps ~ N(0, I)`` in
        :math:`O(D)` time without Cholesky factorization, supporting all
        floating-point precisions including ``bfloat16``.

        Parameters
        ----------
        mu : torch.Tensor
            Mean tensor of shape ``(..., latent_dim)``.
        logvar : torch.Tensor
            Log-variance tensor with the same shape as ``mu``.

        Returns
        -------
        torch.Tensor
            Reparametrized latent sample tensor with the same shape as ``mu``.
        """
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------

    def get_metad_output(self,
                        latent: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                        meta: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Extract the collective-variable tensor exported for metadynamics.

        Parameters
        ----------
        latent : torch.Tensor or tuple of (torch.Tensor, torch.Tensor)
            Latent representation returned by the encoder (e.g., a tensor or a
            ``(mu, logvar)`` tuple for variational models).
        meta : dict of str to torch.Tensor
            Auxiliary metadata dictionary from the forward pass.

        Returns
        -------
        torch.Tensor
            Collective-variable tensor to use in metadynamics simulations.
        """
        return latent

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_latent_names(self) -> str:
        """
        Return the default name prefix for latent variables.

        Returns
        -------
        str
            Name prefix string (``"latent"``).
        """
        return "latent"

    def save_latent(self, latent: torch.Tensor, labels: torch.Tensor = None) -> None:
        """
        Export latent representations and optional labels to disk.

        Replaces the shadowed ``export_latent`` method name so it does not
        collide with the boolean ``self.export_latent`` configuration flag
        inherited from :class:`CEModelBase`.

        Parameters
        ----------
        latent : torch.Tensor
            Latent representation tensor to export.
        labels : torch.Tensor, optional
            Optional target labels aligned with ``latent``.

        Raises
        ------
        NotImplementedError
            Always raised by the base class unless overridden by a subclass.
        """
        raise NotImplementedError("save_latent() not implemented for this model")

    def get_metatomic_model(self):
        """
        Construct and return a Metatomic-compatible wrapper around this model.

        Returns
        -------
        torch.nn.Module
            Metatomic-exportable model wrapper.

        Raises
        ------
        NotImplementedError
            Always raised by the base class unless overridden by a subclass.
        """
        raise NotImplementedError("get_metatomic_model() not implemented for this model")


class MetatomicModelAE(torch.nn.Module):
    """Lightweight inference wrapper exposing an autoencoder encoder for Metatomic.

    Wraps an encoder module together with persistent input normalization
    buffers (``normIn``, ``Mean``, and ``Range``) so that raw feature tensors
    can be normalized and encoded directly into latent means.
    """

    def __init__(
        self,
        encoder: torch.nn.Module,
        normIn: bool = False,
        dmean: Optional[torch.Tensor] = None,
        drange: Optional[torch.Tensor] = None,
        latent_dim: Optional[int] = None,
    ):
        """
        Initialize the Metatomic autoencoder inference wrapper.

        Parameters
        ----------
        encoder : torch.nn.Module
            Encoder module returning ``((mean, logvar), meta)`` for a normalized
            input tensor.
        normIn : bool, optional
            Whether to normalize inputs before invoking ``encoder``, by default
            ``False``.
        dmean : torch.Tensor, optional
            Feature mean tensor registered as the ``Mean`` buffer. Defaults to
            ``torch.zeros(1)`` when ``None``.
        drange : torch.Tensor, optional
            Feature scale tensor registered as the ``Range`` buffer. Defaults to
            ``torch.ones(1)`` when ``None``.
        latent_dim : int, optional
            Number of collective variables output by this wrapper. When
            ``None``, inferred from ``encoder.layers[-1]`` if available.
        """
        super().__init__()
        self.encoder = encoder
        if latent_dim is not None:
            self.latent_dim: Optional[int] = int(latent_dim)
        elif (
            hasattr(encoder, "layers")
            and isinstance(encoder.layers, (list, tuple))
            and len(encoder.layers) > 0
        ):
            self.latent_dim = int(encoder.layers[-1])
        elif getattr(encoder, "latent_dim", None) is not None:
            self.latent_dim = int(getattr(encoder, "latent_dim"))
        else:
            self.latent_dim = None

        enc_dtype: Optional[torch.dtype] = None
        for param in encoder.parameters():
            if param.is_floating_point():
                enc_dtype = param.dtype
                break

        mean_buf = (
            dmean.detach().clone()
            if isinstance(dmean, torch.Tensor)
            else torch.zeros(1, dtype=enc_dtype or torch.get_default_dtype())
        )
        range_buf = (
            drange.detach().clone()
            if isinstance(drange, torch.Tensor)
            else torch.ones(1, dtype=enc_dtype or torch.get_default_dtype())
        )
        if enc_dtype is not None:
            mean_buf = mean_buf.to(dtype=enc_dtype)
            range_buf = range_buf.to(dtype=enc_dtype)

        norm_flag = (
            bool(normIn.item()) if isinstance(normIn, torch.Tensor) else bool(normIn)
        )
        self.register_buffer("normIn", torch.tensor(norm_flag, dtype=torch.bool))
        self.register_buffer("Mean", mean_buf)
        self.register_buffer("Range", range_buf)

    def normalize(self, x: torch.Tensor):
        """
        Normalize an input feature tensor using the stored ``Mean`` and ``Range`` buffers.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor with batch dimension first.

        Returns
        -------
        torch.Tensor
            Normalized tensor, or ``x`` unchanged if ``self.normIn`` is ``False``.
        """
        if not self.normIn:
            return x
        mean_expanded = self.Mean.view(1, *(x.shape[1:])).expand(x.shape)
        range_expanded = self.Range.view(1, *(x.shape[1:])).expand(x.shape)
        return (x - mean_expanded) / range_expanded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize the input and return the encoded latent mean tensor.

        Parameters
        ----------
        x : torch.Tensor
            Raw input feature tensor.

        Returns
        -------
        torch.Tensor
            Latent mean tensor produced by ``self.encoder``.
        """
        if x.dim() > 2:
            x = x.reshape(x.size(0), -1)
        if x.dtype != self.Mean.dtype:
            x = x.to(dtype=self.Mean.dtype)
        x = self.normalize(x)
        out = self.encoder(x)
        if isinstance(out, tuple):
            latent = out[0]
            if isinstance(latent, tuple):
                return latent[0]
            return latent
        return out
