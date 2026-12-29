import logging
from typing import List

import torch.nn as nn

from collective_encoder import TENSOR_PRECISION
from collective_encoder.utils import get_activation_fn

_log = logging.getLogger(__name__)


class VariationalNN(nn.Module):
    """Variational feed-forward MLP encoder outputting latent mean and log-variance.

    Builds a shared stack of hidden ``Linear -> Activation [-> BatchNorm1d]``
    layers followed by two parallel linear heads predicting the mean (``mu``)
    and log-variance (``logvar``) of a diagonal Gaussian latent distribution.
    """

    def __init__(self,
                 layers: List[int],
                 batch_norm: bool = False,
                 activation: str = "relu",
                 activation_args: dict = None,
                 dtype=TENSOR_PRECISION
                 ):
        """Initialize the variational feed-forward encoder.

        Parameters
        ----------
        layers : list of int
            Sequence of layer dimensions from input to latent space,
            containing at least two integers ``[in_dim, ..., latent_dim]``.
        batch_norm : bool, default=False
            Whether to append ``nn.BatchNorm1d`` after each hidden activation.
        activation : str, default="relu"
            Activation function name resolved via :func:`get_activation_fn`.
        activation_args : dict, optional
            Keyword arguments passed when instantiating each activation layer.
        dtype : torch.dtype, default=TENSOR_PRECISION
            Data type for linear and batch normalization parameters.
        """
        super().__init__()
        self.layers = layers
        self.batch_norm = batch_norm
        self.activation = get_activation_fn(activation)
        self.activation_args = activation_args
        self.dtype = dtype
        self.init_encoder()

    def init_encoder(self):
        """Build the shared hidden layers and the variational output heads."""
        self.init_encoder_layers()
        self.init_encoder_output()

    def init_encoder_layers(self):
        """Construct the shared sequential hidden layers in ``self.encoder_hidden``."""
        layers = self.layers
        batch_norm = self.batch_norm
        encoder_layers = []
        for i in range(len(layers) - 2):
            _log.info("%s --> %s (%s)", layers[i], layers[i + 1], self.activation.__name__)
            encoder_layers.append(nn.Linear(layers[i], layers[i + 1], dtype=self.dtype))
            encoder_layers.append(self.activation(**(self.activation_args or {})))
            if batch_norm:
                encoder_layers.append(nn.BatchNorm1d(layers[i + 1], dtype=self.dtype))
                _log.info("  (batch_normalization layer)")
        self.encoder_hidden = nn.Sequential(*encoder_layers)

    def init_encoder_output(self):
        """Construct the linear output heads ``self.encoder_mu`` and ``self.encoder_logvar``."""
        layers = self.layers
        self.encoder_mu = nn.Linear(layers[-2], layers[-1], dtype=self.dtype)
        self.encoder_logvar = nn.Linear(layers[-2], layers[-1], dtype=self.dtype)
        _log.info("%s --> %s (mu for latent space)", layers[-2], layers[-1])
        _log.info("  \\--> %s (logvar for latent space)", layers[-1])

    def forward(self, x):
        """Encode inputs into latent distribution parameters ``(mu, logvar)``.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape ``(batch_size, layers[0])``.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            Mean tensor ``mu`` and log-variance tensor ``logvar``, each of
            shape ``(batch_size, layers[-1])``.
        """
        x = self.encoder_hidden(x)
        mu = self.encoder_mu(x)
        logvar = self.encoder_logvar(x)
        return mu, logvar
