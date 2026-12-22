from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from collective_encoder.models.neural_nets.dvae_net import DVAE


class EDVAE(DVAE):
    """Embedded Deterministic Variational Autoencoder (EDVAE).

    Extends :class:`DVAE` with an input embedding and output de-embedding layer
    (e.g., ``embedding_type="flatten"``) to handle multi-dimensional structural
    tensors such as atomic positions (``POSITIONS`` datasets) before passing
    them through the dense variational encoder and deterministic decoder.
    """

    _IDENTIFIER = "EDVAE"
    _COMPATIBLE_DATASETS = DVAE._COMPATIBLE_DATASETS + ['POSITIONS']
    _REQUIRED_ARGS = DVAE._REQUIRED_ARGS + ['embedding_type']
    _OPTIONAL_ARGS = DVAE._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        'embedding_args': None,
    })

    def __init__(self,
                args: Dict[str, Any] = None,
                **kwargs
                ):
        self.save_hyperparameters(ignore=['datamodule'])

        super().__init__(args=args, **kwargs)

    def get_norm_len(self) -> int:
        return int(np.prod(self.datapoint_shape))

    def init_network(self) -> None:
        raw_shape = self.datapoint_shape
        embedded_length = int(np.prod(raw_shape))

        if self.embedding_type != "flatten":
            self.raise_error(
                f"Unsupported embedding_type '{self.embedding_type}' for EDVAE. "
                f"Supported types: ['flatten']."
            )

        self.encoder_network[0] = embedded_length
        self.decoder_network[-1] = embedded_length

        self.embedding = nn.Flatten()
        self.log_msg(f"  {raw_shape} --> {embedded_length} (flatten embedding)")

        super().init_network()

        self.deembedding = nn.Unflatten(1, raw_shape)
        self.log_msg(f"  {embedded_length} --> {raw_shape} (unflatten deembedding)")

    def encoder(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        x = self.embedding(x)
        z = self.encoder_net(x)
        return z, {}

    def decoder(self, z: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        x_out = self.decoder_net(z)
        x_out = self.deembedding(x_out)
        return x_out, {}
