from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import torch

from collective_encoder.common.module import CEModule
from collective_encoder.common.protocols import DataInput


class CEMetricBase(CEModule, ABC):
    """
    Abstract base class for all evaluation metrics.

    Metrics are used for logging and evaluation, but not for backpropagation.
    """
        
    def __call__(
        self,
        inp: DataInput,
        latent: Optional[torch.Tensor],
        output: DataInput,
        labels: DataInput,
        meta: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Alias for :meth:`calculate`, conforming to :class:`CEObjectiveProtocol`.
        """
        return self.calculate(inp, latent, output, labels, meta)

    @abstractmethod
    def calculate(
        self,
        inp: DataInput,
        latent: Optional[torch.Tensor],
        output: DataInput,
        labels: DataInput,
        meta: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Compute the evaluation metric.

        Parameters
        ----------
        inp : torch.Tensor
            The original input data provided to the network.
        latent : torch.Tensor
            The latent space representation produced by the encoder.
        output : torch.Tensor
            The reconstruction produced by the decoder.
        labels : torch.Tensor
            Ground truth targets or labels from the dataset.
        meta : dict of str to torch.Tensor
            Additional metadata or auxiliary outputs from the network.

        Returns
        -------
        tuple
            A tuple containing:
            - The scalar metric tensor.
            - A dictionary of individual sub-metrics for logging.
        """
        pass
