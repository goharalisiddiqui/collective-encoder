from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import torch

from collective_encoder.common.module import CEModule
from collective_encoder.common.protocols import DataInput


class CELossBase(torch.nn.Module, CEModule, ABC):
    """
    Abstract base class for all loss functions in the Collective Encoder framework.

    Inherits from `torch.nn.Module` for standard PyTorch gradients and
    from `CEModule` for configuration handling.

    Parameters
    ----------
    args : dict, optional
        Dictionary of configuration options.
    kwargs : dict
        Additional keyword arguments forwarded to the parent modules.
    """

    def __init__(self, 
                args: Dict[str, Any] = None, 
                **kwargs) -> None:
        """
        Initialize the loss module and its parent classes.

        Parameters
        ----------
        args : dict of str to Any, optional
            Dictionary of configuration options for ``CEModule``.
        **kwargs
            Additional keyword arguments forwarded to ``CEModule.__init__``.
        """
        
        torch.nn.Module.__init__(self)
        CEModule.__init__(self, args=args, **kwargs)

    @abstractmethod
    def forward(
        self,
        inp: DataInput,
        latent: Optional[torch.Tensor],
        output: DataInput,
        labels: DataInput,
        meta: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Compute the loss.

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
            - The scalar total loss tensor for backpropagation.
            - A dictionary of individual loss components/metrics for logging.
        """
        pass
