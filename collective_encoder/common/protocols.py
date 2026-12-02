"""Shared structural typing protocols for Collective Encoder interfaces."""

from typing import Any, Dict, Optional, Protocol, Tuple, Union, runtime_checkable

import torch

DataInput = Union[torch.Tensor, Dict[str, Any], Any]


@runtime_checkable
class CEObjectiveProtocol(Protocol):
    """
    Structural protocol unifying loss and metric callables.

    Both :class:`~collective_encoder.losses.base.CELossBase` (via ``nn.Module.forward``)
    and :class:`~collective_encoder.metrics.base.CEMetricBase` (via ``calculate``)
    implement this common ``__call__`` contract for model training, validation,
    and test evaluation loops.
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
        Evaluate the loss or metric for a model forward pass.

        Parameters
        ----------
        inp : torch.Tensor or dict or Any
            Normalized input batch provided to the model (tensor, dict, or PyG ``Data``).
        latent : torch.Tensor or None
            Latent representation produced by the encoder.
        output : torch.Tensor or dict or Any
            Model reconstruction or prediction output.
        labels : torch.Tensor or dict or Any
            Ground-truth labels or target dictionaries for the batch.
        meta : dict of str to Any
            Auxiliary metadata dictionary emitted by the model and prior criteria.

        Returns
        -------
        tuple of (torch.Tensor, dict of str to Any)
            A 2-tuple ``(scalar_value, meta_dict)`` where ``scalar_value`` is a
            0-D or 1-element scalar tensor and ``meta_dict`` holds per-component
            auxiliary scalars or tensors for logging.
        """
        ...
