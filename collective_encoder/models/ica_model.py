import logging
from typing import Any, Dict, Optional

import torch

from collective_encoder.models.analytical_base import CEAnalyticalModelBase
from collective_encoder.models.modules.fast_ica import FastICAModule

_log = logging.getLogger(__name__)


class ICAModel(CEAnalyticalModelBase):
    """
    FastICA Dimensionality Reduction Model inheriting from :class:`CEAnalyticalModelBase`.

    Performs linear independent component extraction via FastICA (Hyvärinen 1999).
    Fitted analytically on training data without requiring PyTorch Lightning training loops.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary. Required keys:
        - ``latent_dim`` (int): Number of independent components.
        - ``datapoint_shape`` (tuple): Shape of the input data.
        - ``dataset_type`` (str): Identifier for the dataset type.
        Optional keys:
        - ``fun`` (str, default 'logcosh'): The functional form of the G function.
        - ``max_iter`` (int, default 200): Maximum number of iterations for FastICA.
        - ``tol`` (float, default 1e-4): Tolerance for convergence.
        - ``whiten`` (bool, default True): Whether to apply whitening before ICA.
        - ``random_state`` (int, default 42): Seed for random number generator.
    kwargs : dict
        Additional arguments forwarded to :class:`CEAnalyticalModelBase`.
    """

    _IDENTIFIER = "ICA"
    _OPTIONAL_ARGS = CEAnalyticalModelBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "fun": "logcosh",
        "max_iter": 200,
        "tol": 1e-4,
        "whiten": True,
        "random_state": 42,
    })

    def __init__(self, args: Dict[str, Any] = None, **kwargs) -> None:
        super().__init__(args=args, **kwargs)
        self.encoder_net = FastICAModule(
            input_dim=self.input_dim,
            latent_dim=self.latent_dim,
            fun=self.fun,
            max_iter=self.max_iter,
            tol=self.tol,
            whiten=self.whiten,
            random_state=self.random_state,
        )

    def fit(self, datamodule=None, X: Optional[torch.Tensor] = None) -> "ICAModel":
        X_prepared = self._prepare_fit_tensor(datamodule=datamodule, X=X)
        self.encoder_net.fit(X_prepared)
        self.log_msg("ICAModel fitted successfully.")
        return self


# Aliases
ICAEncoder = ICAModel
