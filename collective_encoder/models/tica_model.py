import logging
from typing import Any, Dict, Optional, Tuple

import torch

from collective_encoder.models.analytical_base import CEAnalyticalModelBase
from collective_encoder.models.modules.tica import TICAModule

_log = logging.getLogger(__name__)


class TICAModel(CEAnalyticalModelBase):
    """
    Time-lagged Independent Component Analysis (TICA) Model inheriting from
    :class:`CEAnalyticalModelBase`.

    Performs linear dimensionality reduction maximizing autocorrelation at a specified
    lag time tau. Fitted analytically on sequential training data without requiring
    PyTorch Lightning training loops.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary. Required keys:
        - ``latent_dim`` (int): Number of independent components to keep.
        - ``datapoint_shape`` (tuple): Shape of the input data.
        - ``dataset_type`` (str): Identifier for the dataset type.
        Optional keys:
        - ``lag`` (int, default 1): Lag time (in number of frames) for the time-lagged covariance matrix.
        - ``epsilon`` (float, default 1e-6): Small value added to the diagonal of the covariance matrix for numerical stability.
        - ``center`` (bool, default True): Whether to mean-center the data before fitting.
    kwargs : dict
        Additional arguments forwarded to :class:`CEAnalyticalModelBase`.
    """

    _IDENTIFIER = "TICA"
    _OPTIONAL_ARGS = CEAnalyticalModelBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "lag": 1,
        "epsilon": 1e-6,
        "center": True,
    })

    def __init__(self, args: Dict[str, Any] = None, **kwargs) -> None:
        super().__init__(args=args, **kwargs)
        self.lag = int(getattr(self, "lag", 1))
        self.epsilon = float(getattr(self, "epsilon", 1e-6))
        self.center = bool(getattr(self, "center", True))

        self.encoder_net = TICAModule(
            input_dim=self.input_dim,
            latent_dim=self.latent_dim,
            lag=self.lag,
            epsilon=self.epsilon,
            center=self.center,
        )

    def fit(self, datamodule=None, X: Optional[torch.Tensor] = None) -> "TICAModel":
        X_prepared = self._prepare_fit_tensor(datamodule=datamodule, X=X)
        self.encoder_net.fit(X_prepared)
        self.log_msg(
            f"TICAModel fitted successfully with lag={self.lag}. Top eigenvalues: "
            f"{[round(float(v), 4) for v in self.encoder_net.eigenvalues[:min(5, self.latent_dim)]]}"
        )
        return self

    def forward(
        self, data: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, dict]:
        output, z, meta = super().forward(data)
        meta["eigenvalues"] = self.encoder_net.eigenvalues
        meta["timescales"] = self.encoder_net.timescales
        return output, z, meta


# Aliases
TICAEncoder = TICAModel
