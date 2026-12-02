import logging
from typing import Any, Dict, Optional

import torch

from collective_encoder.models.analytical_base import CEAnalyticalModelBase
from collective_encoder.models.modules.pca import PCAModule

_log = logging.getLogger(__name__)


class PCAModel(CEAnalyticalModelBase):
    """
    PCA Dimensionality Reduction Model inheriting from :class:`CEAnalyticalModelBase`.

    Performs exact linear dimensionality reduction via Principal Component Analysis (SVD).
    Fitted analytically on training data without requiring PyTorch Lightning training loops.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary. Required keys:
        - ``latent_dim`` (int): Number of principal components.
        - ``datapoint_shape`` (tuple): Shape of the input data.
        - ``dataset_type`` (str): Identifier for the dataset type.
        Optional keys:
        - ``center`` (bool, default True): Whether to mean-center the data.
    kwargs : dict
        Additional arguments forwarded to :class:`CEAnalyticalModelBase`.
    """

    _IDENTIFIER = "PCA"
    _OPTIONAL_ARGS = CEAnalyticalModelBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "center": True,
    })

    def __init__(self, args: Dict[str, Any] = None, **kwargs) -> None:
        super().__init__(args=args, **kwargs)
        self.encoder_net = PCAModule(
            input_dim=self.input_dim,
            latent_dim=self.latent_dim,
            center=self.center,
        )

    def fit(self, datamodule=None, X: Optional[torch.Tensor] = None) -> "PCAModel":
        X_prepared = self._prepare_fit_tensor(datamodule=datamodule, X=X)
        self.encoder_net.fit(X_prepared)
        self.log_msg(
            f"PCAModel fitted successfully. Total explained variance ratio: "
            f"{float(torch.sum(self.encoder_net.explained_variance_ratio)):.4f}"
        )
        return self


# Aliases
PCAEncoder = PCAModel
