from typing import Any, Dict, Tuple

import torch

from collective_encoder import TENSOR_PRECISION

from .base import CELossBase


class CELossMSEDict(CELossBase):
    """
    Reconstruction loss tailored for dictionary-based outputs and labels.

    Computes per-key MSE or Huber (Smooth L1) losses across multiple named
    components and aggregates them using either static weights or learnable
    Kendall homoscedastic uncertainty weighting.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary. Required keys:
        - ``keys`` (list of str): Keys identifying the components in
          output/labels dictionaries.
        Optional keys:
        - ``weights`` (list of float, optional): Static weighting factors for
          each key.
        - ``reduction`` (str, default ``'mean'``): Element-wise reduction for
          the underlying PyTorch loss.
        - ``accumulation`` (str, default ``'sum'``): Aggregation method across
          keys (``'sum'`` or ``'mean'``).
        - ``loss_type`` (str, default ``'mse'``): Per-element loss function
          (``'mse'``, ``'huber'``, or ``'smooth_l1'``).
        - ``huber_beta`` (float or dict, default ``0.1``): Transition threshold
          ``beta`` for ``SmoothL1Loss`` (scalar or per-key mapping).
        - ``uncertainty_weighting`` (bool, default ``False``): If ``True``,
          learn per-task log-variances ``s_i`` and minimize
          ``0.5 * exp(-s_i) * L_i + 0.5 * s_i`` (Kendall et al., 2018).
        - ``log_var_clamp`` (tuple of float, default ``(-6.0, 6.0)``): Clamp
          range ``(min, max)`` applied to learnable log-variances for
          numerical stability.
    kwargs : dict
        Additional keyword arguments.
    """
    _IDENTIFIER = "CELossMSEDict"
    _REQUIRED_ARGS = ['keys']
    _OPTIONAL_ARGS = {
        'weights': None,
        'reduction': 'mean',
        'accumulation': 'sum',
        'loss_type': 'mse',
        'huber_beta': 0.1,
        'uncertainty_weighting': False,
        'log_var_clamp': (-6.0, 6.0),
    }

    def __init__(
        self,
        args: Dict[str, Any] = None,
        **kwargs,
    ) -> None:
        super().__init__(args, **kwargs)
        if self.weights is None:
            self.weights = [1.0] * len(self.keys)

        if len(self.keys) != len(self.weights):
            self.raise_error(
                f"Keys {self.keys} and weights {self.weights} must be of same length."
            )

        loss_type = str(self.loss_type).strip().lower()
        if loss_type == 'mse':
            self.loss_fn = torch.nn.MSELoss(reduction=self.reduction)
            self._per_key_loss_fns = {key: self.loss_fn for key in self.keys}
        elif loss_type in ('huber', 'smooth_l1'):
            self._per_key_loss_fns = {}
            for key in self.keys:
                if isinstance(self.huber_beta, dict):
                    beta = float(self.huber_beta.get(key, 0.1))
                else:
                    beta = float(self.huber_beta)
                self._per_key_loss_fns[key] = torch.nn.SmoothL1Loss(
                    reduction=self.reduction,
                    beta=beta,
                )
            self.loss_fn = next(iter(self._per_key_loss_fns.values()))
        else:
            self.raise_error(
                f"Unsupported loss_type '{self.loss_type}'. "
                "Expected 'mse', 'huber', or 'smooth_l1'."
            )

        if self.uncertainty_weighting:
            self.log_vars = torch.nn.Parameter(
                torch.zeros(len(self.keys), dtype=TENSOR_PRECISION)
            )
        else:
            self.log_vars = None

    def forward(
        self,
        inp: torch.Tensor,
        latent: torch.Tensor,
        output: dict,
        labels: dict,
        meta: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute the dictionary reconstruction loss.

        Parameters
        ----------
        inp : torch.Tensor
            Original input (unused).
        latent : torch.Tensor
            Latent encoding (unused).
        output : dict
            Dictionary of predicted tensors.
        labels : dict
            Dictionary of target tensors.
        meta : dict
            Metadata (unused).

        Returns
        -------
        tuple
            ``(aggregated_loss, dict_of_individual_losses)``. When
            ``uncertainty_weighting`` is enabled, the logged dictionary also
            includes per-key effective precision weights under ``w_<key>``.
        """
        logged_losses: Dict[str, torch.Tensor] = {}
        terms = []
        lo, hi = self.log_var_clamp

        for idx, (key, weight) in enumerate(zip(self.keys, self.weights)):
            out_t = output[key]
            lbl_t = labels[key]
            loss_fn = self._per_key_loss_fns[key]

            has_valid = True
            if torch.isnan(lbl_t).any():
                valid = ~torch.isnan(lbl_t)
                if valid.any():
                    raw_loss = loss_fn(out_t[valid], lbl_t[valid])
                else:
                    # Preserve autograd connectivity and avoid NaN * 0 = NaN on padded outputs
                    raw_loss = (
                        torch.nan_to_num(
                            out_t, nan=0.0, posinf=0.0, neginf=0.0
                        ).sum()
                        * 0.0
                    )
                    has_valid = False
            else:
                raw_loss = loss_fn(out_t, lbl_t)

            if self.uncertainty_weighting and self.log_vars is not None:
                log_var = torch.clamp(
                    self.log_vars[idx].to(
                        device=raw_loss.device, dtype=raw_loss.dtype
                    ),
                    min=float(lo),
                    max=float(hi),
                )
                precision = 0.5 * torch.exp(-log_var)
                if has_valid:
                    term = precision * raw_loss * weight + 0.5 * log_var
                else:
                    term = raw_loss + (
                        self.log_vars[idx].to(
                            device=raw_loss.device, dtype=raw_loss.dtype
                        )
                        * 0.0
                    )
                terms.append(term)
                logged_losses[key] = raw_loss.detach()
                logged_losses[f"w_{key}"] = precision.detach()
            else:
                weighted = raw_loss * weight
                terms.append(weighted)
                logged_losses[key] = weighted.detach()

        if self.accumulation == 'sum':
            loss = sum(terms)
        elif self.accumulation == 'mean':
            loss = sum(terms) / len(terms)
        else:
            self.raise_error(
                f"Accumulation type '{self.accumulation}' is not recognized."
            )

        return loss, logged_losses

