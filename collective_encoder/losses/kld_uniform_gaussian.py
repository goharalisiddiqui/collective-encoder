from typing import Any, Dict, Tuple

import torch

from .base import CELossBase
from .kld_schedulers.resolver import KLDResolver

EPSILON = 1e-7


class CELossKLDUniformGaussian(CELossBase):
    """
    Standard KLD loss between a Gaussian encoder and a standard uniform Gaussian prior.

    Includes a capacity scheduler (beta-VAE type) to constrain the KLD penalty,
    supporting both one-sided hinge clamping, two-sided Burgess controlled
    capacity (``|KLD - C|``), and per-dimension free bits.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary. Optional keys:
        - ``mu_name`` (str, default 'mu_latent'): Key for latent mean in `meta`.
        - ``logvar_name`` (str, default 'logvar_latent'): Key for latent logvar in `meta`.
        - ``kld_max_type`` (str, default 'Fixed'): Type of KLD scheduling.
        - ``kld_max_scheduler_args`` (dict, optional): Arguments for the scheduler.
        - ``capacity_mode`` (str, default 'hinge'): How ``kld_max`` (capacity ``C``)
          is applied:
            - ``'hinge'``: zero out KLD penalty when ``mean_kld <= C`` (legacy default).
            - ``'burgess'`` (aliases ``'abs'``, ``'controlled'``): two-sided
              Burgess et al. (2018) capacity objective ``|mean_kld - C|``.
            - ``'free_bits'``: per-dimension threshold
              ``sum_i max(0, mean_kld_i - C)``.
        - ``log_per_dim_kld`` (bool, default True): Whether to include per-dimension
          mean KLD entries (``kld_ld1``, ``kld_ld2``, ...) in the returned metadata.
    kwargs : dict
        Additional keyword arguments.
    """
    _IDENTIFIER = "CELossKLDUniformGaussian"
    _VALID_CAPACITY_MODES = ("hinge", "burgess", "abs", "controlled", "free_bits")
    _OPTIONAL_ARGS = {
        'mu_name': 'mu_latent',
        'logvar_name': 'logvar_latent',
        "kld_max_type": 'Fixed',
        "kld_max_scheduler_args": None,
        "capacity_mode": 'hinge',
        "log_per_dim_kld": True,
    }

    def __init__(self,
                args: Dict[str, Any] = None,
                **kwargs) -> None:
        super().__init__(args, **kwargs)

        self.capacity_mode = str(self.capacity_mode).strip().lower()
        if self.capacity_mode not in self._VALID_CAPACITY_MODES:
            self.raise_error(
                f"Unsupported capacity_mode '{self.capacity_mode}'. "
                f"Expected one of {self._VALID_CAPACITY_MODES}."
            )

        self.kld_scheduler = KLDResolver(self.kld_max_type,
                                        self.kld_max_scheduler_args,
                                        **kwargs)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if hasattr(self.kld_scheduler, "state_dict"):
            for key, val in self.kld_scheduler.state_dict().items():
                destination[f"{prefix}kld_scheduler.{key}"] = torch.tensor(
                    val, dtype=torch.float64
                )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        sched_prefix = f"{prefix}kld_scheduler."
        sched_state: Dict[str, Any] = {}
        for key in list(state_dict.keys()):
            if key.startswith(sched_prefix):
                tensor_val = state_dict.pop(key)
                sched_state[key[len(sched_prefix) :]] = (
                    tensor_val.item()
                    if isinstance(tensor_val, torch.Tensor)
                    else tensor_val
                )
        if sched_state and hasattr(self.kld_scheduler, "load_state_dict"):
            self.kld_scheduler.load_state_dict(sched_state)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def on_validation_epoch_end(self, plmodule):
        """
        Hook called at the end of a validation epoch to update the KLD capacity scheduler.

        Parameters
        ----------
        plmodule : pytorch_lightning.LightningModule
            The parent Lightning module.
        """
        self.kld_scheduler.on_validation_epoch_end(plmodule)

    def kld_per_dim(self,
                inp: torch.Tensor,
                latent: torch.Tensor,
                output: torch.Tensor,
                labels: torch.Tensor,
                meta: Dict[str, torch.Tensor],
                ) -> torch.Tensor:
        """
        Compute per-sample, per-dimension analytical KLD against N(0, 1).

        Returns
        -------
        torch.Tensor
            A 2D tensor of shape ``(batch_size, latent_dim)``.
        """
        mu = meta[self.mu_name]
        logvar = meta[self.logvar_name]
        # KLD between univariate gaussian and standard normal N(0, 1):
        # https://stats.stackexchange.com/questions/7440/kl-divergence-between-two-univariate-gaussians
        return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())

    def kld(self,
                inp: torch.Tensor,
                latent: torch.Tensor,
                output: torch.Tensor,
                labels: torch.Tensor,
                meta: Dict[str, torch.Tensor],
                ) -> torch.Tensor:
        """
        Compute the analytical KLD between the encoded Gaussian and a standard N(0, I) prior.

        Parameters
        ----------
        inp : torch.Tensor
            Network input (unused).
        latent : torch.Tensor
            Sampled latent variables (unused here, purely analytical).
        output : torch.Tensor
            Network output (unused).
        labels : torch.Tensor
            Ground truth labels (unused).
        meta : dict
            Metadata containing ``mu_latent`` and ``logvar_latent``.

        Returns
        -------
        torch.Tensor
            A 1D tensor of KLD values for each batch sample.
        """
        return torch.sum(self.kld_per_dim(inp, latent, output, labels, meta), dim=1)

    def forward(self,
                inp: torch.Tensor,
                latent: torch.Tensor,
                output: torch.Tensor,
                labels: torch.Tensor,
                meta: Dict[str, torch.Tensor],
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute the total regularized KLD loss.

        Applies the configured capacity constraint (``hinge``, ``burgess``,
        or ``free_bits``) using the KLD capacity scheduler and logs total
        KLD, current capacity ``kld_max``, and optional per-dimension KLDs.

        Parameters
        ----------
        inp : torch.Tensor
            Network input.
        latent : torch.Tensor
            Latent representation.
        output : torch.Tensor
            Network output.
        labels : torch.Tensor
            Ground truth labels.
        meta : dict
            Metadata dictionary.

        Returns
        -------
        tuple
            (regularized_kld_loss, metric_dict).
        """
        uses_custom_kld = (
            type(self).kld is not CELossKLDUniformGaussian.kld
            and type(self).kld_per_dim is CELossKLDUniformGaussian.kld_per_dim
        )
        if uses_custom_kld:
            kld_vals = self.kld(inp, latent, output, labels, meta)
            raw_kld = torch.mean(kld_vals)
            per_dim_mean = None
        else:
            kld_dims = self.kld_per_dim(inp, latent, output, labels, meta)
            per_dim_mean = torch.mean(kld_dims, dim=0)
            raw_kld = torch.sum(per_dim_mean)
        kld_max = float(self.kld_scheduler.get_kld_max())

        out_meta: Dict[str, torch.Tensor] = {
            "kld": raw_kld.detach(),
            "kld_max": torch.tensor(kld_max, device=raw_kld.device, dtype=raw_kld.dtype),
        }
        if self.log_per_dim_kld and per_dim_mean is not None:
            for dim_idx in range(per_dim_mean.shape[0]):
                out_meta[f"kld_ld{dim_idx + 1}"] = per_dim_mean[dim_idx].detach()

        if self.capacity_mode in ("burgess", "abs", "controlled"):
            loss_reg = torch.abs(raw_kld - kld_max)
        elif self.capacity_mode == "free_bits":
            if per_dim_mean is not None:
                loss_reg = torch.sum(torch.clamp(per_dim_mean - kld_max, min=0.0))
            else:
                loss_reg = torch.clamp(raw_kld - kld_max, min=0.0)
        else:
            # Default 'hinge' mode (backward compatible)
            loss_reg = raw_kld
            if loss_reg <= kld_max:
                loss_reg = loss_reg * 0.0

        return loss_reg, out_meta
