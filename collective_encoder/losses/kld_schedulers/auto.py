import math

import pytorch_lightning as pl
import torch

from .base import KLDSchedulerBase


class KLDAutoScheduler(KLDSchedulerBase):
    """
    Adaptive KLD scheduler driven by a monitored validation metric.

    Automatically adjusts the scheduled maximum KLD value at the end of each
    validation epoch based on ``monitor_metric`` (e.g., validation
    reconstruction loss). While the monitored metric improves (decreases), the
    current KLD maximum is held constant. When the metric stops improving, the
    KLD maximum is scaled by ``1.0 + increase_factor`` up to ``kld_max``.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary supporting the following optional keys:

        - ``kld_initial`` (float, default ``0.0``): Initial maximum KLD value
          (must be ``>= 0``).
        - ``kld_max`` (float, default ``1.0``): Upper bound on the scheduled
          maximum KLD value (must be ``> 0``).
        - ``increase_factor`` (float, default ``0.1``): Relative multiplicative
          increase applied when the monitored metric fails to improve (must be
          ``> 0``).
        - ``monitor_metric`` (str, default ``"val_rec_loss"``): Name of the
          metric in ``plmodule.trainer.callback_metrics`` to monitor.
    **kwargs
        Additional keyword arguments forwarded to ``KLDSchedulerBase``.

    Raises
    ------
    ValueError
        If ``kld_initial < 0``, ``kld_max <= 0``, ``increase_factor <= 0``, or
        if ``monitor_metric`` is missing from callback metrics at validation
        epoch end.
    """

    _IDENTIFIER = "KLDAutoScheduler"
    _OPTIONAL_ARGS = {
        "kld_initial": 0.0,
        "kld_max":1.0,
        "increase_factor": 0.1,
        "monitor_metric": "val_rec_loss",
    }

    def __init__(
        self,
        args,
        **kwargs
    ):
        super().__init__(args=args, **kwargs)
        self.value = self.kld_initial
        self.prev_metric = float('inf')

        if self.kld_initial < 0 or self.kld_max <= 0:
            self.raise_error("kld_initial must be >= 0 and kld_max must be > 0")
        if self.increase_factor <= 0:
            self.raise_error("increase_factor must be > 0")

    def get_kld_max(self) -> float:
        return self.value

    def on_validation_epoch_end(self, plmodule: pl.LightningModule):
        if plmodule is None:
            return
        if "_trainer" in getattr(plmodule, "__dict__", {}) or isinstance(
            plmodule, pl.LightningModule
        ):
            trainer = getattr(plmodule, "_trainer", None)
        else:
            try:
                trainer = getattr(plmodule, "trainer", None)
            except RuntimeError:
                trainer = None
        if trainer is None or getattr(trainer, "sanity_checking", False):
            return

        monitor_metric = self.monitor_metric

        metric_value = trainer.callback_metrics.get(monitor_metric)
        if metric_value is None:
            self.raise_error(
                f"Monitor metric '{monitor_metric}' not found in callback metrics. "
                f" Found metrics: {list(trainer.callback_metrics.keys())}. "
            )
        if isinstance(metric_value, torch.Tensor):
            metric_scalar = float(metric_value.detach().item())
        else:
            metric_scalar = float(metric_value)

        if not math.isfinite(metric_scalar):
            self.log_warn(
                f"Validation metric '{monitor_metric}' is non-finite "
                f"({metric_scalar}); skipping KLDAutoScheduler update."
            )
            return

        if metric_scalar < self.prev_metric:
            self.prev_metric = metric_scalar
        else:
            if self.value == 0.0:
                new_val = self.kld_max * self.increase_factor
            else:
                new_val = self.value * (1.0 + self.increase_factor)
            self.value = min(self.kld_max, new_val)
            if self.value != self.kld_max:
                self.log_info(
                    f"Validation metric '{monitor_metric}' did not improve "
                    f"(current: {metric_scalar:.4f}, best: {self.prev_metric:.4f}). "
                    f"Increasing kld_max to {self.value:.4f} for next epoch."
                )

    def state_dict(self) -> dict:
        return {
            "value": float(self.value),
            "prev_metric": float(self.prev_metric),
        }

    def load_state_dict(self, state: dict) -> None:
        if "value" in state:
            self.value = float(state["value"])
        if "prev_metric" in state:
            self.prev_metric = float(state["prev_metric"])

