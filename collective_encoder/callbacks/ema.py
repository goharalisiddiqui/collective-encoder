"""Exponential Moving Average (EMA) callback for PyTorch Lightning."""

import contextlib
from typing import Any, Dict, Iterator, Tuple

import pytorch_lightning as pl
import torch


class EMACallback(pl.Callback):
    """Maintain an exponential moving average of trainable model weights.

    Shadow weights are updated after each optimization step (once
    ``warmup_steps`` have elapsed) using a ramp-up decay factor
    ``min(decay, (1 + n) / (10 + n))``. Shadow weights are swapped into the
    model during validation, testing, and prediction, and restored afterward so
    gradient updates always proceed on the online parameters. When saving a
    checkpoint, EMA weights are written into ``checkpoint["state_dict"]`` and
    the EMA tracker state is stored under ``checkpoint["ema_state"]``.

    Parameters
    ----------
    decay : float, optional
        Target exponential moving average decay factor in ``(0, 1)``, by
        default ``0.995``.
    warmup_steps : int, optional
        Number of initial training batches during which shadow parameters track
        the online weights directly before exponential smoothing begins, by
        default ``0``.
    update_every : int, optional
        Apply an EMA update once every ``update_every`` steps after warmup, by
        default ``1``.

    Raises
    ------
    ValueError
        If ``decay`` is outside ``(0, 1)``, ``warmup_steps < 0``, or
        ``update_every < 1``.
    """

    def __init__(
        self,
        decay: float = 0.995,
        warmup_steps: int = 0,
        update_every: int = 1,
    ) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}.")
        if warmup_steps < 0:
            raise ValueError(
                f"EMA warmup_steps must be >= 0, got {warmup_steps}."
            )
        if update_every < 1:
            raise ValueError(
                f"EMA update_every must be >= 1, got {update_every}."
            )
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.update_every = int(update_every)
        self._shadow_params: Dict[str, torch.Tensor] = {}
        self._backup_params: Dict[str, torch.Tensor] = {}
        self._step: int = 0
        self._last_global_step: int = -1
        self._swapped: bool = False

    @staticmethod
    def _iter_tracked_params(
        pl_module: pl.LightningModule,
    ) -> Iterator[Tuple[str, torch.nn.Parameter]]:
        """Yield ``(name, param)`` pairs for trainable floating-point parameters.

        Parameters
        ----------
        pl_module : pytorch_lightning.LightningModule
            Model whose parameters should be inspected.

        Yields
        ------
        tuple of (str, torch.nn.Parameter)
            Parameter name and tensor for each parameter with
            ``requires_grad=True`` and a floating-point dtype.
        """
        for name, param in pl_module.named_parameters():
            if param.requires_grad and param.is_floating_point():
                yield name, param

    def _init_shadow_params(self, pl_module: pl.LightningModule) -> None:
        """Initialize shadow parameter copies from ``pl_module``.

        Parameters
        ----------
        pl_module : pytorch_lightning.LightningModule
            Model whose current weights seed any missing shadow entries.
        """
        for name, param in self._iter_tracked_params(pl_module):
            if name not in self._shadow_params:
                self._shadow_params[name] = param.detach().clone()

    def _swap_to_ema(self, pl_module: pl.LightningModule) -> None:
        """Swap EMA shadow weights into ``pl_module``, backing up online weights.

        Parameters
        ----------
        pl_module : pytorch_lightning.LightningModule
            Model whose parameters will be replaced with EMA shadow weights.
        """
        if self._swapped or not self._shadow_params:
            return
        self._backup_params = {}
        with torch.no_grad():
            for name, param in self._iter_tracked_params(pl_module):
                if name in self._shadow_params:
                    self._backup_params[name] = param.detach().clone()
                    shadow = self._shadow_params[name].to(
                        device=param.device, dtype=param.dtype
                    )
                    self._shadow_params[name] = shadow
                    param.data.copy_(shadow)
        self._swapped = True

    def _restore_from_backup(self, pl_module: pl.LightningModule) -> None:
        """Restore previously backed-up online weights into ``pl_module``.

        Parameters
        ----------
        pl_module : pytorch_lightning.LightningModule
            Model whose online weights should be restored.
        """
        if not self._swapped:
            return
        with torch.no_grad():
            for name, param in self._iter_tracked_params(pl_module):
                if name in self._backup_params:
                    param.data.copy_(
                        self._backup_params[name].to(
                            device=param.device, dtype=param.dtype
                        )
                    )
        self._backup_params = {}
        self._swapped = False

    @contextlib.contextmanager
    def use_ema_weights(
        self, pl_module: pl.LightningModule
    ) -> Iterator[pl.LightningModule]:
        """
        Context manager that temporarily swaps EMA shadow weights into
        ``pl_module`` and restores the original online weights upon exit.

        Parameters
        ----------
        pl_module : pytorch_lightning.LightningModule
            Model whose parameters should temporarily hold EMA shadow weights.

        Yields
        ------
        pytorch_lightning.LightningModule
            The model with EMA shadow weights applied (if initialized).
        """
        already_swapped = self._swapped
        if not already_swapped:
            self._swap_to_ema(pl_module)
        try:
            yield pl_module
        finally:
            if not already_swapped:
                self._restore_from_backup(pl_module)

    def on_fit_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Ensure shadow weights are initialized before training begins."""
        self._init_shadow_params(pl_module)
        if trainer is not None:
            cur_step = getattr(trainer, "global_step", None)
            if isinstance(cur_step, int):
                self._last_global_step = cur_step

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Update EMA shadow parameters once per optimizer step."""
        if not self._shadow_params:
            self._init_shadow_params(pl_module)

        if trainer is not None:
            cur_step = getattr(trainer, "global_step", None)
            if isinstance(cur_step, int):
                if cur_step == self._last_global_step:
                    return
                self._last_global_step = cur_step

        self._step += 1
        if self._step <= self.warmup_steps:
            with torch.no_grad():
                for name, param in self._iter_tracked_params(pl_module):
                    if name not in self._shadow_params:
                        self._shadow_params[name] = param.detach().clone()
                    else:
                        shadow = self._shadow_params[name].to(
                            device=param.device, dtype=param.dtype
                        )
                        shadow.copy_(param.detach())
                        self._shadow_params[name] = shadow
            return

        post_warmup = self._step - self.warmup_steps
        if post_warmup % self.update_every != 0:
            return

        num_updates = post_warmup // self.update_every
        eff_decay = min(self.decay, (1.0 + num_updates) / (10.0 + num_updates))
        one_minus_decay = 1.0 - eff_decay

        with torch.no_grad():
            for name, param in self._iter_tracked_params(pl_module):
                if name not in self._shadow_params:
                    self._shadow_params[name] = param.detach().clone()
                else:
                    shadow = self._shadow_params[name].to(
                        device=param.device, dtype=param.dtype
                    )
                    shadow.lerp_(param.detach(), one_minus_decay)
                    self._shadow_params[name] = shadow

    def on_validation_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Activate EMA weights prior to validation."""
        self._swap_to_ema(pl_module)

    def on_validation_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Restore online weights after validation completes."""
        self._restore_from_backup(pl_module)

    def on_test_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Activate EMA weights prior to testing."""
        self._swap_to_ema(pl_module)

    def on_test_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Restore online weights after testing completes."""
        self._restore_from_backup(pl_module)

    def on_predict_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Activate EMA weights prior to prediction."""
        self._swap_to_ema(pl_module)

    def on_predict_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        """Restore online weights after prediction completes."""
        self._restore_from_backup(pl_module)

    def on_save_checkpoint(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        checkpoint: Dict[str, Any],
    ) -> None:
        """Persist EMA tracker state and write EMA weights into the checkpoint."""
        online_params: Dict[str, torch.Tensor] = {}
        if self._swapped and self._backup_params:
            online_params = {
                name: tensor.detach().cpu().clone()
                for name, tensor in self._backup_params.items()
            }
        else:
            online_params = {
                name: param.detach().cpu().clone()
                for name, param in self._iter_tracked_params(pl_module)
            }
        checkpoint["ema_state"] = {
            "step": self._step,
            "last_global_step": self._last_global_step,
            "decay": self.decay,
            "warmup_steps": self.warmup_steps,
            "update_every": self.update_every,
            "shadow_params": {
                name: tensor.detach().cpu().clone()
                for name, tensor in self._shadow_params.items()
            },
            "online_params": online_params,
        }
        state_dict = checkpoint.get("state_dict")
        if self._shadow_params and isinstance(state_dict, dict):
            for name, shadow in self._shadow_params.items():
                if name in state_dict:
                    ref = state_dict[name]
                    state_dict[name] = shadow.to(
                        device=ref.device, dtype=ref.dtype
                    ).clone()

    def on_load_checkpoint(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        checkpoint: Dict[str, Any],
    ) -> None:
        """Restore EMA shadow weights, online weights, and step count from a checkpoint."""
        ema_state = checkpoint.get("ema_state")
        if not isinstance(ema_state, dict):
            return
        self._step = int(ema_state.get("step", 0))
        if "last_global_step" in ema_state:
            self._last_global_step = int(ema_state["last_global_step"])
        elif trainer is not None and isinstance(getattr(trainer, "global_step", None), int):
            self._last_global_step = int(trainer.global_step)
        shadow_params = ema_state.get("shadow_params", {})
        if isinstance(shadow_params, dict):
            self._shadow_params = {
                name: tensor.detach().clone()
                for name, tensor in shadow_params.items()
            }
        online_params = ema_state.get("online_params", {})
        if isinstance(online_params, dict) and online_params:
            with torch.no_grad():
                for name, param in self._iter_tracked_params(pl_module):
                    if name in online_params:
                        param.data.copy_(
                            online_params[name].to(
                                device=param.device, dtype=param.dtype
                            )
                        )
