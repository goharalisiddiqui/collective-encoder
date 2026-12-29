from abc import ABC
from typing import Any, Dict

import pytorch_lightning as pl
import torch

from collective_encoder.losses.mse import CELossMSE
from collective_encoder.metrics.mae import CEMetricMAE
from collective_encoder.models.base import CEModelBase


class CENetBase(CEModelBase, pl.LightningModule, ABC):
    """Shared PyTorch Lightning + CEModelBase base for all neural network models.

    Provides unified optimizer configuration, LR-scheduler setup, training-start
    logging, gradient-based training/validation/testing steps, and loss aggregation.

    Subclasses must implement:
        - ``get_norm_len() -> int``
        - ``_normalize(x)``
        - ``_denormalize(x)``

    Subclasses may override:
        - ``_build_optimizer()``
        - ``_validate_norm_sizes(Mean, Range)``
        - ``print_hparams()``
    """

    _OPTIONAL_ARGS = CEModelBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "lrate": 1e-3,
        "weight_decay": 0.0,
        "optimizer": "Adam",
        "optimizer_args": None,
        "lr_warmup": False,
        "lr_warmup_args": None,
        "lr_scheduler": None,
        "lr_scheduler_args": None,
    })

    def __init__(self, args: Dict[str, Any] = None, **kwargs) -> None:
        """
        Initialize the neural network base model, default loss, and default metric.

        Initializes :class:`pytorch_lightning.LightningModule` and
        :class:`CEModelBase`, and configures a default MSE reconstruction loss
        (``self.losses["loss"]``) and MAE metric (``self.metrics["mae"]``).

        Parameters
        ----------
        args : dict of str to Any, optional
            Model configuration dictionary. Optional keys added by this class
            include ``lrate``, ``weight_decay``, ``lr_scheduler``, and
            ``lr_scheduler_args``.
        **kwargs
            Additional runtime keyword arguments forwarded to
            :class:`CEModelBase`, default loss, and default metric constructors.
        """
        pl.LightningModule.__init__(self)
        CEModelBase.__init__(self, args=args, **kwargs)

        self.losses = torch.nn.ModuleDict({
            "loss": CELossMSE({}, **kwargs),
        })
        self.metrics = {
            "mae": CEMetricMAE({}, **kwargs),
        }

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "losses":
            if isinstance(value, dict) and not isinstance(value, torch.nn.ModuleDict):
                if all(isinstance(v, torch.nn.Module) for v in value.values()):
                    value = torch.nn.ModuleDict(value)
                elif "_modules" in self.__dict__:
                    self._modules.pop("losses", None)
            elif not isinstance(value, torch.nn.Module) and "_modules" in self.__dict__:
                self._modules.pop("losses", None)
        super().__setattr__(name, value)

    # ------------------------------------------------------------------
    # Optimizer and Scheduler Configuration
    # ------------------------------------------------------------------

    def _get_train_params(self):
        """
        Collect all learnable parameters from the model and its loss modules.

        Deduplicates parameters by object identity so loss modules that are
        also registered as ``nn.Module`` children are included only once.

        Returns
        -------
        list of torch.nn.Parameter
            Combined list of unique parameters from ``self.parameters()`` and
            every loss object in ``self.losses``.
        """
        params = []
        seen = set()
        for param in self.parameters():
            if id(param) not in seen:
                seen.add(id(param))
                params.append(param)
        for loss in self.losses.values():
            if isinstance(loss, torch.nn.Module):
                for param in loss.parameters():
                    if id(param) not in seen:
                        seen.add(id(param))
                        params.append(param)
        return params

    def _get_param_groups(self):
        """
        Split trainable parameters into weight-decayed and non-decayed groups.

        Parameters from normalization layers, embeddings, 1-D tensors (such as
        biases and scale factors), and learnable loss parameters (such as
        homoscedastic uncertainty log-variances) are assigned
        ``weight_decay=0.0``; all remaining parameters use ``self.weight_decay``.

        Returns
        -------
        list of dict
            Parameter group dictionaries suitable for PyTorch optimizers.
        """
        no_decay_ids = set()
        for loss in self.losses.values():
            if isinstance(loss, torch.nn.Module):
                for param in loss.parameters():
                    no_decay_ids.add(id(param))

        for module in self.modules():
            mod_name = type(module).__name__
            if isinstance(
                module,
                (
                    torch.nn.Embedding,
                    torch.nn.BatchNorm1d,
                    torch.nn.BatchNorm2d,
                    torch.nn.BatchNorm3d,
                    torch.nn.LayerNorm,
                    torch.nn.GroupNorm,
                ),
            ) or "Norm" in mod_name:
                for param in module.parameters(recurse=False):
                    no_decay_ids.add(id(param))

        decay_params = []
        no_decay_params = []
        for param in self._get_train_params():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or id(param) in no_decay_ids:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        groups = []
        if decay_params:
            groups.append(
                {"params": decay_params, "weight_decay": self.weight_decay}
            )
        if no_decay_params:
            groups.append({"params": no_decay_params, "weight_decay": 0.0})
        return groups

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """
        Construct the PyTorch optimizer for training.

        Resolves ``self.optimizer`` from ``torch.optim`` (default ``"Adam"``)
        and forwards ``self.lrate``, ``self.weight_decay``, and any extra
        ``self.optimizer_args``. When using ``"AdamW"`` with positive
        ``self.weight_decay``, automatically excludes biases, normalization
        layers, embeddings, and learnable loss parameters from weight decay via
        :meth:`_get_param_groups`.

        Returns
        -------
        torch.optim.Optimizer
            Configured optimizer instance.

        Raises
        ------
        ValueError
            If ``self.optimizer`` is not found in ``torch.optim`` or
            initialization fails.
        """
        opt_name = self.optimizer or "Adam"
        if not isinstance(opt_name, str) or not hasattr(torch.optim, opt_name):
            self.raise_error(
                f"Optimizer '{opt_name}' not found in torch.optim."
            )
        opt_cls = getattr(torch.optim, opt_name)
        opt_kwargs = dict(self.optimizer_args or {})

        if opt_name == "AdamW" and self.weight_decay > 0.0:
            params = self._get_param_groups()
            opt_kwargs.setdefault("lr", self.lrate)
            try:
                return opt_cls(params, **opt_kwargs)
            except Exception as e:
                self.raise_error(
                    f"Failed to initialize optimizer '{opt_name}' with args "
                    f"{opt_kwargs}: {e}"
                )

        opt_kwargs.setdefault("lr", self.lrate)
        opt_kwargs.setdefault("weight_decay", self.weight_decay)
        try:
            return opt_cls(self._get_train_params(), **opt_kwargs)
        except Exception as e:
            self.raise_error(
                f"Failed to initialize optimizer '{opt_name}' with args "
                f"{opt_kwargs}: {e}"
            )

    def _has_lr_scheduler(self) -> bool:
        """
        Check whether a learning rate scheduler is configured.

        Returns
        -------
        bool
            ``True`` when ``self.lr_scheduler`` specifies an active scheduler name.
        """
        if self.lr_scheduler is None or self.lr_scheduler is False:
            return False
        if isinstance(self.lr_scheduler, str) and self.lr_scheduler.strip().lower() in (
            "",
            "none",
            "null",
            "false",
        ):
            return False
        return True

    def configure_optimizers(self):
        """
        Configure the PyTorch optimizer and optional learning rate scheduler.

        Searches ``torch.optim.lr_scheduler`` for the scheduler class named by
        ``self.lr_scheduler``. Extracts optional ``frequency`` (default ``1``),
        ``metric`` (default ``"val_loss"``), and ``interval`` (default
        ``"epoch"``) from ``self.lr_scheduler_args`` for PyTorch Lightning's
        scheduler configuration dictionary. When ``self.lr_warmup`` is ``True``,
        reads ``epochs`` and ``start_factor`` (default ``0.01``) from
        ``self.lr_warmup_args`` and prepends a linear warmup via
        :class:`torch.optim.lr_scheduler.LinearLR` composed with the primary
        scheduler using :class:`torch.optim.lr_scheduler.SequentialLR`.

        Returns
        -------
        torch.optim.Optimizer or dict
            The optimizer alone when neither ``lr_scheduler`` nor ``lr_warmup``
            is enabled, or a PyTorch Lightning optimizer/lr_scheduler
            configuration dictionary.

        Raises
        ------
        ValueError
            If ``lr_warmup`` is enabled with invalid ``epochs``, if the
            scheduler class is not found in ``torch.optim.lr_scheduler``, or if
            scheduler initialization fails.
        """
        optimizer = self._build_optimizer()
        has_scheduler = self._has_lr_scheduler()
        use_warmup = bool(self.lr_warmup)
        warmup_epochs = 0
        warmup_start_factor = 0.01

        if use_warmup:
            warmup_args = dict(self.lr_warmup_args or {})
            warmup_epochs = int(warmup_args.get("epochs", 0))
            warmup_start_factor = float(warmup_args.get("start_factor", 0.01))
            if warmup_epochs <= 0:
                self.raise_error(
                    "lr_warmup is enabled but lr_warmup_args['epochs'] must be > 0."
                )

        if not has_scheduler and not use_warmup:
            return optimizer

        sched_kwargs = dict(self.lr_scheduler_args or {})
        frequency = sched_kwargs.pop("frequency", 1)
        metric = sched_kwargs.pop("metric", "val_loss")
        interval = sched_kwargs.pop("interval", "epoch")

        if not has_scheduler:
            scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=warmup_start_factor,
                total_iters=warmup_epochs,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": interval,
                    "frequency": frequency,
                },
            }

        if not isinstance(self.lr_scheduler, str) or not hasattr(
            torch.optim.lr_scheduler, self.lr_scheduler
        ):
            self.raise_error(
                f"Learning rate scheduler '{self.lr_scheduler}' not found in "
                f"torch.optim.lr_scheduler."
            )
        scheduler_cls = getattr(torch.optim.lr_scheduler, self.lr_scheduler)

        try:
            main_scheduler = scheduler_cls(optimizer, **sched_kwargs)
        except Exception as e:
            self.raise_error(
                f"Failed to initialize learning rate scheduler "
                f"'{self.lr_scheduler}' with args {sched_kwargs}: {e}"
            )

        if use_warmup:
            if isinstance(
                main_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                self.log_warn(
                    "lr_warmup cannot be wrapped with ReduceLROnPlateau via "
                    "SequentialLR; ignoring warmup.",
                    once=True,
                )
                scheduler = main_scheduler
            else:
                warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=warmup_start_factor,
                    total_iters=warmup_epochs,
                )
                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    optimizer,
                    schedulers=[warmup_scheduler, main_scheduler],
                    milestones=[warmup_epochs],
                )
        else:
            scheduler = main_scheduler

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": metric,
                "interval": interval,
                "frequency": frequency,
            },
        }

    # ------------------------------------------------------------------
    # Training Lifecycle
    # ------------------------------------------------------------------

    def on_train_start(self) -> None:
        """
        Log optimization settings and model hyperparameters when training starts.

        PyTorch Lightning lifecycle hook that prints the learning rate, weight
        decay, normalization flag, latent export settings, output directory,
        learning rate scheduler configuration, and delegates model-specific
        hyperparameter logging to :meth:`print_hparams`.
        """
        self.log_msg("==================================")
        self.log_msg(f"Starting training {type(self).__name__} module")
        self.log_msg("==================================")
        self.log_msg("[Optimization Settings]")
        self.log_msg(f"  Optimizer          = {self.optimizer}")
        self.log_msg(f"  Learning rate      = {self.lrate}")
        self.log_msg(f"  l2 regularization  = {self.weight_decay}")
        self.log_msg(f"  norm_in            = {self.normIn}")
        self.log_msg(f"  export_latent      = {self.export_latent}")
        self.log_msg(f"  output_directory   = {self.output_directory}")
        if self._has_lr_scheduler():
            extra = self.lr_scheduler_args or {}
            self.log_msg(f"  LR scheduler       = {self.lr_scheduler} {extra}")
        else:
            self.log_msg("  LR scheduler       = Disabled")
        if self.lr_warmup:
            self.log_msg(
                f"  LR warmup          = Enabled {self.lr_warmup_args or {}}"
            )
        else:
            self.log_msg("  LR warmup          = Disabled")
        trainer = getattr(self, "_trainer", None)
        if trainer is not None:
            self.log_msg(f"  Precision          = {trainer.precision} (model_dtype={self._get_model_dtype()})")
            self.log_msg(f"  Accumulate grads   = {trainer.accumulate_grad_batches}")
            dm = getattr(trainer, "datamodule", None)
            if dm is not None and int(getattr(dm, "lag", 0) or 0) > 0:
                self.log_msg(
                    f"  Time-lag (frames)  = {int(dm.lag)} "
                    f"(symmetric_lag={bool(getattr(dm, 'symmetric_lag', False))})"
                )
        self.log_msg("[Hyperparameters]")
        self.print_hparams()
        self.log_msg("==================================")

    def print_hparams(self) -> None:
        """
        Log model-specific hyperparameters at the start of training.

        No-op hook intended to be overridden by subclasses to print
        architecture-specific settings during :meth:`on_train_start`.
        """
        pass

    # ------------------------------------------------------------------
    # PyTorch Lightning Step Hooks
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        """
        Execute a single training step.

        Parameters
        ----------
        batch : tuple or list
            Batch of ``(data, labels)`` yielded by the training dataloader.
        batch_idx : int
            Index of the current batch within the training epoch.

        Returns
        -------
        torch.Tensor
            Aggregated scalar training loss for backpropagation.
        """
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx) -> torch.Tensor:
        """
        Execute a single validation step.

        Parameters
        ----------
        batch : tuple or list
            Batch of ``(data, labels)`` yielded by the validation dataloader.
        batch_idx : int
            Index of the current batch within the validation epoch.

        Returns
        -------
        torch.Tensor
            Aggregated scalar validation loss.
        """
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx) -> torch.Tensor:
        """
        Execute a single test step.

        Parameters
        ----------
        batch : tuple or list
            Batch of ``(data, labels)`` yielded by the test dataloader.
        batch_idx : int
            Index of the current batch within the test loop.

        Returns
        -------
        torch.Tensor
            Scalar test MAE metric (or a zero tensor if ``"mae"`` is absent).
        """
        return self._step(batch, "test")

    def predict_step(self, batch, batch_idx, dataloader_idx: int = 0):
        """
        Execute a single prediction step by running :meth:`forward` on the batch.

        Parameters
        ----------
        batch : Any
            Input batch yielded by the prediction dataloader.
        batch_idx : int
            Index of the current batch.
        dataloader_idx : int, optional
            Index of the prediction dataloader when multiple dataloaders are
            used, by default ``0``.

        Returns
        -------
        tuple
            Forward pass output ``(output_tensor, latent_tensor, metadata_dict)``.
        """
        if isinstance(batch, (tuple, list)) and len(batch) in (2, 3):
            data, _, _ = self._unpack_batch(batch)
        else:
            data = batch
        target_dtype = self._get_model_dtype()
        if isinstance(target_dtype, torch.dtype) and target_dtype.is_floating_point:
            data = self._cast_floating_tensors(data, target_dtype)
        return self.forward(data)

    def extra_training_step(self, inp, latent, output, labels, meta, losses):
        """
        Optional hook to modify or augment computed losses before aggregation.

        Called during ``"train"`` and ``"val"`` stages in :meth:`_step` after
        evaluating ``self.losses`` and before calling :meth:`aggregate_losses`.

        Parameters
        ----------
        inp : torch.Tensor or torch_geometric.data.Data
            Normalized input batch.
        latent : torch.Tensor
            Latent representation tensor returned by :meth:`forward`.
        output : torch.Tensor or None
            Model output tensor returned by :meth:`forward`.
        labels : torch.Tensor or dict
            Target labels for the batch.
        meta : dict of str to Any
            Metadata dictionary populated by the forward pass, metrics, and
            losses.
        losses : dict of str to torch.Tensor
            Dictionary of individual loss terms computed from ``self.losses``.

        Returns
        -------
        dict of str to torch.Tensor
            Updated dictionary of loss terms to be aggregated.
        """
        return losses

    @staticmethod
    def _cast_floating_tensors(obj: Any, target_dtype: torch.dtype) -> Any:
        """
        Recursively cast floating-point tensors in ``obj`` to ``target_dtype``.

        Handles plain :class:`torch.Tensor`, nested ``dict``/``list``/``tuple``,
        and PyTorch Geometric ``Data``/``Batch`` objects while leaving integer
        and boolean tensors (and tensors already matching ``target_dtype``)
        untouched.

        Parameters
        ----------
        obj : Any
            Input tensor, container, or graph batch object.
        target_dtype : torch.dtype
            Target floating-point dtype matching the model parameters.

        Returns
        -------
        Any
            Structure with floating-point tensors aligned to ``target_dtype``.
        """
        if isinstance(obj, torch.Tensor):
            if obj.is_floating_point() and obj.dtype != target_dtype:
                return obj.to(dtype=target_dtype)
            return obj
        if isinstance(obj, dict):
            changed = False
            out = {}
            for k, v in obj.items():
                cast_v = CENetBase._cast_floating_tensors(v, target_dtype)
                if cast_v is not v:
                    changed = True
                out[k] = cast_v
            return out if changed else obj
        if isinstance(obj, tuple):
            items = tuple(
                CENetBase._cast_floating_tensors(v, target_dtype) for v in obj
            )
            return items if any(a is not b for a, b in zip(items, obj)) else obj
        if isinstance(obj, list):
            items = [
                CENetBase._cast_floating_tensors(v, target_dtype) for v in obj
            ]
            return items if any(a is not b for a, b in zip(items, obj)) else obj
        if hasattr(obj, "apply") and hasattr(obj, "keys") and callable(obj.apply):
            # PyTorch Geometric Data / Batch objects
            needs_cast = False
            for key in obj.keys():
                val = obj[key]
                if (
                    isinstance(val, torch.Tensor)
                    and val.is_floating_point()
                    and val.dtype != target_dtype
                ):
                    needs_cast = True
                    break
            if needs_cast:
                return obj.apply(
                    lambda t: (
                        t.to(dtype=target_dtype)
                        if isinstance(t, torch.Tensor)
                        and t.is_floating_point()
                        and t.dtype != target_dtype
                        else t
                    )
                )
        return obj

    def _step(self, batch, stage: str) -> torch.Tensor:
        """
        Shared forward, metric evaluation, loss aggregation, and logging routine.

        Unpacks ``batch``, aligns floating-point tensor dtypes with ``self.dtype``,
        runs :meth:`forward`, normalizes inputs, evaluates metrics under
        ``torch.no_grad()``, and either dispatches test plotters (for
        ``stage == "test"``) or evaluates and aggregates losses (for
        ``"train"`` and ``"val"``).

        Parameters
        ----------
        batch : tuple or list
            Two-element batch of ``(data, labels)``.
        stage : str
            Execution stage name (``"train"``, ``"val"``, or ``"test"``).

        Returns
        -------
        torch.Tensor
            Scalar test MAE metric during ``"test"``, or aggregated scalar loss
            during ``"train"`` and ``"val"``.
        """
        data, labels, target = self._unpack_batch(batch)
        is_lagged = target is not data
        target_dtype = self._get_model_dtype()
        if isinstance(target_dtype, torch.dtype) and target_dtype.is_floating_point:
            data = self._cast_floating_tensors(data, target_dtype)
            labels = self._cast_floating_tensors(labels, target_dtype)
            target = self._cast_floating_tensors(target, target_dtype) if is_lagged else data
        output, latent, meta = self(data)
        if is_lagged:
            meta["target"] = target
            meta["target_norm"] = self.normalize(target) if self.normIn else target
        labels = self._align_targets(output, labels, meta, stage=stage)
        trainer = getattr(self, "_trainer", None)
        dm = getattr(trainer, "datamodule", None) if trainer is not None else None
        if dm is not None:
            if stage == "val":
                batch_size = getattr(dm, "val_batch_size", None) or getattr(dm, "batch_size", None)
            elif stage == "test":
                batch_size = getattr(dm, "test_batch_size", None) or getattr(dm, "batch_size", None)
            else:
                batch_size = getattr(dm, "batch_size", None)
        else:
            batch_size = None

        with torch.no_grad():
            metrics = self.metrics if stage in ["train", "val"] else self.test_metrics
            metrics = self._multiple_calculate(data, latent, output, labels, meta,
                                        metrics, stage, batch_size)

        if stage == "test":
            if len(self.test_plotters) > 0:
                self._plot_test_batch(data, latent, output, labels, meta)
            return metrics.get("mae", torch.tensor(0.0, device=self.device, dtype=target_dtype))

        losses = self._multiple_calculate(data, latent, output, labels, meta,
                                        self.losses, stage, batch_size)
        losses = self.extra_training_step(data, latent, output, labels, meta, losses)
        loss = self.aggregate_losses(losses)
        if "loss" not in self.losses and trainer is not None:
            self.log(f"{stage}_loss", loss.detach(), prog_bar=(stage == "train"),
                    on_step=(stage == "train"), on_epoch=True, batch_size=batch_size)
        return loss

    def on_test_start(self):
        """
        Initialize registered test plotters at the start of the Lightning test loop.
        """
        self._plot_test_start()

    def on_test_end(self):
        """
        Finalize registered test plotters at the end of the Lightning test loop.
        """
        self._plot_test_finish()

    def aggregate_losses(self, losses: dict) -> torch.Tensor:
        """
        Combine individual loss terms into a single scalar optimization objective.

        Parameters
        ----------
        losses : dict of str to torch.Tensor
            Mapping of loss names to scalar loss tensors.

        Returns
        -------
        torch.Tensor
            Sum of all loss tensor values in ``losses``.
        """
        return torch.sum(torch.stack(list(losses.values())))
