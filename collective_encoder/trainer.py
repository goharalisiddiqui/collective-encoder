import contextlib
import copy
import inspect
import logging
import os
import shutil
from typing import Any, Dict, List, Optional

import numpy as np
import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks.lr_monitor import LearningRateMonitor
from pytorch_lightning.callbacks.model_checkpoint import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

import collective_encoder.ce_run_base as crb
from collective_encoder.callbacks import EMACallback
from collective_encoder.loggers import CSVPlotLogger

_log = logging.getLogger(__name__)

_SETTINGS = {
    'module': 'trainer',
}


def _setup_logger(config: dict, run_dir: str):
    """
    Set up PyTorch Lightning logger(s) based on ``logger`` and ``logger_args``.

    Local :class:`CSVPlotLogger` is always enabled. When ``logger`` is set to
    ``"wandb"``, returns ``[WandbLogger(...), CSVPlotLogger(...)]`` so both
    Weights & Biases and local CSV/summary plots are recorded. When ``logger``
    is omitted, ``None``, or ``"csv"``, returns ``[CSVPlotLogger(...)]``.

    Parameters
    ----------
    config : dict
        Configuration dictionary containing optional ``logger`` and
        ``logger_args`` settings.
    run_dir : str
        The directory where logs should be saved.

    Returns
    -------
    list of pytorch_lightning.loggers.Logger
        List of instantiated PyTorch Lightning loggers.

    Raises
    ------
    ValueError
        If ``logger`` is unrecognized or ``"wandb"`` is requested without
        ``project`` and ``entity`` in ``logger_args``.
    """
    logger_type = config.get('logger', None)
    if logger_type is None or str(logger_type).strip().lower() in (
        '',
        'none',
        'null',
        'csv',
    ):
        logger_args = dict(config.get('logger_args') or {})
        return [
            CSVPlotLogger(
                save_dir=run_dir,
                name="csv_logs",
                version="version_0",
                **logger_args,
            )
        ]

    if str(logger_type).strip().lower() == 'wandb':
        logger_args = dict(config.get('logger_args') or {})
        args = {
            'save_dir': run_dir,
            'name': run_dir.strip(".").strip("/").replace("/", "_"),
            'log_model': False,
        }
        args.update(logger_args)
        if not args.get('project') or args['project'] == 'None':
            raise ValueError(
                "Wandb logger requires 'project' in 'logger_args'."
            )
        if not args.get('entity') or args['entity'] == 'None':
            raise ValueError(
                "Wandb logger requires 'entity' in 'logger_args'."
            )
        return [
            WandbLogger(**args),
            CSVPlotLogger(
                save_dir=run_dir,
                name="csv_logs",
                version="version_0",
            ),
        ]

    raise ValueError(
        f"Unsupported logger '{logger_type}'. Expected 'csv' or 'wandb'."
    )


def _log_run_config_to_wandb(
    wandb_loggers: List[Any],
    config: Dict[str, Any],
    run_dir: str,
) -> None:
    """
    Log the full run configuration and ``run_config.yaml`` to active W&B loggers.

    Parameters
    ----------
    wandb_loggers : list of WandbLogger
        Active Weights & Biases logger instances attached to the trainer.
    config : dict of str to Any
        Full resolved training configuration dictionary.
    run_dir : str
        Run output directory that may contain ``run_config.yaml``.
    """
    run_config_file = os.path.join(run_dir, "run_config.yaml")
    has_config_file = os.path.isfile(run_config_file)
    clean_config = {
        k: v for k, v in config.items() if k != "_explicit_config_keys"
    }
    for wb_logger in wandb_loggers:
        try:
            wb_logger.log_hyperparams(copy.deepcopy(clean_config))
        except Exception as e:
            _log.warning(f"Could not log run config hyperparameters to W&B: {e}")
        if has_config_file:
            try:
                exp = getattr(wb_logger, "experiment", None)
                if exp is not None and hasattr(exp, "save"):
                    exp.save(run_config_file, base_path=run_dir, policy="now")
            except Exception as e:
                _log.warning(f"Could not upload run_config.yaml to W&B: {e}")


def run_training_experiment(
    config: Dict[str, Any],
    metargs: Dict[str, Any],
    trial: Optional[Any] = None,
    pruning_monitor: str = 'val_loss',
) -> Dict[str, Any]:
    """
    Run a training experiment using prepared config and metargs dictionaries.

    Parameters
    ----------
    config : dict
        Training configuration dictionary.
    metargs : dict
        Metadata dictionary containing run_dir, verbose, etc.
    trial : optuna.Trial, optional
        Optional Optuna trial object for pruning callback.
    pruning_monitor : str, optional
        Metric name to monitor for Optuna pruning (default 'val_loss').

    Returns
    -------
    dict
        Dictionary containing experiment results and metrics (val_loss, best_checkpoint_path, run_dir, test_results).
    """
    precision_name, pl_precision, model_dtype = crb.resolve_precision(
        config.get('precision', 'fp64')
    )
    accumulate_grad_batches = crb.resolve_accumulate_grad_batches(
        config.get('accumulate_grad_batches', 1)
    )
    prev_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(model_dtype)
    try:
        return _run_training_experiment_with_precision(
            config=config,
            metargs=metargs,
            precision_name=precision_name,
            pl_precision=pl_precision,
            model_dtype=model_dtype,
            accumulate_grad_batches=accumulate_grad_batches,
            trial=trial,
            pruning_monitor=pruning_monitor,
        )
    finally:
        torch.set_default_dtype(prev_default_dtype)


def _has_split_data(dm: Any, split_attr: str, size_attr: str) -> bool:
    """
    Determine whether ``dm`` has a non-empty dataset split for ``split_attr``.

    Parameters
    ----------
    dm : Any
        DataModule instance to inspect.
    split_attr : str
        Dataset attribute name (e.g., ``"val_data"`` or ``"test_data"``).
    size_attr : str
        Fallback integer split-size attribute name (e.g., ``"validation_size"``
        or ``"test_size"``).

    Returns
    -------
    bool
        ``True`` if the split is present and non-empty (or if ``dm`` is a custom
        DataModule stub without explicit split attributes); ``False`` otherwise.
    """
    if hasattr(dm, split_attr):
        split = getattr(dm, split_attr)
        if split is None:
            return False
        if hasattr(split, "__len__"):
            return len(split) > 0
        return True
    if hasattr(dm, size_attr):
        return int(getattr(dm, size_attr) or 0) > 0
    return True


def _run_training_experiment_with_precision(
    config: Dict[str, Any],
    metargs: Dict[str, Any],
    precision_name: str,
    pl_precision: str,
    model_dtype: torch.dtype,
    accumulate_grad_batches: Any,
    trial: Optional[Any] = None,
    pruning_monitor: str = 'val_loss',
) -> Dict[str, Any]:
    """
    Execute the training experiment under the resolved precision and gradient
    accumulation configuration.

    Parameters
    ----------
    config : dict
        Training configuration dictionary.
    metargs : dict
        Metadata dictionary containing ``run_dir``, ``verbose``, etc.
    precision_name : str
        Canonical precision label (``"fp64"``, ``"fp32"``, ``"bf16"``, or
        ``"bf16-true"``).
    pl_precision : str
        PyTorch Lightning ``Trainer(precision=...)`` setting.
    model_dtype : torch.dtype
        Target floating-point dtype for model weights and buffers.
    accumulate_grad_batches : int or dict
        Validated gradient accumulation factor or schedule.
    trial : optuna.Trial, optional
        Optional Optuna trial object for pruning callback.
    pruning_monitor : str, optional
        Metric name to monitor for Optuna pruning (default ``'val_loss'``).

    Returns
    -------
    dict
        Experiment results dictionary.
    """
    if (
        model_dtype == torch.float32
        and torch.cuda.is_available()
        and not config.get('nogpu', False)
    ):
        torch.set_float32_matmul_precision('high')

    _log.info(
        "Training precision: %s (lightning='%s', model_dtype=%s), "
        "accumulate_grad_batches=%s",
        precision_name,
        pl_precision,
        model_dtype,
        accumulate_grad_batches,
    )

    dm = crb.load_datamodule(config, metargs)
    model = crb.load_model(config, metargs, dm)
    run_dir = metargs['run_dir']

    # Pre-compute normalization statistics before CUDA / W&B / DataLoader
    # workers initialize to avoid lazy scaler fitting inside sanity checks.
    if (
        getattr(model, "normIn", False)
        and not getattr(model, "normSet", False)
        and hasattr(model, "set_norm")
        and hasattr(dm, "get_scaler_mean")
    ):
        _log.info("Pre-computing input normalization statistics from datamodule...")
        model.set_norm(dm)

    if isinstance(model, pl.LightningModule):
        model = model.to(dtype=model_dtype)

    test_results = {}
    best_val_loss = float('inf')
    best_checkpoint_path = ""
    ema_callback: Optional[EMACallback] = None
    has_val_data = _has_split_data(dm, "val_data", "validation_size")
    has_test_data = _has_split_data(dm, "test_data", "test_size")

    ##################################
    # Training / Fitting the Model
    ##################################
    if isinstance(model, pl.LightningModule):
        trainargs = {
            "max_epochs": config.get('nepochs', 50),
            "log_every_n_steps": 1,
            "default_root_dir": run_dir,
            "precision": pl_precision,
            "accumulate_grad_batches": accumulate_grad_batches,
        }
        if not has_val_data:
            _log.warning(
                "Validation split is empty; disabling validation loop, "
                "val_loss EarlyStopping, and val_loss ModelCheckpoint monitoring."
            )
            trainargs["limit_val_batches"] = 0
            trainargs["num_sanity_val_steps"] = 0
        if config.get('gradient_clip', False):
            gc_args = config.get('gradient_clip_args', None) or {}
            trainargs["gradient_clip_val"] = gc_args.get('val', 1.0)
            trainargs["gradient_clip_algorithm"] = gc_args.get(
                'algorithm', 'norm'
            )
        if not config.get('nogpu', False):
            trainargs["accelerator"] = 'auto'
            trainargs["devices"] = 'auto'
        else:
            trainargs["accelerator"] = 'cpu'

        trainargs["logger"] = _setup_logger(config, run_dir)

        ## PL Callbacks
        callbacks = []
        lr_sched_args = config.get('lr_scheduler_args', None)
        lr_interval = (
            lr_sched_args.get('interval', 'epoch')
            if isinstance(lr_sched_args, dict)
            else 'epoch'
        )
        lr_monitor = LearningRateMonitor(logging_interval=lr_interval)
        callbacks.append(lr_monitor)

        # Early stopping (only when validation data is available)
        if config.get('early_stopping', True) and has_val_data:
            es_args = config.get('early_stopping_args') or {}
            early_stop_callback = pl.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=es_args.get('patience', 100),
                min_delta=es_args.get('min_delta', 1e-8),
                verbose=True,
                mode='min'
            )
            callbacks.append(early_stop_callback)

        # Optuna pruning callback if trial is provided
        if trial is not None:
            if not has_val_data and pruning_monitor == 'val_loss':
                _log.warning(
                    "Skipping PyTorchLightningPruningCallback(monitor='val_loss') "
                    "because validation split is empty."
                )
            else:
                try:
                    from optuna.integration import PyTorchLightningPruningCallback
                    callbacks.append(PyTorchLightningPruningCallback(trial, monitor=pruning_monitor))
                except Exception as e:
                    _log.warning(f"Could not attach PyTorchLightningPruningCallback: {e}")

        model_name = config.get('network_type', config.get('model_type', 'model'))
        if has_val_data:
            checkpoint_callback = ModelCheckpoint(
                monitor='val_loss',
                dirpath=os.path.join(run_dir, 'checkpoints'),
                filename=model_name + '-{epoch:02d}-{val_loss:.6f}',
                save_top_k=1,
                mode='min',
            )
        else:
            checkpoint_callback = ModelCheckpoint(
                dirpath=os.path.join(run_dir, 'checkpoints'),
                filename=model_name + '-{epoch:02d}',
                save_last=True,
            )
        callbacks.append(checkpoint_callback)

        # Exponential Moving Average callback (attached after ModelCheckpoint
        # so EMA weights are active during validation checkpointing)
        if config.get('ema', False):
            ema_args = config.get('ema_args', None) or {}
            ema_callback = EMACallback(**ema_args)
            callbacks.append(ema_callback)

        trainargs["callbacks"] = callbacks

        trainer = pl.Trainer(**trainargs)

        nepochs = config.get('nepochs', 50)
        wandb_loggers = [
            lg for lg in getattr(trainer, 'loggers', [])
            if isinstance(lg, WandbLogger)
        ]
        try:
            if wandb_loggers:
                _log_run_config_to_wandb(wandb_loggers, config, run_dir)

            if nepochs > 0:
                _log.info("Starting training for %d epochs...", nepochs)
                trainer.fit(model, datamodule=dm)
                _log.info("Training completed.")

            if nepochs == 0 and 'load_model' not in config and 'load_network' not in config:
                _log.warning("Both nepochs and load_model are not set. Nothing to do.")

            best_checkpoint_path = (
                checkpoint_callback.best_model_path
                or getattr(checkpoint_callback, "last_model_path", "")
            )
            if best_checkpoint_path != "" and os.path.exists(best_checkpoint_path):
                shutil.copy(best_checkpoint_path, os.path.join(os.path.dirname(best_checkpoint_path), "best.ckpt"))
                if checkpoint_callback.best_model_score is not None:
                    score = checkpoint_callback.best_model_score
                    best_val_loss = float(score.item() if hasattr(score, 'item') else score)
            _log.info(f"Best model saved at: {best_checkpoint_path} with val_loss: {best_val_loss}")

            ##################################
            # Testing the NN
            ##################################
            if not has_test_data:
                _log.warning("Test split is empty; skipping test evaluation.")
            else:
                if config.get('test_plotters', False) and isinstance(config['test_plotters'], list):
                    for tp in config['test_plotters']:
                        if 'tester_type' in tp:
                            model.add_test_plotter(tp['tester_type'], tp.get('tester_args', None))
                elif config.get('test_plotter_type', False):
                    model.add_test_plotter(config['test_plotter_type'], config.get('test_plotter_args', None))

                _log.info("Starting testing...")
                if (
                    nepochs > 0
                    and has_val_data
                    and checkpoint_callback.best_model_path != ""
                    and os.path.exists(checkpoint_callback.best_model_path)
                ):
                    _log.info("Testing best checkpoint: %s", checkpoint_callback.best_model_path)
                    test_out = trainer.test(
                        model, datamodule=dm, ckpt_path="best", weights_only=False
                    )
                else:
                    test_out = trainer.test(model, datamodule=dm)
                if test_out and len(test_out) > 0:
                    test_results = dict(test_out[0])
                plotter_metrics = model.get_test_plotter_metrics() if hasattr(model, "get_test_plotter_metrics") else {}
                test_results.update(plotter_metrics)
                _log.info(f"Testing completed. Test metrics: {list(test_results.keys())}")
        finally:
            if wandb_loggers:
                try:
                    import wandb
                    wandb.finish()
                except Exception:
                    pass

    else:
        # Analytical non-gradient model (e.g. PCA, ICA)
        loaded_model = config.get('load_network', config.get('load_model', None)) is not None
        skip_fit = loaded_model and int(config.get('nepochs', 1)) == 0
        ckpt_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        best_ckpt = os.path.join(ckpt_dir, "best.ckpt")
        if skip_fit:
            _log.info(
                f"Skipping analytical fit for loaded {model.__class__.__name__} "
                f"(nepochs=0)."
            )
        else:
            _log.info(f"Fitting {model.__class__.__name__} analytically on training data...")
            model.fit(datamodule=dm)
            model.save_checkpoint(best_ckpt)
            best_checkpoint_path = best_ckpt
            _log.info(f"Fitted model saved at: {best_ckpt}")

        ##################################
        # Testing the Model
        ##################################
        if not has_test_data:
            _log.warning("Test split is empty; skipping analytical model test evaluation.")
        else:
            if config.get('test_plotters', False) and isinstance(config['test_plotters'], list):
                for tp in config['test_plotters']:
                    if 'tester_type' in tp:
                        model.add_test_plotter(tp['tester_type'], tp.get('tester_args', None))
            elif config.get('test_plotter_type', False):
                model.add_test_plotter(config['test_plotter_type'], config.get('test_plotter_args', None))

            _log.info("Starting testing...")
            test_out = model.test(datamodule=dm)
            if isinstance(test_out, dict):
                test_results = dict(test_out)
            plotter_metrics = model.get_test_plotter_metrics() if hasattr(model, "get_test_plotter_metrics") else {}
            test_results.update(plotter_metrics)
            _log.info(f"Testing completed. Test metrics: {list(test_results.keys())}")

    #####################################
    # Save metatomic model
    #####################################
    if config.get('save_metatomic', False):
        try:
            from metatomic.torch import (
                AtomisticModel,
                ModelCapabilities,
                ModelEvaluationOptions,
                ModelMetadata,
            )

            from collective_encoder.mtomic.wrapper import MetatomicCV
        except ImportError:
            raise ImportError("metatomic is not installed. Please install it with `pip install metatomic`")

        base_dataset = dm.get_any_dataset() if hasattr(dm, "get_any_dataset") else dm.get_dataset()
        dataprocessor = base_dataset.get_metatomic_dataprocessor()
        ema_ctx = (
            ema_callback.use_ema_weights(model)
            if ema_callback is not None and isinstance(model, pl.LightningModule)
            else contextlib.nullcontext()
        )
        # Metatomic supports float32 and float64; export bf16-true models in float32
        export_dtype = (
            torch.float32
            if model_dtype in (torch.float32, torch.bfloat16)
            else torch.float64
        )
        mta_dtype = "float32" if export_dtype == torch.float32 else "float64"

        with ema_ctx:
            metamodel = model.get_metatomic_model()
            inferred_num_outputs = getattr(metamodel, "latent_dim", None)
            if inferred_num_outputs is None:
                inferred_num_outputs = getattr(metamodel, "num_outputs", None)
            if inferred_num_outputs is None:
                inferred_num_outputs = getattr(model, "latent_dim", None)
            if inferred_num_outputs is None:
                inferred_num_outputs = getattr(model, "num_outputs", None)
            if (
                inferred_num_outputs is not None
                and "num_outputs" in inspect.signature(MetatomicCV.__init__).parameters
            ):
                metatomic_model = MetatomicCV(
                    dataprocessor, metamodel, num_outputs=int(inferred_num_outputs)
                )
            else:
                metatomic_model = MetatomicCV(dataprocessor, metamodel)
            if model_dtype == torch.bfloat16:
                metatomic_model = metatomic_model.to(dtype=export_dtype)
            meta_cfg = config.get('metatomic_metadata') or {}
            metadata = ModelMetadata(
                name=meta_cfg.get('name', 'unknown'),
                description=meta_cfg.get('description', 'unknown'),
                authors=meta_cfg.get('authors', []),
                references=meta_cfg.get('references', {}),
            )
            capabilities = ModelCapabilities(
                outputs=metamodel.get_metatomic_outputs(),
                atomic_types=dataprocessor.get_atomic_types(),
                interaction_range=dataprocessor.get_interaction_range(),
                length_unit=dataprocessor.get_length_unit(),
                supported_devices=["cpu", "cuda"],
                dtype=mta_dtype,
            )
            metatomic_module = AtomisticModel(
                module=metatomic_model.eval(),
                metadata=metadata,
                capabilities=capabilities,
            )
            fake_systems_fn = (
                dm.get_fake_systems
                if hasattr(dm, "get_fake_systems")
                else base_dataset.get_fake_systems
            )
            prev_mta_dtype = torch.get_default_dtype()
            torch.set_default_dtype(export_dtype)
            try:
                sig = inspect.signature(fake_systems_fn)
                if "dtype" in sig.parameters:
                    fake_systems = fake_systems_fn(dtype=export_dtype)
                else:
                    fake_systems = fake_systems_fn()
            finally:
                torch.set_default_dtype(prev_mta_dtype)

            fake_options = ModelEvaluationOptions(
                length_unit=dataprocessor.get_length_unit(),
                outputs=metamodel.get_metatomic_outputs(),
                selected_atoms=None,
            )
            try:
                print("Running sanity check of the metatomic model...")
                with torch.no_grad():
                    _ = metatomic_module(fake_systems, fake_options, False)
            except Exception as e:
                raise RuntimeError("metatomic model failed the sanity check: " + str(e))

            print("metatomic model passed the sanity check.\nSerializing the model...")
            metatomic_model_file = os.path.join(run_dir, "metatomic_model.pt")
            metatomic_extension_directory = os.path.join(run_dir, "metatomic_extensions")
            metatomic_module.save(
                metatomic_model_file,
                collect_extensions=metatomic_extension_directory
            )
            print(f"@@ metatomic model saved as: {metatomic_model_file}")

    def _to_serializable(val):
        if isinstance(val, np.ndarray):
            return val.tolist()
        if hasattr(val, "item"):
            try:
                return val.item()
            except Exception:
                pass
        if isinstance(val, dict):
            return {k: _to_serializable(v) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [_to_serializable(x) for x in val]
        return val

    results = {
        'val_loss': _to_serializable(best_val_loss),
        'best_checkpoint_path': str(best_checkpoint_path) if best_checkpoint_path else "",
        'run_dir': str(run_dir),
        'test_results': _to_serializable(test_results),
    }

    try:
        metrics_file = os.path.join(run_dir, "metrics.yaml")
        with open(metrics_file, "w") as f:
            yaml.safe_dump(results, f)
    except Exception as e:
        _log.warning(f"Could not save metrics.yaml to {run_dir}: {e}")

    return results


def train():
    """
    Main CLI entry point for collective-encoder-train.
    """
    config, metargs = crb._prepare(_SETTINGS)
    run_training_experiment(config, metargs)


def main():
    """
    Entry point for trainer module.
    """
    train()


if __name__ == "__main__":
    main()





