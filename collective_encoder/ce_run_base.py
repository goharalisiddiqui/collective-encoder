import argparse
import gc
import logging
import os
import random
import shutil
import warnings

import numpy as np
import torch
import yaml
from gslibs.utils.common import recursive_update
from gslibs.utils.filesystem import create_rundir, output_to_file

from collective_encoder import CONFIG_PATH, TENSOR_PRECISION
from collective_encoder.common.config_check import (
    validate_duplicate_keys,
)
from collective_encoder.common.registry import get_module
from collective_encoder.utils import check_dict_contains_keys

_log = logging.getLogger(__name__)

warnings.filterwarnings("ignore", ".*does not have many workers.*")
torch.set_default_dtype(TENSOR_PRECISION)
_COMMON_REQUIRED_KEYS = ['outpath', 'outfolder', 'nexp', 'overwrite', 'output_to_file']
_OVERRIDABLE_DMOD_ARGS = ['batch_size', 'val_batch_size',
                         'num_workers', 'test_batch_size',
                         'persistent_workers', 'lag', 'symmetric_lag']
_VALID_MODULES = ['dmod', 'trainer', 'tester', 'sweep']

_PRECISION_MAP = {
    "fp64": ("fp64", "64-true", torch.float64),
    "64": ("fp64", "64-true", torch.float64),
    "64-true": ("fp64", "64-true", torch.float64),
    "float64": ("fp64", "64-true", torch.float64),
    "double": ("fp64", "64-true", torch.float64),
    "fp32": ("fp32", "32-true", torch.float32),
    "32": ("fp32", "32-true", torch.float32),
    "32-true": ("fp32", "32-true", torch.float32),
    "float32": ("fp32", "32-true", torch.float32),
    "float": ("fp32", "32-true", torch.float32),
    "bf16": ("bf16", "bf16-mixed", torch.float32),
    "bf16-mixed": ("bf16", "bf16-mixed", torch.float32),
    "bfloat16": ("bf16", "bf16-mixed", torch.float32),
    "bf16-true": ("bf16-true", "bf16-true", torch.bfloat16),
}


def resolve_precision(precision=None):
    """
    Resolve a user-facing precision setting into canonical name, PyTorch Lightning
    ``Trainer(precision=...)`` string, and model parameter ``torch.dtype``.

    Parameters
    ----------
    precision : str or int or None, optional
        Requested precision identifier. Supported canonical values are
        ``"fp64"`` (default, 64-bit), ``"fp32"`` (32-bit), and ``"bf16"``
        (``"bf16-mixed"`` with FP32 master weights and BF16 autocast). Common
        aliases (``"64"``, ``"64-true"``, ``"float64"``, ``"32"``, ``"32-true"``,
        ``"float32"``, ``"bf16-mixed"``, ``"bfloat16"``, ``"bf16-true"``) are
        also accepted case-insensitively.

    Returns
    -------
    tuple of (str, str, torch.dtype)
        ``(canonical_name, pl_precision, model_dtype)``.

    Raises
    ------
    ValueError
        If ``precision`` is not a recognized precision specification.
    """
    if precision is None:
        return _PRECISION_MAP["fp64"]
    key = str(precision).strip().lower()
    if key not in _PRECISION_MAP:
        raise ValueError(
            f"Unsupported precision '{precision}'. Expected one of "
            "'fp64', 'fp32', 'bf16' (or 'bf16-mixed', 'bf16-true')."
        )
    return _PRECISION_MAP[key]


def resolve_accumulate_grad_batches(value=1):
    """
    Validate and normalize ``accumulate_grad_batches`` for PyTorch Lightning.

    Parameters
    ----------
    value : int or dict of int to int or None, optional
        Number of micro-batches to accumulate gradients over before each
        optimizer step (default ``1``), or a Lightning epoch-to-factor schedule
        dictionary ``{start_epoch: accum_steps}``.

    Returns
    -------
    int or dict of int to int
        Validated gradient accumulation specification.

    Raises
    ------
    ValueError
        If ``value`` is not a positive integer or a valid ``dict[int, int]``
        schedule.
    """
    if value is None:
        return 1
    if isinstance(value, bool):
        raise ValueError(
            f"'accumulate_grad_batches' must be a positive integer or dict, got bool ({value})."
        )
    if isinstance(value, int):
        if value < 1:
            raise ValueError(
                f"'accumulate_grad_batches' must be >= 1, got {value}."
            )
        return value
    if isinstance(value, dict):
        if len(value) == 0:
            raise ValueError("'accumulate_grad_batches' schedule dict cannot be empty.")
        normalized = {}
        for k, v in value.items():
            if isinstance(k, bool) or isinstance(v, bool):
                raise ValueError(
                    "'accumulate_grad_batches' dict keys and values must be integers."
                )
            try:
                epoch_idx = int(k)
                accum_steps = int(v)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid accumulate_grad_batches entry ({k!r}: {v!r})."
                ) from exc
            if epoch_idx < 0 or accum_steps < 1:
                raise ValueError(
                    f"Invalid accumulate_grad_batches schedule entry ({epoch_idx}: {accum_steps}); "
                    "epoch keys must be >= 0 and accumulation steps must be >= 1."
                )
            normalized[epoch_idx] = accum_steps
        return normalized
    raise ValueError(
        f"'accumulate_grad_batches' must be a positive integer or dict, got {type(value).__name__}."
    )

##################################
# Arguments
##################################
def parse_args():
    """
    Parse common command-line arguments for scripts in the collective encoder framework.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    desc = "Prepare datamodule for training a collective encoder model based on the provided configuration."
    parser = argparse.ArgumentParser(description=desc)

    # Run Settings
    parser.add_argument('--config', required=True, type=str,
                        help='')
    parser.add_argument('--debug', action='store_true',
                        help='Run in debug mode with small data and epochs')

    args = parser.parse_args()

    return args

def get_required_keys(settings: dict) -> list:
    """Get the required keys for the module."""
    req_keys = settings.get('required_keys', [])
    req_keys = list(set(req_keys + _COMMON_REQUIRED_KEYS))
    return req_keys

def get_default_config_path(settings: dict) -> str:
    """Get the default config path for the module."""
    return os.path.join(CONFIG_PATH,
                        settings.get('module'),
                        'defaults.yaml')

def get_debug_config_path(settings: dict) -> str:
    """Get the debug config path for the module."""
    return os.path.join(CONFIG_PATH,
                        settings.get('module'),
                        'debug.yaml')

def set_global_seed(seed: int) -> None:
    """
    Seed Python, NumPy, PyTorch, and PyTorch Lightning RNGs for reproducibility.

    Parameters
    ----------
    seed : int
        Integer random seed.
    """
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    try:
        import pytorch_lightning as pl
        pl.seed_everything(seed_int, workers=True)
    except Exception:
        pass


def prepare_from_config(
    config: dict,
    settings: dict,
    debug: bool = False,
    explicit_keys: set = None,
    preserve_run_dir: bool = False,
):
    """
    Prepare runtime directory and metadata arguments from an existing config dict.

    Parameters
    ----------
    config : dict
        Configuration dictionary.
    settings : dict
        Module-specific settings (e.g., required keys, module name).
    debug : bool, optional
        Whether to run in debug mode.
    explicit_keys : set of str, optional
        Set of top-level keys explicitly provided by the user prior to merging
        ``defaults.yaml``. When provided, stored under ``config['_explicit_config_keys']``
        so :func:`load_model` only overrides checkpoint hyperparameters for
        explicitly specified keys.
    preserve_run_dir : bool, optional
        When ``True`` (or when ``config.get('preserve_run_dir')`` is truthy),
        debug overrides from ``debug.yaml`` will not overwrite ``outpath``,
        ``outfolder``, ``nexp``, ``overwrite``, or ``output_to_file``.

    Returns
    -------
    tuple
        Tuple containing the processed config dictionary and metadata arguments dict.
    """
    if 'module' not in settings:
        raise ValueError("Module name must be specified in settings.")

    if explicit_keys is not None:
        config['_explicit_config_keys'] = sorted(explicit_keys)

    required_keys = get_required_keys(settings)
    debug_config_path = get_debug_config_path(settings)
    keep_run_dir = bool(preserve_run_dir or config.get('preserve_run_dir', False))

    if debug or config.get('debug', False):
        config['debug'] = True
        if os.path.isfile(debug_config_path):
            with open(debug_config_path, 'r') as f:
                debug_cfg = yaml.safe_load(f) or {}
            if keep_run_dir:
                for dir_key in ('outpath', 'outfolder', 'nexp', 'overwrite', 'output_to_file'):
                    debug_cfg.pop(dir_key, None)
            recursive_update(config, debug_cfg)
        if config.get('seed') is None:
            set_global_seed(0)
        print("Running in debug mode.")

    if config.get('seed') is not None:
        set_global_seed(int(config['seed']))

    check_dict_contains_keys(config, required_keys=required_keys)

    ##################################
    # Output directory
    ##################################
    run_dir = create_rundir(config['outpath'],
                            config['outfolder'],
                            config['nexp'],
                            overwrite=config['overwrite'])

    ##################################
    # Output to file
    ##################################
    if config.get('output_to_file', False):
        output_to_file(run_dir, filename="out.txt")

    ##################################
    # Meta args used in all modules
    ##################################
    logging_level = config.get('verbose', 'INFO')
    if logging_level is True:
        logging_level = 'INFO'
    if logging_level is False:
        logging_level = 'WARNING'
    if not hasattr(logging, str(logging_level).upper()):
        raise ValueError(f"Invalid logging level: {logging_level}. "
                         f"Valid levels: {logging._nameToLevel.keys()}")
    logging_level = getattr(logging, str(logging_level).upper(), logging.INFO)
    logging.basicConfig(filename=os.path.join(run_dir, "run.log"),
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                        level=logging_level,
                        force=True)
    metargs = {
        'verbose': config.get('verbose', True),
        'root_logger_name': settings['module'],
        'run_dir': run_dir,
    }
    return config, metargs

def _read_config(config_path: str) -> dict:
    """
    Read a YAML configuration file and return its contents as a dictionary.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.

    Returns
    -------
    dict
        Configuration dictionary.
    """
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found at {config_path}")

    validate_duplicate_keys(config_path)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f) or {}

    return config

def prepare(settings: dict, config_path, debug: bool = False):
    """
    Prepare the module runtime environment from configuration files and defaults.

    Merges the module default configuration with the user configuration file
    (or CLI-supplied configuration path), applies debug overrides when enabled,
    initializes the run directory and logging, and saves ``run_config.yaml``.

    Parameters
    ----------
    settings : dict
        Module-specific settings dictionary containing at least ``'module'``
        (one of ``'dmod'``, ``'trainer'``, or ``'tester'``) and optional
        ``'required_keys'``.
    config_path : str or None
        Path to the user YAML configuration file. If ``None``, arguments are
        parsed from the command line via :func:`parse_args`.
    debug : bool, optional
        Whether to enable debug mode and merge the module's ``debug.yaml``
        overrides. Default is ``False``.

    Returns
    -------
    tuple of (dict, dict)
        A 2-tuple ``(config, metargs)`` containing the resolved configuration
        dictionary and runtime metadata arguments (``verbose``,
        ``root_logger_name``, and ``run_dir``).

    Raises
    ------
    ValueError
        If ``'module'`` is missing from ``settings`` or not a valid module name.
    FileNotFoundError
        If the default or user configuration file does not exist.
    """
    return _prepare(settings, config_path, debug)

def _prepare(settings: dict, config_path: str = None, debug: bool = False):
    """
    Prepare the module environment from CLI arguments and default configurations.

    Parameters
    ----------
    settings : dict
        Module-specific settings.

    Returns
    -------
    tuple
        Processed configuration dictionary and metadata arguments.
    """
    if 'module' not in settings:
        raise ValueError("Missing module name in settings.")
    if settings['module'] not in _VALID_MODULES:
        raise ValueError(f"Invalid or missing module name in settings. "
                         f"Valid modules: {_VALID_MODULES}")
    # Load default configuration
    default_config_path = get_default_config_path(settings)
    config = _read_config(default_config_path)

    # Read user-provided configuration
    if config_path is None:
        args = parse_args()
        config_path = args.config
        debug = args.debug
    current_config = _read_config(config_path)

    # Update the default configuration with user-provided values
    explicit_keys = set(current_config.keys())
    recursive_update(config, current_config)

    config, settings = prepare_from_config(
        config,
        settings,
        debug=debug,
        explicit_keys=explicit_keys,
    )

    # Save the final resolved configuration (preserving raw user config alongside if present)
    run_dir = settings['run_dir']
    run_config_target = os.path.join(run_dir, "run_config.yaml")
    config_to_save = {
        k: v for k, v in config.items() if k != '_explicit_config_keys'
    }
    with open(run_config_target, 'w') as f:
        yaml.safe_dump(config_to_save, f, sort_keys=False)
    if config_path and os.path.isfile(config_path):
        shutil.copy2(config_path, os.path.join(run_dir, "user_config.yaml"))

    return config, settings


def load_datamodule(config, metargs):
    """
    Load or initialize a DataModule based on configuration settings.

    Parameters
    ----------
    config : dict
        Configuration dictionary containing DataModule parameters or path to a saved DataModule.
    metargs : dict
        Metadata arguments passed to the DataModule constructor.

    Returns
    -------
    pytorch_lightning.LightningDataModule
        The initialized or loaded DataModule.
    """
    if config.get('load_datamodule') is not None:
        dmod_path = config['load_datamodule']
        _log.info("Loading datamodule from: " + dmod_path)
        if dmod_path.endswith(".pth"):
            dmod_ckpt = dmod_path
            dmod_dir = os.path.dirname(dmod_path)
        else:
            dmod_ckpt = os.path.join(dmod_path, "datamodule.pth")
            dmod_dir = dmod_path

        if not os.path.isfile(dmod_ckpt):
            raise FileNotFoundError(f"Saved datamodule not found at {dmod_ckpt}")

        # torch.serialization.add_safe_globals(torch.serialization.get_unsafe_globals_in_checkpoint(dmod_ckpt)) # !!! Very Unsafe, only do this if you trust the source of the checkpoint !!!
        dm = torch.load(dmod_ckpt, weights_only=False)

        # Free any heavy trajectory Universes / raw arrays embedded in older saved checkpoints
        if hasattr(dm, "release_reader_memory"):
            dm.release_reader_memory()
            gc.collect()

        # Rebase relative precomputed graph directories if not found from current working directory
        for split_attr in ("train_data", "val_data", "test_data", "predict_data"):
            ds = getattr(dm, split_attr, None)
            if (
                ds is not None
                and getattr(ds, "precompute_graphs", False)
                and hasattr(ds, "precompute_graphs_dir")
                and ds.precompute_graphs_dir
                and not os.path.isdir(ds.precompute_graphs_dir)
            ):
                candidate = os.path.join(
                    dmod_dir,
                    os.path.basename(os.path.normpath(ds.precompute_graphs_dir)),
                )
                if os.path.isdir(candidate):
                    _log.info(
                        f"Rebasing {split_attr}.precompute_graphs_dir from "
                        f"'{ds.precompute_graphs_dir}' to '{candidate}'"
                    )
                    ds.precompute_graphs_dir = candidate

        dm_args = dm.get_args()
        dm_override_args = config.get('datamodule_args') or {}
        for key, value in dm_override_args.items():
            if key not in _OVERRIDABLE_DMOD_ARGS:
                if config.get('debug', False):
                    continue
                raise ValueError(f"Cannot override datamodule argument '{key}'. "
                                 f"Allowed keys: {_OVERRIDABLE_DMOD_ARGS}")
            if key == "batch_size":
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(
                        f"Overridden 'batch_size' must be a positive integer > 0, got {value!r}."
                    )
            elif key in ("val_batch_size", "test_batch_size", "num_workers", "lag"):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(
                        f"Overridden '{key}' must be a non-negative integer >= 0, got {value!r}."
                    )
            _log.info(f"Overriding datamodule argument '{key}' with "
                      f"value: {value}, previous value: {getattr(dm, key, 'N/A')}")
            dm_args[key] = value
            setattr(dm, key, value)
        if dm_override_args and hasattr(dm, "_check_batch_sizes"):
            dm._check_batch_sizes()
    else:
        dm_type = config['datamodule_type']
        dm_args = config['datamodule_args']
        dm_cls = get_module('datamodules', dm_type)
        dm = dm_cls(args=dm_args, **metargs)

    return dm

def load_model(config, metargs, dm):
    """
    Load or initialize a CEModel based on configuration and the provided DataModule.

    Parameters
    ----------
    config : dict
        Configuration dictionary containing model parameters or a path to a saved checkpoint.
    metargs : dict
        Metadata arguments.
    dm : pytorch_lightning.LightningDataModule
        DataModule instance to extract shape and type parameters.

    Returns
    -------
    CEModelBase
        The initialized or loaded model.
    """
    nn_args = {
        'lrate': config.get('lrate', 1e-3),
        'weight_decay': config.get('weight_decay', 0.0),
        'normIn': config.get('normIn', False),
        'lr_scheduler': config.get('lr_scheduler', None),
        'lr_scheduler_args': config.get('lr_scheduler_args', {}),
    }
    for opt_key in (
        'optimizer',
        'optimizer_args',
        'lr_warmup',
        'lr_warmup_args',
    ):
        if opt_key in config:
            nn_args[opt_key] = config[opt_key]
    nn_args.update(config.get('network_args') or config.get('model_args') or {})
    load_path = config.get('load_network', config.get('load_model', None))

    if load_path is not None:
        user_net_args = config.get('network_args') or config.get('model_args') or {}
        if len(user_net_args) > 0:
            _log.warning("network_args/model_args will be ignored when loading a model.")

        ckpt_path = os.path.join(load_path, "checkpoints")
        potential_ckpts = sorted(
            a for a in os.listdir(ckpt_path) if a.endswith(".ckpt")
        )
        if len(potential_ckpts) == 0:
            raise FileNotFoundError(f"No checkpoint found in {ckpt_path}")
        for name in ['best', 'saved', 'last']:
            if name + ".ckpt" in potential_ckpts:
                nn_ckpt = os.path.join(ckpt_path, name + ".ckpt")
                break
        else:
            _log.warning("No 'best', 'saved', or 'last' checkpoint found. "
                            "Using the first available checkpoint.")
            nn_ckpt = os.path.join(ckpt_path, potential_ckpts[0])
        _log.info("Loading network from: " + nn_ckpt)

        # We need the network type
        if os.path.isfile(os.path.join(load_path, "run_config.yaml")):
            with open(os.path.join(load_path, "run_config.yaml"), 'r') as f:
                loaded_config = yaml.safe_load(f) or {}
            nn_type = loaded_config.get('network_type', loaded_config.get('model_type', None))
            if nn_type is None:
                raise ValueError("Missing 'network_type' or 'model_type' in loaded configuration.")
        else:
            nn_type = config.get('network_type', config.get('model_type', None))
            if nn_type is None:
                raise ValueError("'run_config.yaml' not found in the loaded "
                                 "model directory, 'model_type' must be "
                                 "specified in the current configuration "
                                 "to load the model.")

        nn_args_saved = torch.load(
            nn_ckpt,
            weights_only=False,
            map_location=torch.device('cpu'),
        )['hyper_parameters']['args']
        nn_args_saved = dict(nn_args_saved)
        nn_cls = get_module("models", nn_type)
        # Only allow explicit top-level optimizer/runtime overrides when loading a checkpoint;
        # never clobber saved architecture/optimizer hyperparameters with defaults or ignored network_args.
        _load_override_keys = (
            'lrate',
            'weight_decay',
            'lr_scheduler',
            'lr_scheduler_args',
            'optimizer',
            'optimizer_args',
            'lr_warmup',
            'lr_warmup_args',
        )
        explicit_keys = config.get('_explicit_config_keys', None)
        explicit_set = set(explicit_keys) if explicit_keys is not None else None
        for key in _load_override_keys:
            if key not in config:
                continue
            if explicit_set is not None:
                if key in explicit_set:
                    nn_args_saved[key] = config[key]
            elif config[key] is not None:
                nn_args_saved[key] = config[key]
        nn_args = nn_cls.extract_args_from_datamodule(dm, nn_args_saved)
        model = nn_cls.load_from_checkpoint(nn_ckpt, args=nn_args, **metargs)

    else:
        nn_type = config.get('network_type', config.get('model_type', None))
        if nn_type is None:
            raise ValueError("Missing 'network_type' or 'model_type' in configuration.")
        nn_cls = get_module("models", nn_type)
        nn_args = nn_cls.extract_args_from_datamodule(dm, nn_args)
        model = nn_cls(args=nn_args, **metargs)

    return model





