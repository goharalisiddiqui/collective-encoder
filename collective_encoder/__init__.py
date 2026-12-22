"""
Collective Encoder: A machine learning framework for molecular dynamics.

This package provides autoencoder-based architectures for creating surrogate models
that predict dynamics of molecular systems as time series data.
"""

import os

import torch

__version__ = "0.1.0"
TENSOR_PRECISION = torch.float64
LIBRARY_ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(LIBRARY_ROOT, 'configs')
EXECUTION_DIR = os.getcwd()

from . import (  # noqa: E402
    dataanalysers,
    datalabelers,
    datamodules,
    datareaders,
    datasets,
    loggers,
    losses,
    metrics,
    models,
    testplotters,
)

__all__ = [
    "CONFIG_PATH",
    "EXECUTION_DIR",
    "LIBRARY_ROOT",
    "TENSOR_PRECISION",
    "__version__",
    "dataanalysers",
    "datalabelers",
    "datamodules",
    "datareaders",
    "datasets",
    "loggers",
    "losses",
    "metrics",
    "models",
    "testplotters",
]
