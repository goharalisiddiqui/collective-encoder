"""
Hyperparameter Sweep package for collective_encoder.

This module provides an Optuna-based framework for automated hyperparameter
sweeps. It includes tools for defining search spaces from configs, wrapping
the training loop as an objective, running studies, and visualizing the results.
"""

from collective_encoder.sweep.objective import OptunaObjective
from collective_encoder.sweep.resolver import ConfigResolver
from collective_encoder.sweep.runner import OptunaStudyRunner
from collective_encoder.sweep.search_space import SearchSpace
from collective_encoder.sweep.visualizer import (
    export_study_visualizations,
    launch_dashboard,
)

__all__ = [
    "ConfigResolver",
    "SearchSpace",
    "OptunaObjective",
    "OptunaStudyRunner",
    "export_study_visualizations",
    "launch_dashboard",
]
