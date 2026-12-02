"""Shared fixtures for registry-driven contract tests."""

from typing import Any, Dict

import pytest


@pytest.fixture
def synthetic_fixtures(
    synthetic_universe,
    synthetic_peptide_universe,
    synthetic_atoms_list,
    plumed_colvar_file,
    plumed_dataframe,
    trajectory_files,
    metargs,
) -> Dict[str, Any]:
    """Bundle all synthetic data fixtures into a single dict for plugin factories."""
    return {
        "synthetic_universe": synthetic_universe,
        "synthetic_peptide_universe": synthetic_peptide_universe,
        "synthetic_atoms_list": synthetic_atoms_list,
        "plumed_colvar_file": plumed_colvar_file,
        "plumed_dataframe": plumed_dataframe,
        "trajectory_files": trajectory_files,
        "metargs": metargs,
    }
