"""Unit tests for hyperparameter optimization utilities and runner configuration."""

import importlib.util
import os

import pandas as pd
import pytest

import collective_encoder.ce_run_base as crb


def _load_config_resolver():
    resolver_path = os.path.join(
        os.path.dirname(crb.__file__),
        "sweep",
        "resolver.py",
    )
    spec = importlib.util.spec_from_file_location("_ce_hpo_resolver", resolver_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ConfigResolver


@pytest.mark.unit
def test_hpo_config_resolver():
    ConfigResolver = _load_config_resolver()
    base_cfg = {
        "lrate": 1e-3,
        "weight_decay": 0.0,
        "datamodule_args": {"batch_size": 32, "val_batch_size": 32},
        "network_args": {
            "network": [20, 16, 8, 3],
            "encoder_network": [20, 16, 8, 3],
            "beta": 1.0,
        },
    }
    overrides = {
        "latent_dim": 2,
        "hidden_layers": "[20, 12]",
        "beta": 4.0,
        "lr": "0.0005",
        "batch_size": 16,
        "kld_max_value": 0.5,
        "network_args.activation": "elu",
    }
    resolved = ConfigResolver.apply_overrides(base_cfg, overrides)
    assert resolved["lrate"] == 0.0005
    assert resolved["datamodule_args"]["batch_size"] == 16
    assert resolved["network_args"]["network"] == [20, 12, 2]
    assert resolved["network_args"]["encoder_network"] == [20, 12, 2]
    assert resolved["network_args"]["beta"] == 4.0
    assert resolved["network_args"]["activation"] == "elu"
    assert resolved["network_args"]["kld_args"]["kld_max_scheduler_args"]["value"] == 0.5

    changes = ConfigResolver.diff(base_cfg, resolved)
    assert "lrate" in changes
    assert changes["lrate"] == (1e-3, 0.0005)


@pytest.mark.unit
def test_hpo_search_space_grid_and_continuous():
    optuna = pytest.importorskip("optuna")
    from collective_encoder.sweep.search_space import SearchSpace

    grid_space = SearchSpace(
        {
            "latent_dim": [2, 3],
            "beta": {"type": "categorical", "choices": [0.5, 1.0]},
            "depth": {"type": "int", "low": 1, "high": 2, "step": 1},
        }
    )
    assert grid_space.is_grid_compatible() is True
    assert grid_space.total_combinations() == 2 * 2 * 2

    cont_space = SearchSpace(
        {
            "lr": {"type": "loguniform", "low": 1e-4, "high": 1e-2},
            "dropout": {"type": "uniform", "low": 0.0, "high": 0.5},
        }
    )
    assert cont_space.is_grid_compatible() is False
    assert cont_space.total_combinations() == 0

    study = optuna.create_study()
    trial = study.ask()
    sampled = cont_space.sample(trial)
    assert 1e-4 <= sampled["lr"] <= 1e-2
    assert 0.0 <= sampled["dropout"] <= 0.5


@pytest.mark.unit
def test_hpo_extract_metric_and_direction():
    pytest.importorskip("optuna")
    from collective_encoder.sweep.objective import extract_metric
    from collective_encoder.sweep.runner import (
        infer_metric_direction,
    )

    assert infer_metric_direction("val_loss") == "minimize"
    assert infer_metric_direction("DIS_mig") == "maximize"
    assert infer_metric_direction("beta_score") == "maximize"

    results = {"val_loss": 0.25}
    test_results = {
        "mig_score": 0.82,
        "C_cross_matrix": {
            "x_labels": ["LD_1", "LD_2"],
            "y_labels": ["phi", "psi"],
            "matrix": [[-0.9, 0.1], [0.2, 0.85]],
        },
    }
    assert extract_metric("val_loss", results, test_results) == 0.25
    assert extract_metric("mig_score", results, test_results) == 0.82
    assert extract_metric("C_cross[LD_1, phi]", results, test_results) == -0.9
    assert extract_metric("abs(C_cross[LD_1, phi])", results, test_results) == 0.9
    assert extract_metric("C_cross[0, 1]", results, test_results) == 0.1

    with pytest.raises(KeyError, match="not found"):
        extract_metric("nonexistent_metric", results, test_results)


@pytest.mark.unit
def test_optuna_objective_read_trial_metrics_csv_fallback(tmp_path):
    pytest.importorskip("optuna")
    from collective_encoder.sweep.objective import OptunaObjective
    from collective_encoder.sweep.search_space import SearchSpace

    obj = OptunaObjective(
        base_config={},
        search_space=SearchSpace({}),
        study_run_dir=str(tmp_path),
    )
    trial_dir = tmp_path / "trial_0000"
    csv_dir = trial_dir / "csv_logs" / "version_0"
    csv_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "epoch": [0, 1],
            "val_loss": [0.9, 0.4],
            "train_loss": [1.1, 0.5],
            "test_mae": [float("nan"), 0.2],
        }
    ).to_csv(csv_dir / "metrics.csv", index=False)

    res = obj._read_trial_metrics(str(trial_dir))
    assert res["val_loss"] == pytest.approx(0.4)
    assert res["test_results"]["mae"] == pytest.approx(0.2)
    assert res["run_dir"] == str(trial_dir)


@pytest.mark.unit
def test_sweep_module_config_and_cli_entry_points():
    """Sweep module defaults and CLI entry points are wired under 'sweep'."""
    pytest.importorskip("optuna")
    from collective_encoder import cli
    from collective_encoder.sweep import runner

    assert runner._SETTINGS["module"] == "sweep"
    assert os.path.isfile(crb.get_default_config_path(runner._SETTINGS))
    assert os.path.isfile(crb.get_debug_config_path(runner._SETTINGS))
    assert callable(cli.main_sweep)
