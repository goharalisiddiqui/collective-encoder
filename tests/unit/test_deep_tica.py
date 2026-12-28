"""Unit tests for CELossDeepTICA, DeepTICA, and VDeepTICA."""

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest
import pytorch_lightning as pl
import torch

from collective_encoder import TENSOR_PRECISION
from collective_encoder.datamodules.colvars import ColvarsDataModule
from collective_encoder.losses.deep_tica import CELossDeepTICA
from collective_encoder.models.modules.tica import TICAModule
from collective_encoder.models.neural_nets.deep_tica import DeepTICA, VDeepTICA
from collective_encoder.models.tica_model import TICAModel


def _run_args(tmp_path: Path, name: str) -> Dict[str, Any]:
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return {
        "run_dir": str(run_dir),
        "verbose": False,
        "root_logger_name": "test_deep_tica",
    }


def _write_colvar_file(path: Path, arr: np.ndarray, cols: list) -> str:
    header = "#! FIELDS time " + " ".join(cols) + "\n"
    t = np.arange(arr.shape[0], dtype=np.float64)[:, None]
    data = np.hstack([t, arr])
    with open(path, "w") as fh:
        fh.write(header)
        np.savetxt(fh, data, fmt="%.8f")
    return str(path)


def _make_colvar_dm(
    tmp_path: Path,
    features: np.ndarray,
    *,
    lag: int = 1,
    batch_size: int = 128,
    name: str = "dm",
) -> Tuple[ColvarsDataModule, int]:
    feat_cols = [f"f{i}" for i in range(features.shape[1])]
    colvar_path = _write_colvar_file(
        tmp_path / f"{name}.colvar", features, feat_cols
    )
    n_total = features.shape[0]
    n_train = int(0.7 * n_total)
    n_val = int(0.15 * n_total)
    n_test = n_total - n_train - n_val
    dm = ColvarsDataModule(
        args={
            "datareader_type": "PLUMED_OUTPUT",
            "datareader_args": {
                "plumed_file": colvar_path,
                "columns": feat_cols,
            },
            "dataset_type": "COLVAR",
            "labeler_type": "DUMMY",
            "train_size": n_train,
            "validation_size": n_val,
            "test_size": n_test,
            "batch_size": min(batch_size, max(2, n_train - lag)),
            "val_batch_size": min(batch_size, max(2, n_val - lag)),
            "test_batch_size": min(batch_size, max(2, n_test - lag)),
            "num_workers": 0,
            "sequential": True,
            "lag": lag,
        },
        **_run_args(tmp_path, name),
    )
    return dm, n_test


# ------------------------------------------------------------------
# 1. CELossDeepTICA Mathematical & Stability Tests
# ------------------------------------------------------------------


@pytest.mark.unit
def test_deep_tica_loss_matches_analytical_tica_eigenvalues(tmp_path):
    """CELossDeepTICA reversible score equals -sum(lambda_k^2) from TICAModule."""
    rng = np.random.default_rng(42)
    n = 400
    k = 3
    # Generate correlated AR(1) trajectories with distinct timescales
    x = np.zeros((n, k), dtype=np.float64)
    phis = np.array([0.96, 0.75, 0.20])
    for t in range(1, n):
        x[t] = phis * x[t - 1] + np.sqrt(1.0 - phis**2) * rng.normal(size=k)
    # Apply an arbitrary invertible linear mix
    mix = np.array([[1.2, 0.4, -0.3], [-0.5, 1.1, 0.6], [0.2, -0.7, 0.9]])
    x_mix = torch.tensor(x @ mix.T, dtype=TENSOR_PRECISION)

    tica = TICAModule(input_dim=k, latent_dim=k, lag=1, epsilon=1e-6, center=True)
    tica.fit(x_mix)
    expected_vamp2 = float(torch.sum(tica.eigenvalues**2).item())

    loss_fn = CELossDeepTICA(
        args={"tica_mode": "tica", "epsilon": 1e-6, "center": True},
        **_run_args(tmp_path, "loss_match"),
    )
    h_t = x_mix[:-1].clone().requires_grad_(True)
    h_lag = x_mix[1:].clone().requires_grad_(True)
    loss, meta = loss_fn(None, None, None, None, {"h_t": h_t, "h_lag": h_lag})

    assert np.isclose(-float(loss.item()), expected_vamp2, atol=1e-3)
    assert np.isclose(float(meta["vamp2_score"].item()), expected_vamp2, atol=1e-3)
    loss.backward()
    assert torch.isfinite(h_t.grad).all()
    assert torch.isfinite(h_lag.grad).all()


@pytest.mark.unit
def test_deep_tica_loss_degenerate_and_zero_eigenvalues_have_finite_grads(tmp_path):
    """Degenerate / identical / collapsed-noise dimensions never yield NaN gradients."""
    torch.manual_seed(0)
    # Identical columns + pure i.i.d. noise (degenerate eigenvalues at 0 and identical pairs)
    base = torch.randn(32, 1, dtype=TENSOR_PRECISION)
    h_t = torch.cat([base, base, torch.randn(32, 2, dtype=TENSOR_PRECISION)], dim=1).requires_grad_(True)
    h_lag = torch.cat([base, base, torch.randn(32, 2, dtype=TENSOR_PRECISION)], dim=1).requires_grad_(True)

    for cfg in [
        {"tica_mode": "tica", "score_power": 2.0},
        {"tica_mode": "vamp2", "score_power": 2.0},
        {"tica_mode": "tica", "n_components": 2, "score_power": 2.0},
        {"tica_mode": "tica", "n_components": 2, "score_power": 1.0},
        {"tica_mode": "vamp2", "n_components": 2, "score_power": 1.0},
    ]:
        h_t_in = h_t.detach().clone().requires_grad_(True)
        h_lag_in = h_lag.detach().clone().requires_grad_(True)
        loss_fn = CELossDeepTICA(args=cfg, **_run_args(tmp_path, "loss_deg"))
        loss, meta = loss_fn(None, None, None, None, {"h_t": h_t_in, "h_lag": h_lag_in})
        assert torch.isfinite(loss).all()
        assert "vamp2_score" in meta
        loss.backward()
        assert torch.isfinite(h_t_in.grad).all()
        assert torch.isfinite(h_lag_in.grad).all()


@pytest.mark.unit
def test_deep_tica_loss_validation_errors(tmp_path):
    """Invalid modes, missing meta keys, or batch size < 2 raise ValueError."""
    with pytest.raises(ValueError):
        CELossDeepTICA(args={"tica_mode": "invalid"}, **_run_args(tmp_path, "bad1"))
    with pytest.raises(ValueError):
        CELossDeepTICA(
            args={"tica_mode": "tica", "reversible": False},
            **_run_args(tmp_path, "bad2"),
        )

    loss_fn = CELossDeepTICA(args={}, **_run_args(tmp_path, "valid"))
    with pytest.raises(ValueError):
        loss_fn(None, None, None, None, {})
    with pytest.raises(ValueError):
        loss_fn(
            None,
            None,
            None,
            None,
            {
                "h_t": torch.randn(1, 2, dtype=TENSOR_PRECISION),
                "h_lag": torch.randn(1, 2, dtype=TENSOR_PRECISION),
            },
        )


# ------------------------------------------------------------------
# 2. DeepTICA Nonlinear Slow-Mode Recovery, TICA Head & Checkpointing
# ------------------------------------------------------------------


@pytest.mark.unit
def test_deeptica_recovers_nonlinear_slow_mode_better_than_linear_tica(tmp_path):
    """On a radially warped slow mode (zero linear correlation), DeepTICA beats linear TICA."""
    pl.seed_everything(7)
    rng = np.random.default_rng(7)
    n = 1200
    # Slow 2-state Markov process s_t in {-1, +1} (slow jump prob = 0.015)
    s = np.ones(n, dtype=np.float64)
    for t in range(1, n):
        s[t] = -s[t - 1] if rng.random() < 0.015 else s[t - 1]

    # Embed slow state into radius r(s) with uniform random angle theta:
    # Linear covariance between (x, y) and s is ~0, so linear TICA cannot separate s!
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    radius = np.where(s > 0, 2.5, 0.8) + rng.normal(0.0, 0.08, size=n)
    x0 = radius * np.cos(theta)
    x1 = radius * np.sin(theta)
    fast_noise = rng.normal(0.0, 2.0, size=(n, 2))
    features = np.column_stack([x0, x1, fast_noise])
    labels = s[:, None]

    dm, n_test = _make_colvar_dm(tmp_path, features, lag=1, batch_size=256, name="nl_dm")

    # Baseline: linear TICA
    tica_args = TICAModel.extract_args_from_datamodule(
        dm, {"latent_dim": 2, "lag": 1, "normIn": True}
    )
    tica_model = TICAModel(args=tica_args, **_run_args(tmp_path, "lin_tica"))
    tica_model.fit(datamodule=dm)
    x_test = torch.tensor(dm.get_test_dataset().get_data()[0], dtype=TENSOR_PRECISION)
    y_test = labels[-n_test:, 0]
    z_lin = tica_model.get_latent(x_test).detach().cpu().numpy()
    lin_corr = max(abs(np.corrcoef(z_lin[:, i], y_test)[0, 1]) for i in range(2))

    # DeepTICA with nonlinear encoder
    dt_args = DeepTICA.extract_args_from_datamodule(
        dm,
        {
            "encoder_network": [32, 16, 4],
            "latent_dim": 2,
            "activation": "tanh",
            "lrate": 5e-3,
            "normIn": True,
        },
    )
    model = DeepTICA(args=dt_args, **_run_args(tmp_path, "deeptica_nl"))
    model.set_norm(dm)

    trainer = pl.Trainer(
        max_epochs=25,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, datamodule=dm)

    assert bool(model.tica_fitted.item()) is True
    assert float(model.tica_eigenvalues[0].item()) > 0.80
    assert float(model.tica_eigenvalues[0].item()) >= float(model.tica_eigenvalues[1].item())

    # Check zero-mean, uncorrelated unit-variance property on train split
    x_train = torch.tensor(dm.get_train_dataset().get_data()[0], dtype=TENSOR_PRECISION)
    z_train = model.get_latent(x_train)
    assert np.allclose(z_train.mean(axis=0), 0.0, atol=0.15)
    cov_z = np.cov(z_train.T)
    assert abs(cov_z[0, 1]) < 0.15

    # DeepTICA recovers the nonlinear radial slow mode cleanly where linear TICA fails
    z_deep = model.get_latent(x_test)
    deep_corr = max(abs(np.corrcoef(z_deep[:, i], y_test)[0, 1]) for i in range(2))
    assert deep_corr > 0.85, f"Expected DeepTICA |r| > 0.85, got {deep_corr:.3f}"
    assert deep_corr > lin_corr + 0.35, (
        f"Expected DeepTICA ({deep_corr:.3f}) to vastly outperform linear TICA ({lin_corr:.3f})"
    )

    # Checkpoint round-trip preserves fitted TICA buffers exactly
    ckpt_path = str(tmp_path / "deeptica_fitted.ckpt")
    model.save_checkpoint(ckpt_path)
    reloaded = DeepTICA.load_from_checkpoint(
        ckpt_path, **_run_args(tmp_path, "deeptica_reloaded")
    )
    reloaded.eval()
    assert bool(reloaded.tica_fitted.item()) is True
    np.testing.assert_allclose(reloaded.get_latent(x_test), z_deep, rtol=1e-5, atol=1e-6)

    # Metatomic wrapper matches model.get_latent and compiles with TorchScript
    meta_model = model.get_metatomic_model().eval()
    with torch.no_grad():
        z_meta = meta_model(x_test).cpu().numpy()
    np.testing.assert_allclose(z_meta, z_deep, rtol=1e-5, atol=1e-6)
    scripted = torch.jit.script(meta_model)
    with torch.no_grad():
        z_script = scripted(x_test).cpu().numpy()
    np.testing.assert_allclose(z_script, z_deep, rtol=1e-5, atol=1e-6)


@pytest.mark.unit
def test_deeptica_requires_lagged_batches_for_training(tmp_path):
    """Training DeepTICA on a lag=0 datamodule raises a descriptive ValueError."""
    rng = np.random.default_rng(3)
    dm_static, _ = _make_colvar_dm(
        tmp_path,
        rng.normal(size=(60, 4)),
        lag=0,
        batch_size=16,
        name="static_dm",
    )
    args = DeepTICA.extract_args_from_datamodule(
        dm_static, {"encoder_network": [8, 2], "normIn": True}
    )
    model = DeepTICA(args=args, **_run_args(tmp_path, "dt_static"))
    model.set_norm(dm_static)
    batch = next(iter(dm_static.train_dataloader()))

    with pytest.raises(ValueError, match="time-lagged"):
        model.training_step(batch, 0)

    # Testing / inference on a static lag=0 datamodule works without error
    out = model.test_step(batch, 0)
    assert torch.isfinite(out).all()


# ------------------------------------------------------------------
# 3. VDeepTICA Variational IB Pruning & Metatomic Export
# ------------------------------------------------------------------


@pytest.mark.unit
def test_vdeeptica_recovers_slow_mode_and_prunes_noise_dims(tmp_path):
    """VDeepTICA with beta > 0 retains the slow mode and prunes redundant noise dimensions."""
    pl.seed_everything(11)
    rng = np.random.default_rng(11)
    n = 1200
    s = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        s[t] = 0.96 * s[t - 1] + np.sqrt(1.0 - 0.96**2) * rng.normal()
    # 1 slow feature + 3 fast i.i.d. noise features
    features = np.column_stack([s, rng.normal(0.0, 1.0, size=(n, 3))])
    labels = s[:, None]

    dm, n_test = _make_colvar_dm(tmp_path, features, lag=1, batch_size=256, name="vdt_dm")
    args = VDeepTICA.extract_args_from_datamodule(
        dm,
        {
            "encoder_network": [24, 12, 4],
            "activation": "tanh",
            "beta": 0.05,
            "lrate": 5e-3,
            "normIn": True,
        },
    )
    model = VDeepTICA(args=args, **_run_args(tmp_path, "vdeeptica"))
    model.set_norm(dm)

    trainer = pl.Trainer(
        max_epochs=30,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, datamodule=dm)

    x_test = torch.tensor(dm.get_test_dataset().get_data()[0], dtype=TENSOR_PRECISION)
    y_test = labels[-n_test:, 0]
    mu_np, logvar_np = model.get_latent(x_test)
    assert mu_np.shape == (x_test.shape[0], 4)
    assert logvar_np.shape == (x_test.shape[0], 4)

    # Per-dimension KLD: active slow dim should have substantially higher KLD than pruned dims
    kld_per_dim = 0.5 * np.mean(
        mu_np**2 + np.exp(logvar_np) - logvar_np - 1.0, axis=0
    )
    sorted_kld = np.sort(kld_per_dim)[::-1]
    assert sorted_kld[0] > 0.3, f"Expected active slow dim KLD > 0.3, got {sorted_kld}"
    assert sorted_kld[-1] < 0.25 * sorted_kld[0], (
        f"Expected redundant dims pruned relative to active dim, got {sorted_kld}"
    )

    best_corr = max(abs(np.corrcoef(mu_np[:, i], y_test)[0, 1]) for i in range(4))
    assert best_corr > 0.85, f"Expected VDeepTICA slow-mode |r| > 0.85, got {best_corr:.3f}"

    # Metatomic wrapper matches mu_np and compiles cleanly with TorchScript
    meta_model = model.get_metatomic_model().eval()
    with torch.no_grad():
        z_meta = meta_model(x_test).cpu().numpy()
    np.testing.assert_allclose(z_meta, mu_np, rtol=1e-5, atol=1e-6)
    scripted = torch.jit.script(meta_model)
    with torch.no_grad():
        z_script = scripted(x_test).cpu().numpy()
    np.testing.assert_allclose(z_script, mu_np, rtol=1e-5, atol=1e-6)
