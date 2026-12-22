"""Unit tests for physics losses, KLD losses/schedulers, and disentanglement metrics."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from collective_encoder import TENSOR_PRECISION
from collective_encoder.losses.bond_deviation import CELossBondDeviation
from collective_encoder.losses.kld_flow import CELossKLDFlow
from collective_encoder.losses.kld_gaussian_mixture import CELossKLDGaussianMixture
from collective_encoder.losses.kld_schedulers.auto import KLDAutoScheduler
from collective_encoder.losses.kld_schedulers.linear import KLDLinearScheduler
from collective_encoder.losses.kld_uniform_gaussian import CELossKLDUniformGaussian
from collective_encoder.losses.mse_dict import CELossMSEDict
from collective_encoder.losses.steric import CELossSteric
from collective_encoder.models.neural_nets.vae_net import VAE
from collective_encoder.testplotters.disentanglement_metrics.modularity import (
    DisentanglementModularityMetric,
)


@pytest.mark.unit
def test_bond_deviation_operates_on_output_across_full_batch(tmp_path):
    """CELossBondDeviation differentiates w.r.t. output and respects every sample in the batch."""
    loss_fn = CELossBondDeviation(
        args={"atomic_numbers": [6, 6], "bond_indices": [(0, 1)]},
        run_dir=str(tmp_path),
        verbose=False,
    )
    inp = torch.tensor(
        [[0.0, 0.0, 0.0, 1.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.5, 0.0, 0.0]],
        dtype=TENSOR_PRECISION,
    )
    # Sample 0 has ideal bond length (~1.52 A), sample 1 is heavily stretched (5.0 A)
    out_a = torch.tensor(
        [[0.0, 0.0, 0.0, 1.52, 0.0, 0.0], [0.0, 0.0, 0.0, 1.52, 0.0, 0.0]],
        dtype=TENSOR_PRECISION,
        requires_grad=True,
    )
    out_b = torch.tensor(
        [[0.0, 0.0, 0.0, 1.52, 0.0, 0.0], [0.0, 0.0, 0.0, 5.0, 0.0, 0.0]],
        dtype=TENSOR_PRECISION,
        requires_grad=True,
    )
    val_a, _ = loss_fn(inp, torch.zeros((2, 1)), out_a, torch.zeros((2, 1)), {})
    val_b, _ = loss_fn(inp, torch.zeros((2, 1)), out_b, torch.zeros((2, 1)), {})
    assert float(val_b.item()) > float(val_a.item()) + 1.0
    val_b.backward()
    assert out_b.grad is not None and float(out_b.grad[1].abs().sum().item()) > 0.0


@pytest.mark.unit
def test_steric_loss_excludes_bonded_pairs_and_reads_all_samples(tmp_path):
    """CELossSteric differentiates w.r.t. output, reads all batch samples, and excludes bonds."""
    # Two overlapping carbons at 0.3 A in sample 1 only
    inp = torch.zeros((2, 6), dtype=TENSOR_PRECISION)
    out = torch.tensor(
        [[0.0, 0.0, 0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.3, 0.0, 0.0]],
        dtype=TENSOR_PRECISION,
        requires_grad=True,
    )
    loss_no_bonds = CELossSteric(
        args={"atomic_numbers": [6, 6]}, run_dir=str(tmp_path), verbose=False
    )
    val, _ = loss_no_bonds(inp, torch.zeros((2, 1)), out, torch.zeros((2, 1)), {})
    assert float(val.item()) > 0.0
    val.backward()
    assert out.grad is not None and float(out.grad[1].abs().sum().item()) > 0.0

    # When (0, 1) is marked bonded, steric clash loss for that pair must be 0
    loss_with_bonds = CELossSteric(
        args={"atomic_numbers": [6, 6], "bond_indices": [(0, 1)]},
        run_dir=str(tmp_path),
        verbose=False,
    )
    val_bonded, _ = loss_with_bonds(
        inp, torch.zeros((2, 1)), out.detach().requires_grad_(True), torch.zeros((2, 1)), {}
    )
    assert float(val_bonded.item()) == 0.0


@pytest.mark.unit
def test_vae_physics_losses_init_and_aggregation(tmp_path):
    """VAE initializes and aggregates bond_deviation_loss and steric_loss cleanly."""
    model = VAE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (6,),
            "encoder_network": [6, 2],
            "decoder_network": [2, 6],
            "use_bond_deviation_loss": True,
            "use_steric_loss": True,
            "atomic_numbers": [6, 6],
            "bond_indices": [(0, 1)],
            "bond_deviation_weight": 2.0,
            "steric_weight": 3.0,
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    losses = {
        "rec_loss": torch.tensor(1.0),
        "reg_loss": torch.tensor(0.5),
        "bond_deviation_loss": torch.tensor(0.25),
        "steric_loss": torch.tensor(0.1),
    }
    total = model.aggregate_losses(losses)
    assert torch.isclose(total, torch.tensor(1.0 + 0.5 + 2.0 * 0.25 + 3.0 * 0.1))


@pytest.mark.unit
def test_kld_gaussian_mixture_is_sample_independent(tmp_path):
    """CELossKLDGaussianMixture computes per-sample KLD without mixing batch entries."""
    loss_fn = CELossKLDGaussianMixture(
        args={"n_components": 3}, run_dir=str(tmp_path), verbose=False
    )
    mu = torch.tensor([[0.1, -0.2], [2.0, -1.5]], dtype=TENSOR_PRECISION)
    logvar = torch.zeros_like(mu)
    z1 = torch.tensor([[0.2, -0.1], [2.1, -1.4]], dtype=TENSOR_PRECISION)
    z2 = torch.tensor([[0.2, -0.1], [9.5, 8.2]], dtype=TENSOR_PRECISION)

    kld1 = loss_fn.kld(None, z1, None, None, {"mu_latent": mu, "logvar_latent": logvar})
    kld2 = loss_fn.kld(None, z2, None, None, {"mu_latent": mu, "logvar_latent": logvar})
    assert kld1.shape == (2,)
    torch.testing.assert_close(kld1[0], kld2[0])


@pytest.mark.unit
def test_kld_uniform_gaussian_does_not_mutate_meta_when_clamped(tmp_path):
    """Below kld_max, CELossKLDUniformGaussian preserves grad and does not zero meta['kld']."""
    loss_fn = CELossKLDUniformGaussian(
        args={"kld_max_scheduler": "fixed", "kld_max_scheduler_args": {"value": 100.0}},
        run_dir=str(tmp_path),
        verbose=False,
    )
    mu = torch.tensor([[1.0, 2.0]], dtype=TENSOR_PRECISION, requires_grad=True)
    logvar = torch.zeros_like(mu)
    reg, meta = loss_fn(None, mu, None, None, {"mu_latent": mu, "logvar_latent": logvar})
    assert float(reg.item()) == 0.0
    assert reg.requires_grad
    assert float(meta["kld"].item()) > 0.0


@pytest.mark.unit
def test_kld_flow_is_quarantined():
    """CELossKLDFlow raises NotImplementedError cleanly while quarantined."""
    with pytest.raises(NotImplementedError):
        CELossKLDFlow(args={"latent_dim": 2})


@pytest.mark.unit
def test_mse_dict_all_nan_key_returns_finite_zero(tmp_path):
    """CELossMSEDict produces finite 0.0 instead of NaN when a key is all-NaN."""
    loss_fn = CELossMSEDict(
        args={"keys": ["a", "b"], "weights": [1.0, 1.0]},
        run_dir=str(tmp_path),
        verbose=False,
    )
    out = {
        "a": torch.tensor([1.0, 2.0], dtype=TENSOR_PRECISION, requires_grad=True),
        "b": torch.tensor([float("nan"), float("nan")], dtype=TENSOR_PRECISION),
    }
    lbl = {
        "a": torch.tensor([1.5, 2.5], dtype=TENSOR_PRECISION),
        "b": torch.tensor([float("nan"), float("nan")], dtype=TENSOR_PRECISION),
    }
    total, logged = loss_fn(None, None, out, lbl, {})
    assert torch.isfinite(total)
    assert torch.isfinite(logged["b"]) and float(logged["b"].item()) == 0.0
    assert not logged["a"].requires_grad


@pytest.mark.unit
def test_kld_schedulers_skip_sanity_checking_and_bootstrap_from_zero(tmp_path):
    """KLDAutoScheduler escapes kld_initial=0.0 and both schedulers skip sanity_checking."""
    auto = KLDAutoScheduler(
        args={"kld_initial": 0.0, "kld_max": 1.0, "increase_factor": 0.2},
        run_dir=str(tmp_path),
        verbose=False,
    )
    linear = KLDLinearScheduler(
        args={"start_value": 0.0, "end_value": 1.0, "start_epoch": 1, "end_epoch": 5},
        run_dir=str(tmp_path),
        verbose=False,
    )

    sanity_pl = SimpleNamespace(
        trainer=SimpleNamespace(sanity_checking=True, callback_metrics={"val_rec_loss": 1.0})
    )
    auto.on_validation_epoch_end(sanity_pl)
    linear.on_validation_epoch_end(sanity_pl)
    assert auto.get_kld_max() == 0.0
    assert linear.epoch == 1

    real_pl_1 = SimpleNamespace(
        trainer=SimpleNamespace(sanity_checking=False, callback_metrics={"val_rec_loss": 1.0})
    )
    auto.on_validation_epoch_end(real_pl_1)  # improves from inf -> 1.0
    assert auto.get_kld_max() == 0.0

    real_pl_2 = SimpleNamespace(
        trainer=SimpleNamespace(sanity_checking=False, callback_metrics={"val_rec_loss": 1.2})
    )
    auto.on_validation_epoch_end(real_pl_2)  # stalled -> must increase above 0.0
    assert auto.get_kld_max() > 0.0


@pytest.mark.unit
def test_modularity_formula_rewards_modular_representation(tmp_path):
    """DisentanglementModularityMetric gives high score (~1) to modular latents and handles <10 samples."""
    rng = np.random.default_rng(42)
    f1 = rng.uniform(-1, 1, size=200)
    f2 = rng.uniform(-1, 1, size=200)
    # Perfectly modular: LD_1 = f1, LD_2 = f2
    z_mod = np.column_stack([f1, f2])
    # Completely entangled: both latents equal f1 + f2
    z_ent = np.column_stack([f1 + f2, f1 - f2])

    base_dis_args = {
        "generative_factors": ["f1", "f2"],
        "latent_dimensions": ["LD_1", "LD_2"],
        "labels_selection": {"f1": "f1", "f2": "f2"},
        "latents_selection": {"LD_1": 0, "LD_2": 1},
        "num_models": 3,
        "compute_explicitness": False,
        "plot_mi_matrix": False,
    }
    plotter_mod = DisentanglementModularityMetric(
        args=base_dis_args,
        run_dir=str(tmp_path / "mod"),
        verbose=False,
    )
    plotter_mod.plot(
        data=None,
        latent=z_mod,
        pred=None,
        labels={"f1": f1, "f2": f2},
        meta={},
    )
    plotter_ent = DisentanglementModularityMetric(
        args=base_dis_args,
        run_dir=str(tmp_path / "ent"),
        verbose=False,
    )
    plotter_ent.plot(
        data=None,
        latent=z_ent,
        pred=None,
        labels={"f1": f1, "f2": f2},
        meta={},
    )
    mod_score = plotter_mod.get_metrics()["modularity_score"]
    ent_score = plotter_ent.get_metrics()["modularity_score"]
    assert mod_score > 0.85
    assert mod_score > ent_score

    # Small-sample (< 10) guard must not crash
    plotter_small = DisentanglementModularityMetric(
        args={**base_dis_args, "num_models": 2},
        run_dir=str(tmp_path / "small"),
        verbose=False,
    )
    plotter_small.plot(
        data=None,
        latent=z_mod[:6],
        pred=None,
        labels={"f1": f1[:6], "f2": f2[:6]},
        meta={},
    )
    assert "modularity_score" in plotter_small.get_metrics()
