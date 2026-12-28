"""Regression tests for Workstream A2 (v2 remediation: models, losses, metrics, eval)."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.data import Data

from collective_encoder import TENSOR_PRECISION
from collective_encoder.datamodules.colvars import ColvarsDataModule
from collective_encoder.datasets.utils.bondgraph import build_template_graph
from collective_encoder.losses.deep_tica import CELossDeepTICA
from collective_encoder.losses.kld_gaussian_mixture import CELossKLDGaussianMixture
from collective_encoder.losses.kld_schedulers.auto import KLDAutoScheduler
from collective_encoder.losses.kld_uniform_gaussian import CELossKLDUniformGaussian
from collective_encoder.losses.mse_dict import CELossMSEDict
from collective_encoder.losses.steric import CELossSteric
from collective_encoder.metrics.mae_dict import CEMetricMAEDict
from collective_encoder.models.ica_model import ICAModel
from collective_encoder.models.modules.fast_ica import FastICAModule
from collective_encoder.models.modules.pca import PCAModule
from collective_encoder.models.modules.tica import TICAModule
from collective_encoder.models.neural_nets.ae_net import AE
from collective_encoder.models.neural_nets.bge import BondGraphEncoderDecoder
from collective_encoder.models.neural_nets.deep_tica import DeepTICA, VDeepTICA
from collective_encoder.models.neural_nets.modules.automorphism_aligner import (
    AutomorphismAligner,
)
from collective_encoder.models.neural_nets.vae_net import VAE
from collective_encoder.models.pca_model import PCAModel
from collective_encoder.models.tica_model import TICAModel
from collective_encoder.testplotters.disentanglement import DisentanglementPlotter
from collective_encoder.testplotters.disentanglement_metrics.beta import (
    DisentanglementBetaMetric,
)
from collective_encoder.testplotters.disentanglement_metrics.dci import (
    DisentanglementDCIMetric,
)
from collective_encoder.testplotters.disentanglement_metrics.factor import (
    DisentanglementFactorMetric,
)
from collective_encoder.testplotters.disentanglement_metrics.modularity import (
    DisentanglementModularityMetric,
)
from collective_encoder.testplotters.latent_correlations import (
    LatentCorrelationsPlotter,
)
from collective_encoder.testplotters.simple import SimplePlotter

pytestmark = pytest.mark.unit


def _run_args(tmp_path: Path, name: str) -> dict:
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return {
        "run_dir": str(run_dir),
        "verbose": False,
        "root_logger_name": "test_remediation_v2_models_eval",
    }


def _make_colvar_dm(
    tmp_path: Path,
    features: np.ndarray,
    *,
    lag: int = 1,
    batch_size: int = 16,
    name: str = "dm",
) -> ColvarsDataModule:
    feat_cols = [f"f{i}" for i in range(features.shape[1])]
    colvar_path = tmp_path / f"{name}.colvar"
    header = "#! FIELDS time " + " ".join(feat_cols) + "\n"
    t = np.arange(features.shape[0], dtype=np.float64)[:, None]
    with open(colvar_path, "w") as fh:
        fh.write(header)
        np.savetxt(fh, np.hstack([t, features]), fmt="%.8f")

    n_total = features.shape[0]
    n_train = int(0.7 * n_total)
    n_val = int(0.15 * n_total)
    n_test = n_total - n_train - n_val
    return ColvarsDataModule(
        args={
            "datareader_type": "PLUMED_OUTPUT",
            "datareader_args": {
                "plumed_file": str(colvar_path),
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


# ------------------------------------------------------------------
# P0-1: CELossKLDGaussianMixture regression & z_sample usage
# ------------------------------------------------------------------


def test_p0_1_kld_gaussian_mixture_forward_executes_gmm_and_uses_z_sample(tmp_path):
    """CELossKLDGaussianMixture.forward() uses GMM prior and meta['z_sample'], not N(0,1)."""
    torch.manual_seed(0)
    mu = torch.tensor([[1.0, 0.2], [-1.0, -0.3], [0.0, 0.5]], dtype=TENSOR_PRECISION)
    logvar = torch.full_like(mu, -0.5)
    z_sample = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    uni = CELossKLDUniformGaussian(args={}, **_run_args(tmp_path, "uni"))
    gmm = CELossKLDGaussianMixture(
        args={"n_components": 3}, **_run_args(tmp_path, "gmm")
    )

    # Pass deterministic `mu` as `latent` (like VDeepTICA) and stochastic `z_sample` in meta
    meta = {"mu_latent": mu, "logvar_latent": logvar, "z_sample": z_sample}
    loss_uni, _ = uni(None, mu, None, None, meta)
    loss_gmm, _ = gmm(None, mu, None, None, meta)

    expected_gmm = torch.mean(gmm.kld(None, mu, None, None, meta))
    torch.testing.assert_close(loss_gmm, expected_gmm)
    assert not torch.isclose(loss_gmm, loss_uni, atol=1e-4)

    # Verify changing meta['z_sample'] changes GMM KLD even when `latent` stays fixed at `mu`
    meta_alt = {"mu_latent": mu, "logvar_latent": logvar, "z_sample": z_sample + 2.0}
    loss_gmm_alt, _ = gmm(None, mu, None, None, meta_alt)
    assert not torch.isclose(loss_gmm, loss_gmm_alt, atol=1e-4)

    # Also verify end-to-end inside VDeepTICA
    torch.manual_seed(42)
    base_args = {
        "dataset_type": "COLVAR",
        "datapoint_shape": (4,),
        "encoder_network": [8, 2],
        "beta": 0.5,
    }
    v_uni = VDeepTICA(
        args={**base_args, "kld_type": "gaussian"}, **_run_args(tmp_path, "v_uni")
    )
    v_gmm = VDeepTICA(
        args={**base_args, "kld_type": "gaussian_mixture", "kld_args": {"n_components": 3}},
        **_run_args(tmp_path, "v_gmm"),
    )
    v_gmm.load_state_dict(v_uni.state_dict(), strict=False)
    v_uni.train()
    v_gmm.train()

    x0 = torch.randn(16, 4, dtype=TENSOR_PRECISION)
    x1 = torch.randn(16, 4, dtype=TENSOR_PRECISION)
    lbl = torch.zeros(16, 1, dtype=TENSOR_PRECISION)
    torch.manual_seed(99)
    l_uni = v_uni.training_step((x0, lbl, x1), 0)
    torch.manual_seed(99)
    l_gmm = v_gmm.training_step((x0, lbl, x1), 0)
    assert not torch.isclose(l_uni, l_gmm, atol=1e-4)


# ------------------------------------------------------------------
# P0-2: Default float32 subprocess dtype alignment
# ------------------------------------------------------------------


def test_p0_2_default_float32_subprocess_no_dtype_mismatch(tmp_path):
    """Under default torch.float32, CENetBase and DeepTICA _step() never crash."""
    code = f"""
import torch
assert torch.get_default_dtype() == torch.float32

from collective_encoder.models.neural_nets.ae_net import AE
from collective_encoder.models.neural_nets.vae_net import VAE
from collective_encoder.models.neural_nets.deep_tica import DeepTICA, VDeepTICA

run_args = {{"run_dir": {str(tmp_path)!r}, "verbose": False}}
x32 = torch.randn(8, 4, dtype=torch.float32)
x32_lag = torch.randn(8, 4, dtype=torch.float32)
y32 = torch.zeros(8, 1, dtype=torch.float32)

ae = AE(args={{"dataset_type": "DEFAULT", "datapoint_shape": (4,), "encoder_network": [8, 2], "decoder_network": [8]}}, **run_args)
assert torch.isfinite(ae.training_step((x32, y32), 0))
assert torch.isfinite(ae.test_step((x32, y32), 0))

vae = VAE(args={{"dataset_type": "DEFAULT", "datapoint_shape": (4,), "encoder_network": [8, 2], "decoder_network": [8]}}, **run_args)
assert torch.isfinite(vae.training_step((x32, y32), 0))

dt = DeepTICA(args={{"dataset_type": "COLVAR", "datapoint_shape": (4,), "encoder_network": [8, 2]}}, **run_args)
assert torch.isfinite(dt.training_step((x32, y32, x32_lag), 0))
assert torch.isfinite(dt.test_step((x32, y32), 0))

vdt = VDeepTICA(args={{"dataset_type": "COLVAR", "datapoint_shape": (4,), "encoder_network": [8, 2]}}, **run_args)
assert torch.isfinite(vdt.training_step((x32, y32, x32_lag), 0))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ------------------------------------------------------------------
# P0-3: bf16-true support in CELossDeepTICA and VAE
# ------------------------------------------------------------------


def test_p0_3_bf16_true_deep_tica_and_vae(tmp_path):
    """CELossDeepTICA and VAE train cleanly under BFloat16 (bf16-true)."""
    torch.manual_seed(0)
    h_t = torch.randn(16, 3, dtype=torch.bfloat16, requires_grad=True)
    h_lag = (0.8 * h_t.detach() + 0.2 * torch.randn(16, 3, dtype=torch.bfloat16)).requires_grad_(True)

    for mode in ("tica", "vamp2"):
        loss_fn = CELossDeepTICA(
            args={"tica_mode": mode}, **_run_args(tmp_path, f"bf16_{mode}")
        )
        h0 = h_t.detach().clone().requires_grad_(True)
        h1 = h_lag.detach().clone().requires_grad_(True)
        loss, meta = loss_fn(None, None, None, None, {"h_t": h0, "h_lag": h1})
        assert torch.isfinite(loss)
        assert torch.isfinite(meta["vamp2_score"])
        loss.backward()
        assert h0.grad is not None and torch.isfinite(h0.grad).all()
        assert h1.grad is not None and torch.isfinite(h1.grad).all()

    # VAE reparametrize_multivariate + Trainer(precision="bf16-true")
    vae = VAE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (6,),
            "encoder_network": [8, 3],
            "decoder_network": [8],
        },
        **_run_args(tmp_path, "vae_bf16"),
    )
    mu = torch.randn(4, 3, dtype=torch.bfloat16, requires_grad=True)
    logvar = torch.zeros(4, 3, dtype=torch.bfloat16, requires_grad=True)
    z = vae.reparametrize_multivariate(mu, logvar)
    assert z.dtype == torch.bfloat16 and torch.isfinite(z).all()
    z.sum().backward()
    assert mu.grad is not None

    x = torch.randn(16, 6, dtype=torch.float32)
    y = torch.zeros(16, 1, dtype=torch.float32)
    dl = DataLoader(TensorDataset(x, y), batch_size=8)
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        precision="bf16-true",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(vae, train_dataloaders=dl)


# ------------------------------------------------------------------
# P1-1: POSITIONS (B, N_atoms, 3) compatibility
# ------------------------------------------------------------------


def test_p1_1_positions_3d_inputs_supported_in_flat_and_analytical_models(tmp_path):
    """DeepTICA, VDeepTICA, PCA, ICA, and TICA flatten (B, N_atoms, 3) POSITIONS cleanly."""
    torch.manual_seed(0)
    n_samples, n_atoms = 40, 4
    pos = torch.randn(n_samples, n_atoms, 3, dtype=TENSOR_PRECISION)
    pos_lag = 0.9 * pos + 0.1 * torch.randn_like(pos)
    lbl = torch.zeros(n_samples, 1, dtype=TENSOR_PRECISION)

    for cls in (DeepTICA, VDeepTICA):
        model = cls(
            args={
                "dataset_type": "POSITIONS",
                "datapoint_shape": (n_atoms, 3),
                "encoder_network": [16, 3],
                "latent_dim": 2,
            },
            **_run_args(tmp_path, f"pos_{cls.__name__}"),
        )
        assert model.input_dim == n_atoms * 3
        assert model.get_norm_len() == n_atoms * 3
        out, z, _ = model(pos[:8])
        assert out is None and z.shape == (8, 2)
        loss = model.training_step((pos[:8], lbl[:8], pos_lag[:8]), 0)
        assert torch.isfinite(loss)
        meta_m = model.get_metatomic_model().eval()
        with torch.no_grad():
            z_meta = meta_m(pos[:8])
        assert z_meta.shape == (8, 2)

    for cls in (PCAModel, ICAModel, TICAModel):
        model = cls(
            args={
                "dataset_type": "POSITIONS",
                "datapoint_shape": (n_atoms, 3),
                "latent_dim": 2,
                "normIn": True,
            },
            **_run_args(tmp_path, f"pos_{cls.__name__}"),
        )
        assert model.input_dim == n_atoms * 3
        assert model.get_norm_len() == n_atoms * 3
        model.fit(X=pos)
        _, z, _ = model(pos[:8])
        assert z.shape == (8, 2)
        assert model.get_latent(pos[:8]).shape == (8, 2)
        rec = model.get_decoded(z)
        assert rec.shape == (8, n_atoms, 3)


# ------------------------------------------------------------------
# P1-2: BondGraphEncoderDecoder._init_decoder forwards out_labels
# ------------------------------------------------------------------


def test_p1_2_bge_custom_out_labels_forwarded_to_decoder(tmp_path):
    """BondGraphEncoderDecoder forwards custom out_labels to BondGraphDecoder."""
    z_nums = [6, 6, 6, 6]
    bonds = [(0, 1), (1, 2), (2, 3)]
    tmpl = build_template_graph(z_nums, bonds, k=2, dtype=TENSOR_PRECISION)
    label_indices = ([[0, 1], [1, 2], [2, 3]], [[0, 1, 2], [1, 2, 3]], [[0, 1, 2, 3]])
    custom_labels = ["my_bonds", "my_angles", "my_cos", "my_sin"]

    model = BondGraphEncoderDecoder(
        args={
            "out_labels": custom_labels,
            "encoder_args": {
                "node_feat": 3,
                "edge_feat": 5,
                "latent_dim": 4,
                "hidden_dim": 8,
                "num_layers": 1,
                "heads": 2,
            },
            "decoder_args": {
                "template_khop": 2,
                "template_data": tmpl,
                "label_indices": label_indices,
                "hidden_dim": 8,
                "num_layers": 1,
                "heads": 2,
                "final_mlp_layers": 1,
            },
        },
        **_run_args(tmp_path, "bge_custom_labels"),
    )
    assert model.decoder_net.out_labels == custom_labels
    preds = model.decoder_net(torch.randn(2, 4, dtype=TENSOR_PRECISION))
    assert list(preds.keys()) == custom_labels


# ------------------------------------------------------------------
# P1-3: NaN predictions propagate NaN (not 0.0)
# ------------------------------------------------------------------


def test_p1_3_nan_predictions_propagate_nan_in_losses_metrics_aligner(tmp_path):
    """NaN predictions with valid targets produce NaN (never silently masked to 0.0)."""
    loss_fn = CELossMSEDict(
        args={"keys": ["a", "b"], "weights": [1.0, 1.0]},
        **_run_args(tmp_path, "nan_mse"),
    )
    metric_fn = CEMetricMAEDict(
        args={"keys": ["a", "b"]},
        **_run_args(tmp_path, "nan_mae"),
    )
    out_nan = {
        "a": torch.tensor([float("nan"), float("nan")], dtype=TENSOR_PRECISION),
        "b": torch.tensor([float("nan"), float("nan")], dtype=TENSOR_PRECISION),
    }
    lbl_valid_a_pad_b = {
        "a": torch.tensor([1.0, 2.0], dtype=TENSOR_PRECISION),
        "b": torch.tensor([float("nan"), float("nan")], dtype=TENSOR_PRECISION),
    }
    total_loss, logged_loss = loss_fn(None, None, out_nan, lbl_valid_a_pad_b, {})
    assert torch.isnan(total_loss)
    assert torch.isnan(logged_loss["a"])
    assert torch.isfinite(logged_loss["b"]) and float(logged_loss["b"].item()) == 0.0

    total_mae, logged_mae = metric_fn(None, None, out_nan, lbl_valid_a_pad_b, {})
    assert torch.isnan(total_mae)
    assert torch.isnan(logged_mae["a_mae"])
    assert torch.isfinite(logged_mae["b_mae"]) and float(logged_mae["b_mae"].item()) == 0.0

    # AutomorphismAligner._mean_elem_loss_over_coords
    elem_fn = torch.nn.SmoothL1Loss(reduction="none", beta=0.05)
    out_exp = torch.tensor([[[float("nan"), 1.0]]], dtype=TENSOR_PRECISION)
    y_valid = torch.tensor([[[0.5, float("nan")]]], dtype=TENSOR_PRECISION)
    cost = AutomorphismAligner._mean_elem_loss_over_coords(elem_fn, out_exp, y_valid)
    assert torch.isnan(cost).all()


# ------------------------------------------------------------------
# P1-4, P1-5, P1-6: Disentanglement & Correlation Plotters
# ------------------------------------------------------------------


def test_p1_4_factor_metric_excludes_constant_pruned_dims(tmp_path):
    """DisentanglementFactorMetric ignores constant/pruned latent dims instead of collapsing."""
    rng = np.random.default_rng(7)
    n = 600
    f1 = rng.uniform(-1.0, 1.0, size=n)
    f2 = rng.uniform(-1.0, 1.0, size=n)
    # 2 perfectly disentangled dims + 1 constant pruned dim
    z = np.column_stack([f1, f2, np.zeros(n)])

    metric = DisentanglementFactorMetric(
        args={
            "generative_factors": ["f1", "f2"],
            "latent_dimensions": ["LD_1", "LD_2", "LD_3"],
            "labels_selection": {"f1": "f1", "f2": "f2"},
            "latents_selection": {"LD_1": 0, "LD_2": 1, "LD_3": 2},
            "num_models": 3,
            "seed": 42,
            "plot_confusion_matrix": False,
        },
        **_run_args(tmp_path, "factor_pruned"),
    )
    metric.plot(data=None, latent=z, pred=None, labels={"f1": f1, "f2": f2}, meta={})
    assert metric.get_metrics()["factor_score"] > 0.90


def test_p1_5_disentanglement_plotter_transformed_generative_factors(tmp_path):
    """DisentanglementPlotter resolves generative_factors referencing transformed_values."""
    rng = np.random.default_rng(13)
    n = 300
    phi = rng.uniform(-np.pi, np.pi, size=n)
    psi = rng.uniform(-np.pi, np.pi, size=n)
    z = np.column_stack([phi, psi])

    dp = DisentanglementPlotter(
        args={
            "name": "DIS",
            "metrics": ["mig"],
            "transformed_values": {"phi_ang": "sin_cos_to_angle:sin_phi:cos_phi"},
            "generative_factors": ["phi_ang", "psi"],
            "num_models": 2,
            "seed": 13,
            "plot_mi_matrix": False,
        },
        **_run_args(tmp_path, "dis_transformed"),
    )
    dp.plot(
        data=None,
        latent=z,
        pred=None,
        labels={"sin_phi": np.sin(phi), "cos_phi": np.cos(phi), "psi": psi},
        meta={},
    )
    assert dp.get_metrics()["DIS_mig"] > 0.7
    # P2: No junk test_plotter_disentanglement* subdirectories left behind
    junk_dirs = [
        p.name
        for p in Path(dp.outpath).iterdir()
        if p.is_dir() and p.name.startswith("test_plotter_disentanglement")
    ]
    assert junk_dirs == []


def test_p1_6_correlation_plotters_finite_with_constant_latent_dim(tmp_path):
    """SimplePlotter & LatentCorrelationsPlotter use nanmean/nanmax when a latent dim is constant."""
    rng = np.random.default_rng(5)
    n = 200
    x1 = rng.normal(size=n)
    x2 = 0.5 * x1 + rng.normal(scale=0.5, size=n)
    z_const = np.column_stack([x1, x2, np.ones(n)])

    lc = LatentCorrelationsPlotter(
        args={"name": "LC"},
        **_run_args(tmp_path, "lc_const"),
    )
    lc.plot(data=None, latent=z_const, pred=None, labels={}, meta={})
    metrics = lc.get_metrics()
    for key in ("LC_avg", "LC_max", "LC_min", "LC_mean_abs"):
        assert np.isfinite(metrics[key]), f"{key} was not finite: {metrics[key]}"

    # All-constant latents should safely fall back to 0.0 instead of NaN
    sp = SimplePlotter(
        args={
            "latents_selection": {"L1": 0, "L2": 1},
            "correlations": [{"name": "C", "x": "L1:L2", "y": "L1:L2", "type": "pearson"}],
        },
        **_run_args(tmp_path, "sp_all_const"),
    )
    sp.plot(data=None, latent=np.ones((50, 2)), pred=None, labels={}, meta={})
    assert sp.get_metrics()["C_avg"] == 0.0
    assert sp.get_metrics()["C_max"] == 0.0


# ------------------------------------------------------------------
# P1-7: PCAModule, FastICAModule, TICAModule after .float()
# ------------------------------------------------------------------


def test_p1_7_analytical_modules_work_after_float_cast():
    """PCAModule, FastICAModule, and TICAModule do not crash after .float()."""
    torch.manual_seed(0)
    X64 = torch.randn(40, 5, dtype=torch.float64)
    X32 = X64.float()

    for mod in (
        PCAModule(input_dim=5, latent_dim=2),
        FastICAModule(input_dim=5, latent_dim=2),
        TICAModule(input_dim=5, latent_dim=2, lag=1),
    ):
        mod.fit(X64)
        mod.float()
        z = mod(X32)
        assert z.dtype == torch.float32 and z.shape == (40, 2)
        x_rec = mod.inverse(z)
        assert x_rec.dtype == torch.float32 and x_rec.shape == (40, 5)


# ------------------------------------------------------------------
# P1-8: extra_test_metrics preserved & latent-only test metrics run
# ------------------------------------------------------------------


def test_p1_8_extra_test_metrics_preserved_and_run_when_output_is_none(tmp_path):
    """DeepTICA/VDeepTICA/BGE preserve extra_test_metrics and run KLD with output=None."""
    vdt = VDeepTICA(
        args={
            "dataset_type": "COLVAR",
            "datapoint_shape": (4,),
            "encoder_network": [8, 2],
            "extra_test_metrics": [{"name": "KLD", "args": {}}],
        },
        **_run_args(tmp_path, "vdt_kld_metric"),
    )
    assert "KLD" in vdt.test_metrics
    assert "mae" not in vdt.test_metrics

    x = torch.randn(10, 4, dtype=TENSOR_PRECISION)
    y = torch.zeros(10, 1, dtype=TENSOR_PRECISION)
    called = []
    orig_kld = vdt.test_metrics["KLD"]

    def _spy_kld(inp, latent, output, labels, meta):
        val, m = orig_kld(inp, latent, output, labels, meta)
        called.append(float(val.item()))
        return val, m

    vdt.test_metrics["KLD"] = _spy_kld
    vdt.test_step((x, y), 0)
    assert len(called) == 1 and np.isfinite(called[0])

    # Also verify CEModelBase.test() runs latent-only metrics when output is None
    dm = SimpleNamespace(
        test_dataloader=lambda: [(x, y)],
        get_label_names=lambda: ["lbl"],
    )
    called.clear()
    vdt.test(dm)
    assert len(called) == 1 and np.isfinite(called[0])

    # BGE also preserves extra_test_metrics alongside dict MAE
    z_nums = [6, 6, 6, 6]
    bonds = [(0, 1), (1, 2), (2, 3)]
    tmpl = build_template_graph(z_nums, bonds, k=2, dtype=TENSOR_PRECISION)
    label_indices = ([[0, 1], [1, 2], [2, 3]], [[0, 1, 2], [1, 2, 3]], [[0, 1, 2, 3]])
    bge = BondGraphEncoderDecoder(
        args={
            "extra_test_metrics": [{"name": "KLD", "args": {}}],
            "encoder_args": {
                "node_feat": 3,
                "edge_feat": 5,
                "latent_dim": 4,
                "hidden_dim": 8,
                "num_layers": 1,
                "heads": 2,
            },
            "decoder_args": {
                "template_khop": 2,
                "template_data": tmpl,
                "label_indices": label_indices,
                "hidden_dim": 8,
                "num_layers": 1,
                "heads": 2,
                "final_mlp_layers": 1,
            },
        },
        **_run_args(tmp_path, "bge_extra_metrics"),
    )
    assert "mae" in bge.test_metrics and "KLD" in bge.test_metrics


# ------------------------------------------------------------------
# P1-9: DeepTICA.fit_tica_head edge cases
# ------------------------------------------------------------------


def test_p1_9_deeptica_fit_tica_head_standalone_and_no_val(tmp_path):
    """fit_tica_head handles standalone normIn=True and limit_val_batches=0."""
    rng = np.random.default_rng(1)
    n = 100
    s = np.cumsum(rng.normal(scale=0.1, size=(n, 3)), axis=0)
    dm = _make_colvar_dm(tmp_path, s, lag=1, batch_size=24, name="p19_dm")

    args = DeepTICA.extract_args_from_datamodule(
        dm,
        {"encoder_network": [8, 3], "latent_dim": 2, "normIn": True},
    )
    # 1. Standalone fit_tica_head before set_norm(dm)
    model_standalone = DeepTICA(args=args, **_run_args(tmp_path, "dt_standalone"))
    assert bool(model_standalone.normSet.item()) is False
    model_standalone.fit_tica_head(dm)
    assert bool(model_standalone.normSet.item()) is True
    assert bool(model_standalone.tica_fitted.item()) is True

    # 2. Training with limit_val_batches=0 still fits TICA head via on_train_end()
    model_noval = DeepTICA(args=args, **_run_args(tmp_path, "dt_noval"))
    model_noval.set_norm(dm)
    trainer = pl.Trainer(
        max_epochs=2,
        limit_val_batches=0,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model_noval, datamodule=dm)
    assert bool(model_noval.tica_fitted.item()) is True


# ------------------------------------------------------------------
# P1-10: CENetBase.losses is nn.ModuleDict
# ------------------------------------------------------------------


def test_p1_10_cenetbase_losses_is_moduledict(tmp_path):
    """CENetBase.losses is an nn.ModuleDict that participates in .float() and state_dict()."""
    vae = VAE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (4,),
            "encoder_network": [8, 2],
            "decoder_network": [8],
            "kld_args": {
                "kld_max_type": "Linear",
                "kld_max_scheduler_args": {
                    "start_value": 0.0,
                    "end_value": 2.0,
                    "start_epoch": 1,
                    "end_epoch": 5,
                },
            },
        },
        **_run_args(tmp_path, "moduledict_vae"),
    )
    assert isinstance(vae.losses, torch.nn.ModuleDict)

    # KLD scheduler state round-trips cleanly via state_dict / load_state_dict
    vae.losses["reg_loss"].kld_scheduler.epoch = 4
    sd = vae.state_dict()
    assert "losses.reg_loss.kld_scheduler.epoch" in sd

    vae2 = VAE(
        args=vae.args,
        **_run_args(tmp_path, "moduledict_vae2"),
    )
    assert vae2.losses["reg_loss"].kld_scheduler.epoch == 1
    vae2.load_state_dict(sd)
    assert vae2.losses["reg_loss"].kld_scheduler.epoch == 4

    # Assigning a plain dict of nn.Modules to self.losses auto-wraps into ModuleDict
    ae = AE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (4,),
            "encoder_network": [8, 2],
            "decoder_network": [8],
        },
        **_run_args(tmp_path, "moduledict_ae"),
    )
    ae.losses = {"custom": CELossMSEDict(args={"keys": ["a"]}, **_run_args(tmp_path, "c"))}
    assert isinstance(ae.losses, torch.nn.ModuleDict)


# ------------------------------------------------------------------
# P2 regressions: AEBase, BGE clone, DeepTICA small batch & val det,
# KLDAutoScheduler NaN, Steric continuity, DCI scaling, Modularity,
# BaseTestPlotter reset
# ------------------------------------------------------------------


def test_p2_models_losses_and_eval_fixes(tmp_path):
    """Verify P2 fixes across AEBase, BGE, CELossDeepTICA, VDeepTICA, KLDAutoScheduler, Steric, DCI, Modularity, and BaseTestPlotter."""
    # 1. AEBase.export_latent bool flag no longer shadows save_latent method
    ae = AE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (4,),
            "encoder_network": [8, 2],
            "decoder_network": [8],
        },
        **_run_args(tmp_path, "p2_ae"),
    )
    assert isinstance(ae.export_latent, bool)
    assert callable(ae.save_latent)

    # 2. BGE._normalize clones PyG Data without mutating caller's input
    z_nums = [6, 6, 6, 6]
    bonds = [(0, 1), (1, 2), (2, 3)]
    tmpl = build_template_graph(z_nums, bonds, k=2, dtype=TENSOR_PRECISION)
    label_indices = ([[0, 1], [1, 2], [2, 3]], [[0, 1, 2], [1, 2, 3]], [[0, 1, 2, 3]])
    bge = BondGraphEncoderDecoder(
        args={
            "normIn": True,
            "encoder_args": {
                "node_feat": 3,
                "edge_feat": 5,
                "latent_dim": 4,
                "hidden_dim": 8,
                "num_layers": 1,
                "heads": 2,
            },
            "decoder_args": {
                "template_khop": 2,
                "template_data": tmpl,
                "label_indices": label_indices,
                "hidden_dim": 8,
                "num_layers": 1,
                "heads": 2,
                "final_mlp_layers": 1,
            },
        },
        **_run_args(tmp_path, "p2_bge_norm"),
    )
    bge.Mean.fill_(1.0)
    bge.Range.fill_(2.0)
    bge.normSet.fill_(True)
    raw_g = Data(
        x=torch.ones((4, 3), dtype=TENSOR_PRECISION) * 3.0,
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.ones((2, 5), dtype=TENSOR_PRECISION) * 5.0,
    )
    orig_x = raw_g.x.clone()
    orig_ea = raw_g.edge_attr.clone()
    norm_g = bge._normalize(raw_g)
    assert norm_g is not raw_g
    torch.testing.assert_close(raw_g.x, orig_x)
    torch.testing.assert_close(raw_g.edge_attr, orig_ea)
    assert not getattr(raw_g, "_normalized", False)
    assert getattr(norm_g, "_normalized", False)

    # 3. CELossDeepTICA(allow_small_batch=True) handles batch size 1 with grad
    loss_sb = CELossDeepTICA(
        args={"allow_small_batch": True}, **_run_args(tmp_path, "p2_sb")
    )
    h0 = torch.randn(1, 3, dtype=TENSOR_PRECISION, requires_grad=True)
    h1 = torch.randn(1, 3, dtype=TENSOR_PRECISION, requires_grad=True)
    val_sb, meta_sb = loss_sb(None, None, None, None, {"h_t": h0, "h_lag": h1})
    assert float(val_sb.item()) == 0.0 and val_sb.requires_grad
    assert "vamp2_score" in meta_sb

    # 4. VDeepTICA validation step is deterministic (uses mu, not stochastic sample)
    vdt = VDeepTICA(
        args={
            "dataset_type": "COLVAR",
            "datapoint_shape": (4,),
            "encoder_network": [8, 2],
        },
        **_run_args(tmp_path, "p2_vdt_det"),
    )
    vdt.eval()
    bx0 = torch.randn(8, 4, dtype=TENSOR_PRECISION)
    bx1 = torch.randn(8, 4, dtype=TENSOR_PRECISION)
    blbl = torch.zeros(8, 1, dtype=TENSOR_PRECISION)
    val1 = vdt.validation_step((bx0, blbl, bx1), 0)
    val2 = vdt.validation_step((bx0, blbl, bx1), 0)
    torch.testing.assert_close(val1, val2)

    # 5. KLDAutoScheduler ignores NaN val_loss and stores scalar float prev_metric
    auto = KLDAutoScheduler(
        args={"kld_initial": 0.0, "kld_max": 1.0, "increase_factor": 0.25},
        **_run_args(tmp_path, "p2_auto_nan"),
    )
    pl_ok = SimpleNamespace(
        trainer=SimpleNamespace(
            sanity_checking=False,
            callback_metrics={"val_rec_loss": torch.tensor(0.5)},
        )
    )
    auto.on_validation_epoch_end(pl_ok)
    assert isinstance(auto.prev_metric, float) and auto.prev_metric == 0.5
    pl_nan = SimpleNamespace(
        trainer=SimpleNamespace(
            sanity_checking=False,
            callback_metrics={"val_rec_loss": torch.tensor(float("nan"))},
        )
    )
    auto.on_validation_epoch_end(pl_nan)
    assert auto.get_kld_max() == 0.0
    assert auto.prev_metric == 0.5

    # 6. CELossSteric is continuous across 0.5 * R_cov (no jump discontinuity)
    steric = CELossSteric(
        args={"atomic_numbers": [6, 6]}, **_run_args(tmp_path, "p2_steric")
    )
    r_cut = 0.5 * float(steric.cov_mat[0, 1].item())
    out_below = torch.tensor([[0.0, 0.0, 0.0, r_cut - 1e-4, 0.0, 0.0]], dtype=TENSOR_PRECISION)
    out_above = torch.tensor([[0.0, 0.0, 0.0, r_cut + 1e-4, 0.0, 0.0]], dtype=TENSOR_PRECISION)
    s_below, _ = steric(None, None, out_below, None, {})
    s_above, _ = steric(None, None, out_above, None, {})
    assert float(s_above.item()) == 0.0
    assert float(s_below.item()) < 1e-7

    # 7. DCI with ridge is invariant to latent dimension scaling
    rng = np.random.default_rng(11)
    n = 300
    f1 = rng.uniform(-1.0, 1.0, size=n)
    f2 = rng.uniform(-1.0, 1.0, size=n)
    z_unscaled = np.column_stack([f1, f2])
    z_rescaled = np.column_stack([1e-3 * f1, 1e3 * f2])
    dci_args = {
        "generative_factors": ["f1", "f2"],
        "latent_dimensions": ["L1", "L2"],
        "labels_selection": {"f1": "f1", "f2": "f2"},
        "latents_selection": {"L1": 0, "L2": 1},
        "regressor_type": "ridge",
        "num_models": 3,
        "seed": 7,
        "plot_importance_matrix": False,
    }
    dci_a = DisentanglementDCIMetric(args=dci_args, **_run_args(tmp_path, "dci_a"))
    dci_b = DisentanglementDCIMetric(args=dci_args, **_run_args(tmp_path, "dci_b"))
    dci_a.plot(None, z_unscaled, None, {"f1": f1, "f2": f2}, {})
    dci_b.plot(None, z_rescaled, None, {"f1": f1, "f2": f2}, {})
    assert np.isclose(
        dci_a.get_metrics()["dci_disentanglement"],
        dci_b.get_metrics()["dci_disentanglement"],
        atol=1e-3,
    )

    # 8. Beta metric sample-disjoint evaluation & deterministic seed
    beta_args = {
        "generative_factors": ["f1", "f2"],
        "latent_dimensions": ["L1", "L2"],
        "labels_selection": {"f1": "f1", "f2": "f2"},
        "latents_selection": {"L1": 0, "L2": 1},
        "num_models": 2,
        "max_pairs_per_factor": 200,
        "seed": 42,
        "plot_confusion_matrix": False,
    }
    beta1 = DisentanglementBetaMetric(args=beta_args, **_run_args(tmp_path, "beta1"))
    beta2 = DisentanglementBetaMetric(args=beta_args, **_run_args(tmp_path, "beta2"))
    beta1.plot(None, z_unscaled, None, {"f1": f1, "f2": f2}, {})
    beta2.plot(None, z_unscaled, None, {"f1": f1, "f2": f2}, {})
    assert beta1.get_metrics()["beta_score"] == beta2.get_metrics()["beta_score"]
    assert beta1.get_metrics()["beta_score"] > 0.85

    # 9. Modularity respects test_split & seed
    mod_args = {
        "generative_factors": ["f1", "f2"],
        "latent_dimensions": ["L1", "L2"],
        "labels_selection": {"f1": "f1", "f2": "f2"},
        "latents_selection": {"L1": 0, "L2": 1},
        "num_models": 2,
        "test_split": 0.4,
        "confidence_interval": 0.90,
        "seed": 17,
        "plot_mi_matrix": False,
    }
    mod = DisentanglementModularityMetric(args=mod_args, **_run_args(tmp_path, "mod_ts"))
    mod.plot(None, z_unscaled, None, {"f1": f1, "f2": f2}, {})
    assert mod.get_metrics()["modularity_score"] > 0.85

    # 10. BaseTestPlotter buffers batches in lists and resets cleanly in start()
    lc_reuse = LatentCorrelationsPlotter(
        args={"name": "LC"}, **_run_args(tmp_path, "lc_reuse")
    )
    lc_reuse.start()
    lc_reuse.add_batch(None, z_unscaled[:50], None, {}, {})
    lc_reuse.add_batch(None, z_unscaled[50:100], None, {}, {})
    lc_reuse.finish()
    assert lc_reuse.collected_latent.shape == (100, 2)

    lc_reuse.start()
    lc_reuse.add_batch(None, z_unscaled[:30], None, {}, {})
    lc_reuse.finish()
    assert lc_reuse.collected_latent.shape == (30, 2)
