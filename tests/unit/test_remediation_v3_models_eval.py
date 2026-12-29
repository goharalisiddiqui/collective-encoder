"""Regression tests for Workstream CE-v3-B (v3 remediation: models, losses, eval)."""

import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from torch_geometric.data import Batch, Data

from collective_encoder import TENSOR_PRECISION
from collective_encoder.datamodules.colvars import ColvarsDataModule
from collective_encoder.datasets.utils.bondgraph import build_template_graph
from collective_encoder.losses.kld_gaussian_mixture import CELossKLDGaussianMixture
from collective_encoder.losses.kld_resolver import create_kld_loss
from collective_encoder.losses.kld_schedulers.auto import KLDAutoScheduler
from collective_encoder.losses.kld_schedulers.linear import KLDLinearScheduler
from collective_encoder.losses.latent import CELossLatent
from collective_encoder.losses.mse import CELossMSE
from collective_encoder.losses.mse_dict import CELossMSEDict
from collective_encoder.losses.nll import CELossNLL
from collective_encoder.models.ica_model import ICAModel
from collective_encoder.models.modules.fast_ica import FastICAModule
from collective_encoder.models.modules.tica import TICAModule
from collective_encoder.models.neural_nets.ae_base import MetatomicModelAE
from collective_encoder.models.neural_nets.ae_net import AE
from collective_encoder.models.neural_nets.bge import BondGraphEncoderDecoder
from collective_encoder.models.neural_nets.deep_tica import DeepTICA, VDeepTICA
from collective_encoder.models.neural_nets.edvae_net import EDVAE
from collective_encoder.models.neural_nets.modules.graph_decoder import (
    BondGraphDecoder,
)
from collective_encoder.models.neural_nets.vae_net import VAE, MetatomicModelVAE
from collective_encoder.models.pca_model import PCAModel
from collective_encoder.models.tica_model import TICAModel
from collective_encoder.testplotters.base import BaseTestPlotter
from collective_encoder.testplotters.disentanglement import DisentanglementPlotter
from collective_encoder.testplotters.disentanglement_metrics.dci import (
    DisentanglementDCIMetric,
)
from collective_encoder.testplotters.disentanglement_metrics.factor import (
    DisentanglementFactorMetric,
)
from collective_encoder.testplotters.disentanglement_metrics.mig import (
    DisentanglementMIGMetric,
)
from collective_encoder.testplotters.disentanglement_metrics.modularity import (
    DisentanglementModularityMetric,
)
from collective_encoder.testplotters.latent_correlations import (
    LatentCorrelationsPlotter,
)

pytestmark = pytest.mark.unit


def _run_args(tmp_path: Path, name: str) -> dict:
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return {
        "run_dir": str(run_dir),
        "verbose": False,
        "root_logger_name": "test_remediation_v3_models_eval",
    }


def _make_ring_template(n_atoms: int = 6):
    x = torch.ones((n_atoms, 2), dtype=TENSOR_PRECISION)
    src, dst = [], []
    for i in range(n_atoms):
        j = (i + 1) % n_atoms
        src.extend([i, j])
        dst.extend([j, i])
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.zeros((edge_index.size(1), 6), dtype=TENSOR_PRECISION)
    edge_attr[:, 0] = 1.0
    edge_attr[:, 5] = 1.4
    bonds = np.array([[i, (i + 1) % n_atoms] for i in range(n_atoms)], dtype=int)
    angles = np.array(
        [[i, (i + 1) % n_atoms, (i + 2) % n_atoms] for i in range(n_atoms)],
        dtype=int,
    )
    torsions = np.array(
        [
            [i, (i + 1) % n_atoms, (i + 2) % n_atoms, (i + 3) % n_atoms]
            for i in range(n_atoms)
        ],
        dtype=int,
    )
    tmpl = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    tmpl.k_hop = 2
    return tmpl, (bonds, angles, torsions)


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
# P0-1: CENetBase.losses non-nn.Module callables
# ------------------------------------------------------------------


def test_p0_1_cenetbase_allows_non_module_loss_callables(tmp_path):
    """Subclasses assigning plain dicts with bound methods to self.losses work cleanly."""

    class _CustomCallableLossAE(AE):
        def __init__(self, args=None, **kwargs):
            super().__init__(args=args, **kwargs)
            self.losses = {"loss_prop": self.loss_prop}

        def loss_prop(self, inp, latent, output, labels, meta):
            return torch.mean((output - inp) ** 2), {}

    model = _CustomCallableLossAE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (4,),
            "encoder_network": [8, 2],
            "decoder_network": [8],
            "optimizer": "AdamW",
            "weight_decay": 1e-2,
        },
        **_run_args(tmp_path, "custom_loss_ae"),
    )
    assert isinstance(model.losses, dict)
    assert not isinstance(model.losses, torch.nn.ModuleDict)
    assert "losses" not in model._modules

    # Both parameter collection and AdamW parameter grouping ignore non-nn.Module callables
    params = model._get_train_params()
    assert len(params) > 0
    groups = model._get_param_groups()
    assert len(groups) > 0
    opt = model.configure_optimizers()
    assert isinstance(opt, torch.optim.AdamW)

    x = torch.randn(6, 4, dtype=TENSOR_PRECISION)
    y = torch.zeros(6, 1, dtype=TENSOR_PRECISION)
    loss = model.training_step((x, y), 0)
    assert torch.isfinite(loss)
    loss.backward()

    # Re-assigning a dict of nn.Module losses re-wraps cleanly into nn.ModuleDict
    model.losses = {"loss": CELossMSE({}, **_run_args(tmp_path, "re_wrap"))}
    assert isinstance(model.losses, torch.nn.ModuleDict)
    assert "losses" in model._modules


# ------------------------------------------------------------------
# P0-4: Metatomic wrappers (latent_dim, dtype casting, EDVAE 3D, scriptability)
# ------------------------------------------------------------------


def test_p0_4_metatomic_wrappers_latent_dim_dtype_cast_and_edvae_3d(tmp_path):
    """Metatomic wrappers expose latent_dim, cast float64 inputs, flatten 3D EDVAE, and script."""
    torch.manual_seed(0)

    # 1. VAE with latent_dim=3 (not default 2) exported in float32 & bfloat16
    vae = VAE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (6,),
            "encoder_network": [10, 3],
            "decoder_network": [10],
            "normIn": True,
        },
        **_run_args(tmp_path, "p04_vae"),
    )
    vae.Mean.copy_(torch.linspace(-1.0, 1.0, 6, dtype=TENSOR_PRECISION))
    vae.Range.copy_(torch.linspace(0.5, 2.0, 6, dtype=TENSOR_PRECISION))
    vae.normSet.fill_(True)

    for target_dtype in (torch.float32, torch.bfloat16):
        vae_cast = VAE(args=vae.args, **_run_args(tmp_path, f"p04_vae_{target_dtype}"))
        vae_cast.load_state_dict(vae.state_dict())
        vae_cast.to(dtype=target_dtype).eval()

        meta_vae = vae_cast.get_metatomic_model().eval()
        assert isinstance(meta_vae, MetatomicModelVAE)
        assert meta_vae.latent_dim == 3

        x64 = torch.randn(5, 6, dtype=torch.float64)
        with torch.no_grad():
            z_eager = meta_vae(x64)
        assert z_eager.shape == (5, 3)
        assert z_eager.dtype == target_dtype

        scripted = torch.jit.script(meta_vae)
        with torch.no_grad():
            z_script = scripted(x64)
        torch.testing.assert_close(z_script, z_eager)

    # 2. MetatomicModelAE exposes latent_dim and casts float64 inputs
    ae = AE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (6,),
            "encoder_network": [10, 4],
            "decoder_network": [10],
        },
        **_run_args(tmp_path, "p04_ae"),
    )
    ae.float().eval()
    meta_ae = MetatomicModelAE(encoder=ae.encoder_net, normIn=False)
    assert meta_ae.latent_dim == 4
    with torch.no_grad():
        out_ae = meta_ae(torch.randn(3, 6, dtype=torch.float64))
    assert out_ae.shape == (3, 4) and out_ae.dtype == torch.float32

    # 3. EDVAE with 3D POSITIONS (B, N_atoms, 3)
    edvae = EDVAE(
        args={
            "dataset_type": "POSITIONS",
            "datapoint_shape": (4, 3),
            "encoder_network": [16, 3],
            "decoder_network": [16],
            "embedding_type": "flatten",
            "normIn": True,
        },
        **_run_args(tmp_path, "p04_edvae"),
    )
    edvae.Mean.copy_(torch.linspace(-0.5, 0.5, 12, dtype=TENSOR_PRECISION))
    edvae.Range.copy_(torch.ones(12, dtype=TENSOR_PRECISION) * 2.0)
    edvae.normSet.fill_(True)
    edvae.eval()

    x3d = torch.randn(5, 4, 3, dtype=TENSOR_PRECISION)
    expected_mu = edvae.get_latent_mean(x3d)
    meta_edvae = edvae.get_metatomic_model().eval()
    assert meta_edvae.latent_dim == 3
    with torch.no_grad():
        z_ed = meta_edvae(x3d).cpu().numpy()
    np.testing.assert_allclose(z_ed, expected_mu, rtol=1e-5, atol=1e-6)
    scripted_ed = torch.jit.script(meta_edvae)
    with torch.no_grad():
        z_ed_script = scripted_ed(x3d).cpu().numpy()
    np.testing.assert_allclose(z_ed_script, expected_mu, rtol=1e-5, atol=1e-6)

    # 4. DeepTICA & VDeepTICA metatomic wrappers cast float64 inputs when exported in float32/bf16
    for cls in (DeepTICA, VDeepTICA):
        model = cls(
            args={
                "dataset_type": "COLVAR",
                "datapoint_shape": (5,),
                "encoder_network": [8, 3],
                "latent_dim": 2,
                "normIn": True,
            },
            **_run_args(tmp_path, f"p04_{cls.__name__}"),
        )
        model.normSet.fill_(True)
        model.to(dtype=torch.bfloat16).eval()
        meta_m = model.get_metatomic_model().eval()
        assert meta_m.latent_dim == 2
        x64 = torch.randn(4, 5, dtype=torch.float64)
        with torch.no_grad():
            z_out = meta_m(x64)
        assert z_out.shape == (4, 2) and z_out.dtype == torch.bfloat16
        scripted_m = torch.jit.script(meta_m)
        with torch.no_grad():
            torch.testing.assert_close(scripted_m(x64), z_out)


# ------------------------------------------------------------------
# P1-4: DisentanglementPlotter & BaseDisentanglementMetric on BGE PyG batches
# ------------------------------------------------------------------


def test_p1_4_disentanglement_plotters_do_not_crash_on_pyg_bge_batches(tmp_path):
    """DisentanglementPlotter and sub-metrics omit 'data' so PyG batches never crash."""
    rng = np.random.default_rng(1)
    dp = DisentanglementPlotter(
        args={
            "name": "DIS",
            "metrics": ["mig"],
            "num_models": 2,
            "seed": 1,
            "plot_mi_matrix": False,
        },
        **_run_args(tmp_path, "p14_dp"),
    )
    mig = DisentanglementMIGMetric(
        args={
            "generative_factors": ["f1", "f2"],
            "latent_dimensions": ["LD_1", "LD_2"],
            "labels_selection": {"f1": "f1", "f2": "f2"},
            "latents_selection": {"LD_1": 0, "LD_2": 1},
            "num_models": 2,
            "seed": 1,
            "plot_mi_matrix": False,
        },
        **_run_args(tmp_path, "p14_mig"),
    )
    assert "data" not in dp.collection_list()
    assert "data" not in mig.collection_list()

    # Feed two inhomogeneous PyG Batch objects (different graph sizes)
    g1 = Batch.from_data_list([
        Data(x=torch.randn(5, 2), edge_index=torch.tensor([[0, 1], [1, 0]]))
        for _ in range(120)
    ])
    g2 = Batch.from_data_list([
        Data(x=torch.randn(7, 2), edge_index=torch.tensor([[0, 1], [1, 0]]))
        for _ in range(120)
    ])
    f1 = rng.uniform(-1.0, 1.0, size=240)
    f2 = rng.uniform(-1.0, 1.0, size=240)
    z = np.column_stack([f1, f2])

    for plotter in (dp, mig):
        plotter.start()
        plotter.add_batch(g1, z[:120], None, {"f1": f1[:120], "f2": f2[:120]}, {})
        plotter.add_batch(g2, z[120:], None, {"f1": f1[120:], "f2": f2[120:]}, {})
        plotter.finish()

    assert dp.get_metrics()["DIS_mig"] > 0.7
    assert mig.get_metrics()["mig_score"] > 0.7


# ------------------------------------------------------------------
# P1-5: CEModelBase.load_from_checkpoint
# ------------------------------------------------------------------


def test_p1_5_load_from_checkpoint_map_location_strict_and_hook(tmp_path, caplog):
    """CEModelBase.load_from_checkpoint handles map_location, strict, None args, and hooks."""
    hook_calls = []

    class _HookedAE(AE):
        def on_load_checkpoint(self, checkpoint):
            hook_calls.append(checkpoint)

    ae = _HookedAE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (4,),
            "encoder_network": [8, 2],
            "decoder_network": [8],
        },
        **_run_args(tmp_path, "p15_src"),
    )
    ckpt_path = str(tmp_path / "ae.ckpt")
    ae.save_checkpoint(ckpt_path)

    # 1. map_location and strict are not leaked into run_args; hook is invoked
    reloaded = _HookedAE.load_from_checkpoint(
        ckpt_path,
        map_location="cpu",
        strict=True,
        **_run_args(tmp_path, "p15_strict"),
    )
    assert "map_location" not in reloaded.run_args
    assert "strict" not in reloaded.run_args
    assert len(hook_calls) == 1

    # 2. Mismatched keys raise under strict=True and warn under strict=False
    bad_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bad_ckpt["state_dict"]["extra_unexpected_weight"] = torch.ones(2)
    bad_ckpt_path = str(tmp_path / "ae_bad.ckpt")
    torch.save(bad_ckpt, bad_ckpt_path)

    with pytest.raises(RuntimeError):
        _HookedAE.load_from_checkpoint(
            bad_ckpt_path, strict=True, **_run_args(tmp_path, "p15_bad_strict")
        )

    with caplog.at_level(logging.WARNING):
        _HookedAE.load_from_checkpoint(
            bad_ckpt_path, strict=False, **_run_args(tmp_path, "p15_bad_nonstrict")
        )
    assert any("extra_unexpected_weight" in rec.message for rec in caplog.records)

    # 3. Checkpoint with hyper_parameters={"args": None} does not crash when args override is passed
    none_args_ckpt = {
        "state_dict": ae.state_dict(),
        "hyper_parameters": {"args": None},
    }
    none_ckpt_path = str(tmp_path / "ae_none_args.ckpt")
    torch.save(none_args_ckpt, none_ckpt_path)
    loaded_override = _HookedAE.load_from_checkpoint(
        none_ckpt_path,
        args=ae.args,
        map_location=torch.device("cpu"),
        strict=True,
        **_run_args(tmp_path, "p15_none_args"),
    )
    assert loaded_override.latent_dim == 2


# ------------------------------------------------------------------
# P1-6: BondGraphEncoderDecoder encdec_loss dedup & legacy checkpoint migration
# ------------------------------------------------------------------


def test_p1_6_bge_encdec_loss_no_duplicate_and_legacy_strict_load(tmp_path):
    """BGE stores encdec_loss only in losses.encdec and strictly loads legacy/v2/v3 ckpts."""
    z_nums = [6, 6, 6, 6]
    bonds = [(0, 1), (1, 2), (2, 3)]
    tmpl = build_template_graph(z_nums, bonds, k=2, dtype=TENSOR_PRECISION)
    label_indices = ([[0, 1], [1, 2], [2, 3]], [[0, 1, 2], [1, 2, 3]], [[0, 1, 2, 3]])
    bge_args = {
        "uncertainty_weighting": True,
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
    }

    model = BondGraphEncoderDecoder(args=bge_args, **_run_args(tmp_path, "p16_src"))
    with torch.no_grad():
        model.encdec_loss.log_vars.copy_(
            torch.tensor([0.1, -0.2, 0.3, -0.4], dtype=TENSOR_PRECISION)
        )

    assert model.encdec_loss is model.losses["encdec"]
    sd = model.state_dict()
    assert "losses.encdec.log_vars" in sd
    assert "encdec_loss.log_vars" not in sd

    # (a) Strict load on new v3 state_dict
    m_v3 = BondGraphEncoderDecoder(args=bge_args, **_run_args(tmp_path, "p16_v3"))
    m_v3.load_state_dict(sd, strict=True)
    torch.testing.assert_close(m_v3.encdec_loss.log_vars, model.encdec_loss.log_vars)

    # (b) Strict load on pre-v2 legacy state_dict (only encdec_loss.log_vars)
    legacy_sd = {
        ("encdec_loss.log_vars" if k == "losses.encdec.log_vars" else k): v.clone()
        for k, v in sd.items()
    }
    assert "encdec_loss.log_vars" in legacy_sd and "losses.encdec.log_vars" not in legacy_sd
    m_legacy = BondGraphEncoderDecoder(
        args=bge_args, **_run_args(tmp_path, "p16_legacy")
    )
    m_legacy.load_state_dict(legacy_sd, strict=True)
    torch.testing.assert_close(
        m_legacy.encdec_loss.log_vars, model.encdec_loss.log_vars
    )

    # (c) Strict load on v2 duplicate state_dict (both encdec_loss.log_vars and losses.encdec.log_vars)
    dup_sd = {k: v.clone() for k, v in sd.items()}
    dup_sd["encdec_loss.log_vars"] = sd["losses.encdec.log_vars"].clone()
    m_dup = BondGraphEncoderDecoder(args=bge_args, **_run_args(tmp_path, "p16_dup"))
    m_dup.load_state_dict(dup_sd, strict=True)
    torch.testing.assert_close(m_dup.encdec_loss.log_vars, model.encdec_loss.log_vars)


# ------------------------------------------------------------------
# P1-7: CELossKLDGaussianMixture NaN underflow & n_components validation
# ------------------------------------------------------------------


def test_p1_7_kld_gaussian_mixture_validation_and_negative_logvar_stability(tmp_path):
    """CELossKLDGaussianMixture validates n_components>=1 and avoids NaN on very negative logvar."""
    for bad_k in (0, -3):
        with pytest.raises(ValueError, match="n_components"):
            CELossKLDGaussianMixture(
                args={"n_components": bad_k}, **_run_args(tmp_path, f"bad_k_{bad_k}")
            )

    gmm = CELossKLDGaussianMixture(
        args={"n_components": 3}, **_run_args(tmp_path, "gmm_stable")
    )
    for dt in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        mu = torch.zeros((4, 3), dtype=dt, requires_grad=True)
        logvar = torch.full((4, 3), -200.0, dtype=dt, requires_grad=True)
        # z == mu triggers 0.0 / exp(-200) -> 0.0 / 0.0 = NaN without clamping
        z = mu.detach().clone()
        loss, _ = gmm(
            None, z, None, None, {"mu_latent": mu, "logvar_latent": logvar, "z_sample": z}
        )
        assert loss.dtype == dt
        assert torch.isfinite(loss), f"Non-finite GMM KLD for dtype={dt}: {loss}"
        loss.backward()
        assert mu.grad is not None and torch.isfinite(mu.grad).all()
        assert logvar.grad is not None and torch.isfinite(logvar.grad).all()


# ------------------------------------------------------------------
# P1-8: DisentanglementDCIMetric completeness = 0.0 on dead latent
# ------------------------------------------------------------------


def test_p1_8_dci_completeness_zero_on_dead_latent(tmp_path):
    """DisentanglementDCIMetric reports dci_completeness == 0.0 when all latents are dead."""
    rng = np.random.default_rng(9)
    n = 150
    f1 = rng.uniform(-1.0, 1.0, size=n)
    f2 = rng.uniform(-1.0, 1.0, size=n)
    z_dead = np.zeros((n, 3), dtype=np.float64)

    dci = DisentanglementDCIMetric(
        args={
            "generative_factors": ["f1", "f2"],
            "latent_dimensions": ["L1", "L2", "L3"],
            "labels_selection": {"f1": "f1", "f2": "f2"},
            "latents_selection": {"L1": 0, "L2": 1, "L3": 2},
            "regressor_type": "ridge",
            "num_models": 2,
            "seed": 5,
            "plot_importance_matrix": False,
        },
        **_run_args(tmp_path, "p18_dci_dead"),
    )
    dci.plot(None, z_dead, None, {"f1": f1, "f2": f2}, {})
    assert dci.get_metrics()["dci_completeness"] == 0.0
    assert dci.get_metrics()["dci_informativeness"] == 0.0


# ------------------------------------------------------------------
# P1-9: CEAnalyticalModelBase._prepare_fit_tensor on lag > 0 & TICAModule lag validation
# ------------------------------------------------------------------


def test_p1_9_analytical_models_lagged_datamodule_and_tica_lag_validation(tmp_path):
    """Analytical models fit on lag>0 3-tuple loaders and TICAModule rejects lag<1."""
    for bad_lag in (0, -2):
        with pytest.raises(ValueError, match="lag"):
            TICAModule(input_dim=4, latent_dim=2, lag=bad_lag)

    rng = np.random.default_rng(3)
    features = np.cumsum(rng.normal(scale=0.1, size=(80, 4)), axis=0)
    dm = _make_colvar_dm(tmp_path, features, lag=2, batch_size=16, name="p19_lag_dm")

    # Wrapper exposing only train_dataloader() (which yields 3-tuples when lag > 0)
    lagged_loader_only_dm = SimpleNamespace(
        train_dataloader=dm.train_dataloader,
        get_scaler_mean=dm.get_scaler_mean,
        get_scaler_scale=dm.get_scaler_scale,
    )

    for cls in (PCAModel, ICAModel, TICAModel):
        args = cls.extract_args_from_datamodule(dm, {"latent_dim": 2, "normIn": True})
        model = cls(args=args, **_run_args(tmp_path, f"p19_{cls.__name__}"))
        model.fit(datamodule=lagged_loader_only_dm)
        x = torch.tensor(features[:10], dtype=TENSOR_PRECISION)
        _, z, _ = model(x)
        assert z.shape == (10, 2) and torch.isfinite(z).all()


# ------------------------------------------------------------------
# P2/P3 fixes: GraphDecoder DDP, DeepTICA hooks, VAE bond_indices & kld_resolver,
# KLD schedulers, Factor disjoint split, Plotter non-mutation & dict/subset latents,
# BaseTestPlotter None buffering, Modularity StandardScaler, Loss edge cases,
# BGE variable-length extra y_*, FastICA whiten=False warning
# ------------------------------------------------------------------


def test_p2_graph_decoder_no_unused_atom_id_embeddings():
    """BondGraphDecoder allocates only active atom_id_embed / species_atom_id_embeds."""
    tmpl0, lbl0 = _make_ring_template(6)
    tmpl1, lbl1 = _make_ring_template(5)

    # Single-species (even if 1-entry species_templates dict is passed)
    dec_single = BondGraphDecoder(
        template_data=tmpl0,
        latent_dim=4,
        label_indices=lbl0,
        species_templates={0: tmpl0},
        species_label_indices={0: lbl0},
        hidden_dim=8,
        num_layers=1,
        heads=2,
        final_mlp_layers=1,
        use_atom_id_embedding=True,
    )
    assert dec_single.is_multispecies is False
    assert dec_single.atom_id_embed is not None
    assert dec_single.species_atom_id_embeds is None
    out_s = dec_single(torch.randn(2, 4, dtype=TENSOR_PRECISION))
    sum(v.sum() for v in out_s.values()).backward()
    for name, param in dec_single.named_parameters():
        assert param.grad is not None, f"Unused parameter in single-species decoder: {name}"

    # Multi-species
    dec_multi = BondGraphDecoder(
        template_data=tmpl0,
        latent_dim=4,
        label_indices=lbl0,
        species_templates={0: tmpl0, 1: tmpl1},
        species_label_indices={0: lbl0, 1: lbl1},
        hidden_dim=8,
        num_layers=1,
        heads=2,
        final_mlp_layers=1,
        use_atom_id_embedding=True,
    )
    assert dec_multi.is_multispecies is True
    assert dec_multi.atom_id_embed is None
    assert dec_multi.species_atom_id_embeds is not None
    out_m = dec_multi(
        torch.randn(2, 4, dtype=TENSOR_PRECISION),
        species_id=torch.tensor([0, 1], dtype=torch.long),
    )
    sum(torch.nan_to_num(v).sum() for v in out_m.values()).backward()
    for name, param in dec_multi.named_parameters():
        assert param.grad is not None, f"Unused parameter in multi-species decoder: {name}"


def test_p2_deeptica_skips_sanity_check_and_redundant_train_end_fit(tmp_path, monkeypatch):
    """DeepTICA skips fit_tica_head during sanity check and avoids redundant pass in on_train_end."""
    rng = np.random.default_rng(4)
    features = np.cumsum(rng.normal(scale=0.1, size=(100, 3)), axis=0)
    dm = _make_colvar_dm(tmp_path, features, lag=1, batch_size=24, name="p2_dt_dm")
    args = DeepTICA.extract_args_from_datamodule(
        dm, {"encoder_network": [8, 3], "latent_dim": 2, "normIn": True}
    )
    model = DeepTICA(args=args, **_run_args(tmp_path, "p2_dt_hooks"))
    model.set_norm(dm)

    call_steps = []
    orig_fit = model.fit_tica_head

    def _spy_fit(datamodule):
        call_steps.append(
            (
                bool(getattr(model._trainer, "sanity_checking", False)),
                int(model.global_step),
            )
        )
        return orig_fit(datamodule)

    monkeypatch.setattr(model, "fit_tica_head", _spy_fit)

    trainer = pl.Trainer(
        max_epochs=2,
        num_sanity_val_steps=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, datamodule=dm)

    # Exactly 2 calls (one per epoch validation), zero during sanity_checking, zero redundant in on_train_end
    assert len(call_steps) == 2
    assert all(not is_sanity for is_sanity, _ in call_steps)


def test_p2_vae_steric_bond_indices_and_kld_resolver_value_error():
    """VAE.extract_args_from_datamodule sets bond_indices for steric-only; unknown kld_type raises ValueError."""
    dm = SimpleNamespace(
        get_datapoint_shape=lambda: (6,),
        dataset_type="DEFAULT",
        get_atns=lambda: [6, 6],
        get_bond_indices=lambda: [(0, 1)],
    )
    args = VAE.extract_args_from_datamodule(dm, {"use_steric_loss": True})
    assert args["atomic_numbers"] == [6, 6]
    assert args["bond_indices"] == [(0, 1)]

    with pytest.raises(ValueError, match="Unknown kld_type"):
        create_kld_loss("nflow", {})
    with pytest.raises(ValueError, match="Unknown kld_type"):
        create_kld_loss("nonexistent_prior", {})


def test_p2_kld_schedulers_unattached_module_and_linear_sync(tmp_path):
    """KLDAutoScheduler and KLDLinearScheduler handle unattached LightningModules and check_val_every_n_epoch."""
    vae = VAE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (4,),
            "encoder_network": [8, 2],
            "decoder_network": [8],
        },
        **_run_args(tmp_path, "p2_unattached_vae"),
    )
    auto = KLDAutoScheduler(
        args={"kld_initial": 0.0, "kld_max": 1.0, "increase_factor": 0.2},
        **_run_args(tmp_path, "p2_auto"),
    )
    linear = KLDLinearScheduler(
        args={"start_value": 0.0, "end_value": 4.0, "start_epoch": 1, "end_epoch": 5},
        **_run_args(tmp_path, "p2_linear"),
    )

    # Must not raise RuntimeError on unattached LightningModule
    auto.on_validation_epoch_end(vae)
    assert auto.get_kld_max() == 0.0
    linear.on_validation_epoch_end(vae)
    assert linear.epoch == 2

    # When attached to a trainer with check_val_every_n_epoch > 1 (e.g., epoch 3 finishes),
    # linear scheduler syncs to upcoming 1-indexed epoch (current_epoch + 2 = 5 -> end_value).
    attached_pl = SimpleNamespace(
        _trainer=SimpleNamespace(sanity_checking=False, current_epoch=3)
    )
    linear.on_validation_epoch_end(attached_pl)
    assert linear.epoch == 5
    assert linear.get_kld_max() == 4.0


def test_p2_factor_disjoint_split_and_modularity_explicitness_scaling(tmp_path):
    """FactorVAE uses sample-disjoint train/test split; Modularity Explicitness is scale-invariant."""
    rng = np.random.default_rng(21)
    n = 400
    f1 = rng.uniform(-1.0, 1.0, size=n)
    f2 = rng.uniform(-1.0, 1.0, size=n)
    z = np.column_stack([f1, f2])

    factor = DisentanglementFactorMetric(
        args={
            "generative_factors": ["f1", "f2"],
            "latent_dimensions": ["L1", "L2"],
            "labels_selection": {"f1": "f1", "f2": "f2"},
            "latents_selection": {"L1": 0, "L2": 1},
            "num_models": 2,
            "seed": 21,
            "plot_confusion_matrix": False,
        },
        **_run_args(tmp_path, "p2_factor_disjoint"),
    )
    factor.plot(None, z, None, {"f1": f1, "f2": f2}, {})
    assert factor.get_metrics()["factor_score"] > 0.9

    # Modularity Explicitness invariance to 1e-4 / 1e4 scaling
    z_scaled = np.column_stack([1e-4 * f1, 1e4 * f2])
    mod_args = {
        "generative_factors": ["f1", "f2"],
        "latent_dimensions": ["L1", "L2"],
        "labels_selection": {"f1": "f1", "f2": "f2"},
        "latents_selection": {"L1": 0, "L2": 1},
        "num_models": 3,
        "seed": 11,
        "compute_explicitness": True,
        "plot_mi_matrix": False,
    }
    m1 = DisentanglementModularityMetric(args=mod_args, **_run_args(tmp_path, "mod_1"))
    m2 = DisentanglementModularityMetric(args=mod_args, **_run_args(tmp_path, "mod_2"))
    m1.plot(None, z, None, {"f1": f1, "f2": f2}, {})
    m2.plot(None, z_scaled, None, {"f1": f1, "f2": f2}, {})
    assert np.isclose(
        m1.get_metrics()["explicitness_score"],
        m2.get_metrics()["explicitness_score"],
        atol=1e-4,
    )
    assert m2.get_metrics()["explicitness_score"] > 0.95


def test_p2_plotters_non_mutation_dict_latents_subset_dims_and_none_buffer(tmp_path):
    """Plotters avoid in-place mutation, support dict/subset latents, and keep pred=None as None."""
    rng = np.random.default_rng(17)
    n = 400
    f1 = rng.uniform(-1.0, 1.0, size=n)
    f2 = rng.uniform(-1.0, 1.0, size=n)
    noise1 = rng.normal(size=n)
    noise2 = rng.normal(size=n)

    # 1. LatentCorrelationsPlotter does not mutate selections/correlations across runs of different dims
    lc = LatentCorrelationsPlotter(
        args={"name": "LC"}, **_run_args(tmp_path, "p2_lc_reuse")
    )
    lc.plot(None, np.column_stack([f1, f2]), None, {}, {})
    assert lc.latents_selection is None
    assert lc.meta_selection is None
    assert lc.correlations == []
    assert lc.corr_matrix.shape == (2, 2)

    lc.plot(None, np.column_stack([f1, f2, noise1]), None, {}, {})
    assert lc.corr_matrix.shape == (3, 3)

    # 2. DisentanglementPlotter with use_mu_latent does not mutate meta_selection/latent_dimensions
    dp_mu = DisentanglementPlotter(
        args={
            "name": "DIS",
            "metrics": ["mig"],
            "use_mu_latent": True,
            "num_models": 2,
            "seed": 3,
            "plot_mi_matrix": False,
        },
        **_run_args(tmp_path, "p2_dp_mu"),
    )
    dp_mu.plot(
        None,
        np.column_stack([noise1, noise2]),
        None,
        {"f1": f1, "f2": f2},
        {"mu_latent": np.column_stack([f1, f2])},
    )
    assert dp_mu.meta_selection is None
    assert dp_mu.latent_dimensions is None

    # 3. DisentanglementPlotter handles dict latents
    dp_dict = DisentanglementPlotter(
        args={
            "name": "DICT",
            "metrics": ["mig"],
            "num_models": 2,
            "seed": 3,
            "plot_mi_matrix": False,
        },
        **_run_args(tmp_path, "p2_dp_dict"),
    )
    dp_dict.plot(
        None,
        {"z_a": f1, "z_b": f2},
        None,
        {"f1": f1, "f2": f2},
        {},
    )
    assert dp_dict.get_metrics()["DICT_mig"] > 0.7

    # 4. DisentanglementPlotter handles subset latent_dimensions=['LD_2', 'LD_4'] on 4D array
    z4 = np.column_stack([noise1, f1, noise2, f2])
    dp_sub = DisentanglementPlotter(
        args={
            "name": "SUB",
            "metrics": ["mig"],
            "latent_dimensions": ["LD_2", "LD_4"],
            "num_models": 2,
            "seed": 3,
            "plot_mi_matrix": False,
        },
        **_run_args(tmp_path, "p2_dp_sub"),
    )
    dp_sub.plot(None, z4, None, {"f1": f1, "f2": f2}, {})
    # If LD_2/LD_4 wrongly selected columns 0 and 1 (noise1, f1), MIG would be low (~0.5 or less);
    # selecting columns 1 and 3 (f1, f2) gives high MIG (> 0.7).
    assert dp_sub.get_metrics()["SUB_mig"] > 0.7

    # 5. BaseTestPlotter skips None values so pred=None finalizes to None (not object array)
    seen = {}

    class _ProbePlotter(BaseTestPlotter):
        _IDENTIFIER = "ProbePlotter"

        def collection_list(self):
            return ["latent", "pred"]

        def plot(self, data, latent, pred, labels, meta):
            seen["latent"] = latent
            seen["pred"] = pred

    probe = _ProbePlotter(args={}, **_run_args(tmp_path, "p2_probe"))
    probe.start()
    probe.add_batch(None, np.zeros((4, 2)), None, {}, {})
    probe.add_batch(None, np.ones((4, 2)), None, {}, {})
    probe.finish()
    assert seen["pred"] is None
    assert seen["latent"].shape == (8, 2)


def test_p2_loss_edge_cases_and_bge_varlen_and_fastica_warning(tmp_path, caplog):
    """Verify CELossMSEDict DDP grad, CELossLatent B=1, CELossNLL 3D, BGE varlen y_*, FastICA warn."""
    # 1. CELossMSEDict keeps requires_grad & log_vars grad when a key has all-NaN targets
    mse_dict = CELossMSEDict(
        args={"keys": ["a", "b"], "uncertainty_weighting": True},
        **_run_args(tmp_path, "p2_mse_dict_ddp"),
    )
    out = {
        "a": torch.tensor([1.0, 2.0], dtype=TENSOR_PRECISION, requires_grad=True),
        "b": torch.tensor(
            [float("nan"), float("nan")], dtype=TENSOR_PRECISION, requires_grad=True
        ),
    }
    lbl = {
        "a": torch.tensor([1.5, 2.5], dtype=TENSOR_PRECISION),
        "b": torch.tensor([float("nan"), float("nan")], dtype=TENSOR_PRECISION),
    }
    total, _ = mse_dict(None, None, out, lbl, {})
    assert torch.isfinite(total) and total.requires_grad
    total.backward()
    assert out["b"].grad is not None and torch.isfinite(out["b"].grad).all()
    assert mse_dict.log_vars.grad is not None and torch.isfinite(mse_dict.log_vars.grad).all()

    # All-NaN across EVERY key still stays finite and requires_grad=True
    out2 = {
        "a": torch.tensor([1.0, 2.0], dtype=TENSOR_PRECISION, requires_grad=True),
        "b": torch.tensor([3.0, 4.0], dtype=TENSOR_PRECISION, requires_grad=True),
    }
    lbl_all_nan = {
        "a": torch.tensor([float("nan"), float("nan")], dtype=TENSOR_PRECISION),
        "b": torch.tensor([float("nan"), float("nan")], dtype=TENSOR_PRECISION),
    }
    mse_dict.zero_grad()
    total_nan, _ = mse_dict(None, None, out2, lbl_all_nan, {})
    assert float(total_nan.item()) == 0.0 and total_nan.requires_grad
    total_nan.backward()
    assert mse_dict.log_vars.grad is not None and torch.all(mse_dict.log_vars.grad == 0.0)

    # 2. CELossLatent at B=1 preserves dtype and requires_grad
    lat_loss = CELossLatent(args={}, **_run_args(tmp_path, "p2_lat"))
    z_single = torch.randn(1, 3, dtype=torch.float32, requires_grad=True)
    l_val, _ = lat_loss(None, z_single, None, None, {})
    assert l_val.dtype == torch.float32
    assert l_val.requires_grad
    assert float(l_val.item()) == 0.0
    l_val.backward()
    assert z_single.grad is not None and torch.all(z_single.grad == 0.0)

    # 3. CELossNLL on 3-D (B, N_atoms, 3) matches flattened 2-D (B, 3 * N_atoms)
    nll = CELossNLL(args={}, **_run_args(tmp_path, "p2_nll"))
    torch.manual_seed(0)
    inp_3d = torch.randn(4, 5, 3, dtype=TENSOR_PRECISION)
    mu_3d = torch.randn(4, 5, 3, dtype=TENSOR_PRECISION)
    lv_3d = torch.zeros(4, 5, 3, dtype=TENSOR_PRECISION)
    l_3d, _ = nll(inp_3d, None, None, None, {"mu_x": mu_3d, "logvar_x": lv_3d})
    l_2d, _ = nll(
        inp_3d.reshape(4, 15),
        None,
        None,
        None,
        {"mu_x": mu_3d.reshape(4, 15), "logvar_x": lv_3d.reshape(4, 15)},
    )
    torch.testing.assert_close(l_3d, l_2d)

    # 4. BGE.extract_labels guards variable-length per-atom y_* attributes
    tmpl0, lbl0 = _make_ring_template(4)
    bge = BondGraphEncoderDecoder(
        args={
            "encoder_args": {
                "node_feat": 2,
                "edge_feat": 3,
                "latent_dim": 4,
                "hidden_dim": 8,
                "num_layers": 1,
                "heads": 2,
            },
            "decoder_args": {
                "template_khop": 2,
                "template_data": tmpl0,
                "label_indices": lbl0,
                "hidden_dim": 8,
                "num_layers": 1,
                "heads": 2,
                "final_mlp_layers": 1,
            },
        },
        **_run_args(tmp_path, "p2_bge_varlen"),
    )
    g_a = Data(
        x=torch.ones((4, 2), dtype=TENSOR_PRECISION),
        edge_index=tmpl0.edge_index.clone(),
        edge_attr=torch.ones((tmpl0.edge_index.size(1), 3), dtype=TENSOR_PRECISION),
        y_atom_charges=torch.zeros(4, dtype=TENSOR_PRECISION),
    )
    g_b = Data(
        x=torch.ones((5, 2), dtype=TENSOR_PRECISION),
        edge_index=tmpl0.edge_index.clone(),
        edge_attr=torch.ones((tmpl0.edge_index.size(1), 3), dtype=TENSOR_PRECISION),
        y_atom_charges=torch.zeros(5, dtype=TENSOR_PRECISION),
    )
    batch = Batch.from_data_list([g_a, g_b])  # 9 elements across 2 graphs (9 % 2 != 0)
    extracted = bge.extract_labels(batch)
    assert extracted["y_atom_charges"].shape == (9,)

    # 5. FastICAModule(whiten=False) warns when latent_dim < input_dim
    ica = FastICAModule(input_dim=5, latent_dim=2, whiten=False)
    with caplog.at_level(logging.WARNING):
        ica.fit(torch.randn(30, 5, dtype=TENSOR_PRECISION))
    assert any("truncates input features" in rec.message for rec in caplog.records)
