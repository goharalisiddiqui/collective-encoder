"""Unit tests for modern GNN training upgrades (EMA, AdamW, warmup, Kendall loss, BGE)."""

import os
from typing import Dict, Tuple

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

from collective_encoder import TENSOR_PRECISION
from collective_encoder.callbacks import EMACallback
from collective_encoder.datasets.bondgraph import _attach_graph_label
from collective_encoder.loggers import CSVPlotLogger
from collective_encoder.losses.mse_dict import CELossMSEDict
from collective_encoder.models.neural_nets.ae_net import AE
from collective_encoder.models.neural_nets.bge import BondGraphEncoderDecoder
from collective_encoder.models.neural_nets.modules.graph_decoder import (
    BondGraphDecoder,
)
from collective_encoder.models.neural_nets.modules.graph_encoder import (
    BondGraphEncoder,
)
from collective_encoder.models.neural_nets.modules.mp_modules import AttentionMP
from collective_encoder.trainer import _setup_logger, run_training_experiment

pytestmark = pytest.mark.unit


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _make_symmetric_ring_template(
    n_atoms: int = 6,
    dtype: torch.dtype = TENSOR_PRECISION,
) -> Tuple[Data, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build a perfectly symmetric C_n ring template graph (all nodes/edges identical)."""
    x = torch.ones((n_atoms, 2), dtype=dtype)
    src, dst = [], []
    for i in range(n_atoms):
        j = (i + 1) % n_atoms
        src.extend([i, j])
        dst.extend([j, i])
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.zeros((edge_index.size(1), 6), dtype=dtype)
    edge_attr[:, 0] = 1.0  # bond-type one-hot
    edge_attr[:, 5] = 1.4  # identical bond length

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


def _make_bge_batch(
    tmpl: Data,
    label_indices: Tuple[np.ndarray, np.ndarray, np.ndarray],
    batch_size: int = 4,
    species_id: int = 0,
    dtype: torch.dtype = TENSOR_PRECISION,
) -> Batch:
    """Create a PyG Batch compatible with BondGraphEncoderDecoder."""
    bonds, angles, torsions = label_indices
    graphs = []
    for i in range(batch_size):
        g = Data(
            x=tmpl.x.clone() + 0.05 * i,
            edge_index=tmpl.edge_index.clone(),
            edge_attr=tmpl.edge_attr[:, :3].clone() + 0.02 * i,
            y_bonds=torch.linspace(1.3, 1.5, len(bonds), dtype=dtype),
            y_angles=torch.linspace(1.9, 2.2, len(angles), dtype=dtype),
            y_cos_torsions=torch.linspace(-0.5, 0.5, len(torsions), dtype=dtype),
            y_sin_torsions=torch.linspace(-0.3, 0.3, len(torsions), dtype=dtype),
            species_id=torch.tensor([species_id], dtype=torch.long),
        )
        graphs.append(g)
    return Batch.from_data_list(graphs)


class _TinyLinearModule(pl.LightningModule):
    """Minimal LightningModule for testing EMACallback hooks directly."""

    def __init__(self, init_val: float = 1.0) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.tensor([init_val], dtype=TENSOR_PRECISION)
        )


# ------------------------------------------------------------------
# 1. EMACallback tests
# ------------------------------------------------------------------


def test_ema_callback_warmup_update_swap_and_checkpoint() -> None:
    """EMACallback tracks warmup, updates shadow weights, swaps for eval, and saves EMA in ckpt."""
    model = _TinyLinearModule(init_val=1.0)
    ema = EMACallback(decay=0.9, warmup_steps=1, update_every=1)
    dummy_trainer = None

    ema.on_fit_start(dummy_trainer, model)
    assert torch.allclose(ema._shadow_params["weight"], torch.tensor([1.0], dtype=TENSOR_PRECISION))

    # Step 1 (within warmup): shadow tracks online weight directly
    with torch.no_grad():
        model.weight.fill_(2.0)
    ema.on_train_batch_end(dummy_trainer, model, None, None, 0)
    assert torch.allclose(ema._shadow_params["weight"], torch.tensor([2.0], dtype=TENSOR_PRECISION))

    # Step 2 (first EMA step): eff_decay = min(0.9, 2/11) = 2/11
    with torch.no_grad():
        model.weight.fill_(10.0)
    ema.on_train_batch_end(dummy_trainer, model, None, None, 1)
    expected_shadow = (2.0 / 11.0) * 2.0 + (9.0 / 11.0) * 10.0
    assert torch.allclose(
        ema._shadow_params["weight"],
        torch.tensor([expected_shadow], dtype=TENSOR_PRECISION),
    )

    # Validation swap & restore
    ema.on_validation_start(dummy_trainer, model)
    assert torch.allclose(model.weight, torch.tensor([expected_shadow], dtype=TENSOR_PRECISION))
    ema.on_validation_end(dummy_trainer, model)
    assert torch.allclose(model.weight, torch.tensor([10.0], dtype=TENSOR_PRECISION))

    # Checkpoint save writes EMA weights into state_dict and preserves ema_state
    ckpt: Dict[str, object] = {"state_dict": {"weight": model.weight.detach().clone()}}
    ema.on_save_checkpoint(dummy_trainer, model, ckpt)
    assert "ema_state" in ckpt
    assert torch.allclose(
        ckpt["state_dict"]["weight"],
        torch.tensor([expected_shadow], dtype=TENSOR_PRECISION),
    )

    # Load into fresh EMACallback restores shadow & step
    ema_reloaded = EMACallback(decay=0.9, warmup_steps=1)
    ema_reloaded.on_load_checkpoint(dummy_trainer, model, ckpt)
    assert ema_reloaded._step == 2
    assert torch.allclose(
        ema_reloaded._shadow_params["weight"],
        torch.tensor([expected_shadow], dtype=TENSOR_PRECISION),
    )


def test_ema_callback_invalid_arguments() -> None:
    """EMACallback validates decay, warmup_steps, and update_every."""
    with pytest.raises(ValueError):
        EMACallback(decay=1.0)
    with pytest.raises(ValueError):
        EMACallback(decay=0.0)
    with pytest.raises(ValueError):
        EMACallback(warmup_steps=-1)
    with pytest.raises(ValueError):
        EMACallback(update_every=0)


# ------------------------------------------------------------------
# 2. CENetBase optimizer (AdamW param groups) & warmup + cosine LR
# ------------------------------------------------------------------


def test_cenet_adamw_param_groups_and_warmup_cosine() -> None:
    """AdamW excludes biases/norms from weight decay and SequentialLR ramps then decays LR."""
    model = AE(
        args={
            "datapoint_shape": (8,),
            "dataset_type": "DEFAULT",
            "encoder_network": [16, 2],
            "decoder_network": [16],
            "batch_norm": True,
            "optimizer": "AdamW",
            "lrate": 1e-3,
            "weight_decay": 1e-2,
            "lr_warmup": True,
            "lr_warmup_args": {"epochs": 4, "start_factor": 0.1},
            "lr_scheduler": "CosineAnnealingLR",
            "lr_scheduler_args": {"T_max": 6, "eta_min": 1e-5, "interval": "epoch"},
        }
    )

    cfg = model.configure_optimizers()
    opt = cfg["optimizer"]
    sched_cfg = cfg["lr_scheduler"]
    scheduler = sched_cfg["scheduler"]

    assert isinstance(opt, torch.optim.AdamW)
    assert len(opt.param_groups) == 2
    wds = {g["weight_decay"] for g in opt.param_groups}
    assert wds == {1e-2, 0.0}
    # All biases (1-D tensors) must be in the weight_decay=0.0 group
    no_decay_group = [g for g in opt.param_groups if g["weight_decay"] == 0.0][0]
    decay_group = [g for g in opt.param_groups if g["weight_decay"] == 1e-2][0]
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert any(p.ndim == 1 for p in no_decay_group["params"])

    assert sched_cfg["interval"] == "epoch"
    assert isinstance(scheduler, torch.optim.lr_scheduler.SequentialLR)

    # Step through warmup (4 epochs) and cosine decay (6 epochs)
    lrs = [opt.param_groups[0]["lr"]]
    for _ in range(10):
        opt.step()
        scheduler.step()
        lrs.append(opt.param_groups[0]["lr"])

    assert pytest.approx(lrs[0], rel=1e-5) == 1e-4  # 0.1 * 1e-3
    assert lrs[2] > lrs[0]
    assert pytest.approx(lrs[4], rel=1e-5) == 1e-3  # peak after warmup
    assert lrs[-1] < lrs[4]
    assert pytest.approx(lrs[-1], rel=1e-4) == 1e-5  # eta_min at end


# ------------------------------------------------------------------
# 3. CELossMSEDict: Huber loss & Kendall uncertainty weighting
# ------------------------------------------------------------------


def test_loss_mse_dict_huber_and_nan_masking() -> None:
    """CELossMSEDict with loss_type='huber' matches F.smooth_l1_loss and masks NaNs."""
    loss_mod = CELossMSEDict(
        {
            "keys": ["a", "b"],
            "loss_type": "huber",
            "huber_beta": {"a": 0.05, "b": 0.2},
        }
    )
    out = {
        "a": torch.tensor([[1.0, 2.0]], dtype=TENSOR_PRECISION, requires_grad=True),
        "b": torch.tensor([[0.5, 1.5]], dtype=TENSOR_PRECISION, requires_grad=True),
    }
    lbl = {
        "a": torch.tensor([[1.1, float("nan")]], dtype=TENSOR_PRECISION),
        "b": torch.tensor([[0.2, 1.8]], dtype=TENSOR_PRECISION),
    }
    total, parts = loss_mod(None, None, out, lbl, {})
    expected_a = F.smooth_l1_loss(out["a"][:, :1], lbl["a"][:, :1], beta=0.05)
    expected_b = F.smooth_l1_loss(out["b"], lbl["b"], beta=0.2)
    assert torch.allclose(parts["a"], expected_a)
    assert torch.allclose(parts["b"], expected_b)
    assert torch.allclose(total, expected_a + expected_b)


def test_loss_mse_dict_uncertainty_weighting_gradients_and_meta() -> None:
    """Kendall uncertainty weighting produces finite gradients on outputs and log_vars."""
    loss_mod = CELossMSEDict(
        {
            "keys": ["bond", "dih"],
            "loss_type": "huber",
            "huber_beta": 0.05,
            "uncertainty_weighting": True,
            "log_var_clamp": (-5.0, 5.0),
        }
    )
    out = {
        "bond": torch.tensor([[1.0, 1.1]], dtype=TENSOR_PRECISION, requires_grad=True),
        "dih": torch.tensor([[0.0, 0.5]], dtype=TENSOR_PRECISION, requires_grad=True),
    }
    lbl = {
        "bond": torch.tensor([[1.01, 1.09]], dtype=TENSOR_PRECISION),
        "dih": torch.tensor([[0.8, -0.4]], dtype=TENSOR_PRECISION),
    }
    total, meta = loss_mod(None, None, out, lbl, {})
    assert torch.isfinite(total)
    assert {"bond", "dih", "w_bond", "w_dih"}.issubset(meta.keys())

    total.backward()
    assert out["bond"].grad is not None and torch.isfinite(out["bond"].grad).all()
    assert out["dih"].grad is not None and torch.isfinite(out["dih"].grad).all()
    assert loss_mod.log_vars.grad is not None
    # Smaller loss ('bond') should push log_var downward (positive grad) relative to 'dih'
    assert loss_mod.log_vars.grad[0].item() > loss_mod.log_vars.grad[1].item()


# ------------------------------------------------------------------
# 4. BGE architectural upgrades
# ------------------------------------------------------------------


def test_attention_mp_degree_invariant_self_message() -> None:
    """AttentionMP projects each node's self-feature once (no degree-proportional scaling)."""
    torch.manual_seed(0)
    # Star graph: node 0 connected to nodes 1, 2, 3, 4 (degree 4 vs degree 1)
    edge_index = torch.tensor(
        [[1, 2, 3, 4, 0, 0, 0, 0], [0, 0, 0, 0, 1, 2, 3, 4]], dtype=torch.long
    )
    x = torch.ones((5, 8), dtype=TENSOR_PRECISION)
    edge_attr = torch.zeros((8, 4), dtype=TENSOR_PRECISION)

    mp = AttentionMP(8, 4, hidden_dim=8, heads=2)
    out = mp(x, edge_index, edge_attr)

    # Identical node features and zero edge features -> hub (deg 4) and leaves (deg 1) match
    assert torch.allclose(out[0], out[1], atol=1e-6)


@pytest.mark.parametrize("norm_type", ["batch", "layer", "graph"])
@pytest.mark.parametrize("update_edges", [False, True])
def test_bond_graph_encoder_modern_options(norm_type: str, update_edges: bool) -> None:
    """BondGraphEncoder supports Pre-Norm residuals, layer/graph/batch norm, and update_edges."""
    tmpl, lbl_idx = _make_symmetric_ring_template(6)
    batch = _make_bge_batch(tmpl, lbl_idx, batch_size=3)

    enc = BondGraphEncoder(
        node_feat=2,
        edge_feat=3,
        latent_dim=8,
        node_embed_dim=16,
        edge_embed_dim=16,
        hidden_dim=16,
        num_layers=2,
        heads=2,
        set2set_steps=2,
        norm_type=norm_type,
        activation="silu",
        update_edges=update_edges,
    )
    z = enc(batch)
    assert z.shape == (3, 8)
    assert torch.isfinite(z).all()
    z.pow(2).mean().backward()
    assert enc.input_proj.weight.grad is not None
    assert torch.isfinite(enc.input_proj.weight.grad).all()
    if update_edges:
        assert enc.edge_norms is not None
        edge_grad = enc.layers[0].edge_model.edge_mlp[0].weight.grad
        assert edge_grad is not None
        assert torch.isfinite(edge_grad).all()
    else:
        assert enc.edge_norms is None


def test_decoder_dynamic_gnn_grads_and_atom_id_breaks_symmetry() -> None:
    """Decoder always trains template GNN end-to-end; use_atom_id_embedding breaks 1-WL symmetry."""
    torch.manual_seed(42)
    tmpl, lbl_idx = _make_symmetric_ring_template(6)
    z = torch.randn((2, 8), dtype=TENSOR_PRECISION)

    # Without atom_id_embedding: symmetric ring produces identical bond predictions
    dec_sym = BondGraphDecoder(
        template_data=tmpl,
        latent_dim=8,
        label_indices=lbl_idx,
        node_embed_dim=16,
        edge_embed_dim=16,
        hidden_dim=16,
        num_layers=2,
        heads=2,
        final_mlp_layers=2,
        norm_type="layer",
        activation="silu",
        use_atom_id_embedding=False,
    )
    out_sym = dec_sym(z)
    assert torch.allclose(
        out_sym["bond_dist"][:, :1].expand_as(out_sym["bond_dist"]),
        out_sym["bond_dist"],
        atol=1e-6,
    )

    # With atom_id_embedding=True (default): symmetry is broken AND decoder GNN gets grads
    dec_asym = BondGraphDecoder(
        template_data=tmpl,
        latent_dim=8,
        label_indices=lbl_idx,
        node_embed_dim=16,
        edge_embed_dim=16,
        hidden_dim=16,
        num_layers=2,
        heads=2,
        final_mlp_layers=2,
        norm_type="layer",
        activation="silu",
        use_atom_id_embedding=True,
    )
    out_asym = dec_asym(z)
    assert out_asym["bond_dist"].std(dim=1).min().item() > 1e-5

    loss = sum(v.pow(2).mean() for v in out_asym.values())
    loss.backward()
    assert dec_asym.node_embed.mlps[0][0].weight.grad is not None
    assert dec_asym.node_embed.mlps[0][0].weight.grad.abs().sum().item() > 0.0
    assert dec_asym.mp_layers[0].q_proj.weight.grad is not None
    assert dec_asym.mp_layers[0].q_proj.weight.grad.abs().sum().item() > 0.0
    assert dec_asym.atom_id_embed.weight.grad is not None
    assert dec_asym.atom_id_embed.weight.grad.abs().sum().item() > 0.0


def test_bge_modern_multispecies_end_to_end_and_checkpoint_reload(tmp_path) -> None:
    """Multi-species BGE uses fixed Huber loss, optional uncertainty weighting, and reloads cleanly."""
    torch.manual_seed(7)
    tmpl0, lbl0 = _make_symmetric_ring_template(6)
    tmpl1, lbl1 = _make_symmetric_ring_template(5)

    args = {
        "optimizer": "AdamW",
        "lrate": 1e-3,
        "weight_decay": 1e-4,
        "lr_warmup": True,
        "lr_warmup_args": {"epochs": 2, "start_factor": 0.01},
        "lr_scheduler": "CosineAnnealingLR",
        "lr_scheduler_args": {"T_max": 5, "eta_min": 1e-5, "interval": "epoch"},
        "uncertainty_weighting": True,
        "encoder_args": {
            "node_feat": 2,
            "edge_feat": 3,
            "latent_dim": 8,
            "node_embed_dim": 16,
            "edge_embed_dim": 16,
            "hidden_dim": 16,
            "num_layers": 2,
            "heads": 2,
            "set2set_steps": 2,
            "norm_type": "layer",
            "activation": "silu",
        },
        "decoder_args": {
            "template_khop": 2,
            "template_data": tmpl0,
            "label_indices": lbl0,
            "species_templates": {0: tmpl0, 1: tmpl1},
            "species_label_indices": {0: lbl0, 1: lbl1},
            "node_embed_dim": 16,
            "edge_embed_dim": 16,
            "hidden_dim": 16,
            "num_layers": 2,
            "heads": 2,
            "final_mlp_layers": 2,
            "norm_type": "layer",
            "activation": "silu",
            "use_atom_id_embedding": True,
        },
    }
    model = BondGraphEncoderDecoder(args=args)
    assert isinstance(model.losses["encdec"].loss_fn, torch.nn.SmoothL1Loss)
    assert model.losses["encdec"].loss_fn.beta == 0.05

    # Verify log_vars is registered as a module param (for GPU/ckpt) AND in AdamW no-decay group
    assert "losses.encdec.log_vars" in dict(model.named_parameters())
    opt = model.configure_optimizers()["optimizer"]
    no_decay_ids = {
        id(p)
        for g in opt.param_groups
        if g["weight_decay"] == 0.0
        for p in g["params"]
    }
    assert id(model.encdec_loss.log_vars) in no_decay_ids

    # Mixed-species batch forward & backward
    g0 = _make_bge_batch(tmpl0, lbl0, batch_size=2, species_id=0)
    g1 = _make_bge_batch(tmpl1, lbl1, batch_size=2, species_id=1)
    mixed = Batch.from_data_list(g0.to_data_list() + g1.to_data_list())

    loss = model.training_step(mixed, 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.encdec_loss.log_vars.grad is not None

    # Save & reload state_dict equivalence
    ckpt_file = tmp_path / "bge_modern.pt"
    torch.save(model.state_dict(), ckpt_file)
    model2 = BondGraphEncoderDecoder(args=args)
    model2.load_state_dict(torch.load(ckpt_file, weights_only=True))
    model.eval()
    model2.eval()
    with torch.no_grad():
        out1, z1, _ = model(mixed)
        out2, z2, _ = model2(mixed)
    assert torch.allclose(z1, z2)
    for k in out1:
        v1, v2 = out1[k], out2[k]
        mask = ~torch.isnan(v1)
        assert torch.allclose(v1[mask], v2[mask])


# ------------------------------------------------------------------
# 5. Trainer pipeline integration (EMA + grad clip + best ckpt test)
# ------------------------------------------------------------------


class _DummyTabDataModule(pl.LightningDataModule):
    """Tiny deterministic tabular DataModule for trainer integration test."""

    def __init__(self) -> None:
        super().__init__()
        self.batch_size = 8
        self.dataset_type = "DEFAULT"
        g = torch.Generator().manual_seed(0)
        x = torch.randn((24, 6), generator=g, dtype=TENSOR_PRECISION)
        y = torch.zeros((24, 1), dtype=TENSOR_PRECISION)
        self._train = torch.utils.data.TensorDataset(x[:16], y[:16])
        self._val = torch.utils.data.TensorDataset(x[16:20], y[16:20])
        self._test = torch.utils.data.TensorDataset(x[20:], y[20:])

    def get_datapoint_shape(self):
        return (6,)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(self._train, batch_size=self.batch_size)

    def val_dataloader(self):
        return torch.utils.data.DataLoader(self._val, batch_size=4)

    def test_dataloader(self):
        return torch.utils.data.DataLoader(self._test, batch_size=4)


def test_trainer_ema_grad_clip_and_best_ckpt(tmp_path, monkeypatch) -> None:
    """run_training_experiment attaches EMACallback, clips gradients, and tests best.ckpt."""
    dm = _DummyTabDataModule()
    monkeypatch.setattr(
        "collective_encoder.ce_run_base.load_datamodule",
        lambda config, metargs: dm,
    )

    run_dir = str(tmp_path / "ema_run")
    os.makedirs(run_dir, exist_ok=True)
    config = {
        "nepochs": 3,
        "nogpu": True,
        "optimizer": "AdamW",
        "lrate": 1e-3,
        "weight_decay": 1e-3,
        "lr_warmup": True,
        "lr_warmup_args": {"epochs": 1, "start_factor": 0.1},
        "lr_scheduler": "CosineAnnealingLR",
        "lr_scheduler_args": {"T_max": 2, "eta_min": 1e-5, "interval": "epoch"},
        "gradient_clip": True,
        "gradient_clip_args": {"val": 0.5, "algorithm": "norm"},
        "ema": True,
        "ema_args": {"decay": 0.9, "warmup_steps": 1},
        "early_stopping": False,
        "network_type": "AE",
        "network_args": {
            "encoder_network": [8, 2],
            "decoder_network": [8],
        },
    }
    metargs = {
        "run_dir": run_dir,
        "verbose": False,
        "root_logger_name": "trainer",
    }

    res = run_training_experiment(config, metargs)
    best_ckpt = os.path.join(run_dir, "checkpoints", "best.ckpt")
    assert os.path.isfile(best_ckpt)
    assert res["best_checkpoint_path"] != ""
    saved = torch.load(best_ckpt, weights_only=False, map_location="cpu")
    assert "ema_state" in saved
    assert saved["ema_state"]["step"] > 0


# ------------------------------------------------------------------
# 6. Logger schema & W&B lifecycle tests
# ------------------------------------------------------------------


def test_setup_logger_strict_schema_and_always_csv(tmp_path, monkeypatch) -> None:
    """_setup_logger uses logger/logger_args strictly and always includes CSVPlotLogger."""
    run_dir = str(tmp_path / "logger_run")
    os.makedirs(run_dir, exist_ok=True)

    # Absent logger -> local CSVPlotLogger only (no fallback to legacy wandb=True)
    loggers_default = _setup_logger({"wandb": True}, run_dir)
    assert len(loggers_default) == 1
    assert isinstance(loggers_default[0], CSVPlotLogger)

    # Unrecognized logger raises ValueError
    with pytest.raises(ValueError, match="Unsupported logger"):
        _setup_logger({"logger": "tensorboard"}, run_dir)

    # Missing project or entity raises ValueError
    with pytest.raises(ValueError, match="project"):
        _setup_logger({"logger": "wandb", "logger_args": {"entity": "me"}}, run_dir)
    with pytest.raises(ValueError, match="entity"):
        _setup_logger({"logger": "wandb", "logger_args": {"project": "proj"}}, run_dir)

    # Valid logger: wandb -> [WandbLogger, CSVPlotLogger] with forwarded args
    captured = {}

    class _FakeWandbLogger:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("collective_encoder.trainer.WandbLogger", _FakeWandbLogger)
    loggers_wb = _setup_logger(
        {
            "logger": "wandb",
            "logger_args": {
                "project": "md17-proj",
                "entity": "my-team",
                "group": "md17-encoder",
                "tags": ["bge", "modern"],
                "offline": True,
            },
        },
        run_dir,
    )
    assert len(loggers_wb) == 2
    assert isinstance(loggers_wb[0], _FakeWandbLogger)
    assert isinstance(loggers_wb[1], CSVPlotLogger)
    assert captured["project"] == "md17-proj"
    assert captured["entity"] == "my-team"
    assert captured["group"] == "md17-encoder"
    assert captured["tags"] == ["bge", "modern"]
    assert captured["offline"] is True


def test_wandb_finish_runs_after_trainer_test(tmp_path, monkeypatch) -> None:
    """W&B logs run config + run_config.yaml before training and calls finish() after test()."""
    events = []
    logged_hparams = []
    saved_files = []
    dm = _DummyTabDataModule()
    monkeypatch.setattr(
        "collective_encoder.ce_run_base.load_datamodule",
        lambda config, metargs: dm,
    )

    class _DummyExperiment:
        def save(self, path, base_path=None, policy=None):
            saved_files.append((path, base_path, policy))
            events.append("save_run_config")

    class _DummyWandbLogger(pl.loggers.Logger):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs
            self._experiment = _DummyExperiment()

        @property
        def experiment(self):
            return self._experiment

        @property
        def name(self):
            return "dummy"

        @property
        def version(self):
            return "0"

        def log_hyperparams(self, params):
            logged_hparams.append(params)
            if isinstance(params, dict) and "network_type" in params:
                events.append("log_run_config")

        def log_metrics(self, metrics, step=None):
            pass

    _DummyWandbLogger.__name__ = "WandbLogger"
    monkeypatch.setattr("collective_encoder.trainer.WandbLogger", _DummyWandbLogger)

    orig_test = pl.Trainer.test

    def _tracked_test(self, *args, **kwargs):
        events.append("test_start")
        out = orig_test(self, *args, **kwargs)
        events.append("test_end")
        return out

    monkeypatch.setattr(pl.Trainer, "test", _tracked_test)

    import wandb

    monkeypatch.setattr(wandb, "finish", lambda *a, **k: events.append("wandb_finish"))

    run_dir = str(tmp_path / "wb_order_run")
    os.makedirs(run_dir, exist_ok=True)
    run_cfg_path = os.path.join(run_dir, "run_config.yaml")
    with open(run_cfg_path, "w") as f:
        f.write("nepochs: 1\nnetwork_type: AE\n")

    config = {
        "nepochs": 1,
        "nogpu": True,
        "logger": "wandb",
        "logger_args": {
            "project": "test-proj",
            "entity": "test-ent",
            "offline": True,
        },
        "early_stopping": False,
        "network_type": "AE",
        "network_args": {
            "encoder_network": [8, 2],
            "decoder_network": [8],
        },
    }
    metargs = {
        "run_dir": run_dir,
        "verbose": False,
        "root_logger_name": "trainer",
    }

    run_training_experiment(config, metargs)
    assert events == [
        "log_run_config",
        "save_run_config",
        "test_start",
        "test_end",
        "wandb_finish",
    ]
    assert any(
        isinstance(p, dict)
        and p.get("network_type") == "AE"
        and p.get("logger") == "wandb"
        and p.get("nepochs") == 1
        for p in logged_hparams
    )
    assert saved_files == [(run_cfg_path, run_dir, "now")]
    assert os.path.isdir(os.path.join(run_dir, "csv_logs"))


def test_attach_graph_label_clones_sliced_storage(tmp_path) -> None:
    """_attach_graph_label must clone label slices so saved .pt files don't embed parent arrays."""
    big_bonds = torch.randn((1000, 25), dtype=TENSOR_PRECISION)
    big_angles = torch.randn((1000, 76), dtype=TENSOR_PRECISION)
    g = Data(
        x=torch.zeros((4, 3), dtype=TENSOR_PRECISION),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr=torch.zeros((2, 3), dtype=TENSOR_PRECISION),
    )
    _attach_graph_label(
        g,
        {"bonds": big_bonds[0].reshape(1, -1), "angles": big_angles[0].reshape(1, -1)},
        dtype=TENSOR_PRECISION,
    )
    out_file = tmp_path / "graph_0.pt"
    torch.save(g, out_file)
    reloaded = torch.load(out_file, weights_only=False)
    for attr in ("y_bonds", "y_angles"):
        t = reloaded[attr]
        assert t.untyped_storage().nbytes() == t.nelement() * t.element_size()


def test_datamodule_minmax_get_scaler_scale_returns_data_range() -> None:
    """For norm_type='minmax', (x - get_scaler_mean()) / get_scaler_scale() must map into [0, 1]."""
    from sklearn.preprocessing import MinMaxScaler

    from collective_encoder.datamodules.base import BaseDataModule

    class _StubDM(BaseDataModule):
        def _calculate_indices(self):
            pass

        def _create_datasets(self):
            pass

    x = np.array([[1.0, 10.0], [1.2, 20.0], [1.5, 30.0]], dtype=np.float64)
    scaler = MinMaxScaler().fit(x)

    dm = _StubDM.__new__(_StubDM)
    dm.norm_type = "minmax"
    dm.target_scaler = scaler
    dm.fit_target_scaler = lambda: None

    normed = (x - dm.get_scaler_mean()) / dm.get_scaler_scale()
    assert np.allclose(normed.min(axis=0), [0.0, 0.0])
    assert np.allclose(normed.max(axis=0), [1.0, 1.0])


def test_bge_trainer_test_loads_best_ckpt_with_pyg_hparams(tmp_path, monkeypatch) -> None:
    """trainer.test(ckpt_path='best', weights_only=False) reloads BGE checkpoints containing PyG Data."""
    from torch_geometric.loader import DataLoader as PyGDataLoader

    tmpl, lbl = _make_symmetric_ring_template(n_atoms=5)
    graphs = _make_bge_batch(tmpl, lbl, batch_size=6, species_id=0).to_data_list()

    class _DummyGraphDataset:
        num_node_features = tmpl.x.size(1)
        num_edge_features = 3

        def get_template_graph(self, k=2):
            return tmpl

        def get_label_indices(self):
            return lbl

    class _DummyBGEDataModule(pl.LightningDataModule):
        def __init__(self) -> None:
            super().__init__()
            self.batch_size = 2
            self.dataset_type = "GRAPH"
            self.train_data = _DummyGraphDataset()
            self.val_data = self.train_data
            self.test_data = self.train_data

        def get_any_dataset(self):
            return self.train_data

        def get_datapoint_shape(self):
            return (tmpl.x.size(1) + 3,)

        def train_dataloader(self):
            return PyGDataLoader(graphs[:4], batch_size=2)

        def val_dataloader(self):
            return PyGDataLoader(graphs[4:5], batch_size=1)

        def test_dataloader(self):
            return PyGDataLoader(graphs[5:], batch_size=1)

    dm = _DummyBGEDataModule()
    monkeypatch.setattr(
        "collective_encoder.ce_run_base.load_datamodule",
        lambda config, metargs: dm,
    )

    run_dir = str(tmp_path / "bge_best_ckpt_test")
    os.makedirs(run_dir, exist_ok=True)
    config = {
        "nepochs": 2,
        "nogpu": True,
        "optimizer": "AdamW",
        "lrate": 1e-3,
        "ema": True,
        "ema_args": {"decay": 0.9, "warmup_steps": 1},
        "early_stopping": False,
        "network_type": "BGE",
        "network_args": {
            "normIn": False,
            "encoder_args": {
                "latent_dim": 4,
                "hidden_dim": 8,
                "num_layers": 1,
                "heads": 2,
                "set2set_steps": 1,
            },
            "decoder_args": {
                "template_khop": 2,
                "node_embed_dim": 8,
                "edge_embed_dim": 8,
                "hidden_dim": 8,
                "num_layers": 1,
                "heads": 2,
                "final_mlp_layers": 1,
            },
        },
    }
    metargs = {
        "run_dir": run_dir,
        "verbose": False,
        "root_logger_name": "trainer",
    }

    res = run_training_experiment(config, metargs)
    best_ckpt = os.path.join(run_dir, "checkpoints", "best.ckpt")
    assert os.path.isfile(best_ckpt)
    assert res["best_checkpoint_path"] != ""
    assert "test_mae" in res["test_results"]

    reloaded = BondGraphEncoderDecoder.load_from_checkpoint(best_ckpt)
    reloaded.eval()
    batch = Batch.from_data_list(graphs[:2])
    with torch.no_grad():
        out, z, _ = reloaded(batch)
    assert z.shape == (2, 4)
    assert set(out.keys()) == {"bond_dist", "angle", "dihedral_cos", "dihedral_sin"}
