"""Unit tests for configurable precision and gradient accumulation."""

import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.data import Batch as PyGBatch
from torch_geometric.data import Data as PyGData

import collective_encoder.ce_run_base as crb
from collective_encoder.callbacks import EMACallback
from collective_encoder.models.neural_nets.ae_net import AE
from collective_encoder.models.neural_nets.base import CENetBase
from collective_encoder.tester import _resolve_tester_precision
from collective_encoder.trainer import run_training_experiment


class _Float64ToyDataModule(pl.LightningDataModule):
    """Minimal float64 DataModule mimicking a saved datamodule.pth."""

    def __init__(
        self, n_train: int = 12, n_val: int = 4, dim: int = 6, batch_size: int = 2
    ):
        super().__init__()
        self.batch_size = batch_size
        self.val_batch_size = batch_size
        self.test_batch_size = batch_size
        self.dataset_type = "DEFAULT"
        self._dim = dim
        g = torch.Generator().manual_seed(0)
        self.train_data = TensorDataset(
            torch.randn(n_train, dim, dtype=torch.float64, generator=g),
            torch.zeros(n_train, 1, dtype=torch.float64),
        )
        self.val_data = TensorDataset(
            torch.randn(n_val, dim, dtype=torch.float64, generator=g),
            torch.zeros(n_val, 1, dtype=torch.float64),
        )
        self.test_data = self.val_data

    def get_datapoint_shape(self):
        return (self._dim,)

    def get_label_names(self):
        return ["dummy"]

    def train_dataloader(self):
        return DataLoader(self.train_data, batch_size=self.batch_size, shuffle=False)

    def val_dataloader(self):
        return DataLoader(self.val_data, batch_size=self.val_batch_size, shuffle=False)

    def test_dataloader(self):
        return DataLoader(
            self.test_data, batch_size=self.test_batch_size, shuffle=False
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, ("fp64", "64-true", torch.float64)),
        ("fp64", ("fp64", "64-true", torch.float64)),
        ("FP64", ("fp64", "64-true", torch.float64)),
        ("64-true", ("fp64", "64-true", torch.float64)),
        ("float64", ("fp64", "64-true", torch.float64)),
        ("fp32", ("fp32", "32-true", torch.float32)),
        ("32", ("fp32", "32-true", torch.float32)),
        ("32-true", ("fp32", "32-true", torch.float32)),
        ("float32", ("fp32", "32-true", torch.float32)),
        ("bf16", ("bf16", "bf16-mixed", torch.float32)),
        ("bf16-mixed", ("bf16", "bf16-mixed", torch.float32)),
        ("bfloat16", ("bf16", "bf16-mixed", torch.float32)),
        ("bf16-true", ("bf16-true", "bf16-true", torch.bfloat16)),
    ],
)
def test_resolve_precision_valid(raw, expected):
    assert crb.resolve_precision(raw) == expected


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["fp16", "int8", "fpt32", ""])
def test_resolve_precision_invalid(bad):
    with pytest.raises(ValueError, match="Unsupported precision"):
        crb.resolve_precision(bad)


@pytest.mark.unit
def test_resolve_accumulate_grad_batches():
    assert crb.resolve_accumulate_grad_batches(None) == 1
    assert crb.resolve_accumulate_grad_batches(1) == 1
    assert crb.resolve_accumulate_grad_batches(4) == 4
    assert crb.resolve_accumulate_grad_batches({0: 2, 5: 4}) == {0: 2, 5: 4}

    for bad in (0, -2, True, False, {}, {0: 0}, {-1: 2}, "2", 1.5):
        with pytest.raises(ValueError):
            crb.resolve_accumulate_grad_batches(bad)


@pytest.mark.unit
def test_cast_floating_tensors_handles_containers_and_pyg():
    t_fp64 = torch.ones(2, 3, dtype=torch.float64)
    t_int = torch.tensor([0, 1], dtype=torch.long)
    nested = {"x": t_fp64, "idx": t_int, "lst": [t_fp64]}
    cast_nested = CENetBase._cast_floating_tensors(nested, torch.float32)
    assert cast_nested["x"].dtype == torch.float32
    assert cast_nested["idx"].dtype == torch.long
    assert cast_nested["lst"][0].dtype == torch.float32

    # Zero-copy no-op when already matching
    same = CENetBase._cast_floating_tensors(cast_nested, torch.float32)
    assert same is cast_nested

    # PyG Batch casting preserves integer edge_index while casting float64 attributes
    g1 = PyGData(
        x=torch.ones(3, 4, dtype=torch.float64),
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        edge_attr=torch.ones(2, 2, dtype=torch.float64),
    )
    batch = PyGBatch.from_data_list([g1, g1])
    cast_batch = CENetBase._cast_floating_tensors(batch, torch.float32)
    assert cast_batch.x.dtype == torch.float32
    assert cast_batch.edge_attr.dtype == torch.float32
    assert cast_batch.edge_index.dtype == torch.long


@pytest.mark.unit
def test_ema_updates_once_per_optimizer_step_with_grad_accumulation():
    dm = _Float64ToyDataModule(n_train=12, n_val=4, dim=6, batch_size=2)
    model = AE(
        args={
            "datapoint_shape": (6,),
            "dataset_type": "DEFAULT",
            "encoder_network": [6, 8, 2],
            "decoder_network": [2, 8, 6],
        }
    ).to(dtype=torch.float32)
    ema = EMACallback(decay=0.99)
    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        precision="32-true",
        accumulate_grad_batches=3,
        callbacks=[ema],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, datamodule=dm)
    # 12 samples / bs 2 = 6 micro-batches/epoch -> 2 steps/epoch -> 4 total steps
    assert trainer.global_step == 4
    assert ema._step == 4


@pytest.mark.unit
@pytest.mark.parametrize(
    "precision, expected_dtype",
    [
        ("fp64", torch.float64),
        ("fp32", torch.float32),
        ("bf16", torch.float32),
    ],
)
def test_run_training_experiment_precision_and_grad_accum(
    tmp_path, monkeypatch, precision, expected_dtype
):
    dm = _Float64ToyDataModule(n_train=8, n_val=4, dim=6, batch_size=2)
    captured = {}

    orig_load_model = crb.load_model

    def _spy_load_model(cfg, metargs, loaded_dm):
        m = orig_load_model(cfg, metargs, loaded_dm)
        captured["model"] = m
        return m

    monkeypatch.setattr(crb, "load_datamodule", lambda cfg, metargs: dm)
    monkeypatch.setattr(crb, "load_model", _spy_load_model)

    orig_dtype = torch.get_default_dtype()
    run_dir = tmp_path / f"run_{precision}"
    run_dir.mkdir()
    config = {
        "nepochs": 1,
        "nogpu": True,
        "precision": precision,
        "accumulate_grad_batches": 2,
        "ema": True,
        "early_stopping": False,
        "model_type": "AE",
        "model_args": {
            "encoder_network": [6, 8, 2],
            "decoder_network": [2, 8, 6],
        },
        "lrate": 1e-3,
        "weight_decay": 0.0,
        "normIn": False,
    }
    metargs = {"run_dir": str(run_dir), "verbose": False, "root_logger_name": "test"}

    res = run_training_experiment(config, metargs)
    assert "val_loss" in res
    assert captured["model"].dtype == expected_dtype
    # Global default dtype must be restored after run_training_experiment returns
    assert torch.get_default_dtype() == orig_dtype


@pytest.mark.unit
def test_resolve_tester_precision_inherits_from_run_config(tmp_path):
    run_dir = tmp_path / "trained_run"
    run_dir.mkdir()
    (run_dir / "run_config.yaml").write_text("precision: bf16\n", encoding="utf-8")

    # Inherits bf16 from run_config.yaml when tester config omits precision
    assert _resolve_tester_precision({"load_model": str(run_dir)}) == (
        "bf16",
        "bf16-mixed",
        torch.float32,
    )
    # Explicit tester config overrides run_config.yaml
    assert _resolve_tester_precision(
        {"load_model": str(run_dir), "precision": "fp32"}
    ) == ("fp32", "32-true", torch.float32)
    # Defaults to fp64 when neither specifies precision
    assert _resolve_tester_precision({}) == ("fp64", "64-true", torch.float64)


@pytest.mark.unit
@pytest.mark.parametrize(
    "precision, expected_dtype",
    [
        ("fp64", torch.float64),
        ("fp32", torch.float32),
        ("bf16", torch.float32),
    ],
)
def test_prepare_dmod_respects_precision_and_restores_default_dtype(
    tmp_path, monkeypatch, precision, expected_dtype
):
    import yaml

    from collective_encoder.prepare_dmod import prepare_dmod

    cfg_path = tmp_path / f"dmod_{precision}.yaml"
    cfg = {
        "outpath": str(tmp_path / "out"),
        "outfolder": f"ver_{precision}",
        "nexp": 1,
        "overwrite": True,
        "output_to_file": False,
        "precision": precision,
        "datamodule_type": "DUMMY_TEST",
        "datamodule_args": {},
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    def _fake_load_datamodule(config, metargs):
        return {"tensor": torch.zeros(4, 3), "dtype": torch.get_default_dtype()}

    monkeypatch.setattr(crb, "load_datamodule", _fake_load_datamodule)

    orig_dtype = torch.get_default_dtype()
    prepare_dmod(config_path=str(cfg_path))
    assert torch.get_default_dtype() == orig_dtype

    saved = torch.load(
        tmp_path / "out" / f"ver_{precision}_1" / "datamodule.pth",
        weights_only=False,
    )
    assert saved["dtype"] == expected_dtype
    assert saved["tensor"].dtype == expected_dtype
