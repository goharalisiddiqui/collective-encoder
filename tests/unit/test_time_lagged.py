"""Unit and algorithmic tests for time-lagged non-linear models (x_t -> x_{t+lag})."""

import pickle

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import Dataset

import collective_encoder.ce_run_base as crb
from collective_encoder.datamodules.base import BaseDataModule
from collective_encoder.datasets.time_lagged import TimeLaggedDataset
from collective_encoder.models.neural_nets.ae_net import sAE
from collective_encoder.models.neural_nets.dvae_net import sDVAE
from collective_encoder.models.neural_nets.vae_net import sVAE
from collective_encoder.sweep.resolver import ConfigResolver


class _SimpleSeqDataset(Dataset):
    """Minimal picklable sequential dataset for testing TimeLaggedDataset."""

    def __init__(self, features: torch.Tensor, labels: torch.Tensor):
        self.features = features
        self.labels = labels

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx]

    def get_norm_data(self) -> np.ndarray:
        return self.features.detach().cpu().numpy()

    def get_datapoint_shape(self) -> tuple:
        return tuple(self.features.shape[1:])


class _DummySeqDataModule(BaseDataModule):
    """Lightweight BaseDataModule subclass backed by in-memory sequential tensors."""

    _IDENTIFIER = "DUMMY_SEQ"
    _COMPATIBLE_DATASETS = ["DISTANCES"]
    _OPTIONAL_ARGS = BaseDataModule._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({"sequential": True})

    def __init__(self, x_train, y_train, x_val, y_val, x_test, y_test, args=None, **kwargs):
        self._raw = (x_train, y_train, x_val, y_val, x_test, y_test)
        self.dataset_type = "DISTANCES"
        super().__init__(args=args, **kwargs)
        self._create_datasets()
        self.fit_target_scaler()
        self._check_batch_sizes()

    def _calculate_indices(self) -> None:
        pass

    def _create_datasets(self) -> None:
        x_tr, y_tr, x_va, y_va, x_te, y_te = self._raw
        self.train_data = _SimpleSeqDataset(x_tr, y_tr)
        self.val_data = _SimpleSeqDataset(x_va, y_va)
        self.test_data = _SimpleSeqDataset(x_te, y_te)
        self.predict_data = _SimpleSeqDataset(x_te[:4], y_te[:4])
        self.datapoint_shape = self.train_data.get_datapoint_shape()
        self.label_list = ["phi", "psi"]

    def get_label_names(self):
        return list(self.label_list)

    def get_datapoint_shape(self):
        return self.datapoint_shape


@pytest.mark.unit
def test_time_lagged_dataset_forward_symmetric_and_pickle():
    """TimeLaggedDataset pairs (x_t, labels_t, x_{t+lag}), supports symmetric mode, and pickles."""
    x = torch.arange(20, dtype=torch.float64).reshape(10, 2)
    y = torch.arange(10, dtype=torch.float64).unsqueeze(1)
    base = _SimpleSeqDataset(x, y)

    ds_fwd = TimeLaggedDataset(base, lag=3, symmetric=False)
    assert len(ds_fwd) == 7
    x0, y0, t0 = ds_fwd[0]
    assert torch.equal(x0, x[0])
    assert torch.equal(y0, y[0])
    assert torch.equal(t0, x[3])
    # Negative index
    xm1, ym1, tm1 = ds_fwd[-1]
    assert torch.equal(xm1, x[6])
    assert torch.equal(ym1, y[6])
    assert torch.equal(tm1, x[9])

    # Symmetric bidirectional mode doubles length with backward pairs
    ds_sym = TimeLaggedDataset(base, lag=3, symmetric=True)
    assert len(ds_sym) == 14
    xb, yb, tb = ds_sym[7]  # first backward pair: (t+lag, labels_{t+lag}, t)
    assert torch.equal(xb, x[3])
    assert torch.equal(yb, y[3])
    assert torch.equal(tb, x[0])

    # Picklable round-trip
    restored = pickle.loads(pickle.dumps(ds_sym))
    assert len(restored) == 14
    assert torch.equal(restored[7][2], x[0])

    # Invalid lags / out-of-bounds
    with pytest.raises(ValueError):
        TimeLaggedDataset(base, lag=0)
    with pytest.raises(ValueError):
        TimeLaggedDataset(base, lag=True)
    with pytest.raises(ValueError):
        TimeLaggedDataset(base, lag=10)
    with pytest.raises(IndexError):
        _ = ds_fwd[7]


@pytest.mark.unit
def test_datamodule_lag_override_and_nonsequential_guard(metargs, tmp_path):
    """BaseDataModule supports lag overrides on saved checkpoints and blocks non-sequential splits."""
    rng = np.random.default_rng(0)
    x_tr = torch.tensor(rng.normal(size=(40, 4)), dtype=torch.float64)
    y_tr = torch.tensor(rng.normal(size=(40, 2)), dtype=torch.float64)
    x_va = torch.tensor(rng.normal(size=(16, 4)), dtype=torch.float64)
    y_va = torch.tensor(rng.normal(size=(16, 2)), dtype=torch.float64)
    x_te = torch.tensor(rng.normal(size=(16, 4)), dtype=torch.float64)
    y_te = torch.tensor(rng.normal(size=(16, 2)), dtype=torch.float64)

    dm_static = _DummySeqDataModule(
        x_tr, y_tr, x_va, y_va, x_te, y_te,
        args={
            "train_size": 40,
            "validation_size": 16,
            "test_size": 16,
            "predict_size": 4,
            "batch_size": 8,
            "val_batch_size": 0,  # defaults to full 16
            "test_batch_size": 0,  # defaults to full 16
            "num_workers": 0,
            "sequential": True,
        },
        **metargs,
    )
    # Static batch is a 2-tuple
    static_batch = next(iter(dm_static.train_dataloader()))
    assert len(static_batch) == 2

    # Simulate an older saved datamodule.pth without lag/symmetric_lag attributes
    delattr(dm_static, "lag")
    delattr(dm_static, "symmetric_lag")
    dmod_dir = tmp_path / "saved_dm"
    dmod_dir.mkdir()
    torch.save(dm_static, dmod_dir / "datamodule.pth")

    # Reload with lag override via ce_run_base.load_datamodule
    dm_lagged = crb.load_datamodule(
        {
            "load_datamodule": str(dmod_dir),
            "datamodule_args": {"lag": 4, "symmetric_lag": True},
        },
        metargs,
    )
    assert dm_lagged.val_batch_size == 12  # auto-adjusted from 16 to 16 - 4
    assert dm_lagged.test_batch_size == 12
    assert len(dm_lagged.train_dataloader().dataset) == 2 * (40 - 4)
    assert len(dm_lagged.val_dataloader().dataset) == 16 - 4
    assert len(dm_lagged.test_dataloader().dataset) == 16 - 4

    tr_batch = next(iter(dm_lagged.train_dataloader()))
    assert len(tr_batch) == 3
    pred_batch = next(iter(dm_lagged.predict_dataloader()))
    assert len(pred_batch) == 2  # predict stays unwrapped single-frame

    # Guard against lag > 0 on randomly split DataModules
    dm_rand = _DummySeqDataModule(
        x_tr, y_tr, x_va, y_va, x_te, y_te,
        args={
            "train_size": 40,
            "validation_size": 16,
            "test_size": 16,
            "batch_size": 8,
            "num_workers": 0,
            "sequential": False,
        },
        **metargs,
    )
    dm_rand.lag = 3
    with pytest.raises(ValueError, match="sequential"):
        dm_rand.train_dataloader()


@pytest.mark.unit
@pytest.mark.parametrize("model_cls", [sAE, sDVAE, sVAE])
@pytest.mark.parametrize("norm_in", [True, False])
def test_time_lagged_models_train_and_test(model_cls, norm_in, metargs, tmp_path):
    """sAE, sDVAE (MSE), and sVAE (NLL) train, validate, test, and predict cleanly with lag > 0."""
    torch.manual_seed(0)
    t = torch.linspace(0, 4 * np.pi, 80, dtype=torch.float64)
    x = torch.stack([torch.sin(t), torch.cos(t), 0.5 * torch.sin(2 * t), 0.5 * torch.cos(2 * t)], dim=1)
    y = torch.stack([t, t * 0.5], dim=1)

    dm = _DummySeqDataModule(
        x[:48], y[:48], x[48:64], y[48:64], x[64:], y[64:],
        args={
            "train_size": 48,
            "validation_size": 16,
            "test_size": 16,
            "predict_size": 4,
            "batch_size": 16,
            "val_batch_size": 16,
            "test_batch_size": 16,
            "num_workers": 0,
            "sequential": True,
            "lag": 3,
            "symmetric_lag": True,
        },
        **metargs,
    )

    model_args = {
        "network": [16, 2],
        "datapoint_shape": (4,),
        "dataset_type": "DISTANCES",
        "normIn": norm_in,
        "lrate": 1e-3,
    }
    if model_cls in (sDVAE, sVAE):
        model_args["beta"] = 1e-3

    model = model_cls(args=model_args, **metargs)
    if norm_in:
        model.set_norm(dm)

    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        default_root_dir=str(tmp_path),
    )
    trainer.fit(model, datamodule=dm)
    test_out = trainer.test(model, datamodule=dm, verbose=False)
    assert len(test_out) == 1
    assert np.isfinite(test_out[0]["test_mae"])

    # predict_step works on both 2-tuple and 3-tuple batches
    pred_out = trainer.predict(model, datamodule=dm)
    assert len(pred_out) == 1
    out_tensor, latent_tensor, _ = pred_out[0]
    assert out_tensor.shape == (4, 4)
    assert latent_tensor.shape == (4, 2)


@pytest.mark.unit
def test_time_lagged_recovers_slow_mode_over_high_variance_noise(metargs, tmp_path):
    """Time-lagged sAE/sDVAE extracts a slow low-variance mode, whereas static sAE encodes fast noise."""
    pl.seed_everything(0, workers=False)
    rng = np.random.default_rng(42)

    n_total = 600
    t = np.linspace(0, 6 * np.pi, n_total)
    slow = np.sin(t)  # variance ~0.5, lag-5 autocorrelation ~0.988
    fast_noise = rng.normal(0.0, 2.5, size=n_total)  # variance ~6.25 (12.5x larger), autocorr ~0

    X = torch.tensor(np.column_stack([slow, fast_noise]), dtype=torch.float64)
    Y = torch.tensor(np.column_stack([slow, fast_noise]), dtype=torch.float64)

    def _fit_and_correlate(model_cls, lag: int):
        pl.seed_everything(0, workers=False)
        dm = _DummySeqDataModule(
            X[:400], Y[:400], X[400:500], Y[400:500], X[500:], Y[500:],
            args={
                "train_size": 400,
                "validation_size": 100,
                "test_size": 100,
                "batch_size": 64,
                "val_batch_size": 100,
                "test_batch_size": 100,
                "num_workers": 0,
                "sequential": True,
                "lag": lag,
            },
            **metargs,
        )
        m_args = {
            "network": [16, 1],
            "datapoint_shape": (2,),
            "dataset_type": "DISTANCES",
            "normIn": False,
            "lrate": 1e-2,
        }
        if model_cls is sDVAE:
            m_args["beta"] = 1e-4
        model = model_cls(args=m_args, **metargs)
        trainer = pl.Trainer(
            max_epochs=40,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            default_root_dir=str(tmp_path),
        )
        trainer.fit(model, datamodule=dm)
        model.eval()
        with torch.no_grad():
            z = model.get_latent_mean(X[500:]) if hasattr(model, "get_latent_mean") else model.get_latent(X[500:]).cpu().numpy()
        z = np.asarray(z).reshape(-1)
        corr_slow = abs(float(np.corrcoef(z, slow[500:])[0, 1]))
        corr_noise = abs(float(np.corrcoef(z, fast_noise[500:])[0, 1]))
        return corr_slow, corr_noise

    static_slow, static_noise = _fit_and_correlate(sAE, lag=0)
    lagged_ae_slow, lagged_ae_noise = _fit_and_correlate(sAE, lag=5)
    lagged_vae_slow, lagged_vae_noise = _fit_and_correlate(sDVAE, lag=5)

    # Static AE optimizes variance -> captures high-variance fast noise
    assert static_noise > 0.90
    assert static_slow < 0.40
    # Time-lagged AE & beta-VAE predict x_{t+5} -> ignore unpredictable noise, capture slow mode
    assert lagged_ae_slow > 0.90
    assert lagged_ae_noise < 0.30
    assert lagged_vae_slow > 0.90
    assert lagged_vae_noise < 0.30


@pytest.mark.unit
def test_config_resolver_lag_and_symmetric_lag():
    """ConfigResolver routes lag to datamodule_args for neural models and network_args for TICA."""
    base_vae = {"network_type": "sDVAE", "network_args": {"network": [128, 64, 2], "beta": 0.001}}
    resolved_vae = ConfigResolver.apply_overrides(base_vae, {"lag": 10, "symmetric_lag": "true"})
    assert resolved_vae["datamodule_args"]["lag"] == 10
    assert resolved_vae["datamodule_args"]["symmetric_lag"] is True

    base_tica = {"model_type": "TICA", "network_args": {"latent_dim": 2, "lag": 1}}
    resolved_tica = ConfigResolver.apply_overrides(base_tica, {"lag": 25})
    assert resolved_tica["network_args"]["lag"] == 25
    assert "datamodule_args" not in resolved_tica
