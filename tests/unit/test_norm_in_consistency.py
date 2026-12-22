"""Unit tests verifying ``normIn=True`` coordinate-space consistency across AE models."""

import numpy as np
import pytest
import torch

from collective_encoder import TENSOR_PRECISION
from collective_encoder.models.neural_nets.ae_net import AE
from collective_encoder.models.neural_nets.dvae_net import DVAE
from collective_encoder.models.neural_nets.edvae_net import EDVAE
from collective_encoder.models.neural_nets.vae_net import VAE


class _IdentityNet(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _DummyScalerDM:
    def __init__(self, mean: np.ndarray, scale: np.ndarray):
        self._mean = mean
        self._scale = scale

    def get_scaler_mean(self) -> np.ndarray:
        return self._mean

    def get_scaler_scale(self) -> np.ndarray:
        return self._scale


@pytest.mark.unit
def test_ae_norm_in_zero_mse_and_zero_mae_on_identity(tmp_path):
    """Identity AE with normIn=True produces zero MSE (normalized) and zero MAE (raw)."""
    model = AE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (4,),
            "encoder_network": [4, 4],
            "decoder_network": [4, 4],
            "normIn": True,
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    model.encoder_net = _IdentityNet()
    model.decoder_net = _IdentityNet()
    mean = np.array([10.0, -5.0, 2.0, 100.0], dtype=np.float64)
    scale = np.array([2.0, 0.5, 4.0, 25.0], dtype=np.float64)
    model.set_norm(_DummyScalerDM(mean, scale))

    x_raw = torch.tensor(
        [[12.0, -4.5, 6.0, 125.0], [8.0, -5.5, -2.0, 75.0]],
        dtype=TENSOR_PRECISION,
    )
    labels = torch.zeros((2, 1), dtype=TENSOR_PRECISION)

    output, latent, meta = model(x_raw)
    torch.testing.assert_close(output, x_raw)
    assert "inp_norm" in meta and "output_norm" in meta
    torch.testing.assert_close(meta["output_norm"], meta["inp_norm"])

    # Training step: MSE in normalized space should be ~0, MAE in raw space should be ~0
    loss = model._step((x_raw, labels), "train")
    assert float(loss.item()) < 1e-12
    mae, _ = model.metrics["mae"](x_raw, latent, output, labels, meta)
    assert float(mae.item()) < 1e-12


@pytest.mark.unit
def test_vae_norm_in_nll_and_mae_consistent(tmp_path):
    """VAE with normIn=True evaluates NLL in normalized space and MAE in raw space."""
    model = VAE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (4,),
            "encoder_network": [4, 2],
            "decoder_network": [2, 4],
            "normIn": True,
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    mean = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    scale = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    model.set_norm(_DummyScalerDM(mean, scale))

    x_raw = torch.tensor(
        [[10.0, 20.0, 30.0, 40.0], [15.0, 25.0, 35.0, 45.0]],
        dtype=TENSOR_PRECISION,
    )
    labels = torch.zeros((2, 1), dtype=TENSOR_PRECISION)

    loss = model._step((x_raw, labels), "train")
    assert torch.isfinite(loss)
    output, latent, meta = model(x_raw)
    assert "inp_norm" in meta
    assert "mu_x" in meta
    # Raw output should be centered around Mean (~10..40), not ~0
    assert float(output.abs().mean().item()) > 5.0


@pytest.mark.unit
def test_edvae_get_norm_len_matches_flattened_positions(tmp_path):
    """EDVAE.get_norm_len() returns prod(datapoint_shape) for multi-dimensional inputs."""
    model = EDVAE(
        args={
            "dataset_type": "POSITIONS",
            "datapoint_shape": (5, 3),
            "encoder_network": [15, 4, 2],
            "decoder_network": [2, 4, 15],
            "embedding_type": "flatten",
            "normIn": True,
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    assert model.get_norm_len() == 15
    assert model.Mean.numel() == 15
    assert model.Range.numel() == 15

    # Unsupported embedding type must raise ValueError
    with pytest.raises(ValueError, match="Unsupported embedding_type"):
        EDVAE(
            args={
                "dataset_type": "POSITIONS",
                "datapoint_shape": (5, 3),
                "encoder_network": [15, 2],
                "decoder_network": [2, 15],
                "embedding_type": "invalid_embed",
            },
            run_dir=str(tmp_path),
            verbose=False,
        )


@pytest.mark.unit
def test_dvae_norm_in_step_finite(tmp_path):
    """DVAE with normIn=True runs train/val/predict steps cleanly."""
    model = DVAE(
        args={
            "dataset_type": "DEFAULT",
            "datapoint_shape": (3,),
            "encoder_network": [3, 2],
            "decoder_network": [2, 3],
            "normIn": True,
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    model.set_norm(
        _DummyScalerDM(np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.0, 2.0]))
    )
    x = torch.randn((4, 3), dtype=TENSOR_PRECISION)
    y = torch.zeros((4, 1), dtype=TENSOR_PRECISION)
    loss = model._step((x, y), "train")
    assert torch.isfinite(loss)
    out, _, _ = model.predict_step((x, y), batch_idx=0)
    assert out.shape == x.shape
