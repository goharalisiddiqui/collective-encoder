"""Focused algorithm-specific and bug-regression unit tests not covered by generic ABC contracts."""

import numpy as np
import pytest
import torch

from collective_encoder import TENSOR_PRECISION
from collective_encoder.datamodules.coordinates import CoordinatesDataModule
from collective_encoder.datareaders.processors import (
    ChunkProcessor,
    CoarseGrainProcessor,
    FilterProcessor,
)
from collective_encoder.datareaders.processors.resolver import get_processor
from collective_encoder.models.neural_nets.bge import BondGraphEncoderDecoder
from collective_encoder.models.neural_nets.edvae_net import EDVAE
from collective_encoder.testplotters.disentanglement import DisentanglementPlotter


@pytest.mark.unit
def test_processors_resolver_and_algorithm_specifics(metargs):
    assert get_processor("Chunk") is ChunkProcessor
    assert get_processor("CoarseGrain") is CoarseGrainProcessor
    assert get_processor("Filter") is FilterProcessor
    with pytest.raises(ValueError, match="Unknown processor"):
        get_processor("NONEXISTENT_PROC")

    # ChunkProcessor expands start indices into contiguous ranges
    chunk_proc = ChunkProcessor(args={"chunk_length": 3}, **metargs)
    assert chunk_proc.prepare_seq([0, 4]) == [0, 1, 2, 4, 5, 6]

    # FilterProcessor filters 2D numpy arrays, 1D arrays, and dicts cleanly
    filt = FilterProcessor(
        args={"label_index": 0, "min_val": 0.0, "max_val": 1.0}, **metargs
    )
    t = np.arange(8, dtype=np.float64).reshape(4, 2)
    lbl = np.array([[-0.5], [0.2], [0.8], [1.5]], dtype=np.float64)
    ft, fl = filt.postprocess_seq(t, lbl)
    assert ft.shape == (2, 2)
    assert fl.shape == (2, 1)


@pytest.mark.unit
def test_coordinates_datamodule_max_frames_alias_and_test_full_dataset(
    trajectory_files, metargs
):
    pdb_path, xtc_path = trajectory_files
    dm = CoordinatesDataModule(
        args={
            "datareader_type": "COMPRESSED_TRAJECTORY",
            "datareader_args": {
                "topology_file": pdb_path,
                "trajectory_file": xtc_path,
                "topology_format": "PDB",
                "parallel": False,
            },
            "dataset_type": "DISTANCES",
            "max_frames": 14,  # Deprecated alias for max_datapoints
            "train_size": 10,
            "validation_size": 4,
            "batch_size": 2,
            "val_batch_size": 2,
            "test_full_dataset": True,
            "sequential": True,
            "num_workers": 0,
        },
        **metargs,
    )
    assert dm.max_datapoints == 14
    assert len(dm.get_train_dataset()) == 10
    assert len(dm.get_val_dataset()) == 4
    assert len(dm.get_test_dataset()) == 14


@pytest.mark.unit
def test_edvae_on_3d_positions_shape(metargs):
    model = EDVAE(
        args={
            "encoder_network": [8, 2],
            "decoder_network": [8],
            "datapoint_shape": (6, 3),
            "dataset_type": "POSITIONS",
            "embedding_type": "flatten",
            "lrate": 1e-3,
        },
        **metargs,
    )
    x = torch.randn(4, 6, 3, dtype=TENSOR_PRECISION)
    out, z, _ = model(x)
    assert out.shape == (4, 6, 3)
    assert z.shape == (4, 2)


@pytest.mark.unit
def test_bge_preserves_template_khop_and_legacy_checkpoint_reload(
    trajectory_files, metargs
):
    pdb_path, xtc_path = trajectory_files
    dm = CoordinatesDataModule(
        args={
            "datareader_type": "COMPRESSED_TRAJECTORY",
            "datareader_args": {
                "topology_file": pdb_path,
                "trajectory_file": xtc_path,
                "topology_format": "PDB",
                "parallel": False,
            },
            "dataset_type": "BONDGRAPH",
            "dataset_args": {"precompute_graphs": False, "parallel": False},
            "labeler_type": "TOPOLOGY",
            "train_size": 12,
            "validation_size": 4,
            "test_size": 4,
            "batch_size": 4,
            "val_batch_size": 4,
            "test_batch_size": 4,
            "num_workers": 0,
            "sequential": True,
        },
        **metargs,
    )
    raw_args = {
        "encoder_args": {
            "latent_dim": 2,
            "num_layers": 1,
            "hidden_dim": 8,
            "heads": 2,
        },
        "decoder_args": {
            "template_khop": 2,
            "num_layers": 1,
            "hidden_dim": 8,
            "heads": 2,
        },
        "lrate": 1e-3,
        "normIn": True,
    }
    args = BondGraphEncoderDecoder.extract_args_from_datamodule(dm, raw_args)
    model = BondGraphEncoderDecoder(args=args, **metargs)
    assert model.decoder_args.get("template_khop") == 2

    # Legacy checkpoints missing 'template_khop' still reload cleanly
    legacy_args = {
        **args,
        "decoder_args": {
            k: v for k, v in args["decoder_args"].items() if k != "template_khop"
        },
    }
    reloaded_args = BondGraphEncoderDecoder.extract_args_from_datamodule(dm, legacy_args)
    assert reloaded_args["decoder_args"]["template_data"].k_hop == 2


@pytest.mark.unit
def test_disentanglement_plotter_scores_when_heatmap_plots_disabled(metargs):
    rng = np.random.default_rng(42)
    f1 = np.repeat(np.linspace(-1.0, 1.0, 15), 10)
    f2 = np.tile(np.linspace(-1.0, 1.0, 10), 15)
    z = np.column_stack([f1 + rng.normal(0, 0.01, 150), f2 + rng.normal(0, 0.01, 150)])
    labels = {"f1": f1, "f2": f2}

    plotter = DisentanglementPlotter(
        args={
            "name": "DIS",
            "metrics": ["beta", "factor", "dci", "mig", "sap"],
            "num_models": 2,
            "num_bins": 5,
            "plot_confusion_matrix": False,
            "plot_importance_matrix": False,
            "plot_mi_matrix": False,
            "plot_sap_matrix": False,
        },
        **metargs,
    )
    plotter.add_batch(data=z, latent=z, pred=z, labels=labels, meta={})
    plotter.finish()
    metrics = plotter.get_metrics()
    for key in ["DIS_beta", "DIS_factor", "DIS_dci", "DIS_mig", "DIS_sap", "DIS_mean"]:
        assert key in metrics
        assert 0.0 <= metrics[key] <= 1.05


@pytest.mark.unit
def test_tica_fit_preserves_sequential_order_despite_shuffled_train_dataloader(metargs):
    """TICAModel.fit reads train_data unshuffled so lag correlations are not destroyed."""
    from types import SimpleNamespace

    from torch.utils.data import DataLoader, TensorDataset

    from collective_encoder.models.tica_model import TICAModel

    t = np.linspace(0, 6 * np.pi, 400)
    rng = np.random.default_rng(0)
    # Slow mode (high autocorrelation) + fast white noise
    X_np = np.column_stack([
        np.sin(t),
        np.cos(t),
        rng.normal(0, 1.0, len(t)),
        rng.normal(0, 1.0, len(t)),
    ])
    ds = TensorDataset(torch.tensor(X_np), torch.zeros(len(t), 1))

    dm = SimpleNamespace(
        train_data=ds,
        batch_size=64,
        get_dataloader=lambda data, bs, shuffle=False, drop_last=False: DataLoader(
            data, batch_size=bs, shuffle=shuffle, drop_last=drop_last
        ),
        train_dataloader=lambda: DataLoader(ds, batch_size=64, shuffle=True, drop_last=True),
    )

    model = TICAModel(
        args={
            "latent_dim": 2,
            "datapoint_shape": (4,),
            "dataset_type": "DISTANCES",
            "normIn": False,
            "lag": 5,
        },
        **metargs,
    )
    model.fit(datamodule=dm)
    # Slow modes have autocorrelation ~cos(5 * dt) > 0.9; shuffled data would yield ~0
    assert float(model.encoder_net.eigenvalues[0]) > 0.9
    assert float(model.encoder_net.eigenvalues[1]) > 0.9


@pytest.mark.unit
def test_filter_processor_invert_and_apply_to_splits(metargs):
    """FilterProcessor supports invert=True (exclusion) and split-selective filtering."""
    from collective_encoder.datareaders.processors.filter import FilterProcessor

    proc = FilterProcessor(
        args={
            "label_index": "phi",
            "min_val": 0.2,
            "max_val": 2.4,
            "invert": True,
            "apply_to_splits": ["train", "val"],
        },
        **metargs,
    )
    assert proc.should_apply_to_split(0) is True   # train
    assert proc.should_apply_to_split(1) is True   # val
    assert proc.should_apply_to_split(2) is False  # test (kept unfiltered)

    targets = ["f0", "f1", "f2", "f3"]
    labels = [
        {"phi": np.array([-1.5])},  # major basin -> keep
        {"phi": np.array([1.1])},   # C7ax rare basin -> exclude
        {"phi": np.array([2.9])},   # C5 periodic edge -> keep
        {"phi": np.array([0.5])},   # C7ax rare basin -> exclude
    ]
    out_t, out_l = proc.postprocess_seq(targets, labels)
    assert out_t == ["f0", "f2"]
    assert len(out_l) == 2


@pytest.mark.unit
def test_filter_processor_wrapped_dataset_is_picklable(metargs, tmp_path):
    """Datasets wrapped by processors using default get_dataset_wrapper remain picklable."""
    import pickle

    from collective_encoder.datareaders.processors.filter import FilterProcessor
    from collective_encoder.datasets.positions import PositionsDataset

    proc = FilterProcessor(
        args={"label_index": 0, "min_val": 0.0, "max_val": 1.0},
        **metargs,
    )
    wrapped_cls = proc.get_dataset_wrapper(PositionsDataset, {})
    assert issubclass(wrapped_cls, PositionsDataset)

    # Verify both class and instance survive pickle and torch.save/torch.load
    assert pickle.loads(pickle.dumps(wrapped_cls)) is wrapped_cls

    ds = wrapped_cls.__new__(wrapped_cls)
    ds._marker = "ok"
    save_path = tmp_path / "wrapped_ds.pth"
    torch.save(ds, save_path)
    loaded = torch.load(save_path, weights_only=False)
    assert isinstance(loaded, PositionsDataset)
    assert loaded._marker == "ok"
