"""End-to-end integration tests covering prepare, load_datamodule, train, and test pipelines."""

import os

import pytest
import torch

import collective_encoder.ce_run_base as crb
from collective_encoder.datamodules.colvars import ColvarsDataModule
from collective_encoder.models.pca_model import PCAModel
from collective_encoder.trainer import run_training_experiment


@pytest.mark.integration
def test_end_to_end_training_experiment(trajectory_files, tmp_path):
    pdb_path, xtc_path = trajectory_files
    outpath = str(tmp_path / "runs")

    train_cfg = {
        "outpath": outpath,
        "outfolder": "e2e_sae",
        "nexp": 1,
        "overwrite": True,
        "output_to_file": False,
        "seed": 42,
        "nepochs": 1,
        "nogpu": True,
        "datamodule_type": "COORDINATES",
        "datamodule_args": {
            "datareader_type": "COMPRESSED_TRAJECTORY",
            "datareader_args": {
                "topology_file": pdb_path,
                "trajectory_file": xtc_path,
                "topology_format": "PDB",
                "parallel": False,
            },
            "dataset_type": "DISTANCES",
            "train_size": 8,
            "batch_size": 4,
            "validation_size": 4,
            "val_batch_size": 4,
            "test_size": 4,
            "test_batch_size": 4,
            "num_workers": 0,
        },
        "network_type": "sAE",
        "network_args": {
            "network": [8, 2],
            "lrate": 1e-3,
        },
        "test_plotters": [],
    }

    config, metargs = crb.prepare_from_config(
        train_cfg,
        settings={"module": "trainer"},
    )
    results = run_training_experiment(config=config, metargs=metargs)
    assert "val_loss" in results
    assert os.path.isdir(results["run_dir"])
    assert os.path.isfile(os.path.join(results["run_dir"], "metrics.yaml"))


@pytest.mark.integration
def test_colvars_datamodule_and_model_end_to_end(plumed_colvar_file, metargs):
    dmod = ColvarsDataModule(
        args={
            "datareader_type": "PLUMED_OUTPUT",
            "datareader_args": {
                "plumed_file": plumed_colvar_file,
                "columns": ["phi", "psi", "ene"],
            },
            "dataset_type": "COLVAR",
            "labeler_type": "COLUMN_SELECTOR",
            "labeler_args": {"columns": ["ene"]},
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
    assert dmod.get_datapoint_shape() == (2,)
    assert len(dmod.get_label_names()) == 1

    # Verify external analysis works cleanly after datamodule preparation
    dmod.ext_analyse_data(
        [
            {
                "analyser_type": "SIMPLE",
                "analyser_args": {
                    "data_selection": {"phi": 0, "psi": 1},
                    "plots_2dscatter_cb": [
                        {"x": "phi", "y": "psi", "name": "colvar_scatter"}
                    ],
                },
            }
        ],
        metargs=metargs,
    )

    # Save & reload via crb.load_datamodule (which also calls release_reader_memory)
    dm_dir = os.path.join(metargs["run_dir"], "saved_dm")
    os.makedirs(dm_dir, exist_ok=True)
    torch.save(dmod, os.path.join(dm_dir, "datamodule.pth"))
    reloaded = crb.load_datamodule(
        {"load_datamodule": dm_dir, "datamodule_args": {"num_workers": 0}},
        metargs=metargs,
    )
    assert reloaded.get_datapoint_shape() == (2,)

    # Fit an analytical model (PCA) end-to-end on the reloaded COLVAR datamodule
    pca_args = PCAModel.extract_args_from_datamodule(reloaded, {"latent_dim": 1})
    pca = PCAModel(args=pca_args, **metargs).fit(datamodule=reloaded)
    batch_x, batch_y = next(iter(reloaded.train_dataloader()))
    assert batch_x.shape == (4, 2)
    assert batch_y.shape[0] == 4
    _, z, _ = pca(batch_x)
    assert z.shape == (4, 1)
