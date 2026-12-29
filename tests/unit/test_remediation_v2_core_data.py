"""Regression tests for Workstream A1 (v2 remediation — core, data, sweeps, loggers)."""

import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import ase
import MDAnalysis as mda
import numpy as np
import pandas as pd
import pytest
import pytorch_lightning as pl
import torch
import yaml
from torch.utils.data import Dataset

import collective_encoder.ce_run_base as crb
from collective_encoder.callbacks.ema import EMACallback
from collective_encoder.common.plotter import BasePlotter
from collective_encoder.datalabelers.coordination import CoordinationCountLabeler
from collective_encoder.datalabelers.debye import DebyeStructureFactorLabeler
from collective_encoder.datalabelers.steinhardt import SteinhardtOrderParameterLabeler
from collective_encoder.datalabelers.structure_factor import (
    StaticStructureFactorLabeler,
)
from collective_encoder.datamodules.base import BaseDataModule
from collective_encoder.datamodules.coordinates import CoordinatesDataModule
from collective_encoder.datamodules.coordinates_hetro import (
    HeterogeneousCoordinatesDataModule,
)
from collective_encoder.datareaders.external_dataset import ExternalDatasetReaderBase
from collective_encoder.datareaders.plumed_output import PlumedOutputReader
from collective_encoder.datareaders.processors.filter import FilterProcessor
from collective_encoder.datasets.bondgraph import BondGraphDataset
from collective_encoder.datasets.bondgraph_latent import BondGraphLatentDataset
from collective_encoder.datasets.colvar import ColvarDataset
from collective_encoder.datasets.distances import DistancesDataset
from collective_encoder.datasets.positions import PositionsDataset
from collective_encoder.datasets.soap import SOAPDataset
from collective_encoder.datasets.soap_ps import SoapPowerSpectrumDataset
from collective_encoder.datasets.time_lagged import TimeLaggedDataset
from collective_encoder.datasets.utils.bondgraph import compute_bondgraph_fast, dihedral
from collective_encoder.loggers.csv_plot_logger import plot_metrics_csv
from collective_encoder.models.neural_nets.ae_net import sAE
from collective_encoder.utils import compute_mfpt_matrix


class _PicklableStubDM(BaseDataModule):
    """Module-level picklable BaseDataModule stub for load_datamodule tests."""

    _IDENTIFIER = "STUB_BS"

    def _calculate_indices(self):
        pass

    def _create_datasets(self):
        pass

    def check_module_compatibility(self):
        pass


class _FakeSystem:
    """Minimal stand-in for metatomic.torch.System for unit tests."""

    def __init__(self, types, positions, cell, pbc):
        self.types = types
        self.positions = positions
        self.cell = cell
        self.pbc = pbc


def _install_fake_metatomic(monkeypatch, capture_dict=None):
    """Install lightweight mock metatomic.torch & MetatomicCV modules into sys.modules."""
    capture = capture_dict if capture_dict is not None else {}

    class _FakeCapabilities:
        def __init__(self, **kwargs):
            capture["capabilities"] = kwargs

    class _FakeMetadata:
        def __init__(self, **kwargs):
            capture["metadata"] = kwargs

    class _FakeEvalOptions:
        def __init__(self, **kwargs):
            capture["eval_options"] = kwargs

    class _FakeAtomisticModel:
        def __init__(self, module, metadata, capabilities):
            self.module = module
            self.metadata = metadata
            self.capabilities = capabilities
            capture["exported_state"] = {
                k: v.detach().cpu().clone()
                for k, v in module.state_dict().items()
            }

        def __call__(self, systems, options, check_consistency):
            capture["sanity_systems"] = systems
            return {}

        def save(self, path, collect_extensions=None):
            capture["saved_path"] = path
            Path(path).write_bytes(b"fake-mta")

    class _FakeMetatomicCV(torch.nn.Module):
        def __init__(self, dataprocessor, metamodel):
            super().__init__()
            self.dataprocessor = dataprocessor
            self.metamodel = metamodel

        def forward(self, *args, **kwargs):
            return {}

    mta_root = types.ModuleType("metatomic")
    mta_torch = types.ModuleType("metatomic.torch")
    mta_torch.System = _FakeSystem
    mta_torch.AtomisticModel = _FakeAtomisticModel
    mta_torch.ModelCapabilities = _FakeCapabilities
    mta_torch.ModelEvaluationOptions = _FakeEvalOptions
    mta_torch.ModelMetadata = _FakeMetadata
    mta_root.torch = mta_torch

    wrapper_mod = types.ModuleType("collective_encoder.mtomic.wrapper")
    wrapper_mod.MetatomicCV = _FakeMetatomicCV

    monkeypatch.setitem(sys.modules, "metatomic", mta_root)
    monkeypatch.setitem(sys.modules, "metatomic.torch", mta_torch)
    monkeypatch.setitem(sys.modules, "collective_encoder.mtomic.wrapper", wrapper_mod)
    return capture


def _write_pdb_xtc(tmp_path: Path, universe: mda.Universe, stem: str):
    d = tmp_path / stem
    d.mkdir(parents=True, exist_ok=True)
    pdb = str(d / f"{stem}.pdb")
    xtc = str(d / f"{stem}.xtc")
    universe.trajectory[0]
    universe.atoms.write(pdb)
    with mda.Writer(xtc, universe.atoms.n_atoms) as writer:
        for _ in universe.trajectory:
            writer.write(universe.atoms)
    return pdb, xtc


# =====================================================================
# P0-4: save_metatomic fake systems (Coordinates & Heterogeneous)
# =====================================================================


@pytest.mark.unit
def test_p0_4_coordinates_get_fake_systems_after_release_memory(
    tmp_path, synthetic_universe, metargs, monkeypatch
):
    """CoordinatesDataModule.get_fake_systems works after release_reader_memory()."""
    _install_fake_metatomic(monkeypatch)
    pdb, xtc = _write_pdb_xtc(tmp_path, synthetic_universe, "coords_p04")

    dm = CoordinatesDataModule(
        args={
            "datareader_type": "COMPRESSED_TRAJECTORY",
            "datareader_args": {
                "topology_file": pdb,
                "trajectory_file": xtc,
                "topology_format": "PDB",
                "parallel": False,
            },
            "dataset_type": "DISTANCES",
            "train_size": 6,
            "batch_size": 2,
            "validation_size": 2,
            "val_batch_size": 2,
            "test_size": 2,
            "test_batch_size": 2,
            "num_workers": 0,
        },
        **metargs,
    )
    # release_reader_memory() has already closed datareader.u
    assert dm.datareader.u is None

    systems = dm.get_fake_systems(dtype=torch.float32)
    assert len(systems) == 2
    assert systems[0].types.dtype == torch.int32
    assert systems[0].positions.dtype == torch.float32
    assert systems[0].cell.dtype == torch.float32
    assert systems[0].pbc.dtype == torch.bool

    # Legacy saved checkpoint without _sample_fake_frames still succeeds cleanly
    delattr(dm, "_sample_fake_frames")
    legacy_systems = dm.get_fake_systems(dtype=torch.float64)
    assert len(legacy_systems) >= 1
    assert legacy_systems[0].types.dtype == torch.int32
    assert legacy_systems[0].positions.dtype == torch.float64


@pytest.mark.unit
def test_p0_4_heterogeneous_get_fake_systems(
    tmp_path, synthetic_universe, synthetic_peptide_universe, metargs, monkeypatch
):
    """HeterogeneousCoordinatesDataModule.get_fake_systems returns int32 per-species systems."""
    _install_fake_metatomic(monkeypatch)
    pdb0, xtc0 = _write_pdb_xtc(tmp_path, synthetic_universe, "het_sp0")
    pdb1, xtc1 = _write_pdb_xtc(tmp_path, synthetic_peptide_universe, "het_sp1")

    dm = HeterogeneousCoordinatesDataModule(
        args={
            "datareaders": [
                {
                    "name": "mol6",
                    "species_id": 0,
                    "datareader_type": "COMPRESSED_TRAJECTORY",
                    "datareader_args": {
                        "topology_file": pdb0,
                        "trajectory_file": xtc0,
                        "topology_format": "PDB",
                        "parallel": False,
                    },
                },
                {
                    "name": "mol9",
                    "species_id": 1,
                    "datareader_type": "COMPRESSED_TRAJECTORY",
                    "datareader_args": {
                        "topology_file": pdb1,
                        "trajectory_file": xtc1,
                        "topology_format": "PDB",
                        "parallel": False,
                    },
                },
            ],
            "dataset_type": "BONDGRAPH",
            "dataset_args": {"precompute_graphs": False},
            "train_size": 8,
            "batch_size": 4,
            "validation_size": 2,
            "val_batch_size": 2,
            "test_size": 2,
            "test_batch_size": 2,
            "num_workers": 0,
        },
        **metargs,
    )
    assert all(dr.u is None for dr in dm.datareaders)

    systems = dm.get_fake_systems(dtype=torch.float32)
    assert len(systems) == 2
    assert systems[0].types.dtype == torch.int32
    assert systems[1].types.dtype == torch.int32
    assert systems[0].positions.shape == (6, 3)
    assert systems[1].positions.shape == (9, 3)
    assert systems[0].positions.dtype == torch.float32
    assert systems[0].pbc.dtype == torch.bool


# =====================================================================
# P0-5: load_model() preserves saved checkpoint hyperparameters
# =====================================================================


@pytest.mark.unit
def test_p0_5_load_model_does_not_clobber_checkpoint_hyperparameters(tmp_path, metargs):
    """crb.load_model preserves saved optimizer/lrate/weight_decay/lr_warmup unless user overrides them."""
    run_dir = tmp_path / "saved_run"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)

    # Create a tiny sAE with non-default optimizer / lrate / weight_decay / lr_warmup
    model_args = {
        "network": [8, 2],
        "datapoint_shape": (4,),
        "dataset_type": "DISTANCES",
        "optimizer": "AdamW",
        "lrate": 2.5e-4,
        "weight_decay": 1.2e-3,
        "lr_warmup": True,
        "lr_warmup_args": {"epochs": 3},
    }
    model = sAE(args=model_args, **metargs)
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    # Minimal dummy fit to bind trainer then save checkpoint
    x = torch.randn(8, 4, dtype=torch.float64)
    y = torch.zeros(8, 1, dtype=torch.float64)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4)
    trainer.fit(model, train_dataloaders=dl, val_dataloaders=dl)
    trainer.save_checkpoint(str(ckpt_dir / "best.ckpt"))
    with open(run_dir / "run_config.yaml", "w") as f:
        yaml.safe_dump({"model_type": "sAE"}, f)

    dm_stub = SimpleNamespace(
        get_datapoint_shape=lambda: (4,),
        dataset_type="DISTANCES",
        get_label_names=lambda: ["l0"],
    )

    # 1. Resume config without explicit optimizer/lrate/weight_decay/lr_warmup
    resume_cfg_path = tmp_path / "resume.yaml"
    with open(resume_cfg_path, "w") as f:
        yaml.safe_dump(
            {
                "outpath": str(tmp_path / "out"),
                "outfolder": "resume_test",
                "nexp": 0,
                "overwrite": True,
                "output_to_file": False,
                "load_model": str(run_dir),
            },
            f,
        )
    cfg, m_args = crb._prepare({"module": "trainer"}, config_path=str(resume_cfg_path))
    loaded = crb.load_model(cfg, m_args, dm_stub)
    assert loaded.optimizer == "AdamW"
    assert loaded.lrate == pytest.approx(2.5e-4)
    assert loaded.weight_decay == pytest.approx(1.2e-3)
    assert loaded.lr_warmup is True
    # _explicit_config_keys must not leak into run_config.yaml
    saved_rc = yaml.safe_load((Path(m_args["run_dir"]) / "run_config.yaml").read_text())
    assert "_explicit_config_keys" not in saved_rc

    # 2. Explicit lrate override IS applied while optimizer remains AdamW
    override_cfg_path = tmp_path / "resume_override.yaml"
    with open(override_cfg_path, "w") as f:
        yaml.safe_dump(
            {
                "outpath": str(tmp_path / "out"),
                "outfolder": "resume_override",
                "nexp": 0,
                "overwrite": True,
                "output_to_file": False,
                "load_model": str(run_dir),
                "lrate": 5.0e-5,
            },
            f,
        )
    cfg2, m_args2 = crb._prepare(
        {"module": "trainer"}, config_path=str(override_cfg_path)
    )
    loaded2 = crb.load_model(cfg2, m_args2, dm_stub)
    assert loaded2.optimizer == "AdamW"
    assert loaded2.lrate == pytest.approx(5.0e-5)
    assert loaded2.weight_decay == pytest.approx(1.2e-3)


# =====================================================================
# P0-6 & P1-20: Sweep --debug directory isolation & stdout/stderr restore
# =====================================================================


@pytest.mark.unit
def test_p0_6_and_p1_20_sweep_debug_isolation_and_stdout_restore(tmp_path, monkeypatch):
    """OptunaObjective with debug=True isolates trial dirs, writes run_config.yaml, and restores stdout/stderr."""
    optuna = pytest.importorskip("optuna")
    from collective_encoder.sweep import objective as obj_mod
    from collective_encoder.sweep.search_space import SearchSpace

    seen_run_dirs = []

    def _fake_train(config, metargs, trial=None, pruning_monitor="val_loss"):
        seen_run_dirs.append(metargs["run_dir"])
        print("trial stdout message")
        return {
            "val_loss": 0.1 * (trial.number + 1) if trial else 0.1,
            "best_checkpoint_path": "",
            "run_dir": metargs["run_dir"],
            "test_results": {},
        }

    monkeypatch.setattr(obj_mod, "run_training_experiment", _fake_train)

    orig_out = sys.stdout
    orig_err = sys.stderr

    obj = obj_mod.OptunaObjective(
        base_config={"model_type": "sAE", "nepochs": 50},
        search_space=SearchSpace({"lr": [1e-3, 1e-4]}),
        study_run_dir=str(tmp_path / "study"),
        debug=True,
        trial_output_to_file=True,
    )
    study = optuna.create_study(direction="minimize")
    study.optimize(obj, n_trials=2)

    # Stdout and stderr must be restored cleanly
    assert sys.stdout is orig_out
    assert sys.stderr is orig_err

    # Trials must be isolated in trial_0000 and trial_0001 (NOT debug_trainer_0)
    assert len(seen_run_dirs) == 2
    assert os.path.basename(seen_run_dirs[0]) == "trial_0000"
    assert os.path.basename(seen_run_dirs[1]) == "trial_0001"
    for rdir in seen_run_dirs:
        rc = Path(rdir) / "run_config.yaml"
        assert rc.is_file()
        cfg = yaml.safe_load(rc.read_text())
        assert cfg["nepochs"] == 2  # debug override still applied
        assert cfg["outfolder"] == "trial"  # trial dir preserved

    # Exception inside trial still restores stdout/stderr
    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(obj_mod, "run_training_experiment", _boom)
    with pytest.raises(RuntimeError, match="boom"):
        study.optimize(obj, n_trials=1)
    assert sys.stdout is orig_out
    assert sys.stderr is orig_err


# =====================================================================
# P0-7: norm_type='minmax' constant feature guard
# =====================================================================


@pytest.mark.unit
def test_p0_7_minmax_constant_feature_no_nan(tmp_path):
    """MinMaxScaler scale replaces 0.0 data_range_ with 1.0 so constant columns normalize to 0.0."""

    class _ArrDS(Dataset):
        def __init__(self, arr):
            self.arr = arr

        def __len__(self):
            return len(self.arr)

        def __getitem__(self, idx):
            return torch.tensor(self.arr[idx]), torch.tensor([0.0])

        def get_norm_data(self):
            return self.arr

    class _MinDM(BaseDataModule):
        _IDENTIFIER = "MINMAX_DM"

        def _calculate_indices(self):
            pass

        def _create_datasets(self):
            pass

        def check_module_compatibility(self):
            pass

    x = np.array([[5.0, 0.0], [5.0, 2.0], [5.0, 4.0]], dtype=np.float64)
    dm = _MinDM(
        args={"train_size": 3, "batch_size": 3, "norm_type": "minmax", "num_workers": 0},
        run_dir=str(tmp_path),
        verbose=False,
    )
    dm.train_data = _ArrDS(x)
    scale = dm.get_scaler_scale()
    mean = dm.get_scaler_mean()
    np.testing.assert_allclose(scale, np.array([1.0, 4.0]))
    normed = (x - mean) / scale
    assert np.all(np.isfinite(normed))
    np.testing.assert_allclose(normed[:, 0], np.zeros(3))
    np.testing.assert_allclose(normed[:, 1], np.array([0.0, 0.5, 1.0]))


# =====================================================================
# P0-8: EMACallback + save_metatomic exports EMA weights
# =====================================================================


@pytest.mark.unit
def test_p0_8_ema_use_weights_and_save_metatomic(tmp_path, monkeypatch):
    """EMACallback.use_ema_weights swaps EMA weights for metatomic export and restores online weights."""
    from collective_encoder import trainer as trainer_mod

    capture = _install_fake_metatomic(monkeypatch)

    class _ToyModel(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2, bias=False)
            with torch.no_grad():
                self.linear.weight.fill_(1.0)
            self.normIn = False
            self.normSet = True

        def forward(self, x):
            return self.linear(x)

        def training_step(self, batch, batch_idx):
            x, _ = batch
            loss = ((self.linear(x) - 10.0) ** 2).mean()
            self.log("train_loss", loss)
            return loss

        def validation_step(self, batch, batch_idx):
            x, _ = batch
            loss = ((self.linear(x) - 10.0) ** 2).mean()
            self.log("val_loss", loss)
            return loss

        def test_step(self, batch, batch_idx):
            x, _ = batch
            loss = ((self.linear(x) - 10.0) ** 2).mean()
            self.log("test_loss", loss)
            return loss

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.5)

        def get_metatomic_model(self):
            # Capture snapshot of current weights at export time
            copy_lin = torch.nn.Linear(2, 2, bias=False, dtype=self.linear.weight.dtype)
            copy_lin.load_state_dict(
                {k: v.detach().clone() for k, v in self.linear.state_dict().items()}
            )
            copy_lin.get_metatomic_outputs = lambda: {"features": None}
            return copy_lin

    class _ToyDS(Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, idx):
            return torch.ones(2, dtype=torch.get_default_dtype()), torch.zeros(1)

        def get_metatomic_dataprocessor(self):
            mod = torch.nn.Identity()
            mod.get_atomic_types = lambda: [6]
            mod.get_interaction_range = lambda: 5.0
            mod.get_length_unit = lambda: "angstrom"
            return mod

    class _ToyDM(pl.LightningDataModule):
        def __init__(self):
            super().__init__()
            self.ds = _ToyDS()

        def train_dataloader(self):
            return torch.utils.data.DataLoader(self.ds, batch_size=4)

        def val_dataloader(self):
            return torch.utils.data.DataLoader(self.ds, batch_size=4)

        def test_dataloader(self):
            return torch.utils.data.DataLoader(self.ds, batch_size=4)

        def get_any_dataset(self):
            return self.ds

        def get_fake_systems(self, dtype=None):
            return [
                _FakeSystem(
                    types=torch.tensor([6], dtype=torch.int32),
                    positions=torch.zeros((1, 3), dtype=dtype or torch.float64),
                    cell=torch.zeros((3, 3), dtype=dtype or torch.float64),
                    pbc=torch.tensor([False, False, False]),
                )
            ]

    toy_model = _ToyModel()
    toy_dm = _ToyDM()
    monkeypatch.setattr(crb, "load_datamodule", lambda cfg, m: toy_dm)
    monkeypatch.setattr(crb, "load_model", lambda cfg, m, dm: toy_model)

    run_dir = str(tmp_path / "ema_run")
    os.makedirs(run_dir, exist_ok=True)
    trainer_mod.run_training_experiment(
        config={
            "nepochs": 2,
            "nogpu": True,
            "ema": True,
            "ema_args": {"decay": 0.9, "warmup_steps": 0},
            "save_metatomic": True,
            "precision": "fp64",
            "early_stopping": False,
        },
        metargs={"run_dir": run_dir, "verbose": False, "root_logger_name": "test"},
    )

    # Verify EMACallback.use_ema_weights directly
    cb = EMACallback(decay=0.5)
    cb._shadow_params = {"linear.weight": torch.full((2, 2), 99.0, dtype=torch.float64)}
    orig_w = toy_model.linear.weight.detach().clone()
    with cb.use_ema_weights(toy_model):
        torch.testing.assert_close(
            toy_model.linear.weight.detach().cpu(),
            torch.full((2, 2), 99.0, dtype=torch.float64),
        )
    torch.testing.assert_close(toy_model.linear.weight.detach().cpu(), orig_w)

    # Verify best.ckpt EMA shadow weights match what was exported to metatomic
    ckpt = torch.load(
        os.path.join(run_dir, "checkpoints", "best.ckpt"), weights_only=False
    )
    ema_shadow_w = ckpt["ema_state"]["shadow_params"]["linear.weight"]
    online_w = ckpt["ema_state"]["online_params"]["linear.weight"]
    exported_w = capture["exported_state"]["metamodel.weight"]

    assert not torch.allclose(ema_shadow_w, online_w)
    torch.testing.assert_close(exported_w, ema_shadow_w)
    # Online weights restored onto toy_model after context exit
    torch.testing.assert_close(toy_model.linear.weight.detach().cpu(), online_w)


# =====================================================================
# P1-11: CSVPlotLogger 1-panel crash
# =====================================================================


@pytest.mark.unit
def test_p1_11_plot_metrics_csv_single_panel(tmp_path):
    """plot_metrics_csv succeeds when only a single panel is plotted."""
    csv_file = tmp_path / "single.csv"
    pd.DataFrame(
        {"epoch": [0, 1, 2], "step": [1, 2, 3], "train_loss": [1.0, 0.7, 0.4]}
    ).to_csv(csv_file, index=False)

    saved = plot_metrics_csv(str(csv_file), output_dir=str(tmp_path / "plots"))
    assert any(os.path.basename(p) == "summary.png" for p in saved)


# =====================================================================
# P1-12, P1-13, P1-14: FilterProcessor split scoping, empty splits, small train
# =====================================================================


@pytest.mark.unit
def test_p1_12_13_filter_processor_plumed_splits_and_dict_labels(tmp_path):
    """PlumedOutputReader forwards split index to FilterProcessor; empty splits & dict labels work."""
    colvar = tmp_path / "COLVAR"
    lines = ["#! FIELDS time cv1 cv2 lbl\n"]
    for i in range(20):
        lines.append(f"{i:.1f} {i * 0.1:.3f} {i * 0.2:.3f} {float(i):.3f}\n")
    colvar.write_text("".join(lines))

    reader = PlumedOutputReader(
        args={
            "plumed_file": str(colvar),
            "processors": [
                {
                    "type": "FILTER",
                    "args": {
                        "label_index": "lbl",
                        "min_val": 4.5,
                        "max_val": 10.5,
                        "apply_to_splits": ["train"],
                    },
                }
            ],
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    trajs, labels = reader.read(
        indices=[list(range(12)), list(range(12, 18)), [], []],
        labeler_type="COLUMN_SELECTOR",
        labeler_args={"columns": ["lbl"], "name": "lbl"},
    )
    # Train split filtered to values strictly inside (4.5, 10.5) -> {5, 6, 7, 8, 9, 10} = 6 frames
    assert len(trajs[0]) == 6
    # Val split untouched because apply_to_splits=["train"]
    assert len(trajs[1]) == 6
    # Empty test/predict splits do not crash
    assert len(trajs[2]) == 0
    assert len(trajs[3]) == 0
    # Surviving frame positions recorded accurately
    assert reader.last_split_frame_positions[0].tolist() == [5, 6, 7, 8, 9, 10]

    # Integer label_index on dict labels works cleanly
    fp_int = FilterProcessor(
        args={"label_index": 0, "min_val": 0.5, "max_val": 2.5},
        run_dir=str(tmp_path),
        verbose=False,
    )
    t_out, l_out = fp_int.postprocess_seq(
        np.arange(4).reshape(4, 1),
        {"a": torch.tensor([[0.0], [1.0], [2.0], [3.0]])},
    )
    assert len(t_out) == 2
    assert l_out["a"].shape == (2, 1)


@pytest.mark.unit
def test_p1_14_coordinates_datamodule_filtered_small_and_empty_splits(
    tmp_path, synthetic_universe, metargs
):
    """CoordinatesDataModule handles FilterProcessor emptying val or shrinking train < batch_size."""
    pdb, xtc = _write_pdb_xtc(tmp_path, synthetic_universe, "filt_dm")
    # Filter with dummy label (always 0.0): range (-1, 1) keeps all, range (10, 20) keeps 0.
    # Use invert=False on (10, 20) applied to val only so val becomes empty!
    dm = CoordinatesDataModule(
        args={
            "datareader_type": "COMPRESSED_TRAJECTORY",
            "datareader_args": {
                "topology_file": pdb,
                "trajectory_file": xtc,
                "topology_format": "PDB",
                "parallel": False,
                "processors": [
                    {
                        "type": "FILTER",
                        "args": {
                            "label_index": 0,
                            "min_val": 10.0,
                            "max_val": 20.0,
                            "apply_to_splits": ["val"],
                        },
                    }
                ],
            },
            "dataset_type": "DISTANCES",
            "train_size": 8,
            "batch_size": 8,
            "validation_size": 4,
            "val_batch_size": 2,
            "test_size": 4,
            "test_batch_size": 2,
            "sequential": True,
            "num_workers": 0,
        },
        **metargs,
    )
    assert len(dm.train_data) == 8
    assert len(dm.val_data) == 0

    # Shrink train_data below batch_size -> train_dataloader must still yield 1 batch (not 0)
    dm.batch_size = 10
    batches = list(dm.train_dataloader())
    assert len(batches) == 1
    assert batches[0][0].shape[0] == 8


# =====================================================================
# P1-15: TimeLaggedDataset safety (PyG guard, filter gaps, species boundaries)
# =====================================================================


@pytest.mark.unit
def test_p1_15_time_lagged_guards_pyg_gaps_and_segments(tmp_path):
    """TimeLaggedDataset rejects PyG Data, never bridges filter gaps or species boundaries."""
    atoms = ase.Atoms(
        numbers=[6, 6, 6],
        positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]],
    )
    bg = BondGraphDataset(
        structures=[atoms, atoms, atoms, atoms],
        labels=[[0.0], [1.0], [2.0], [3.0]],
        args={"bond_indices": [(0, 1), (1, 2)], "precompute_graphs": False},
        run_dir=str(tmp_path),
        verbose=False,
    )
    with pytest.raises(TypeError, match="2-tuples"):
        TimeLaggedDataset(bg, lag=1)

    class _SeqDS(Dataset):
        def __init__(self, vals):
            self.vals = vals

        def __len__(self):
            return len(self.vals)

        def __getitem__(self, idx):
            return torch.tensor([float(self.vals[idx])]), torch.tensor([0.0])

    # Frame gap: frames 3 and 4 dropped -> surviving frame_indices = [0, 1, 2, 5, 6, 7]
    ds_gap = _SeqDS([0, 1, 2, 5, 6, 7])
    tl_gap = TimeLaggedDataset(ds_gap, lag=2, frame_indices=[0, 1, 2, 5, 6, 7])
    pairs_gap = [(int(tl_gap[i][0].item()), int(tl_gap[i][2].item())) for i in range(len(tl_gap))]
    # Only (0, 2) and (5, 7) have true lag=2; never bridges (1, 5) or (2, 6)
    assert pairs_gap == [(0, 2), (5, 7)]

    # Multi-species boundary: species 0 has frames [0, 1, 2], species 1 has frames [0, 1, 2]
    ds_het = _SeqDS([10, 11, 12, 20, 21, 22])
    tl_het = TimeLaggedDataset(
        ds_het,
        lag=1,
        frame_indices=[0, 1, 2, 0, 1, 2],
        segment_ids=[0, 0, 0, 1, 1, 1],
    )
    pairs_het = [(int(tl_het[i][0].item()), int(tl_het[i][2].item())) for i in range(len(tl_het))]
    # Never bridges (12 -> 20)
    assert pairs_het == [(10, 11), (11, 12), (20, 21), (21, 22)]


# =====================================================================
# P1-16: ExternalDatasetReaderBase multi-molecule + ChunkProcessor leakage
# =====================================================================


@pytest.mark.unit
def test_p1_16_external_reader_multimolecule_chunk_no_leakage(tmp_path):
    """Multi-molecule ExternalDatasetReaderBase subtracts L-1 per molecule and never wraps out-of-bounds."""

    class _DummyMultiMolReader(ExternalDatasetReaderBase):
        _IDENTIFIER = "DUMMY_EXT"
        _REQUIRED_ARGS = ["npz_files"]

        def _validate_molecule(self):
            self.molecule_names = [f"mol{i}" for i in range(len(self.npz_files))]

        def _get_download_url(self) -> str:
            return "http://example.invalid/dummy.npz"

        def _get_target_filepaths(self):
            return list(self.npz_files)

    files = []
    for m_idx in range(2):
        p = tmp_path / f"mol{m_idx}.npz"
        coords = np.zeros((10, 3, 3), dtype=np.float64)
        coords[:, :, 0] = np.arange(3)[None, :] + 100.0 * m_idx
        coords[:, :, 1] = np.arange(10)[:, None]
        np.savez(p, coords=coords, nuclear_charges=np.array([6, 6, 6], dtype=np.int64))
        files.append(str(p))

    reader = _DummyMultiMolReader(
        args={
            "npz_files": files,
            "data_dir": str(tmp_path),
            "parallel": False,
            "processors": [{"type": "CHUNK", "args": {"chunk_length": 4}}],
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    # Each molecule has 10 - 4 + 1 = 7 valid chunks -> total 14 (NOT 20 - 3 = 17)
    assert reader.get_total_datapoints() == 14

    trajs, _ = reader.read(indices=[[0, 6], [7, 13]], labeler_type="DUMMY")
    assert all(s.info["molecule_idx"] == 0 for s in trajs[0])
    assert all(s.info["molecule_idx"] == 1 for s in trajs[1])

    # Out-of-bounds index must raise IndexError instead of wrapping to molecule 0
    with pytest.raises(IndexError):
        reader.read(indices=[[14]], labeler_type="DUMMY")


# =====================================================================
# P1-17: BondGraphDataset dtype & run_dir=None
# =====================================================================


@pytest.mark.unit
def test_p1_17_bondgraph_dtype_and_none_run_dir(tmp_path):
    """BondGraphDataset respects self.dtype in non-precomputed/sequential paths and handles run_dir=None."""
    atoms = ase.Atoms(
        numbers=[6, 6, 6, 6],
        positions=[
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [2.5, 1.0, 0.0],
            [3.5, 1.0, 1.0],
        ],
    )
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        ds_on_the_fly = BondGraphDataset(
            structures=[atoms, atoms],
            labels=[[0.0], [1.0]],
            args={
                "bond_indices": [(0, 1), (1, 2), (2, 3)],
                "precompute_graphs": False,
            },
            run_dir=None,
            verbose=False,
        )
        g = ds_on_the_fly[0]
        assert g.x.dtype == torch.float32
        assert g.edge_attr.dtype == torch.float32

        ds_seq_pre = BondGraphDataset(
            structures=[atoms, atoms],
            labels=[[0.0], [1.0]],
            args={
                "bond_indices": [(0, 1), (1, 2), (2, 3)],
                "precompute_graphs": True,
                "parallel": False,
            },
            run_dir=None,
            verbose=False,
        )
        g2 = ds_seq_pre[0]
        assert g2.x.dtype == torch.float32
        assert g2.edge_attr.dtype == torch.float32
        assert os.path.isdir(ds_seq_pre.precompute_graphs_dir)
    finally:
        torch.set_default_dtype(prev)


# =====================================================================
# P1-18: HeterogeneousCoordinatesDataModule stride, get_total_datapoints, NaN padding
# =====================================================================


@pytest.mark.unit
def test_p1_18_heterogeneous_stride_and_nan_padding(
    tmp_path, synthetic_universe, synthetic_peptide_universe, metargs
):
    """HeterogeneousCoordinatesDataModule respects stride and NaN-pads shorter species labels."""
    pdb0, xtc0 = _write_pdb_xtc(tmp_path, synthetic_universe, "het18_sp0")
    pdb1, xtc1 = _write_pdb_xtc(tmp_path, synthetic_peptide_universe, "het18_sp1")

    dm = HeterogeneousCoordinatesDataModule(
        args={
            "datareaders": [
                {
                    "name": "mol6",
                    "species_id": 0,
                    "datareader_type": "COMPRESSED_TRAJECTORY",
                    "datareader_args": {
                        "topology_file": pdb0,
                        "trajectory_file": xtc0,
                        "topology_format": "PDB",
                        "parallel": False,
                    },
                },
                {
                    "name": "mol9",
                    "species_id": 1,
                    "datareader_type": "COMPRESSED_TRAJECTORY",
                    "datareader_args": {
                        "topology_file": pdb1,
                        "trajectory_file": xtc1,
                        "topology_format": "PDB",
                        "parallel": False,
                    },
                },
            ],
            "dataset_type": "BONDGRAPH",
            "dataset_args": {"precompute_graphs": False},
            "labeler_type": "TOPOLOGY",
            "train_size": 8,
            "batch_size": 4,
            "validation_size": 2,
            "val_batch_size": 2,
            "stride": 2,
            "sequential": True,
            "num_workers": 0,
        },
        **metargs,
    )
    # Every selected frame index must be a multiple of stride=2
    for dr_splits in dm.split_indices_per_dr:
        for arr in dr_splits.values():
            assert np.all(arr % 2 == 0)

    # Shorter species (mol6: 5 bonds) must be NaN-padded to 8 bonds (NOT 0.0-padded)
    mol6_items = [
        dm.train_data[i]
        for i in range(len(dm.train_data))
        if int(dm.train_data[i].species_id.item()) == 0
    ]
    assert len(mol6_items) > 0
    bond_dist_0 = mol6_items[0].y_bonds.squeeze(0)
    assert torch.all(torch.isfinite(bond_dist_0[:5]))
    assert torch.all(torch.isnan(bond_dist_0[5:]))


# =====================================================================
# P1-19 & P2: pyproject.toml, sweep defaults & duplicate-key check, CLI sweep args
# =====================================================================


@pytest.mark.unit
def test_p1_19_and_sweep_config_and_cli_forwarding(tmp_path, monkeypatch):
    """Verify optuna-integration in pyproject.toml, sweep overwrite=False, dup-key check, and CLI flags."""
    repo_root = Path(__file__).resolve().parents[2]
    pyproject_text = (repo_root / "pyproject.toml").read_text()
    assert "optuna-integration" in pyproject_text

    sweep_defaults = yaml.safe_load(
        (repo_root / "collective_encoder" / "configs" / "sweep" / "defaults.yaml").read_text()
    )
    assert sweep_defaults["overwrite"] is False

    # CLI sweep forwards --base-train-config, --timeout, --storage, --port
    from collective_encoder import cli
    from collective_encoder.sweep import runner

    captured_argv = []
    with monkeypatch.context() as mp:
        mp.setattr(runner, "main", lambda: captured_argv.extend(sys.argv))
        mp.setattr(
            sys,
            "argv",
            [
                "collective-encoder",
                "sweep",
                "--config",
                "sweep.yaml",
                "--base-train-config",
                "base.yaml",
                "--timeout",
                "120",
                "--storage",
                "sqlite:///x.db",
                "--port",
                "9090",
            ],
        )
        cli.main()
    assert "--base-train-config" in captured_argv and "base.yaml" in captured_argv
    assert "--timeout" in captured_argv and "120" in captured_argv
    assert "--storage" in captured_argv and "sqlite:///x.db" in captured_argv
    assert "--port" in captured_argv and "9090" in captured_argv

    # Duplicate key validation in sweep/runner.py
    dup_yaml = tmp_path / "dup_sweep.yaml"
    dup_yaml.write_text("n_trials: 1\nn_trials: 2\n")
    monkeypatch.setattr(sys, "argv", ["collective-encoder-sweep", "--config", str(dup_yaml)])
    with pytest.raises(ValueError, match="Duplicate keys"):
        runner.main()


# =====================================================================
# P1-21: BaseDataModule.get_dataset() returns raw single split
# =====================================================================


@pytest.mark.unit
def test_p1_21_base_datamodule_get_dataset_single_split(tmp_path):
    """BaseDataModule.get_dataset() returns raw train_data when val/test are empty lists."""

    class _MiniDS(Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, idx):
            return torch.zeros(2), torch.zeros(1)

    class _MiniDM(BaseDataModule):
        _IDENTIFIER = "MINI_GET_DS"

        def _calculate_indices(self):
            pass

        def _create_datasets(self):
            pass

        def check_module_compatibility(self):
            pass

    dm = _MiniDM(
        args={"train_size": 4, "batch_size": 2, "num_workers": 0},
        run_dir=str(tmp_path),
        verbose=False,
    )
    raw_train = _MiniDS()
    dm.train_data = raw_train
    dm.val_data = []
    dm.test_data = []
    assert dm.get_dataset() is raw_train


# =====================================================================
# P1-22: tester.py saves metrics with numpy conversion, no lightning_logs
# =====================================================================


@pytest.mark.unit
def test_p1_22_tester_saves_metrics_and_no_lightning_logs(tmp_path, monkeypatch):
    """tester.test() saves Lightning + plotter metrics (with numpy scalars), sets logger=False, guards set_norm."""
    from collective_encoder import tester as tester_mod

    class _TestModel(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, 2))
            self.normIn = True
            self.normSet = False  # intentionally omit set_norm to test hasattr guard

        def test_step(self, batch, batch_idx):
            x, _ = batch
            self.log("test_loss", (x @ self.w).mean())

        def get_test_plotter_metrics(self):
            return {"np_scalar": np.float64(0.42), "np_arr": np.array([1.0, 2.0])}

    class _TestDM(pl.LightningDataModule):
        def test_dataloader(self):
            ds = torch.utils.data.TensorDataset(
                torch.ones(4, 2, dtype=torch.float64), torch.zeros(4, 1)
            )
            return torch.utils.data.DataLoader(ds, batch_size=2)

    monkeypatch.setattr(crb, "load_datamodule", lambda cfg, m: _TestDM())
    monkeypatch.setattr(crb, "load_model", lambda cfg, m, dm: _TestModel())

    cfg_path = tmp_path / "test_cfg.yaml"
    with open(cfg_path, "w") as f:
        yaml.safe_dump(
            {
                "outpath": str(tmp_path / "runs"),
                "outfolder": "eval",
                "nexp": 0,
                "overwrite": True,
                "output_to_file": False,
                "nogpu": True,
            },
            f,
        )
    res = tester_mod.test(config_path=str(cfg_path))
    assert "test_loss" in res
    assert res["np_scalar"] == pytest.approx(0.42)
    run_dir = tmp_path / "runs" / "eval_0"
    assert (run_dir / "metrics.yaml").is_file()
    assert not (run_dir / "lightning_logs").exists()
    loaded_yaml = yaml.safe_load((run_dir / "metrics.yaml").read_text())
    assert loaded_yaml["np_scalar"] == pytest.approx(0.42)


# =====================================================================
# P2 fixes: labelers zero box, SOAP ImportError, bondgraph zero torsion,
#           load_datamodule batch_size<=0, bf16-true scalers, plotter, MFPT
# =====================================================================


@pytest.mark.unit
def test_p2_mda_labelers_zero_box_non_periodic(tmp_path):
    """MDAnalysis labelers treat all-zero box dimensions as non-periodic (box=None)."""
    u = mda.Universe.empty(4, trajectory=True)
    u.add_TopologyAttr("elements", ["C", "C", "O", "N"])
    u.add_TopologyAttr("names", ["C1", "C2", "O1", "N1"])
    u.atoms.positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, 0.0, 1.5],
        ],
        dtype=np.float32,
    )
    u.dimensions = np.array([0.0, 0.0, 0.0, 90.0, 90.0, 90.0], dtype=np.float32)

    for cls, extra in [
        (DebyeStructureFactorLabeler, {"q_num": 3}),
        (StaticStructureFactorLabeler, {"q_num": 3}),
        (SteinhardtOrderParameterLabeler, {"cutoff_distance": 3.0, "degrees": [4]}),
        (
            CoordinationCountLabeler,
            {"selection_centers": "all", "selection_neighbors": "all", "cutoff_distance": 3.0, "bins": [1]},
        ),
    ]:
        lbl = cls(universe=u, args=extra, run_dir=str(tmp_path), verbose=False)
        out = lbl.compute([0])
        val = next(iter(out.values()))
        assert np.all(np.isfinite(val))


@pytest.mark.unit
def test_p2_soap_missing_featomic_raises_importerror(tmp_path, monkeypatch):
    """SOAPDataset and SoapPowerSpectrumDataset raise ImportError (not NameError) when featomic is missing."""
    from collective_encoder.datasets import soap as soap_mod
    from collective_encoder.datasets import soap_ps as soap_ps_mod

    monkeypatch.setattr(soap_mod, "_FEATOMIC_AVAILABLE", False)
    monkeypatch.setattr(soap_ps_mod, "_FEATOMIC_AVAILABLE", False)

    atoms = ase.Atoms(numbers=[6, 6], positions=[[0, 0, 0], [1, 0, 0]])
    with pytest.raises(ImportError, match="featomic"):
        SOAPDataset(
            structures=[atoms],
            labels=[[0.0]],
            args={"selected_atoms": [0], "cutoff": 3.0},
            run_dir=str(tmp_path),
            verbose=False,
        )
    with pytest.raises(ImportError, match="featomic"):
        SoapPowerSpectrumDataset(
            structures=[atoms],
            labels=[[0.0]],
            args={"selected_atoms": [0], "cutoff": 3.0},
            run_dir=str(tmp_path),
            verbose=False,
        )


@pytest.mark.unit
def test_p2_bondgraph_zero_length_central_bond_and_latent_bf16(tmp_path):
    """compute_bondgraph_fast & dihedral guard zero-length central bond; BondGraphLatentDataset handles bf16 & None labels."""
    # Zero-length central bond between atoms 1 and 2
    atoms = ase.Atoms(
        numbers=[6, 6, 6, 6],
        positions=[
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],  # coincident with atom 1!
            [2.0, 1.0, 0.0],
        ],
    )
    assert np.isfinite(
        dihedral(atoms.positions[0], atoms.positions[1], atoms.positions[2], atoms.positions[3])
    )
    g = compute_bondgraph_fast(atoms, [(0, 1), (1, 2), (2, 3)])
    assert torch.all(torch.isfinite(g.edge_attr))

    # BondGraphLatentDataset with bfloat16 encoded vectors and labels=None
    ds = BondGraphLatentDataset.__new__(BondGraphLatentDataset)
    ds.encoded = [torch.tensor([1.0, 2.0], dtype=torch.bfloat16) for _ in range(3)]
    ds.labels = None
    ds.structures = [atoms]
    assert len(ds) == 3
    norm_arr = ds.get_norm_data()
    assert norm_arr.shape == (3, 2)
    latents_arr, lbls_arr = ds.get_data()
    assert latents_arr.shape == (3, 2)
    assert lbls_arr is None


@pytest.mark.unit
def test_p2_load_datamodule_rejects_nonpositive_batch_size(tmp_path, metargs):
    """load_datamodule raises ValueError when overriding batch_size <= 0."""
    dm = _PicklableStubDM(
        args={"train_size": 10, "batch_size": 4, "num_workers": 0},
        run_dir=str(tmp_path),
        verbose=False,
    )
    dmod_dir = tmp_path / "dm_ckpt"
    dmod_dir.mkdir()
    torch.save(dm, dmod_dir / "datamodule.pth")

    for bad_bs in (0, -2, True):
        with pytest.raises(ValueError, match="batch_size"):
            crb.load_datamodule(
                {
                    "load_datamodule": str(dmod_dir),
                    "datamodule_args": {"batch_size": bad_bs},
                },
                metargs,
            )


@pytest.mark.unit
def test_p2_bf16_true_datasets_and_scaler(tmp_path):
    """Datasets and BaseDataModule.fit_target_scaler handle torch.bfloat16 safely."""
    atoms = ase.Atoms(numbers=[6, 6], positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        pos_ds = PositionsDataset(
            structures=[atoms, atoms],
            labels=[[0.0], [1.0]],
            args={},
            run_dir=str(tmp_path),
            verbose=False,
        )
        assert pos_ds.get_norm_data().dtype == np.float32

        dist_ds = DistancesDataset(
            structures=[atoms, atoms],
            labels=[[0.0], [1.0]],
            args={},
            run_dir=str(tmp_path),
            verbose=False,
        )
        assert dist_ds.get_norm_data().dtype == np.float32

        cv_ds = ColvarDataset(
            structures=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            labels=np.array([[0.0], [1.0]], dtype=np.float32),
            args={},
            run_dir=str(tmp_path),
            verbose=False,
        )
        assert cv_ds.get_norm_data().dtype == np.float32

        class _BF16DM(BaseDataModule):
            _IDENTIFIER = "BF16_DM"

            def _calculate_indices(self):
                pass

            def _create_datasets(self):
                pass

            def check_module_compatibility(self):
                pass

        dm = _BF16DM(
            args={"train_size": 2, "batch_size": 2, "num_workers": 0},
            run_dir=str(tmp_path),
            verbose=False,
        )
        dm.train_data = cv_ds
        dm.fit_target_scaler()
        assert np.all(np.isfinite(dm.get_scaler_mean()))
    finally:
        torch.set_default_dtype(prev)


@pytest.mark.unit
def test_p2_base_plotter_edge_cases():
    """BasePlotter handles run_dir=None, string group_by, (N, 1) correlations, and multi-colorbar subplots."""

    class _DummyPlotter(BasePlotter):
        _IDENTIFIER = "DUMMY_PLOT"
        _PLOTTER_TYPE = "test"

    plotter = _DummyPlotter(
        args={
            "plots_2dscatter_cb": [
                {
                    "name": "str_group_multi_cb",
                    "x": "x",
                    "y": "y",
                    "color": "c1:c2",
                    "group_by": "grp",
                    "group_mode": "subplots",
                }
            ],
            "correlations": [
                {"name": "corr_colvec", "x": "x_col", "y": "y_col", "type": "pearson"}
            ],
        },
        run_dir=None,
        verbose=False,
    )
    assert os.path.isdir(plotter.outpath)
    plotter.vals = {
        "x": np.linspace(0.0, 1.0, 10),
        "y": np.linspace(1.0, 2.0, 10),
        "c1": np.arange(10, dtype=np.float64),
        "c2": np.arange(10, dtype=np.float64) * 2.0,
        "grp": np.array(["molA"] * 5 + ["molB"] * 5),
        "x_col": np.linspace(0.0, 1.0, 10).reshape(10, 1),
        "y_col": np.linspace(2.0, 4.0, 10).reshape(10, 1),
    }
    plotter.plot_vals()
    assert (Path(plotter.outpath) / "str_group_multi_cb.png").is_file()
    assert (Path(plotter.outpath) / "corr_colvec.png").is_file()


@pytest.mark.unit
def test_p2_compute_mfpt_matrix_lag_scaling_and_reducible_chains():
    """compute_mfpt_matrix scales by lag and assigns +inf on disconnected/reducible chains."""
    minima = np.array([[0.0], [10.0]], dtype=np.float64)

    # Alternating trajectory: 0, 1, 0, 1, ... -> lag=1 has P=[[0,1],[1,0]], MFPT=1.0
    alt = np.array([[0.0], [10.0]] * 20, dtype=np.float64)
    _, _, mfpt_1 = compute_mfpt_matrix(alt, minima, lag=1)
    np.testing.assert_allclose(mfpt_1, np.array([[0.0, 1.0], [1.0, 0.0]]))

    # Period-2 blocks: 0,0,1,1,0,0,1,1... -> lag=2 has P=[[0,1],[1,0]], MFPT = 1 step * lag 2 = 2.0 frames
    blk = np.array([[0.0], [0.0], [10.0], [10.0]] * 10, dtype=np.float64)
    _, _, mfpt_2 = compute_mfpt_matrix(blk, minima, lag=2)
    np.testing.assert_allclose(mfpt_2, np.array([[0.0, 2.0], [2.0, 0.0]]))

    # Reducible chain: state 0 never transitions to state 1 (only stays in 0, then 1 stays in 1)
    # Use 3 minima where state 2 is unvisited and 0->1 happens once while 1 is absorbing
    minima3 = np.array([[0.0], [10.0], [20.0]], dtype=np.float64)
    red = np.array([[0.0]] * 5 + [[10.0]] * 5, dtype=np.float64)
    _, _, mfpt_red = compute_mfpt_matrix(red, minima3, lag=1)
    assert mfpt_red[0, 0] == 0.0
    assert mfpt_red[1, 1] == 0.0
    assert mfpt_red[2, 2] == 0.0
    assert np.isfinite(mfpt_red[0, 1]) and mfpt_red[0, 1] > 0.0
    assert np.isinf(mfpt_red[1, 0])  # absorbing state 1 cannot reach 0
    assert np.isinf(mfpt_red[2, 0]) and np.isinf(mfpt_red[2, 1])  # unvisited state 2
    assert not np.any(mfpt_red < 0.0)
