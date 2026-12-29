"""Regression tests for Workstream CE-v3-A (v3 remediation — core, data, sweeps, loggers)."""

import inspect
import logging
import os
import sys
import tomllib
import types
import warnings
from pathlib import Path
from types import SimpleNamespace

import ase
import matplotlib
import MDAnalysis as mda
import numpy as np
import pytest
import pytorch_lightning as pl
import torch
import yaml
from torch.utils.data import Dataset

import collective_encoder.ce_run_base as crb
from collective_encoder.common.plotter import BasePlotter
from collective_encoder.dataanalysers.simple import SimpleDataAnalyser
from collective_encoder.datalabelers.debye import DebyeStructureFactorLabeler
from collective_encoder.datalabelers.dihedral import DihedralValueLabeler
from collective_encoder.datalabelers.distance import DistanceValueLabeler
from collective_encoder.datalabelers.structure_factor import (
    StaticStructureFactorLabeler,
)
from collective_encoder.datamodules.base import BaseDataModule
from collective_encoder.datamodules.colvars import ColvarsDataModule
from collective_encoder.datamodules.coordinates import CoordinatesDataModule
from collective_encoder.datamodules.coordinates_hetro import (
    HeterogeneousCoordinatesDataModule,
)
from collective_encoder.datareaders.external_dataset import ExternalDatasetReaderBase
from collective_encoder.datareaders.processors.coarse_grain import CoarseGrainProcessor
from collective_encoder.datasets.bondgraph import BondGraphDataset
from collective_encoder.datasets.bondgraph_latent import BondGraphLatentDataset
from collective_encoder.datasets.time_lagged import TimeLaggedDataset
from collective_encoder.loggers.csv_plot_logger import CSVPlotLogger
from collective_encoder.models.neural_nets.ae_net import sAE

matplotlib.use("Agg")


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


class _SimpleSeqDS(Dataset):
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def __getitem__(self, idx):
        return torch.tensor([float(self.values[idx])]), torch.tensor([0.0])

    def get_norm_data(self):
        return np.asarray(self.values, dtype=np.float64).reshape(-1, 1)

    def get_datapoint_shape(self):
        return (1,)


class _FakeSystem:
    def __init__(self, types, positions, cell, pbc):
        self.types = types
        self.positions = positions
        self.cell = cell
        self.pbc = pbc


class _PicklableRebaseDS:
    precompute_graphs = True
    precompute_graphs_dir = "/nonexistent/old_path/precomputed_graphs_train/"


class _PicklableRebaseDM:
    def __init__(self):
        self.train_data = _PicklableRebaseDS()
        self.val_data = None
        self.test_data = None
        self.predict_data = None

    def get_args(self):
        return {}


def _install_fake_metatomic(monkeypatch, capture=None):
    cap = capture if capture is not None else {}

    class _FakeCapabilities:
        def __init__(self, **kwargs):
            cap["capabilities"] = kwargs

    class _FakeMetadata:
        def __init__(self, **kwargs):
            cap["metadata"] = kwargs

    class _FakeEvalOptions:
        def __init__(self, **kwargs):
            cap["eval_options"] = kwargs

    class _FakeAtomisticModel:
        def __init__(self, module, metadata, capabilities):
            self.module = module
            cap["module"] = module

        def __call__(self, systems, options, check_consistency):
            cap["sanity_called"] = True
            return {}

        def save(self, path, collect_extensions=None):
            cap["saved_path"] = path
            Path(path).write_bytes(b"fake-mta")

    class _FakeMetatomicCV(torch.nn.Module):
        def __init__(self, dataprocessor, metamodel, num_outputs=None):
            super().__init__()
            self.dataprocessor = dataprocessor
            self.metamodel = metamodel
            self.num_outputs = num_outputs
            cap["num_outputs"] = num_outputs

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
    return cap


# =====================================================================
# P0-2, P1-12, P1-13, P1-15: Sweep defaults, sampler/pruner, grid float,
# direction-aware visualizers, root logger restoration, directions check
# =====================================================================


@pytest.mark.unit
def test_p0_2_sweep_defaults_and_sampler_pruner_selection(tmp_path):
    """configs/sweep/defaults.yaml sets mode/sampler=null and OptunaStudyRunner honors explicit sampler/pruner."""
    optuna = pytest.importorskip("optuna")
    from collective_encoder.sweep.runner import OptunaStudyRunner

    defaults_path = crb.get_default_config_path({"module": "sweep"})
    defaults = yaml.safe_load(Path(defaults_path).read_text())
    assert defaults["mode"] is None
    assert defaults["sampler"] is None

    base_cfg_file = tmp_path / "base_train.yaml"
    base_cfg_file.write_text(yaml.safe_dump({"model_type": "sAE"}))
    run_dir = str(tmp_path / "study")
    os.makedirs(run_dir, exist_ok=True)
    metargs = {"run_dir": run_dir}

    # 1. Continuous space with defaults -> auto-selects TPESampler (no GridSampler crash!)
    cfg_cont = dict(defaults)
    cfg_cont.update(
        {
            "base_train_config": str(base_cfg_file),
            "search_space": {"lr": {"type": "loguniform", "low": 1e-4, "high": 1e-2}},
            "pruner": "median",
        }
    )
    runner_cont = OptunaStudyRunner(cfg_cont, metargs)
    assert isinstance(runner_cont.sampler, optuna.samplers.TPESampler)
    assert isinstance(runner_cont.pruner, optuna.pruners.MedianPruner)

    # 2. Grid-compatible space with defaults (mode=None, sampler=None) -> auto-selects GridSampler
    cfg_grid_auto = dict(defaults)
    cfg_grid_auto.update(
        {
            "base_train_config": str(base_cfg_file),
            "search_space": {"latent_dim": [2, 3]},
        }
    )
    runner_grid_auto = OptunaStudyRunner(cfg_grid_auto, metargs)
    assert isinstance(runner_grid_auto.sampler, optuna.samplers.GridSampler)
    assert isinstance(runner_grid_auto.pruner, optuna.pruners.NopPruner)

    # 3. Grid-compatible space with explicit sampler='tpe' and pruner='median' -> honored!
    cfg_explicit = dict(defaults)
    cfg_explicit.update(
        {
            "base_train_config": str(base_cfg_file),
            "search_space": {"latent_dim": [2, 3]},
            "sampler": "tpe",
            "pruner": "median",
        }
    )
    runner_explicit = OptunaStudyRunner(cfg_explicit, metargs)
    assert isinstance(runner_explicit.sampler, optuna.samplers.TPESampler)
    assert isinstance(runner_explicit.pruner, optuna.pruners.MedianPruner)

    # 4. Explicit mode='grid' overrides sampler/pruner to GridSampler + NopPruner
    cfg_mode_grid = dict(defaults)
    cfg_mode_grid.update(
        {
            "base_train_config": str(base_cfg_file),
            "search_space": {"latent_dim": [2, 3]},
            "mode": "grid",
            "sampler": "tpe",
            "pruner": "median",
        }
    )
    runner_mode_grid = OptunaStudyRunner(cfg_mode_grid, metargs)
    assert isinstance(runner_mode_grid.sampler, optuna.samplers.GridSampler)
    assert isinstance(runner_mode_grid.pruner, optuna.pruners.NopPruner)

    # 5. Mismatched len(directions) != len(metrics) raises ValueError
    cfg_bad_dirs = dict(defaults)
    cfg_bad_dirs.update(
        {
            "base_train_config": str(base_cfg_file),
            "metrics": ["val_loss", "mig_score"],
            "directions": ["minimize"],
        }
    )
    with pytest.raises(ValueError, match="directions"):
        OptunaStudyRunner(cfg_bad_dirs, metargs)


@pytest.mark.unit
def test_p1_13_search_space_grid_casts_float_strings():
    """SearchSpace.get_grid_search_space casts YAML scientific-notation float strings to float."""
    optuna = pytest.importorskip("optuna")
    from collective_encoder.sweep.search_space import SearchSpace

    ss = SearchSpace({"lr": {"type": "float", "values": ["1e-3", "1e-4"]}})
    grid = ss.get_grid_search_space()
    assert grid["lr"] == [1e-3, 1e-4]
    assert all(isinstance(v, float) for v in grid["lr"])

    study = optuna.create_study(sampler=optuna.samplers.GridSampler(grid))
    seen = []

    def _objective(trial):
        sampled = ss.sample(trial)
        seen.append(sampled["lr"])
        return 0.1

    study.optimize(_objective, n_trials=2)
    assert sorted(seen) == [1e-4, 1e-3]


@pytest.mark.unit
def test_p1_12_sweep_visualizer_respects_maximize_direction(tmp_path, monkeypatch):
    """sweep/visualizer.py uses max aggregation and viridis colormap for maximize objectives."""
    optuna = pytest.importorskip("optuna")
    from collective_encoder.sweep import visualizer as vis

    study = optuna.create_study(direction="maximize")
    dists = {
        "latent_dim": optuna.distributions.CategoricalDistribution([2, 4]),
        "beta": optuna.distributions.CategoricalDistribution([0.5, 1.0]),
    }
    for ld, beta, score in [
        (2, 0.5, 0.2),
        (2, 0.5, 0.9),
        (2, 1.0, 0.4),
        (4, 0.5, 0.3),
        (4, 1.0, 0.8),
    ]:
        t = optuna.trial.create_trial(
            params={"latent_dim": ld, "beta": beta},
            distributions=dists,
            value=score,
            user_attrs={"mig_score": score},
        )
        study.add_trial(t)

    # Capture pivot values and plot calls via monkeypatching plt.plot / plt.imshow
    plotted_curves = []
    orig_plot = vis.plt.plot
    orig_imshow = vis.plt.imshow
    imshow_records = []

    def _rec_plot(*args, **kwargs):
        if "Best" in str(kwargs.get("label", "")):
            plotted_curves.append((kwargs.get("label"), list(args[1])))
        return orig_plot(*args, **kwargs)

    def _rec_imshow(data, *args, **kwargs):
        imshow_records.append((np.asarray(data).copy(), kwargs.get("cmap")))
        return orig_imshow(data, *args, **kwargs)

    monkeypatch.setattr(vis.plt, "plot", _rec_plot)
    monkeypatch.setattr(vis.plt, "imshow", _rec_imshow)

    df = vis.study_to_dataframe(study)
    vis.plot_latent_elbow_static(df, str(tmp_path), direction="maximize")
    vis.plot_1d_trends_static(df, ["latent_dim"], "attr_mig_score", str(tmp_path), direction="maximize")
    vis.plot_2d_heatmaps_static(df, ["latent_dim", "beta"], "attr_mig_score", str(tmp_path), direction="maximize")

    # Elbow best curve at ld=2 must be max (0.9), not min (0.2)
    assert any(vals == [0.9, 0.8] and "Maximum" in lbl for lbl, vals in plotted_curves)
    # 1D trend best curve must also be [0.9, 0.8]
    assert any(vals == [0.9, 0.8] and "Max" in lbl for lbl, vals in plotted_curves)
    # 2D heatmap must use max aggregation (cell (2, 0.5) == 0.9) and cmap='viridis'
    assert len(imshow_records) == 1
    hm_vals, hm_cmap = imshow_records[0]
    assert hm_cmap == "viridis"
    assert hm_vals[0, 0] == pytest.approx(0.9)

    # export_study_visualizations threads study.directions automatically
    out_dir = tmp_path / "export_max"
    files = vis.export_study_visualizations(study, str(out_dir), metrics=["mig_score"])
    assert any(p.endswith("latent_elbow.png") for p in files)


@pytest.mark.unit
def test_p1_15_optuna_objective_restores_root_logging_handlers(tmp_path, monkeypatch):
    """OptunaObjective._run_local restores root logger handlers and level after trials."""
    optuna = pytest.importorskip("optuna")
    from collective_encoder.sweep import objective as obj_mod
    from collective_encoder.sweep.search_space import SearchSpace

    def _fake_train(config, metargs, trial=None, pruning_monitor="val_loss"):
        return {
            "val_loss": 0.5,
            "best_checkpoint_path": "",
            "run_dir": metargs["run_dir"],
            "test_results": {},
        }

    monkeypatch.setattr(obj_mod, "run_training_experiment", _fake_train)

    root_logger = logging.getLogger()
    study_handler = logging.NullHandler()
    orig_handlers = list(root_logger.handlers)
    orig_level = root_logger.level
    root_logger.addHandler(study_handler)
    root_logger.setLevel(logging.DEBUG)
    expected_handlers = list(root_logger.handlers)

    try:
        obj = obj_mod.OptunaObjective(
            base_config={"model_type": "sAE", "nepochs": 1},
            search_space=SearchSpace({"lr": [1e-3]}),
            study_run_dir=str(tmp_path / "study_log"),
            trial_output_to_file=False,
        )
        study = optuna.create_study(direction="minimize")
        study.optimize(obj, n_trials=1)
        assert list(root_logger.handlers) == expected_handlers
        assert root_logger.level == logging.DEBUG
        assert study_handler in root_logger.handlers
    finally:
        root_logger.handlers = orig_handlers
        root_logger.setLevel(orig_level)


# =====================================================================
# P0-3 & P0-4: MetatomicDistanceDataset unit & MetatomicCV 0-atom probe
# =====================================================================


@pytest.mark.unit
def test_p0_3_metatomic_distance_length_unit_is_angstrom():
    """MetatomicDistanceDataset.get_length_unit() returns 'angstrom' matching DistancesDataset."""
    from collective_encoder.datasets import distances as dist_mod

    if not hasattr(dist_mod, "MetatomicDistanceDataset"):
        pytest.skip("metatomic/metatensor not installed")
    proc = dist_mod.MetatomicDistanceDataset([(0, 1)])
    assert proc.get_length_unit() == "angstrom"


@pytest.mark.unit
def test_p0_4_metatomic_cv_probe_uses_system_label_and_inferred_outputs():
    """MetatomicCV returns 'system' sample labels on 0-atom probes and respects num_outputs/latent_dim."""
    pytest.importorskip("metatomic.torch")
    from metatomic.torch import ModelOutput, System

    from collective_encoder.mtomic.wrapper import MetatomicCV

    class _DummyModel(torch.nn.Module):
        def __init__(self, latent_dim):
            super().__init__()
            self.latent_dim = latent_dim

        def forward(self, x):
            return torch.zeros((x.shape[0], self.latent_dim), dtype=x.dtype, device=x.device)

    cv_wrap = MetatomicCV(torch.nn.Identity(), _DummyModel(latent_dim=5))
    assert cv_wrap.num_outputs == 5

    empty_sys = System(
        types=torch.zeros((0,), dtype=torch.int32),
        positions=torch.zeros((0, 3), dtype=torch.float64),
        cell=torch.zeros((3, 3), dtype=torch.float64),
        pbc=torch.tensor([False, False, False], dtype=torch.bool),
    )
    out = cv_wrap([empty_sys], {"features": ModelOutput(per_atom=False)})
    block = out["features"].block()
    assert block.samples.names == ["system"]
    assert block.values.shape == (0, 5)

    # Explicit num_outputs kwarg overrides fallback
    cv_override = MetatomicCV(torch.nn.Identity(), torch.nn.Identity(), num_outputs=4)
    assert cv_override.num_outputs == 4


# =====================================================================
# P0-5: trainer.py handles validation_size=0 and test_size=0 cleanly
# =====================================================================


@pytest.mark.unit
def test_p0_5_trainer_handles_empty_val_and_test_splits(tmp_path, monkeypatch):
    """run_training_experiment completes, exports metatomic, and writes metrics.yaml with empty val/test."""
    from collective_encoder import trainer as trainer_mod

    cap = _install_fake_metatomic(monkeypatch)

    class _ZeroValTestDM(BaseDataModule):
        _IDENTIFIER = "ZERO_VT_DM"

        def _calculate_indices(self):
            pass

        def _create_datasets(self):
            pass

        def check_module_compatibility(self):
            pass

        def get_any_dataset(self):
            return self.train_data

        def get_fake_systems(self, dtype=None):
            return [
                _FakeSystem(
                    types=torch.tensor([6], dtype=torch.int32),
                    positions=torch.zeros((1, 3), dtype=dtype or torch.float64),
                    cell=torch.zeros((3, 3), dtype=dtype or torch.float64),
                    pbc=torch.tensor([False, False, False]),
                )
            ]

    class _TrainDS(Dataset):
        def __len__(self):
            return 8

        def __getitem__(self, idx):
            return torch.ones(2, dtype=torch.get_default_dtype()), torch.zeros(1)

        def get_metatomic_dataprocessor(self):
            m = torch.nn.Identity()
            m.get_atomic_types = lambda: [6]
            m.get_interaction_range = lambda: 5.0
            m.get_length_unit = lambda: "angstrom"
            return m

    class _TinyNN(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.latent_dim = 3
            self.lin = torch.nn.Linear(2, 2)
            self.normIn = False
            self.normSet = True

        def training_step(self, batch, batch_idx):
            x, _ = batch
            loss = (self.lin(x) ** 2).mean()
            self.log("train_loss", loss, on_epoch=True)
            return loss

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=1e-2)

        def get_metatomic_model(self):
            m = torch.nn.Linear(2, 3, dtype=self.lin.weight.dtype)
            m.get_metatomic_outputs = lambda: {"features": None}
            return m

    dm = _ZeroValTestDM(
        args={
            "train_size": 8,
            "batch_size": 4,
            "validation_size": 0,
            "test_size": 0,
            "num_workers": 0,
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    dm.train_data = _TrainDS()
    dm.val_data = []
    dm.test_data = []

    monkeypatch.setattr(crb, "load_datamodule", lambda cfg, m: dm)
    monkeypatch.setattr(crb, "load_model", lambda cfg, m, d: _TinyNN())

    run_dir = str(tmp_path / "zero_vt_nn")
    os.makedirs(run_dir, exist_ok=True)
    res = trainer_mod.run_training_experiment(
        config={
            "nepochs": 2,
            "nogpu": True,
            "early_stopping": True,
            "save_metatomic": True,
            "precision": "fp64",
        },
        metargs={"run_dir": run_dir, "verbose": False, "root_logger_name": "test"},
    )
    assert res["test_results"] == {}
    assert cap.get("saved_path") == os.path.join(run_dir, "metatomic_model.pt")
    assert cap.get("num_outputs") == 3
    assert os.path.isfile(os.path.join(run_dir, "metrics.yaml"))

    # Analytical model with empty test_data also skips test cleanly
    class _TinyAnalytical:
        normIn = False
        normSet = True

        def fit(self, datamodule):
            self.fitted = True

        def save_checkpoint(self, path):
            Path(path).write_bytes(b"ckpt")

        def test(self, datamodule):
            raise AssertionError("model.test should be skipped when test_data is empty")

    ana = _TinyAnalytical()
    monkeypatch.setattr(crb, "load_model", lambda cfg, m, d: ana)
    run_dir_ana = str(tmp_path / "zero_vt_ana")
    os.makedirs(run_dir_ana, exist_ok=True)
    res_ana = trainer_mod.run_training_experiment(
        config={"nepochs": 1, "nogpu": True},
        metargs={"run_dir": run_dir_ana, "verbose": False, "root_logger_name": "test"},
    )
    assert ana.fitted is True
    assert res_ana["test_results"] == {}
    assert os.path.isfile(os.path.join(run_dir_ana, "metrics.yaml"))


# =====================================================================
# P1-1, P1-2, P1-3: HeterogeneousCoordinatesDataModule & TimeLaggedDataset
# =====================================================================


@pytest.mark.unit
def test_p1_1_time_lagged_duplicate_key_raises_and_shared_species_id_segments(
    tmp_path, synthetic_universe, metargs
):
    """TimeLaggedDataset rejects duplicate (seg, f_idx); shared species_id readers get distinct segments."""
    ds = _SimpleSeqDS([0, 1, 2, 3])
    with pytest.raises(ValueError, match="Duplicate"):
        TimeLaggedDataset(ds, lag=1, frame_indices=[0, 1, 0, 1], segment_ids=[0, 0, 0, 0])

    pdb0, xtc0 = _write_pdb_xtc(tmp_path, synthetic_universe, "dup_sp0")
    pdb1, xtc1 = _write_pdb_xtc(tmp_path, synthetic_universe, "dup_sp1")

    dm = HeterogeneousCoordinatesDataModule(
        args={
            "datareaders": [
                {
                    "name": "run_a",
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
                    "name": "run_b",
                    "species_id": 0,  # Same species_id across two trajectories!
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
            "validation_size": 4,
            "test_size": 4,
            "sequential": True,
            "num_workers": 0,
        },
        **metargs,
    )
    # Segment IDs must distinguish reader 0 vs reader 1 (not collapse both to species_id=0)
    assert dm._split_segment_ids["train"] == [0, 0, 0, 0, 1, 1, 1, 1]


@pytest.mark.unit
def test_p1_2_and_p1_3_hetro_max_datapoints_chunk_budget_3d_labels_and_shape_fallback(
    tmp_path, synthetic_universe, synthetic_peptide_universe, metargs
):
    """Verify max_datapoints under test_full_dataset, ChunkProcessor budget, 3-D label alignment, and datapoint_shape fallback."""
    pdb0, xtc0 = _write_pdb_xtc(tmp_path, synthetic_universe, "p12_sp0")
    pdb1, xtc1 = _write_pdb_xtc(tmp_path, synthetic_peptide_universe, "p12_sp1")

    # 1. max_datapoints enforced when test_full_dataset=True
    dm_cap = HeterogeneousCoordinatesDataModule(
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
            "train_size": 4,
            "batch_size": 2,
            "validation_size": 2,
            "test_full_dataset": True,
            "max_datapoints": 10,
            "sequential": True,
            "num_workers": 0,
        },
        **metargs,
    )
    assert len(dm_cap.test_data) == 10

    # 2. 3-D label alignment preserves full flattened width (N, n_atoms, 3) -> (N, n_atoms*3)
    raw_3d = {"forces": torch.arange(2 * 4 * 3, dtype=torch.float64).reshape(2, 4, 3)}
    aligned = dm_cap._align_labels(
        raw_3d, dr_idx=0, all_label_names=["forces"], n_frames=2, key_max_dims={"forces": 12}
    )
    assert aligned["forces"].shape == (2, 12)
    torch.testing.assert_close(aligned["forces"], raw_3d["forces"].reshape(2, 12))

    # Also verify width calculation logic directly on 3-D tensors
    t3d = torch.zeros((2, 4, 3))
    assert int(np.prod(t3d.shape[1:])) == 12

    # 3. datapoint_shape fallback when train_data is filtered empty
    dm_empty_train = HeterogeneousCoordinatesDataModule(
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
                        "processors": [
                            {
                                "type": "FILTER",
                                "args": {
                                    "label_index": 0,
                                    "min_val": 10.0,
                                    "max_val": 20.0,
                                    "apply_to_splits": ["train"],
                                },
                            }
                        ],
                    },
                },
            ],
            "dataset_type": "BONDGRAPH",
            "dataset_args": {"precompute_graphs": False},
            "train_size": 4,
            "batch_size": 2,
            "validation_size": 4,
            "val_batch_size": 2,
            "sequential": True,
            "num_workers": 0,
        },
        **metargs,
    )
    assert len(dm_empty_train.train_data) == 0
    assert len(dm_empty_train.val_data) == 4
    assert dm_empty_train.datapoint_shape == dm_empty_train.val_data.get_datapoint_shape()
    assert dm_empty_train.datapoint_shape != ()

    # 4. ChunkProcessor budget not double-divided by sequence_length when stride > 1
    class _ChunkedHetro(HeterogeneousCoordinatesDataModule):
        _OPTIONAL_ARGS = HeterogeneousCoordinatesDataModule._OPTIONAL_ARGS.copy()
        _OPTIONAL_ARGS.update({"sequence_length": 4})

        def _create_datasets(self):
            # Skip dataset creation; only testing __init__ budget calculation
            pass

    dm_chunk = _ChunkedHetro(
        args={
            "datareaders": [
                {
                    "name": "mol6",
                    "datareader_type": "COMPRESSED_TRAJECTORY",
                    "datareader_args": {
                        "topology_file": pdb0,
                        "trajectory_file": xtc0,
                        "topology_format": "PDB",
                        "parallel": False,
                        "processors": [{"type": "CHUNK", "args": {"chunk_length": 4}}],
                    },
                }
            ],
            "dataset_type": "BONDGRAPH",
            "sequence_length": 4,
            "stride": 4,
            "train_size": 4,
            "batch_size": 2,
            "num_workers": 0,
        },
        **metargs,
    )
    # 20 frames, chunk_length=4 -> 17 valid starts, stride=4 -> [0, 4, 8, 12, 16] = 5 datapoints (NOT 5 // 4 = 1!)
    assert dm_chunk.max_datapoints == 5


# =====================================================================
# P1-1 & P1-14: ExternalDatasetReaderBase segment IDs & OSError slot gaps
# =====================================================================


@pytest.mark.unit
def test_p1_1_and_p1_14_external_reader_segments_and_oserror_slots(tmp_path):
    """Multi-molecule ExternalDatasetReaderBase emits segment IDs and preserves OSError slot gaps."""

    class _DummyMultiMolExt(ExternalDatasetReaderBase):
        _IDENTIFIER = "DUMMY_MULTI_EXT"
        _REQUIRED_ARGS = ["npz_files"]

        def _validate_molecule(self):
            self.molecule_names = [f"mol{i}" for i in range(len(self.npz_files))]

        def _get_download_url(self) -> str:
            return "http://example.invalid/dummy.npz"

        def _get_target_filepaths(self):
            return list(self.npz_files)

    f0 = tmp_path / "mol0.npz"
    f1 = tmp_path / "mol1.npz"
    np.savez(
        f0,
        nuclear_charges=np.array([6, 6], dtype=np.int64),
        coords=np.zeros((5, 2, 3), dtype=np.float64),
        E=np.arange(5, dtype=np.float64).reshape(5, 1),
    )
    np.savez(
        f1,
        nuclear_charges=np.array([6, 8, 1], dtype=np.int64),
        coords=np.zeros((5, 3, 3), dtype=np.float64),
        E=np.arange(5, dtype=np.float64).reshape(5, 1),
    )

    reader = _DummyMultiMolExt(
        args={"npz_files": [str(f0), str(f1)], "data_dir": str(tmp_path), "parallel": False},
        run_dir=str(tmp_path),
        verbose=False,
    )
    trajs, _ = reader.read(indices=[[0, 1, 2, 5, 6, 7], [], [], []], labeler_type="DUMMY")
    assert len(trajs[0]) == 6
    assert reader.last_split_segment_ids[0].tolist() == [0, 0, 0, 1, 1, 1]
    assert reader.last_split_frame_positions[0].tolist() == [0, 1, 2, 3, 4, 5]

    # Simulate an OSError dropping frame index 1 in mol 0
    orig_read = reader._read_mol_frames_with_labeler

    def _drop_slot_1(mol_idx, mol_info, local_indices, labeler):
        t_list, l_list, failed, slots = orig_read(mol_idx, mol_info, local_indices, labeler)
        if mol_idx == 0 and len(t_list) >= 3:
            return [t_list[0], t_list[2]], [l_list[0], l_list[2]], [local_indices[1]], [slots[0], slots[2]]
        return t_list, l_list, failed, slots

    reader._read_mol_frames_with_labeler = _drop_slot_1
    reader.non_readability_tolerance = 0.5
    trajs2, _ = reader.read(
        indices=[[0, 1, 2, 5, 6, 7], [], [], []],
        labeler_type="FROM_EXTERNAL",
        labeler_args={"keys": ["E"]},
    )
    assert len(trajs2[0]) == 5
    # Slot 1 was dropped, so surviving frame positions preserve the gap [0, 2, 3, 4, 5]
    assert reader.last_split_frame_positions[0].tolist() == [0, 2, 3, 4, 5]
    assert reader.last_split_segment_ids[0].tolist() == [0, 0, 1, 1, 1]


@pytest.mark.unit
def test_p1_14_trajectory_reader_oserror_preserves_slot_gaps(
    tmp_path, synthetic_universe, monkeypatch
):
    """TrajectoryReaderBase preserves original slot indices in last_split_frame_positions after OSError drops."""
    from collective_encoder.datareaders import base_trajectory as bt_mod
    from collective_encoder.datareaders.compressed_trajectory import (
        CompressedTrajectoryReader,
    )

    pdb, xtc = _write_pdb_xtc(tmp_path, synthetic_universe, "oserr_traj")
    reader = CompressedTrajectoryReader(
        args={
            "topology_file": pdb,
            "trajectory_file": xtc,
            "topology_format": "PDB",
            "parallel": False,
            "non_readability_tolerance": 0.5,
        },
        run_dir=str(tmp_path),
        verbose=False,
    )

    orig_worker = bt_mod._read_and_label_with_slots

    def _drop_frame_2(args):
        mol_traj, labels, failed, slots = orig_worker(args)
        # Drop local slot 2
        keep = [i for i, s in enumerate(slots) if s != 2]
        return (
            [mol_traj[i] for i in keep],
            [labels[i] for i in keep],
            failed + [2],
            [slots[i] for i in keep],
        )

    monkeypatch.setattr(bt_mod, "_read_and_label_with_slots", _drop_frame_2)
    trajs, _ = reader.read(indices=[[0, 1, 2, 3, 4], [], [], []], labeler_type="DUMMY")
    assert len(trajs[0]) == 4
    assert reader.last_split_frame_positions[0].tolist() == [0, 1, 3, 4]


# =====================================================================
# P1-11 & P2: Plotter NaN-safe correlations, (N,1) scatter, group_arr,
# SimpleDataAnalyser split-tagged correlations & thread-safe histograms
# =====================================================================


@pytest.mark.unit
def test_p1_11_and_p2_plotter_nan_correlations_scatter_and_simple_analyser(tmp_path):
    """NaN-padded correlations compute finite pairwise entries; scatter squeezes (N,1) & 2-D group_arr; SimpleDataAnalyser tags splits."""

    class _StubPlotter(BasePlotter):
        _IDENTIFIER = "STUB_PLOTTER"

        def __init__(self, outpath):
            super().__init__(args={}, run_dir=str(outpath), verbose=False)
            self.outpath = str(outpath)
            self.logged_names = []

        def log_image(self, fig, name):
            self.logged_names.append(name)

    plotter = _StubPlotter(tmp_path)

    # 1. Pairwise finite correlations with NaN-padded heterogeneous column
    x = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    y = np.array([[2.0, np.nan], [4.0, np.nan], [6.0, 1.0], [8.0, 2.0]])
    for ctype in ("spearman", "pearson"):
        fig, ax, mat = plotter._plot_correlation(x, y, correlation_type=ctype)
        matplotlib.pyplot.close(fig)
        assert mat.shape == (2, 2)
        assert np.all(np.isfinite(mat))
        np.testing.assert_allclose(mat, np.ones((2, 2)), atol=1e-6)

    # 2. _prepare_scatter_1d squeezes (N, 1) vs (N,) without (N, N) broadcast crash
    x_2d = np.array([[1.0], [2.0], [3.0], [np.nan]])
    y_1d = np.array([4.0, 5.0, 6.0, 7.0])
    x1, y1, _, _, _ = plotter._prepare_scatter_1d(x_2d, y_1d)
    assert x1.shape == (3,)
    assert y1.shape == (3,)

    # 3. _plot_2dscatter_plots handles 2-D group_arr (N, 2) cleanly without crash
    plotter.plots_2dscatter_cb = [
        {"name": "grp_scatter", "x": "a", "y": "b", "group_by": "g", "group_mode": "files"}
    ]
    plotter._plot_2dscatter_plots(
        {
            "a": np.array([1.0, 2.0, 3.0, 4.0]),
            "b": np.array([2.0, 3.0, 4.0, 5.0]),
            "g": np.array([[0, 9], [0, 9], [1, 8], [1, 8]]),
        }
    )
    assert "grp_scatter_species_0" in plotter.logged_names
    assert "grp_scatter_species_1" in plotter.logged_names

    # 4. SimpleDataAnalyser suffixes correlation PNGs per split & runs parallel histograms without fork
    class _MemDS:
        def __init__(self, shift):
            self.shift = shift

        def get_data(self):
            x_d = np.arange(10, dtype=float).reshape(10, 1) + self.shift
            y_d = (x_d * 2.0).reshape(10, 1)
            return x_d, y_d

    analyser = SimpleDataAnalyser(
        args={
            "datamodule_args": {"dataset_type": "COLVAR"},
            "datamodule_labels_list": ["l0"],
            "data_selection": {"x0": 0},
            "labels_selection": {"y0": 0},
            "correlations": [{"name": "corr_xy", "x": "x0", "y": "y0", "type": "pearson"}],
            "plot_histograms": True,
            "parallel": True,
        },
        run_dir=str(tmp_path / "ana"),
        verbose=False,
    )
    analyser.write_data(_MemDS(0.0), label="train")
    analyser.write_data(_MemDS(1.0), label="val")
    assert os.path.isfile(os.path.join(analyser.outpath, "corr_xy_train.png"))
    assert os.path.isfile(os.path.join(analyser.outpath, "corr_xy_val.png"))
    assert os.path.isfile(os.path.join(analyser.outpath, "hist_x0_train.png"))
    assert os.path.isfile(os.path.join(analyser.outpath, "hist_y0_train.png"))


# =====================================================================
# P1-16, P1-17: BaseGraphDataset 0-edge norm, BondGraph worker prefix &
# structure trimming, BondGraphLatentDataset dtype & precompute_graphs=False
# =====================================================================


@pytest.mark.unit
def test_p1_16_and_p1_17_graph_datasets_diatomic_prefix_trim_and_latent(tmp_path, monkeypatch):
    """Diatomic 0-edge get_norm_data has no NaN; BondGraph trims structures & forwards prefix; BondGraphLatent casts dtype."""
    # 1. Diatomic (2 atoms, 1 bond, 0 edges) -> get_norm_data must be finite (no NaN)
    diatomic = ase.Atoms(numbers=[1, 1], positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    ds_diat = BondGraphDataset(
        structures=[diatomic, diatomic],
        labels=[[1.0], [2.0]],
        args={"bond_indices": [(0, 1)], "precompute_graphs": False, "parallel": False},
        run_dir=str(tmp_path / "diat"),
        verbose=False,
    )
    norm_arr = ds_diat.get_norm_data()
    assert norm_arr.shape == (2, 8)
    assert np.all(np.isfinite(norm_arr))
    np.testing.assert_allclose(norm_arr[:, 3:], np.zeros((2, 5)))

    # 2. Precompute graphs trims self.structures to 1 while keeping len(ds) == n_graphs
    #    and forwards custom _GRAPH_LABEL_PREFIX in parallel worker
    class _PrefixedBondGraph(BondGraphDataset):
        _GRAPH_LABEL_PREFIX = "lbl"

    triatomic = ase.Atoms(
        numbers=[6, 6, 6],
        positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]],
    )
    ds_pre = _PrefixedBondGraph(
        structures=[triatomic for _ in range(4)],
        labels={"energy": torch.tensor([[1.0], [2.0], [3.0], [4.0]])},
        args={"bond_indices": [(0, 1), (1, 2)], "precompute_graphs": True, "parallel": True},
        run_dir=str(tmp_path / "pre"),
        verbose=False,
        tag="train",
    )
    assert len(ds_pre) == 4
    assert len(ds_pre.structures) == 1
    g0 = ds_pre[0]
    assert hasattr(g0, "lbl_energy")
    assert ds_pre.get_template_graph() is not None

    # 3. BondGraphLatentDataset defaults precompute_graphs=False and casts encodings to self.dtype
    class _FakeEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dtype = torch.float32
            self.p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

        @classmethod
        def load_from_checkpoint(cls, *args, **kwargs):
            return cls()

        def get_latent(self, batch):
            return torch.ones((batch.num_graphs, 3), dtype=torch.float32)

    from collective_encoder.datasets import bondgraph_latent as bgl_mod

    monkeypatch.setattr(bgl_mod, "get_module", lambda kind, name: _FakeEncoder)

    bgl_dir = tmp_path / "bgl"
    bgl_dir.mkdir()
    ds_lat = BondGraphLatentDataset(
        structures=[triatomic, triatomic],
        labels={"energy": torch.tensor([[1.0], [2.0]], dtype=torch.float64)},
        args={
            "bond_indices": [(0, 1), (1, 2)],
            "encoder_name": "BGE",
            "encoder_ckpt": "unused.ckpt",
        },
        run_dir=str(bgl_dir),
        verbose=False,
        tag="train",
    )
    # No precomputed_graphs_train directory should have been created on disk
    assert not (bgl_dir / "precomputed_graphs_train").exists()
    vec, lbl = ds_lat[0]
    assert vec.dtype == ds_lat.dtype == torch.float64
    assert lbl.dtype == torch.float64


# =====================================================================
# P1-10: SOAP included_types sorted & MetatomicSOAP device/int32 Labels
# =====================================================================


@pytest.mark.unit
def test_p1_10_soap_sorted_types_and_metatomic_int32_labels():
    """SOAPDataset sorts included_types; MetatomicSOAPDataset/PS create int32 Labels on system device."""
    from collective_encoder.datasets import soap as soap_mod
    from collective_encoder.datasets import soap_ps as soap_ps_mod

    if not soap_mod._FEATOMIC_AVAILABLE:
        pytest.skip("featomic-torch / metatensor-torch not installed")

    atoms = ase.Atoms(
        numbers=[8, 6, 7, 1],
        positions=[
            [0.0, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [0.0, 1.3, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )
    ds = soap_mod.SOAPDataset(
        structures=[atoms, atoms],
        labels=[[0.0], [1.0]],
        args={"selected_atoms": [0], "cutoff": 3.0, "excluded_types": [1]},
        verbose=False,
    )
    assert ds.included_types == [6, 7, 8]

    # Verify MetatomicSOAPDataset warning names MetatomicSOAPDataset (not SoapPowerSpectrum)
    src = inspect.getsource(soap_mod.MetatomicSOAPDataset.forward)
    assert "MetatomicSOAPDataset" in src
    assert "MetatomicSoapPowerSpectrumDataset" not in src
    assert "dtype=torch.int32, device=device" in src
    src_ps = inspect.getsource(soap_ps_mod.MetatomicSoapPowerSpectrumDataset.forward)
    assert "dtype=torch.int32, device=device" in src_ps


# =====================================================================
# P2/P3: ce_run_base, predict_dataloader, multi-mol fake systems,
# ColvarsDataModule LSP, CSVPlotLogger, Labelers, CoarseGrain, pyproject
# =====================================================================


@pytest.mark.unit
def test_p2_ce_run_base_explicit_none_override_sorted_ckpt_and_normpath(tmp_path, metargs):
    """ce_run_base honors explicit None overrides, sorts fallback ckpts, and handles trailing slash in precompute_graphs_dir."""
    run_dir = tmp_path / "ckpt_run"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)

    model = sAE(
        args={
            "network": [8, 2],
            "datapoint_shape": (4,),
            "dataset_type": "DISTANCES",
            "lr_scheduler": "ReduceLROnPlateau",
        },
        **metargs,
    )
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    x = torch.randn(4, 4, dtype=torch.float64)
    y = torch.zeros(4, 1, dtype=torch.float64)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=2)
    trainer.fit(model, train_dataloaders=dl, val_dataloaders=dl)
    # Save non-canonical checkpoint names to verify deterministic sorted selection
    trainer.save_checkpoint(str(ckpt_dir / "b_epoch.ckpt"))
    trainer.save_checkpoint(str(ckpt_dir / "a_epoch.ckpt"))
    (run_dir / "run_config.yaml").write_text(yaml.safe_dump({"model_type": "sAE"}))

    dm_stub = SimpleNamespace(
        get_datapoint_shape=lambda: (4,),
        dataset_type="DISTANCES",
        get_label_names=lambda: ["l0"],
    )

    cfg_path = tmp_path / "explicit_null.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "outpath": str(tmp_path / "out"),
                "outfolder": "null_sched",
                "nexp": 0,
                "overwrite": True,
                "output_to_file": False,
                "load_model": str(run_dir),
                "lr_scheduler": None,
            }
        )
    )
    cfg, m_args = crb._prepare({"module": "trainer"}, config_path=str(cfg_path))
    loaded = crb.load_model(cfg, m_args, dm_stub)
    assert loaded.lr_scheduler is None

    # Trailing slash rebase check on precompute_graphs_dir
    src_dm_dir = tmp_path / "rebased_dm"
    precomp = src_dm_dir / "precomputed_graphs_train"
    precomp.mkdir(parents=True)

    torch.save(_PicklableRebaseDM(), src_dm_dir / "datamodule.pth")
    reloaded_dm = crb.load_datamodule({"load_datamodule": str(src_dm_dir)}, metargs)
    assert reloaded_dm.train_data.precompute_graphs_dir == str(precomp)


@pytest.mark.unit
def test_p2_predict_dataloader_multimol_fake_systems_and_colvars_lsp(tmp_path, monkeypatch):
    """predict_dataloader respects predict_batch_size & guards empty; multi-mol fake systems work; ColvarsDataModule accepts dtype."""

    class _PredDM(BaseDataModule):
        _IDENTIFIER = "PRED_DM"

        def _calculate_indices(self):
            pass

        def _create_datasets(self):
            pass

        def check_module_compatibility(self):
            pass

    dm = _PredDM(
        args={
            "train_size": 0,
            "predict_size": 6,
            "predict_batch_size": 2,
            "num_workers": 0,
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    with pytest.raises(ValueError, match="Predict data is not available"):
        dm.predict_dataloader()

    dm.predict_data = _SimpleSeqDS([0, 1, 2, 3, 4, 5])
    batches = list(dm.predict_dataloader())
    assert len(batches) == 3
    assert batches[0][0].shape == (2, 1)

    # ColvarsDataModule.get_fake_systems accepts dtype kwarg for LSP compliance
    sig = inspect.signature(ColvarsDataModule.get_fake_systems)
    assert "dtype" in sig.parameters

    # CoordinatesDataModule.get_fake_systems handles ragged multi-molecule atomic_numbers
    _install_fake_metatomic(monkeypatch)
    dm_coords = CoordinatesDataModule.__new__(CoordinatesDataModule)
    dm_coords.atomic_numbers = [np.array([6, 6]), np.array([6, 8, 1])]
    dm_coords._sample_fake_frames = [
        {
            "atomic_numbers": np.array([6, 6], dtype=np.int32),
            "positions": np.zeros((2, 3), dtype=np.float64),
            "cell": np.zeros((3, 3), dtype=np.float64),
            "pbc": [False, False, False],
        },
        {
            "atomic_numbers": np.array([6, 8, 1], dtype=np.int32),
            "positions": np.zeros((3, 3), dtype=np.float64),
            "cell": np.zeros((3, 3), dtype=np.float64),
            "pbc": [False, False, False],
        },
    ]
    systems = dm_coords.get_fake_systems(dtype=torch.float32)
    assert len(systems) == 2
    assert systems[0].types.tolist() == [6, 6]
    assert systems[1].types.tolist() == [6, 8, 1]


@pytest.mark.unit
def test_p2_csv_plot_logger_triggers_only_on_epoch_metrics(tmp_path, monkeypatch):
    """CSVPlotLogger(plot_each_epoch=True) ignores step-level metrics and plots on val_*/_epoch metrics."""
    logger = CSVPlotLogger(save_dir=str(tmp_path), name="csv_exp", plot_each_epoch=True)
    plot_calls = []
    monkeypatch.setattr(logger, "generate_plots", lambda: plot_calls.append(1) or [])

    # Step-level training metric (no val_* or *_epoch key) -> should NOT trigger plotting
    logger.log_metrics({"epoch": 0, "train_loss_step": 1.0}, step=0)
    assert len(plot_calls) == 0
    assert logger._last_plotted_epoch == -1

    # Epoch-end validation metric -> triggers plotting once for epoch 0
    logger.log_metrics({"epoch": 0, "val_loss": 0.9}, step=10)
    assert len(plot_calls) == 1
    assert logger._last_plotted_epoch == 0

    # Duplicate epoch-end metric for epoch 0 -> does NOT double-plot
    logger.log_metrics({"epoch": 0, "train_loss_epoch": 0.85}, step=10)
    assert len(plot_calls) == 1


@pytest.mark.unit
def test_p2_labelers_pbc_and_q0_sinc_no_warning(synthetic_peptide_universe):
    """Distance/Dihedral handle degenerate PBC boxes via _get_valid_pbc_box; SF/Debye handle q=0 cleanly."""
    u = synthetic_peptide_universe
    u.dimensions = np.array([0.0, 0.0, 0.0, 90.0, 90.0, 90.0], dtype=np.float32)

    dist_lbl = DistanceValueLabeler(
        universe=u, args={"selections": ["index 0 or index 1"]}, verbose=False
    )
    d_out = dist_lbl.compute()
    assert np.all(np.isfinite(list(d_out.values())[0]))

    dih_lbl = DihedralValueLabeler(
        universe=u,
        args={
            "label_dihedrals": [
                {
                    "phi": "(resid 1 and name C) or (resid 2 and (name N or name CA or name C))"
                }
            ]
        },
        verbose=False,
    )
    dih_out = dih_lbl.compute()
    assert np.all(np.isfinite(dih_out["phi"]))

    # q = 0.0 must produce exact S(0) = N (for SF) with zero RuntimeWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        sf_lbl = StaticStructureFactorLabeler(
            universe=u, args={"q_values": [0.0, 1.0]}, verbose=False
        )
        sf_vals = list(sf_lbl.compute().values())[0]
        debye_lbl = DebyeStructureFactorLabeler(
            universe=u, args={"q_values": [0.0, 1.0]}, verbose=False
        )
        deb_vals = list(debye_lbl.compute().values())[0]
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(runtime_warns) == 0
    assert sf_vals[0] == pytest.approx(float(len(u.atoms)))
    assert np.all(np.isfinite(deb_vals))


@pytest.mark.unit
def test_p2_coarse_grain_validation_and_p3_cli_script():
    """CoarseGrainProcessor rejects cg_window < 1 / bool; pyproject.toml registers collective-encoder script."""
    for bad in (0, -2, True, False, 1.5):
        with pytest.raises(ValueError, match="cg_window"):
            CoarseGrainProcessor(args={"cg_window": bad}, verbose=False)

    proc = CoarseGrainProcessor(args={"cg_window": 2}, verbose=False)
    assert proc.cg_window == 2

    repo_root = Path(__file__).resolve().parents[2]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["collective-encoder"] == "collective_encoder.cli:main"
