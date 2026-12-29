"""Unit tests for data pipeline integrity, processors, labelers, datasets, and HPO fixes."""

from pathlib import Path

import ase
import MDAnalysis as mda
import numpy as np
import optuna
import pytest
import torch

from collective_encoder.common.registry import define_kind, get_module, register
from collective_encoder.common.transforms import add_transformed
from collective_encoder.datalabelers.coordination import CoordinationCountLabeler
from collective_encoder.datalabelers.debye import DebyeStructureFactorLabeler
from collective_encoder.datamodules.base import BaseDataModule
from collective_encoder.datareaders.processors.chunk import ChunkProcessor
from collective_encoder.datareaders.processors.coarse_grain import CoarseGrainProcessor
from collective_encoder.datasets.distances import DistancesDataset
from collective_encoder.datasets.utils.bondgraph import build_template_graph
from collective_encoder.sweep.resolver import ConfigResolver
from collective_encoder.sweep.runner import _build_sampler
from collective_encoder.sweep.search_space import SearchSpace
from collective_encoder.testplotters.transforms import (
    add_transformed as tp_add_transformed,
)


@pytest.mark.unit
def test_debye_labeler_two_letter_element_atomic_numbers(tmp_path):
    """DebyeStructureFactorLabeler resolves TitleCase two-letter elements (Na, Cl, Fe)."""
    n_atoms = 3
    u = mda.Universe.empty(n_atoms, trajectory=True)
    u.add_TopologyAttr("elements", ["Na", "Cl", "Fe"])
    u.add_TopologyAttr("names", ["NA", "CL", "FE"])
    u.atoms.positions = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.5, 0.0]], dtype=np.float32
    )
    labeler = DebyeStructureFactorLabeler(
        universe=u,
        args={"q_min": 0.5, "q_max": 2.0, "n_q": 4},
        run_dir=str(tmp_path),
        verbose=False,
    )
    np.testing.assert_allclose(labeler.b_weights, np.array([11.0, 17.0, 26.0]))


@pytest.mark.unit
def test_coordination_labeler_excludes_self_distance(tmp_path):
    """CoordinationCountLabeler does not count an atom's own zero distance."""
    u = mda.Universe.empty(2, trajectory=True)
    u.atoms.positions = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float32)
    labeler = CoordinationCountLabeler(
        universe=u,
        args={
            "selection_centers": "all",
            "selection_neighbors": "all",
            "cutoff_distance": 2.0,
            "bins": [1],
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    out = labeler.compute([0])
    # Atoms are 10 A apart (> 2.0 A), so neither has >= 1 neighbor
    assert float(out[labeler.get_default_label_name()][0]) == 0.0


@pytest.mark.unit
def test_distances_dataset_disjoint_groups_order_independent(tmp_path):
    """DistancesDataset computes pairs even when min(group1) >= max(group2)."""
    atoms = ase.Atoms(
        numbers=[6, 6, 6, 6, 6],
        positions=[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ],
    )
    ds = DistancesDataset(
        structures=[atoms, atoms],
        labels=[[0.0], [1.0]],
        args={"group1": "3:5", "group2": "0:2"},
        run_dir=str(tmp_path),
        verbose=False,
    )
    assert len(ds.pairs) == 4
    assert ds[0][0].shape == (4,)


@pytest.mark.unit
def test_build_template_graph_no_duplicate_virtual_edges():
    """build_template_graph adds each k-hop virtual pair once per direction (not 4x)."""
    # Linear chain 0-1-2: virtual 2-hop pair is (0, 2) -> exactly 2 directed virtual edges
    tmpl = build_template_graph(
        atomic_numbers=[6, 6, 6], bond_indices=[(0, 1), (1, 2)], k=2
    )
    edges = list(zip(tmpl.edge_index[0].tolist(), tmpl.edge_index[1].tolist()))
    assert len(edges) == len(set(edges)), f"Duplicate edges found: {edges}"
    # 2 direct bonds * 2 directions + 1 virtual pair * 2 directions = 6 directed edges
    assert len(edges) == 6


@pytest.mark.unit
def test_chunk_and_coarse_grain_processors(tmp_path):
    """ChunkProcessor adjusts total datapoints and CoarseGrainProcessor reduces axis 0."""
    chunk = ChunkProcessor(args={"chunk_length": 4}, run_dir=str(tmp_path), verbose=False)
    assert chunk.adjust_total_datapoints(10) == 7
    assert chunk.adjust_total_datapoints(3) == 0

    cg = CoarseGrainProcessor(args={"cg_window": 2}, run_dir=str(tmp_path), verbose=False)
    arr = np.arange(24, dtype=np.float64).reshape(6, 4)  # 6 frames, 4 features
    lbl = np.arange(12, dtype=np.float64).reshape(6, 2)
    out_t, out_l = cg.postprocess_seq(arr, lbl)
    assert out_t.shape == (3, 4)
    assert out_l.shape == (3, 2)
    np.testing.assert_allclose(out_t[0], arr[:2].mean(axis=0))

    # Empty split targets must not raise
    empty_t, empty_l = cg.postprocess_seq([], [])
    assert empty_t == [] and empty_l == []


@pytest.mark.unit
def test_base_datamodule_drop_last_and_train_only_scaler(tmp_path):
    """BaseDataModule fits scaler on train_data only and sets drop_last=False for eval loaders."""

    class _SimpleDS(torch.utils.data.Dataset):
        def __init__(self, arr: np.ndarray):
            self.arr = arr

        def __len__(self):
            return len(self.arr)

        def __getitem__(self, idx):
            return torch.tensor(self.arr[idx]), torch.tensor([0.0])

        def get_norm_data(self):
            return self.arr

    class _MinimalDM(BaseDataModule):
        _IDENTIFIER = "MINIMAL_DM"

        def _initialize_datareader(self):
            pass

        def _calculate_indices(self):
            pass

        def _create_datasets(self):
            pass

    dm = _MinimalDM(
        args={
            "train_size": 5,
            "batch_size": 2,
            "validation_size": 3,
            "val_batch_size": 2,
            "test_size": 3,
            "test_batch_size": 2,
            "norm_type": "minmax",
            "num_workers": 0,
        },
        run_dir=str(tmp_path),
        verbose=False,
    )
    dm.train_data = _SimpleDS(np.zeros((5, 2), dtype=np.float64))
    dm.val_data = _SimpleDS(np.full((3, 2), 100.0, dtype=np.float64))
    dm.test_data = _SimpleDS(np.full((3, 2), 500.0, dtype=np.float64))

    # Scaler must fit strictly on train_data (all zeros), ignoring 100/500 in val/test
    dm.fit_target_scaler()
    np.testing.assert_allclose(dm.get_scaler_mean(), np.zeros(2))
    # get_scaler_var must work for minmax without AttributeError
    np.testing.assert_allclose(dm.get_scaler_var(), np.zeros(2))

    # Val and test loaders must NOT drop the final incomplete batch (3 items, batch_size=2 -> 2 batches)
    assert len(list(dm.val_dataloader())) == 2
    assert len(list(dm.test_dataloader())) == 2


@pytest.mark.unit
def test_transforms_consolidation_and_error_safety():
    """common.transforms and testplotters.transforms are unified and never inject None."""
    assert tp_add_transformed is add_transformed
    vals = {"lv": np.array([0.0, np.log(4.0)])}
    add_transformed({"std": "lv2std:lv", "bad": "lv2std:missing"}, vals)
    np.testing.assert_allclose(vals["std"], np.array([1.0, 2.0]))
    assert "bad" not in vals


@pytest.mark.unit
def test_registry_accepts_pathlib_path(tmp_path):
    """registry.register() works when source is a pathlib.Path."""
    plugin_file = tmp_path / "dummy_plugin.py"
    plugin_file.write_text("class DummyPlugin:\n    pass\n")
    define_kind("_test_path_kind", object)
    register("_test_path_kind", "DUMMY", Path(plugin_file), "DummyPlugin", overwrite=True)
    cls = get_module("_test_path_kind", "DUMMY")
    assert cls.__name__ == "DummyPlugin"


@pytest.mark.unit
def test_hpo_sampler_respects_explicit_tpe_and_resolver_preserves_model_args():
    """Explicit TPE sampler is not overridden by GridSampler and model_args is preserved."""
    ss = SearchSpace({"lr": {"type": "float", "values": [1e-3, 1e-4]}, "const": 42})
    assert ss.is_grid_compatible()
    grid = ss.get_grid_search_space()
    assert "lr" in grid and "const" not in grid

    sampler = _build_sampler("tpe", ss)
    assert isinstance(sampler, optuna.samplers.TPESampler)

    cfg = {"model_type": "AE", "model_args": {"network": [10, 8, 2], "existing": True}}
    resolved = ConfigResolver.apply_overrides(cfg, {"latent_dim": 4, "beta": 0.5})
    assert "network_args" not in resolved
    assert resolved["model_args"]["existing"] is True
    assert resolved["model_args"]["network"] == [10, 8, 4]
    assert resolved["model_args"]["beta"] == 0.5


@pytest.mark.unit
def test_coordinates_datamodule_stride_sequential_and_random(tmp_path):
    """CoordinatesDataModule applies stride to both sequential and random index pools."""
    from types import SimpleNamespace

    from collective_encoder.datamodules.coordinates import CoordinatesDataModule

    dm = CoordinatesDataModule.__new__(CoordinatesDataModule)
    dm.stride = 10
    dm.max_datapoints = 10
    dm.train_size = 5
    dm.validation_size = 2
    dm.test_size = 3
    dm.predict_size = 0
    dm.test_full_dataset = False
    dm.sequential = True
    dm.datareader = SimpleNamespace(get_total_datapoints=lambda: 101)
    dm.log_info = lambda *a, **k: None
    dm.log_debug = lambda *a, **k: None
    dm.log_msg = lambda *a, **k: None

    dm._calculate_indices()
    np.testing.assert_array_equal(dm.train_indices, np.array([0, 10, 20, 30, 40]))
    np.testing.assert_array_equal(dm.val_indices, np.array([50, 60]))
    np.testing.assert_array_equal(dm.test_indices, np.array([70, 80, 90]))

    # test_full_dataset with stride
    dm.test_full_dataset = True
    dm.test_size = 10
    dm.train_size = 6
    dm.validation_size = 4
    dm._calculate_indices()
    np.testing.assert_array_equal(dm.test_indices, np.arange(0, 100, 10))

    # Random split with stride: all selected indices must be multiples of stride and disjoint
    dm.sequential = False
    dm.test_full_dataset = False
    dm.train_size = 5
    dm.validation_size = 2
    dm.test_size = 3
    dm._calculate_indices()
    combined = list(dm.train_indices) + list(dm.val_indices) + list(dm.test_indices)
    assert sorted(combined) == list(range(0, 100, 10))

    # Exceeding strided available frames raises ValueError
    dm.max_datapoints = 12
    with pytest.raises(ValueError, match="stride=10"):
        dm._calculate_indices()

    # Invalid stride <= 0 or bool raises ValueError during __init__
    for bad_stride in (0, -2, True):
        with pytest.raises(ValueError, match="stride"):
            CoordinatesDataModule(
                args={
                    "datareader_type": "COMPRESSED_TRAJECTORY",
                    "dataset_type": "DISTANCES",
                    "train_size": 2,
                    "batch_size": 1,
                    "stride": bad_stride,
                },
                run_dir=str(tmp_path),
                verbose=False,
            )
