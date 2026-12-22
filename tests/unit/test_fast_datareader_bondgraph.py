"""Unit tests for fast vectorized BondGraph construction and ExternalDatasetReaderBase.read()."""

import ase
import numpy as np
import pytest
import torch

from collective_encoder import TENSOR_PRECISION
from collective_encoder.datareaders.base_trajectory import _read_and_label
from collective_encoder.datareaders.external_dataset import ExternalDatasetReaderBase
from collective_encoder.datasets.utils.bondgraph import (
    angle_and_torsion_edges,
    assemble_bonds,
    bond_node_features,
    compute_bondgraph_fast,
)


class _DummyExternalReader(ExternalDatasetReaderBase):
    """Minimal concrete ExternalDatasetReaderBase backed by synthetic in-memory .npz."""

    _IDENTIFIER = "_TEST_EXTERNAL_FAST"

    def __init__(self, npz_path: str, parallel: bool = False):
        self._npz_path = npz_path
        super().__init__(args={"parallel": parallel, "verbose": False})

    def _validate_molecule(self):
        pass

    def _get_download_url(self) -> str:
        return "http://example.invalid/dummy.npz"

    def _get_target_filepath(self) -> str:
        return self._npz_path


@pytest.mark.unit
def test_compute_bondgraph_fast_matches_scalar_reference():
    """Verify compute_bondgraph_fast matches scalar assemble_bonds + angle_and_torsion_edges."""
    rng = np.random.default_rng(7)
    # 6-atom branched chain with bonds, angles, and torsions
    numbers = [6, 6, 6, 8, 1, 1]
    bond_indices = [(0, 1), (1, 2), (2, 3), (0, 4), (1, 5)]

    for frame in range(5):
        positions = rng.normal(0.0, 1.5, size=(6, 3))
        atoms = ase.Atoms(numbers=numbers, positions=positions)
        atoms.info["species_id"] = frame % 3

        # Scalar reference
        bonds = assemble_bonds(atoms, bond_indices)
        ref_x = bond_node_features(atoms, bonds, dtype=TENSOR_PRECISION)
        ref_ei, ref_ea, _, _, _ = angle_and_torsion_edges(
            atoms, bonds, dtype=TENSOR_PRECISION
        )

        # Vectorized cached fast path
        fast_graph = compute_bondgraph_fast(atoms, bond_indices, dtype=TENSOR_PRECISION)

        assert torch.allclose(fast_graph.x, ref_x, atol=1e-12)
        assert torch.equal(fast_graph.edge_index, ref_ei)
        assert torch.allclose(fast_graph.edge_attr, ref_ea, atol=1e-12)
        assert int(fast_graph.species_id.item()) == frame % 3


@pytest.mark.unit
def test_external_reader_fast_dummy_and_parallel_labeled(tmp_path):
    """Verify ExternalDatasetReaderBase fast dummy path and parallel labeled path match _read_and_label."""
    rng = np.random.default_rng(42)
    # Simple 4-atom molecule with realistic bond lengths (~1.5 A)
    base_pos = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.5, 1.1, 0.0], [3.5, 1.1, 1.0]],
        dtype=np.float32,
    )
    n_frames = 120
    coords = base_pos[None, :, :] + rng.normal(0.0, 0.05, size=(n_frames, 4, 3)).astype(
        np.float32
    )
    coords += np.array([[[5.0, -3.0, 2.0]]], dtype=np.float32)  # non-zero COM offset
    z = np.array([6, 6, 6, 8], dtype=np.int64)
    npz_path = str(tmp_path / "mol.npz")
    np.savez(npz_path, R=coords, z=z)

    reader_seq = _DummyExternalReader(npz_path, parallel=False)
    indices = [list(range(0, 80)), list(range(80, 100))]

    # 1. Fast dummy path vs legacy _read_and_label reference
    trajs_fast, labels_fast = reader_seq.read(indices, labeler_type="DUMMY")
    assert len(trajs_fast[0]) == 80
    assert len(trajs_fast[1]) == 20
    assert "dummylabeler" in labels_fast[0]
    assert labels_fast[0]["dummylabeler"].shape == (80, 1)

    mol_info = reader_seq.molecules_data[0]
    labeler = reader_seq._initialize_labeler("DUMMY", {}, mol_info["raw_data"], mol_info["u"])
    ref_traj, _, _ = _read_and_label(
        (0, mol_info["u"], reader_seq.selection, mol_info["atns"], mol_info["at_elements"], indices[0], labeler)
    )
    for fast_s, ref_s in zip(trajs_fast[0], ref_traj):
        assert np.allclose(fast_s.get_positions(), ref_s.get_positions(), atol=1e-5)
        assert np.array_equal(fast_s.get_atomic_numbers(), ref_s.get_atomic_numbers())
        assert np.array_equal(fast_s.info["bonds"], mol_info["bonds"])
        assert fast_s.info["molecule_idx"] == 0

    # 2. Parallel non-dummy labeler path (TOPOLOGY) matches sequential path
    reader_par = _DummyExternalReader(npz_path, parallel=True)
    t_seq, l_seq = reader_seq.read(indices, labeler_type="TOPOLOGY")
    t_par, l_par = reader_par.read(indices, labeler_type="TOPOLOGY")
    assert len(t_seq[0]) == len(t_par[0]) == 80
    for s1, s2 in zip(t_seq[0], t_par[0]):
        assert np.allclose(s1.get_positions(), s2.get_positions(), atol=1e-6)
    for k in l_seq[0]:
        assert torch.allclose(l_seq[0][k], l_par[0][k], atol=1e-6)
