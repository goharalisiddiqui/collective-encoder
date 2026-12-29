"""Unit tests for MD17Reader revised vs. original (chronological) dataset selection."""

import os
from typing import List, Tuple

import numpy as np
import pytest

from collective_encoder.datareaders.datasets.md17 import MD17Reader

pytestmark = pytest.mark.unit


def _write_synthetic_npz(path: str, revised: bool, n_frames: int = 8) -> None:
    """Write a minimal synthetic MD17 or rMD17 ``.npz`` file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # 3-atom water-like geometry with monotonically increasing O-H bond length
    z = np.array([8, 1, 1], dtype=np.int64)
    coords = np.stack(
        [
            np.array(
                [[0.0, 0.0, 0.0], [0.96 + 0.05 * i, 0.0, 0.0], [0.0, 0.96, 0.0]],
                dtype=np.float64,
            )
            for i in range(n_frames)
        ],
        axis=0,
    )
    energies = np.linspace(-10.0, -9.0, n_frames, dtype=np.float64)
    forces = np.zeros_like(coords)
    if revised:
        np.savez(
            path,
            coords=coords,
            nuclear_charges=z,
            energies=energies,
            forces=forces,
        )
    else:
        np.savez(
            path,
            R=coords,
            z=z,
            E=energies.reshape(-1, 1),
            F=forces,
        )


def test_md17_revised_default_and_original_urls_and_paths(tmp_path) -> None:
    """MD17Reader defaults to revised=True (rMD17) and switches cleanly to original MD17."""
    # Revised (default)
    rev_path = str(tmp_path / "rmd17" / "npz_data" / "rmd17_benzene.npz")
    _write_synthetic_npz(rev_path, revised=True, n_frames=6)

    reader_rev = MD17Reader(
        args={"molecule_name": "benzene", "data_dir": str(tmp_path), "parallel": False}
    )
    assert reader_rev.revised is True
    assert reader_rev._get_download_url() == MD17Reader._ARCHIVE_URL
    assert reader_rev._get_target_filepath() == rev_path
    assert len(reader_rev.u.trajectory) == 6

    # Original (revised=False) with chronological R/z/E/F arrays
    orig_path = str(tmp_path / "md17" / "md17_benzene2017.npz")
    _write_synthetic_npz(orig_path, revised=False, n_frames=10)

    reader_orig = MD17Reader(
        args={
            "molecule_name": "benzene",
            "revised": False,
            "data_dir": str(tmp_path),
            "parallel": False,
        }
    )
    assert reader_orig.revised is False
    assert (
        reader_orig._get_download_url()
        == "http://www.quantum-machine.org/gdml/data/npz/md17_benzene2017.npz"
    )
    assert reader_orig._get_target_filepath() == orig_path
    assert len(reader_orig.u.trajectory) == 10

    # Verify exact chronological frame ordering is preserved via internal bond length
    structs, _ = reader_orig.read(indices=[[0, 1, 2, 3]], labeler_type="DUMMY")
    oh_dists = [
        float(np.linalg.norm(s.get_positions()[1] - s.get_positions()[0]))
        for s in structs[0]
    ]
    assert np.allclose(oh_dists, [0.96, 1.01, 1.06, 1.11], atol=1e-5)


def test_md17_original_all_molecules_and_multimolecule_downloads(
    tmp_path, monkeypatch
) -> None:
    """Original MD17 resolves distinct per-molecule URLs and creates target subdirectories."""
    downloads: List[Tuple[str, str]] = []

    def _fake_download(self, url: str, destination: str) -> None:
        downloads.append((url, destination))
        _write_synthetic_npz(destination, revised=False, n_frames=5)

    monkeypatch.setattr(MD17Reader, "_download_file", _fake_download)

    reader = MD17Reader(
        args={
            "molecule_name": ["aspirin", "azobenzene", "paracetamol"],
            "revised": False,
            "data_dir": str(tmp_path),
            "parallel": False,
        }
    )

    assert len(downloads) == 3
    assert downloads[0][0].endswith("/md17_aspirin.npz")
    assert downloads[1][0].endswith("/azobenzene_dft.npz")
    assert downloads[2][0].endswith("/paracetamol_dft.npz")
    assert all(os.path.exists(dest) for _, dest in downloads)
    assert len(reader.molecules_data) == 3

    # Verify every canonical molecule key in _MOLECULES has an original filename mapping
    for canonical_key in set(MD17Reader._MOLECULES.values()):
        assert canonical_key in MD17Reader._ORIGINAL_FILENAMES
