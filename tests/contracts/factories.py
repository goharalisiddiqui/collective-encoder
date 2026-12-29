"""Centralized deterministic plugin factory registry for contract test suites.

Every plugin registered in :mod:`collective_encoder.common.registry` must have
a corresponding factory entry in :data:`CONTRACT_FACTORIES`. A guard test in
``tests/contracts/test_registry_and_lsp.py`` fails CI if any newly registered
plugin lacks a factory, ensuring 100% contract coverage across the framework.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple, Type

import numpy as np
import pytest
import torch

from collective_encoder import TENSOR_PRECISION
from collective_encoder.common import registry
from collective_encoder.common.module import CEModule

# ---------------------------------------------------------------------------
# Helpers for lightweight synthetic artifacts used across contract factories
# ---------------------------------------------------------------------------


def _ensure_run_dir(tmp_path: Path, name: str = "run") -> Dict[str, Any]:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    return {
        "run_dir": str(d),
        "verbose": False,
        "root_logger_name": "collective_encoder_contract_test",
    }


def _make_cached_md17_dir(tmp_path: Path, molecule: str = "benzene") -> str:
    """Write a tiny valid MD17-formatted `.npz` file so MD17Reader runs offline."""
    data_dir = tmp_path / "md17_cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    n_frames = 20
    # 6-atom planar ring (benzene heavy-atom skeleton for fast bond guessing)
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    base = np.stack([1.4 * np.cos(angles), 1.4 * np.sin(angles), np.zeros(6)], axis=1)
    coords = np.stack(
        [base + rng.normal(0.0, 0.02, size=base.shape) for _ in range(n_frames)],
        axis=0,
    ).astype(np.float64)
    z = np.array([6, 6, 6, 6, 6, 6], dtype=np.int64)
    energies = rng.normal(-230.0, 0.5, size=(n_frames, 1)).astype(np.float64)
    forces = rng.normal(0.0, 0.1, size=(n_frames, 6, 3)).astype(np.float64)

    # MD17Reader checks for `rmd17_<molecule>.npz` directly inside data_dir
    np.savez(
        data_dir / f"rmd17_{molecule}.npz",
        coords=coords,
        nuclear_charges=z,
        energies=energies,
        forces=forces,
    )
    return str(data_dir)


def _make_small_distances_dm(tmp_path: Path, fixtures: Dict[str, Any]):
    from collective_encoder.datamodules.coordinates import CoordinatesDataModule

    pdb_path, xtc_path = fixtures["trajectory_files"]
    metargs = _ensure_run_dir(tmp_path, "dm_dist")
    return CoordinatesDataModule(
        args={
            "datareader_type": "COMPRESSED_TRAJECTORY",
            "datareader_args": {
                "topology_file": pdb_path,
                "trajectory_file": xtc_path,
                "topology_format": "PDB",
                "parallel": False,
            },
            "dataset_type": "DISTANCES",
            "labeler_type": "DISTANCE",
            "labeler_args": {"selections": ["index 0 or index 5"]},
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


def _make_small_lagged_distances_dm(tmp_path: Path, fixtures: Dict[str, Any]):
    from collective_encoder.datamodules.coordinates import CoordinatesDataModule

    pdb_path, xtc_path = fixtures["trajectory_files"]
    metargs = _ensure_run_dir(tmp_path, "dm_dist_lagged")
    return CoordinatesDataModule(
        args={
            "datareader_type": "COMPRESSED_TRAJECTORY",
            "datareader_args": {
                "topology_file": pdb_path,
                "trajectory_file": xtc_path,
                "topology_format": "PDB",
                "parallel": False,
            },
            "dataset_type": "DISTANCES",
            "labeler_type": "DISTANCE",
            "labeler_args": {"selections": ["index 0 or index 5"]},
            "train_size": 12,
            "validation_size": 4,
            "test_size": 4,
            "batch_size": 8,
            "val_batch_size": 4,
            "test_batch_size": 4,
            "num_workers": 0,
            "sequential": True,
            "lag": 1,
        },
        **metargs,
    )


def _make_small_bondgraph_dm(tmp_path: Path, fixtures: Dict[str, Any]):
    from collective_encoder.datamodules.coordinates import CoordinatesDataModule

    pdb_path, xtc_path = fixtures["trajectory_files"]
    metargs = _ensure_run_dir(tmp_path, "dm_bg")
    return CoordinatesDataModule(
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


@dataclass
class PluginContractContext:
    """Container returned by every contract factory."""

    instance: CEModule
    cls: Type[CEModule]
    valid_args: Dict[str, Any]
    init_kwargs: Dict[str, Any]
    extra: Dict[str, Any] = field(default_factory=dict)


FactoryFn = Callable[[Path, Dict[str, Any]], PluginContractContext]


# ---------------------------------------------------------------------------
# 1. DataProcessors
# ---------------------------------------------------------------------------


def _build_chunk_processor(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
    cls = registry.get_module("dataprocessors", "CHUNK")
    metargs = _ensure_run_dir(tmp_path, "proc_chunk")
    args = {"chunk_length": 3}
    inst = cls(args=args, **metargs)
    return PluginContractContext(
        instance=inst,
        cls=cls,
        valid_args=args,
        init_kwargs=metargs,
        extra={
            "sample_seq": [0, 3],
            "sample_targets": np.arange(12, dtype=np.float64).reshape(6, 2),
            "sample_labels": np.arange(6, dtype=np.float64).reshape(6, 1),
            "total_frames": 20,
        },
    )


def _build_cg_processor(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
    cls = registry.get_module("dataprocessors", "COARSE_GRAIN")
    metargs = _ensure_run_dir(tmp_path, "proc_cg")
    args = {"cg_window": 2}
    inst = cls(args=args, **metargs)
    return PluginContractContext(
        instance=inst,
        cls=cls,
        valid_args=args,
        init_kwargs=metargs,
        extra={
            "sample_seq": [0, 1, 2, 3],
            "sample_targets": np.arange(24, dtype=np.float64).reshape(1, 6, 4),
            "sample_labels": np.arange(12, dtype=np.float64).reshape(1, 6, 2),
            "total_frames": 20,
        },
    )


def _build_filter_processor(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
    cls = registry.get_module("dataprocessors", "FILTER")
    metargs = _ensure_run_dir(tmp_path, "proc_filter")
    args = {"label_index": 0, "min_val": -0.5, "max_val": 0.5}
    inst = cls(args=args, **metargs)
    return PluginContractContext(
        instance=inst,
        cls=cls,
        valid_args=args,
        init_kwargs=metargs,
        extra={
            "sample_seq": [0, 1, 2, 3, 4],
            "sample_targets": np.arange(10, dtype=np.float64).reshape(5, 2),
            "sample_labels": np.array([[-1.0], [-0.2], [0.0], [0.3], [1.0]], dtype=np.float64),
            "total_frames": 20,
        },
    )


# ---------------------------------------------------------------------------
# 2. DataLabelers
# ---------------------------------------------------------------------------


def _build_labeler(name: str) -> FactoryFn:
    def _builder(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
        cls = registry.get_module("datalabelers", name)
        metargs = _ensure_run_dir(tmp_path, f"lbl_{name.lower()}")
        u = fx["synthetic_universe"]
        u_pep = fx["synthetic_peptide_universe"]
        df = fx["plumed_dataframe"]

        if name == "DUMMY":
            args, kw = {}, {"universe": u, **metargs}
            indices = [0, 1, 2]
            reinit_kw = {"universe": u}
        elif name == "COORDINATION":
            args = {
                "selection_centers": "index 0",
                "selection_neighbors": "index 1:5",
                "cutoff_distance": 5.0,
            }
            kw = {"universe": u, **metargs}
            indices = [0, 1, 2]
            reinit_kw = {"universe": u}
        elif name == "DISTANCE":
            args = {"selections": ["index 0 or index 5"]}
            kw = {"universe": u, **metargs}
            indices = [0, 1, 2]
            reinit_kw = {"universe": u}
        elif name == "DIHEDRAL":
            args = {
                "label_dihedrals": [
                    {
                        "phi": "(resid 1 and name C) or (resid 2 and (name N or name CA or name C))"
                    }
                ]
            }
            kw = {"universe": u_pep, **metargs}
            indices = [0, 1, 2]
            reinit_kw = {"universe": u_pep}
        elif name == "TOPOLOGY":
            args = {}
            kw = {"universe": u, **metargs}
            indices = [0, 1, 2]
            reinit_kw = {"universe": u}
        elif name == "COLUMN_SELECTOR":
            args = {"columns": ["phi", "psi"]}
            kw = {"dataframe": df, **metargs}
            indices = [0, 1, 2]
            reinit_kw = {"dataframe": df}
        elif name in ("STRUCTURE_FACTOR", "STATIC_STRUCTURE_FACTOR"):
            args = {"q_min": 0.5, "q_max": 3.0, "q_num": 6}
            kw = {"universe": u, **metargs}
            indices = [0, 1]
            reinit_kw = {"universe": u}
        elif name == "DEBYE_STRUCTURE_FACTOR":
            args = {"q_min": 0.5, "q_max": 3.0, "q_num": 5}
            kw = {"universe": u, **metargs}
            indices = [0, 1]
            reinit_kw = {"universe": u}
        elif name in ("STEINHARDT_ORDER_PARAMETER", "STEINHARDT"):
            args = {"degrees": [4], "cutoff_distance": 5.0}
            kw = {"universe": u, **metargs}
            indices = [0, 1]
            reinit_kw = {"universe": u}
        elif name == "CONCAT":
            args = {
                "labelers": [
                    {
                        "labeler_type": "DISTANCE",
                        "labeler_args": {"selections": ["index 0 or index 5"]},
                    },
                    {"labeler_type": "DUMMY", "labeler_args": {}},
                ]
            }
            kw = {"universe": u, **metargs}
            indices = [0, 1, 2]
            reinit_kw = {"universe": u}
        elif name == "FROM_EXTERNAL":
            ext_ds = {"E": np.linspace(-10.0, -1.0, 20).reshape(20, 1)}
            args = {"keys": ["E"]}
            kw = {"dataset": ext_ds, **metargs}
            indices = [0, 1, 2]
            reinit_kw = {"dataset": ext_ds}
        else:
            raise KeyError(f"Unhandled labeler '{name}'")

        inst = cls(args=args, **kw)
        return PluginContractContext(
            instance=inst,
            cls=cls,
            valid_args=args,
            init_kwargs=kw,
            extra={"indices": indices, "reinit_kwargs": reinit_kw},
        )

    return _builder


# ---------------------------------------------------------------------------
# 3. DataReaders
# ---------------------------------------------------------------------------


def _build_datareader(name: str) -> FactoryFn:
    def _builder(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
        cls = registry.get_module("datareaders", name)
        metargs = _ensure_run_dir(tmp_path, f"dr_{name.lower()}")
        if name in ("COMPRESSED_TRAJECTORY", "XTC"):
            pdb_path, xtc_path = fx["trajectory_files"]
            args = {
                "topology_file": pdb_path,
                "trajectory_file": xtc_path,
                "topology_format": "PDB",
                "parallel": False,
            }
            valid_labeler = ("DISTANCE", {"selections": ["index 0 or index 5"]})
            invalid_labeler = "COLUMN_SELECTOR"
        elif name == "MD17":
            cache_dir = _make_cached_md17_dir(tmp_path, "benzene")
            args = {
                "molecule_name": "benzene",
                "data_dir": cache_dir,
                "parallel": False,
            }
            valid_labeler = ("FROM_EXTERNAL", {"keys": ["energies"]})
            invalid_labeler = "COLUMN_SELECTOR"
        elif name == "PLUMED_OUTPUT":
            args = {
                "plumed_file": fx["plumed_colvar_file"],
                "columns": ["phi", "psi", "ene"],
            }
            valid_labeler = ("COLUMN_SELECTOR", {"columns": ["ene"]})
            invalid_labeler = "DIHEDRAL"
        else:
            raise KeyError(f"Unhandled datareader '{name}'")

        inst = cls(args=args, **metargs)
        return PluginContractContext(
            instance=inst,
            cls=cls,
            valid_args=args,
            init_kwargs=metargs,
            extra={
                "split_indices": [[0, 1, 2, 3], [4, 5], []],
                "valid_labeler_type": valid_labeler[0],
                "valid_labeler_args": valid_labeler[1],
                "invalid_labeler_type": invalid_labeler,
            },
        )

    return _builder


# ---------------------------------------------------------------------------
# 4. Datasets
# ---------------------------------------------------------------------------


def _build_dataset(name: str) -> FactoryFn:
    def _builder(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
        if name in ("SOAP", "SOAP_PS", "SOAP_POWER_SPECTRUM"):
            if importlib.util.find_spec("featomic") is None:
                pytest.skip("Optional dependency 'featomic' is not installed")

        cls = registry.get_module("datasets", name)
        metargs = _ensure_run_dir(tmp_path, f"ds_{name.lower()}")
        structures, labels = fx["synthetic_atoms_list"]
        pdb_path, xtc_path = fx["trajectory_files"]

        if name in ("POSITIONS", "DEFAULT", "DISTANCES"):
            args: Dict[str, Any] = {}
            kw = {"structures": structures[:8], "labels": labels[:8], **metargs}
            reader = registry.get_module("datareaders", "COMPRESSED_TRAJECTORY")(
                args={
                    "topology_file": pdb_path,
                    "trajectory_file": xtc_path,
                    "topology_format": "PDB",
                    "parallel": False,
                },
                **_ensure_run_dir(tmp_path, f"ds_dr_{name.lower()}"),
            )
            inst = cls(args=args, **kw)
            return PluginContractContext(
                instance=inst,
                cls=cls,
                valid_args=args,
                init_kwargs=kw,
                extra={"datareader": reader, "expected_len": 8, "is_graph": False},
            )
        elif name == "COLVAR":
            rng = np.random.default_rng(11)
            arr = rng.normal(size=(8, 3)).astype(np.float64)
            lbl = rng.normal(size=(8, 2)).astype(np.float64)
            args = {}
            kw = {"structures": arr, "labels": lbl, **metargs}
            reader = registry.get_module("datareaders", "PLUMED_OUTPUT")(
                args={"plumed_file": fx["plumed_colvar_file"], "columns": ["phi", "psi"]},
                **_ensure_run_dir(tmp_path, "ds_dr_colvar"),
            )
            inst = cls(args=args, **kw)
            return PluginContractContext(
                instance=inst,
                cls=cls,
                valid_args=args,
                init_kwargs=kw,
                extra={"datareader": reader, "expected_len": 8, "is_graph": False},
            )
        elif name == "BONDGRAPH":
            bonds = [(0, 1), (1, 2), (2, 3)]
            args = {"bond_indices": bonds, "precompute_graphs": False, "parallel": False}
            kw = {"structures": structures[:6], "labels": labels[:6], **metargs}
            reader = registry.get_module("datareaders", "COMPRESSED_TRAJECTORY")(
                args={
                    "topology_file": pdb_path,
                    "trajectory_file": xtc_path,
                    "topology_format": "PDB",
                    "parallel": False,
                },
                **_ensure_run_dir(tmp_path, "ds_dr_bg"),
            )
            inst = cls(args=args, **kw)
            return PluginContractContext(
                instance=inst,
                cls=cls,
                valid_args=args,
                init_kwargs=kw,
                extra={"datareader": reader, "expected_len": 6, "is_graph": True},
            )
        elif name == "BONDGRAPH_LATENT":
            # Build & save a tiny BGE checkpoint so BondGraphLatentDataset can load it
            dm_bg = _make_small_bondgraph_dm(tmp_path, fx)
            bge_cls = registry.get_module("models", "BGE")
            bge_args = bge_cls.extract_args_from_datamodule(
                dm_bg,
                {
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
                    "normIn": False,
                },
            )
            bge = bge_cls(args=bge_args, **_ensure_run_dir(tmp_path, "bge_enc_init"))
            ckpt_path = str(tmp_path / "bge_encoder.ckpt")
            bge.save_checkpoint(ckpt_path)

            reader = registry.get_module("datareaders", "COMPRESSED_TRAJECTORY")(
                args={
                    "topology_file": pdb_path,
                    "trajectory_file": xtc_path,
                    "topology_format": "PDB",
                    "parallel": False,
                },
                **_ensure_run_dir(tmp_path, "ds_dr_bgl"),
            )
            trajs, lbls = reader.read(indices=[[0, 1, 2, 3]], labeler_type="TOPOLOGY")
            args = {
                "bond_indices": reader.get_bonds(),
                "encoder_name": "BGE",
                "encoder_ckpt": ckpt_path,
                "precompute_graphs": False,
                "parallel": False,
            }
            kw = {"structures": trajs[0], "labels": lbls[0], **metargs}
            inst = cls(args=args, **kw)
            return PluginContractContext(
                instance=inst,
                cls=cls,
                valid_args=args,
                init_kwargs=kw,
                extra={"datareader": reader, "expected_len": 4, "is_graph": False},
            )
        elif name in ("SOAP", "SOAP_PS", "SOAP_POWER_SPECTRUM"):
            args = {"selected_atoms": [0, 1], "cutoff": 3.5}
            kw = {"structures": structures[:4], "labels": labels[:4], **metargs}
            reader = registry.get_module("datareaders", "COMPRESSED_TRAJECTORY")(
                args={
                    "topology_file": pdb_path,
                    "trajectory_file": xtc_path,
                    "topology_format": "PDB",
                    "parallel": False,
                },
                **_ensure_run_dir(tmp_path, f"ds_dr_{name.lower()}"),
            )
            inst = cls(args=args, **kw)
            return PluginContractContext(
                instance=inst,
                cls=cls,
                valid_args=args,
                init_kwargs=kw,
                extra={"datareader": reader, "expected_len": 4, "is_graph": False},
            )
        raise KeyError(f"Unhandled dataset '{name}'")

    return _builder


# ---------------------------------------------------------------------------
# 5. DataModules
# ---------------------------------------------------------------------------


def _build_datamodule(name: str) -> FactoryFn:
    def _builder(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
        cls = registry.get_module("datamodules", name)
        metargs = _ensure_run_dir(tmp_path, f"dm_{name.lower()}")
        pdb_path, xtc_path = fx["trajectory_files"]

        if name in ("COORDINATES", "XTC"):
            args = {
                "datareader_type": "COMPRESSED_TRAJECTORY",
                "datareader_args": {
                    "topology_file": pdb_path,
                    "trajectory_file": xtc_path,
                    "topology_format": "PDB",
                    "parallel": False,
                },
                "dataset_type": "DISTANCES",
                "labeler_type": "DISTANCE",
                "labeler_args": {"selections": ["index 0 or index 5"]},
                "train_size": 10,
                "validation_size": 4,
                "test_size": 4,
                "predict_size": 2,
                "batch_size": 2,
                "val_batch_size": 2,
                "test_batch_size": 2,
                "predict_batch_size": 2,
                "num_workers": 0,
                "sequential": True,
            }
        elif name == "COLVAR":
            args = {
                "datareader_type": "PLUMED_OUTPUT",
                "datareader_args": {
                    "plumed_file": fx["plumed_colvar_file"],
                    "columns": ["phi", "psi", "ene"],
                },
                "dataset_type": "COLVAR",
                "labeler_type": "COLUMN_SELECTOR",
                "labeler_args": {"columns": ["ene"]},
                "train_size": 12,
                "validation_size": 4,
                "test_size": 4,
                "predict_size": 2,
                "batch_size": 4,
                "val_batch_size": 4,
                "test_batch_size": 4,
                "predict_batch_size": 2,
                "num_workers": 0,
                "sequential": True,
            }
        elif name in ("HETEROGENEOUS_COORDINATES", "HETROGENOUS_COORDINATES", "HETRO_COORDINATES"):
            args = {
                "datareaders": [
                    {
                        "name": "species_a",
                        "datareader_type": "COMPRESSED_TRAJECTORY",
                        "datareader_args": {
                            "topology_file": pdb_path,
                            "trajectory_file": xtc_path,
                            "topology_format": "PDB",
                            "parallel": False,
                        },
                        "labeler_type": "TOPOLOGY",
                    },
                    {
                        "name": "species_b",
                        "datareader_type": "COMPRESSED_TRAJECTORY",
                        "datareader_args": {
                            "topology_file": pdb_path,
                            "trajectory_file": xtc_path,
                            "topology_format": "PDB",
                            "parallel": False,
                        },
                        "labeler_type": "TOPOLOGY",
                    },
                ],
                "dataset_type": "BONDGRAPH",
                "dataset_args": {"precompute_graphs": False, "parallel": False},
                "train_size": 8,
                "validation_size": 4,
                "test_size": 4,
                "predict_size": 2,
                "batch_size": 2,
                "val_batch_size": 2,
                "test_batch_size": 2,
                "predict_batch_size": 2,
                "num_workers": 0,
                "sequential": True,
            }
        else:
            raise KeyError(f"Unhandled datamodule '{name}'")

        inst = cls(args=args, **metargs)
        return PluginContractContext(
            instance=inst,
            cls=cls,
            valid_args=args,
            init_kwargs=metargs,
            extra={
                "expected_train": args["train_size"],
                "expected_val": args["validation_size"],
                "expected_test": args["test_size"],
                "expected_predict": args["predict_size"],
            },
        )

    return _builder


# ---------------------------------------------------------------------------
# 6. Losses & 7. Metrics
# ---------------------------------------------------------------------------


def _build_loss(name: str) -> FactoryFn:
    def _builder(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
        cls = registry.get_module("losses", name)
        metargs = _ensure_run_dir(tmp_path, f"loss_{name.lower()}")
        torch.manual_seed(0)

        inp = torch.randn(4, 6, dtype=TENSOR_PRECISION)
        latent = torch.randn(4, 2, dtype=TENSOR_PRECISION, requires_grad=True)
        output = torch.randn(4, 6, dtype=TENSOR_PRECISION, requires_grad=True)
        labels = torch.randn(4, 2, dtype=TENSOR_PRECISION)
        meta: Dict[str, Any] = {
            "mu_x": torch.randn(4, 6, dtype=TENSOR_PRECISION, requires_grad=True),
            "logvar_x": torch.zeros(4, 6, dtype=TENSOR_PRECISION, requires_grad=True),
            "mu_latent": torch.randn(4, 2, dtype=TENSOR_PRECISION, requires_grad=True),
            "logvar_latent": torch.zeros(4, 2, dtype=TENSOR_PRECISION, requires_grad=True),
            "z_sample": latent,
        }

        if name == "CELossMSE":
            args: Dict[str, Any] = {}
        elif name == "CELossMSEDict":
            args = {"keys": ["bonds", "angles"]}
            output = {
                "bonds": torch.randn(4, 3, dtype=TENSOR_PRECISION, requires_grad=True),
                "angles": torch.randn(4, 2, dtype=TENSOR_PRECISION, requires_grad=True),
            }
            labels = {
                "bonds": torch.randn(4, 3, dtype=TENSOR_PRECISION),
                "angles": torch.randn(4, 2, dtype=TENSOR_PRECISION),
            }
        elif name == "CELossNLL":
            args = {}
        elif name == "CELossLatent":
            args = {}
        elif name == "CELossKLDUniformGaussian":
            args = {}
        elif name == "CELossKLDGaussianMixture":
            args = {"n_components": 2}
        elif name == "CELossBondDeviation":
            # 3 atoms => 9 flattened 3D Cartesian coordinates (loss operates on output)
            args = {"atomic_numbers": [6, 6, 8], "bond_indices": [(0, 1), (1, 2)]}
            coords = torch.tensor(
                [[0.0, 0.0, 0.0, 1.9, 0.0, 0.0, 3.6, 0.3, 0.0]] * 4,
                dtype=TENSOR_PRECISION,
                requires_grad=True,
            )
            inp = coords.detach()
            output = coords
        elif name == "CELossSteric":
            # 3 atoms => 9 flattened 3D coordinates, with atoms 0 & 1 overlapping within vdW radius
            args = {"atomic_numbers": [6, 6, 8]}
            coords = torch.tensor(
                [[0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 3.0, 0.0, 0.0]] * 4,
                dtype=TENSOR_PRECISION,
                requires_grad=True,
            )
            inp = coords.detach()
            output = coords
        elif name == "CELossDeepTICA":
            args = {}
            h_t = torch.randn(8, 2, dtype=TENSOR_PRECISION, requires_grad=True)
            h_lag = (
                0.85 * h_t.detach() + 0.15 * torch.randn(8, 2, dtype=TENSOR_PRECISION)
            ).requires_grad_(True)
            meta["h_t"] = h_t
            meta["h_lag"] = h_lag
        else:
            raise KeyError(f"Unhandled loss '{name}'")

        inst = cls(args=args, **metargs)
        return PluginContractContext(
            instance=inst,
            cls=cls,
            valid_args=args,
            init_kwargs=metargs,
            extra={
                "inp": inp,
                "latent": latent,
                "output": output,
                "labels": labels,
                "meta": meta,
            },
        )

    return _builder


def _build_metric(name: str) -> FactoryFn:
    def _builder(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
        cls = registry.get_module("metrics", name)
        metargs = _ensure_run_dir(tmp_path, f"metric_{name.lower()}")
        torch.manual_seed(0)

        inp = torch.randn(4, 6, dtype=TENSOR_PRECISION)
        latent = torch.randn(4, 2, dtype=TENSOR_PRECISION)
        output: Any = torch.randn(4, 6, dtype=TENSOR_PRECISION)
        labels: Any = torch.randn(4, 2, dtype=TENSOR_PRECISION)
        meta: Dict[str, Any] = {
            "mu_latent": torch.randn(4, 2, dtype=TENSOR_PRECISION),
            "logvar_latent": torch.zeros(4, 2, dtype=TENSOR_PRECISION),
        }

        if name in ("MAE", "CEMetricMAE", "KLD", "CEMetricKLD"):
            args: Dict[str, Any] = {}
        elif name in ("MAE_DICT", "CEMetricMAEDict"):
            args = {"keys": ["bonds", "angles"]}
            output = {
                "bonds": torch.randn(4, 3, dtype=TENSOR_PRECISION),
                "angles": torch.randn(4, 2, dtype=TENSOR_PRECISION),
            }
            labels = {
                "bonds": torch.randn(4, 3, dtype=TENSOR_PRECISION),
                "angles": torch.randn(4, 2, dtype=TENSOR_PRECISION),
            }
        else:
            raise KeyError(f"Unhandled metric '{name}'")

        inst = cls(args=args, **metargs)
        return PluginContractContext(
            instance=inst,
            cls=cls,
            valid_args=args,
            init_kwargs=metargs,
            extra={
                "inp": inp,
                "latent": latent,
                "output": output,
                "labels": labels,
                "meta": meta,
            },
        )

    return _builder


# ---------------------------------------------------------------------------
# 8. Models
# ---------------------------------------------------------------------------


def _build_model(name: str) -> FactoryFn:
    def _builder(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
        cls = registry.get_module("models", name)
        metargs = _ensure_run_dir(tmp_path, f"model_{name.lower()}")

        if name == "BGE":
            dm = _make_small_bondgraph_dm(tmp_path, fx)
            raw_args: Dict[str, Any] = {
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
            args = cls.extract_args_from_datamodule(dm, raw_args)
            inst = cls(args=args, **metargs)
            inst.set_norm(dm)
            batch = next(iter(dm.train_dataloader()))
            return PluginContractContext(
                instance=inst,
                cls=cls,
                valid_args=args,
                init_kwargs=metargs,
                extra={
                    "datamodule": dm,
                    "sample_batch": batch,
                    "sample_x": batch,
                    "expected_batch_size": 4,
                    "expected_latent_dim": 2,
                    "is_graph": True,
                },
            )

        if name in ("DeepTICA", "VDeepTICA"):
            dm = _make_small_lagged_distances_dm(tmp_path, fx)
            raw_args: Dict[str, Any] = {
                "encoder_network": [8, 2],
                "lrate": 1e-3,
                "normIn": True,
            }
            if name == "VDeepTICA":
                raw_args["beta"] = 1e-3
            args = cls.extract_args_from_datamodule(dm, dict(raw_args))
            inst = cls(args=args, **metargs)
            inst.set_norm(dm)
            batch = next(iter(dm.train_dataloader()))
            return PluginContractContext(
                instance=inst,
                cls=cls,
                valid_args=args,
                init_kwargs=metargs,
                extra={
                    "datamodule": dm,
                    "sample_batch": batch,
                    "sample_x": batch[0],
                    "expected_batch_size": int(batch[0].shape[0]),
                    "expected_latent_dim": 2,
                    "is_graph": False,
                },
            )

        dm = _make_small_distances_dm(tmp_path, fx)
        if name in ("AE", "VAE", "DVAE"):
            raw_args = {
                "encoder_network": [8, 2],
                "decoder_network": [8],
                "lrate": 1e-3,
                "normIn": True,
            }
        elif name in ("sAE", "sVAE", "sDVAE"):
            raw_args = {
                "encoder_network": [8, 2],
                "decoder_network": [8],
                "lrate": 1e-3,
                "normIn": True,
            }
        elif name == "EDVAE":
            raw_args = {
                "encoder_network": [8, 2],
                "decoder_network": [8],
                "embedding_type": "flatten",
                "lrate": 1e-3,
                "normIn": True,
            }
        elif name in ("PCA", "PCAEncoder", "ICA", "ICAEncoder", "TICA", "TICAEncoder"):
            raw_args = {
                "latent_dim": 2,
                "normIn": True,
            }
        else:
            raise KeyError(f"Unhandled model '{name}'")

        args = cls.extract_args_from_datamodule(dm, dict(raw_args))
        inst = cls(args=args, **metargs)
        inst.set_norm(dm)
        batch = next(iter(dm.train_dataloader()))
        return PluginContractContext(
            instance=inst,
            cls=cls,
            valid_args=args,
            init_kwargs=metargs,
            extra={
                "datamodule": dm,
                "sample_batch": batch,
                "sample_x": batch[0],
                "expected_batch_size": 4,
                "expected_latent_dim": 2,
                "is_graph": False,
            },
        )

    return _builder


# ---------------------------------------------------------------------------
# 9. DataAnalysers & 10. TestPlotters
# ---------------------------------------------------------------------------


def _build_dataanalyser(name: str) -> FactoryFn:
    def _builder(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
        cls = registry.get_module("dataanalysers", name)
        metargs = _ensure_run_dir(tmp_path, f"da_{name.lower()}")
        if name == "SIMPLE":
            dm = _make_small_distances_dm(tmp_path, fx)
            args = {
                "datamodule_args": dm.get_args(),
                "datamodule_labels_list": dm.get_label_names(),
                "data_selection": {"d0": 0, "d1": 1},
                "plots_2dscatter_cb": [
                    {"x": "d0", "y": "d1", "name": "dist_scatter"},
                ],
            }
            sample_dataset = dm.get_train_dataset()
        elif name == "GRAPH":
            dm = _make_small_bondgraph_dm(tmp_path, fx)
            args = {
                "datamodule_args": dm.get_args(),
                "datamodule_labels_list": dm.get_label_names(),
                "labels_selection": {"b0": ["y_bonds", 0], "b1": ["y_bonds", 1]},
                "plots_hist_cb": [
                    {"x": "b0", "name": "hist_bonds"},
                ],
            }
            sample_dataset = dm.get_train_dataset()
        else:
            raise KeyError(f"Unhandled dataanalyser '{name}'")

        inst = cls(args=args, **metargs)
        return PluginContractContext(
            instance=inst,
            cls=cls,
            valid_args=args,
            init_kwargs=metargs,
            extra={
                "sample_dataset": sample_dataset,
                "incompatible_dataset_type": "NON_EXISTENT_DATASET_TYPE",
            },
        )

    return _builder


def _build_testplotter(name: str) -> FactoryFn:
    def _builder(tmp_path: Path, fx: Dict[str, Any]) -> PluginContractContext:
        cls = registry.get_module("testplotters", name)
        metargs = _ensure_run_dir(tmp_path, f"tp_{name.lower()}")

        if name in (
            "DisentanglementBetaMetric",
            "DisentanglementDCIMetric",
            "DisentanglementFactorMetric",
            "DisentanglementMIGMetric",
            "DisentanglementModularityMetric",
            "DisentanglementSAPMetric",
        ):
            args: Dict[str, Any] = {
                "generative_factors": ["f0", "f1"],
                "latent_dimensions": ["LD_1", "LD_2"],
                "latents_selection": {"LD_1": 0, "LD_2": 1},
                "labels_selection": {"f0": "f0", "f1": "f1"},
            }
            if name in ("DisentanglementMIGMetric", "DisentanglementModularityMetric"):
                args["num_bins"] = 5
            if name in ("DisentanglementBetaMetric", "DisentanglementFactorMetric"):
                args["num_bins"] = 5
            if name == "DisentanglementDCIMetric":
                args["num_models"] = 2
        elif name == "SimplePlotter":
            args = {
                "latents_selection": {"z0": 0, "z1": 1},
                "plots_2dscatter_cb": [{"x": "z0", "y": "z1", "name": "lat_scatter"}],
            }
        elif name == "LatentCorrelationsPlotter":
            args = {}
        elif name == "DisentanglementPlotter":
            args = {"metrics": ["mig", "sap"], "num_bins": 5}
        else:
            raise KeyError(f"Unhandled testplotter '{name}'")

        rng = np.random.default_rng(17)
        # 100 samples on a 10x10 grid of factors for well-conditioned disentanglement metrics
        f0 = np.repeat(np.linspace(-1.0, 1.0, 10), 10)
        f1 = np.tile(np.linspace(-1.0, 1.0, 10), 10)
        n = len(f0)
        half = n // 2
        lat_full = np.column_stack(
            [f0 + 0.02 * rng.normal(size=n), f1 + 0.02 * rng.normal(size=n)]
        )
        data_full = rng.normal(size=(n, 4))
        data_b1 = torch.tensor(data_full[:half], dtype=TENSOR_PRECISION)
        data_b2 = torch.tensor(data_full[half:], dtype=TENSOR_PRECISION)
        lat_b1 = torch.tensor(lat_full[:half], dtype=TENSOR_PRECISION)
        lat_b2 = torch.tensor(lat_full[half:], dtype=TENSOR_PRECISION)
        pred_b1 = data_b1 + 0.05 * torch.randn_like(data_b1)
        pred_b2 = data_b2 + 0.05 * torch.randn_like(data_b2)
        labels_b1 = {
            "f0": torch.tensor(f0[:half], dtype=TENSOR_PRECISION),
            "f1": torch.tensor(f1[:half], dtype=TENSOR_PRECISION),
        }
        labels_b2 = {
            "f0": torch.tensor(f0[half:], dtype=TENSOR_PRECISION),
            "f1": torch.tensor(f1[half:], dtype=TENSOR_PRECISION),
        }
        meta_b1 = {"mu_latent": lat_b1}
        meta_b2 = {"mu_latent": lat_b2}

        inst = cls(args=args, **metargs)
        return PluginContractContext(
            instance=inst,
            cls=cls,
            valid_args=args,
            init_kwargs=metargs,
            extra={
                "batches": [
                    (data_b1, lat_b1, pred_b1, labels_b1, meta_b1),
                    (data_b2, lat_b2, pred_b2, labels_b2, meta_b2),
                ]
            },
        )

    return _builder


# ---------------------------------------------------------------------------
# Master Plugin Factory Registry (must cover 100% of registered built-ins)
# ---------------------------------------------------------------------------

CONTRACT_FACTORIES: Dict[Tuple[str, str], FactoryFn] = {
    # dataprocessors (3)
    ("dataprocessors", "CHUNK"): _build_chunk_processor,
    ("dataprocessors", "COARSE_GRAIN"): _build_cg_processor,
    ("dataprocessors", "FILTER"): _build_filter_processor,
    # datalabelers (13)
    **{
        ("datalabelers", n): _build_labeler(n)
        for n in [
            "DUMMY",
            "COORDINATION",
            "DISTANCE",
            "DIHEDRAL",
            "TOPOLOGY",
            "COLUMN_SELECTOR",
            "STRUCTURE_FACTOR",
            "STATIC_STRUCTURE_FACTOR",
            "DEBYE_STRUCTURE_FACTOR",
            "STEINHARDT_ORDER_PARAMETER",
            "STEINHARDT",
            "CONCAT",
            "FROM_EXTERNAL",
        ]
    },
    # datareaders (4)
    **{
        ("datareaders", n): _build_datareader(n)
        for n in ["COMPRESSED_TRAJECTORY", "XTC", "MD17", "PLUMED_OUTPUT"]
    },
    # datasets (9)
    **{
        ("datasets", n): _build_dataset(n)
        for n in [
            "DEFAULT",
            "POSITIONS",
            "DISTANCES",
            "BONDGRAPH",
            "BONDGRAPH_LATENT",
            "SOAP",
            "SOAP_PS",
            "SOAP_POWER_SPECTRUM",
            "COLVAR",
        ]
    },
    # datamodules (6)
    **{
        ("datamodules", n): _build_datamodule(n)
        for n in [
            "COORDINATES",
            "XTC",
            "COLVAR",
            "HETEROGENEOUS_COORDINATES",
            "HETROGENOUS_COORDINATES",
            "HETRO_COORDINATES",
        ]
    },
    # losses (9)
    **{
        ("losses", n): _build_loss(n)
        for n in [
            "CELossMSE",
            "CELossMSEDict",
            "CELossNLL",
            "CELossLatent",
            "CELossKLDUniformGaussian",
            "CELossKLDGaussianMixture",
            "CELossBondDeviation",
            "CELossSteric",
            "CELossDeepTICA",
        ]
    },
    # metrics (6)
    **{
        ("metrics", n): _build_metric(n)
        for n in ["MAE", "CEMetricMAE", "MAE_DICT", "CEMetricMAEDict", "KLD", "CEMetricKLD"]
    },
    # models (14)
    **{
        ("models", n): _build_model(n)
        for n in [
            "AE",
            "sAE",
            "VAE",
            "sVAE",
            "DVAE",
            "sDVAE",
            "EDVAE",
            "DeepTICA",
            "VDeepTICA",
            "BGE",
            "PCA",
            "PCAEncoder",
            "ICA",
            "ICAEncoder",
            "TICA",
            "TICAEncoder",
        ]
    },
    # dataanalysers (2)
    **{("dataanalysers", n): _build_dataanalyser(n) for n in ["SIMPLE", "GRAPH"]},
    # testplotters (9)
    **{
        ("testplotters", n): _build_testplotter(n)
        for n in [
            "SimplePlotter",
            "LatentCorrelationsPlotter",
            "DisentanglementPlotter",
            "DisentanglementBetaMetric",
            "DisentanglementDCIMetric",
            "DisentanglementFactorMetric",
            "DisentanglementMIGMetric",
            "DisentanglementModularityMetric",
            "DisentanglementSAPMetric",
        ]
    },
}


def all_registered_for_kind(kind: str) -> List[str]:
    """Return sorted registered names belonging to ``collective_encoder`` for ``kind``."""
    import collective_encoder  # noqa: F401  # ensure built-in registrations are populated

    names = []
    for name in sorted(registry.available(kind)):
        entry = registry._REGISTRY[kind][name]
        source = entry[0] if isinstance(entry, tuple) else getattr(entry, "__module__", "")
        if isinstance(source, str) and source.startswith("collective_encoder"):
            names.append(name)
    return names


def build_plugin_context(
    kind: str,
    name: str,
    tmp_path: Path,
    fixtures: Dict[str, Any],
) -> PluginContractContext:
    """Invoke the registered contract factory for ``(kind, name)``."""
    key = (kind, name)
    if key not in CONTRACT_FACTORIES:
        raise KeyError(
            f"No contract factory registered in tests/contracts/factories.py for {key}. "
            f"Add a factory entry whenever registering a new plugin."
        )
    return CONTRACT_FACTORIES[key](tmp_path, fixtures)
