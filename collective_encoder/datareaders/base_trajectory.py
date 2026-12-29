import logging
import os
from abc import ABC
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Tuple

import ase
import MDAnalysis.transformations as trans
import numpy as np
import torch
from MDAnalysis.exceptions import NoDataError
from tqdm import tqdm

from collective_encoder.common.registry import get_module
from collective_encoder.datalabelers.base import BaseLabeler
from collective_encoder.datareaders.base import BaseDataReader


def collate_frame_label_dicts(
    frame_dicts: List[Dict[str, Any]],
    default_keys: List[str] = None,
) -> Dict[str, torch.Tensor]:
    """
    Zero-pad varying-length per-frame label dictionaries and convert each key
    into a single 2-D :class:`torch.Tensor` of shape ``(n_frames, max_len_key)``.

    Parameters
    ----------
    frame_dicts : list of dict of str to numpy.ndarray
        Per-frame dictionaries returned by ``labeler.compute()``.
    default_keys : list of str, optional
        Fallback keys to use when ``frame_dicts`` is empty.

    Returns
    -------
    dict of str to torch.Tensor
        Dictionary mapping each label key to a zero-padded 2-D tensor of shape
        ``(n_frames, max_len_key)`` with ``dtype=TENSOR_PRECISION``.
    """
    target_dtype = torch.get_default_dtype()
    n_frames = len(frame_dicts)
    if n_frames == 0:
        keys = list(default_keys or [])
        return {k: torch.zeros((0, 0), dtype=target_dtype) for k in keys}

    all_keys: List[str] = []
    for d in frame_dicts:
        if isinstance(d, dict):
            for k in d.keys():
                if k not in all_keys:
                    all_keys.append(k)

    out: Dict[str, torch.Tensor] = {}
    for k in all_keys:
        arrays = [
            np.asarray(d[k], dtype=float).reshape(-1) if (isinstance(d, dict) and k in d) else np.empty((0,), dtype=float)
            for d in frame_dicts
        ]
        max_len = max((a.size for a in arrays), default=0)
        padded = torch.zeros((n_frames, max_len), dtype=target_dtype)
        for i, a in enumerate(arrays):
            if a.size > 0:
                padded[i, : a.size] = torch.as_tensor(a, dtype=target_dtype)
        out[k] = padded
    return out


def _read_and_label_with_slots(args):
    """
    Worker function that reads a chunk of frame sequences from a copied Universe
    and records each surviving frame's original slot index within ``seqs``.

    Parameters
    ----------
    args : tuple
        Seven-element tuple ``(worker_id, u_copy, selection, atns, at_elements,
        seqs, labeler)``.

    Returns
    -------
    tuple
        Four-element tuple ``(mol_traj, labels, failed_indices, slot_indices)``.
    """
    worker_id, u_copy, selection, atns, at_elements, seqs, labeler = args

    mol = u_copy.select_atoms(selection)

    verbose = worker_id == 0  # Only the main process shows progress bars and logs
    if not verbose:
        labeler.verbose = False
    labeler.reinitialize(universe = u_copy)  # Re-initialize labeler with the copied Universe
    # Cache residue/atom-name info once — constant across all frames
    try:
        residues = np.array([str(r.residue.resname) for r in mol.atoms])
    except NoDataError:
        residues = np.array(['UNK'] * mol.n_atoms)
    try:
        resids = np.array([r.residue.resid for r in mol.atoms])
    except NoDataError:
        resids = np.array([0] * mol.n_atoms)
    try:
        atomnames = np.array([str(a.name) for a in mol.atoms])
    except NoDataError:
        atomnames = np.array(at_elements)

    cell = mol.dimensions[:3].copy() if mol.dimensions is not None else np.zeros(3)
    periodic = not np.all(cell == 0)

    # Re-apply the same transformations to the copied Universe since they are not shared.
    transforms = []
    if periodic:
        transforms.append(trans.unwrap(mol))
    transforms.append(trans.center_in_box(mol, center='geometry', point=[0.0,0.0,0.0], wrap=False))

    mol_traj, labels, failed_indices = [], [], []
    slot_indices: List[int] = []
    for local_slot, idx in enumerate(
        tqdm(
            seqs,
            position=worker_id,
            desc=f"Worker {worker_id}",
            leave=False,
            disable=not verbose,
            dynamic_ncols=True,
        )
    ):
        try:
            u_copy.trajectory[idx]
        except OSError:
            failed_indices.append(idx)
            continue

        frame_cell = (
            mol.dimensions.copy()
            if mol.dimensions is not None
            else np.zeros(6)
        )
        frame_periodic = not np.all(frame_cell[:3] == 0)

        for f in transforms:
            f(u_copy.trajectory.ts)

        structure = ase.Atoms(
            numbers=atns,
            positions=mol.atoms.positions.copy(),
            cell=frame_cell if frame_periodic else np.zeros(3),
            pbc=frame_periodic,
        )
        structure.set_array('residuenames', residues)
        structure.set_array('residuenumbers', resids)
        structure.set_array('atomtypes', atomnames)
        labels.append(labeler.compute([idx]))
        mol_traj.append(structure)
        slot_indices.append(local_slot)

    return mol_traj, labels, failed_indices, slot_indices


def _read_and_label(args):
    """Read and label trajectory frames, returning ``(mol_traj, labels, failed_indices)``."""
    mol_traj, labels, failed_indices, _ = _read_and_label_with_slots(args)
    return mol_traj, labels, failed_indices

class TrajectoryReaderBase(BaseDataReader, ABC):
    """
    Abstract base class for trajectory readers.

    Provides common MDAnalysis functionality for selecting atoms,
    unwrapping trajectories, and extracting topological data (elements,
    atomic numbers, bonds) for downstream models.

    Parameters
    ----------
    args : dict, optional
        Dictionary of configuration options. Optional keys include those from
        :class:`BaseDataReader` as well as:
        - ``selection`` (str, optional): MDAnalysis atom selection string.
          Defaults to ``"all"``.
        - ``type_to_elements`` (dict, optional): Mapping from atom types to
          element symbols used when element metadata is absent.
        - ``parallel`` (bool, optional): Whether to read frames in parallel
          using multiprocessing. Defaults to ``True``.
    **kwargs : dict
        Additional keyword arguments forwarded to :class:`BaseDataReader`.
    """
    _COMPATIBLE_LABELERS  = BaseDataReader._COMPATIBLE_LABELERS + [
        "COORDINATION",
        "DISTANCE",
        "DIHEDRAL",
        "TOPOLOGY",
        "STRUCTURE_FACTOR",
        "STATIC_STRUCTURE_FACTOR",
        "DEBYE_STRUCTURE_FACTOR",
        "STEINHARDT_ORDER_PARAMETER",
        "STEINHARDT",
    ]

    _OPTIONAL_ARGS = BaseDataReader._OPTIONAL_ARGS | {
        'selection': "all",
        'type_to_elements': None,
        'parallel': True,
    }

    def __init__(self, args: Dict[str, Any] = None, **kwargs):
        """
        Initialize the trajectory reader and set MDAnalysis logging to WARNING.

        Parameters
        ----------
        args : dict, optional
            Configuration dictionary forwarded to :class:`BaseDataReader`.
        **kwargs : dict
            Additional keyword arguments forwarded to :class:`BaseDataReader`.
        """
        logging.getLogger("MDAnalysis").setLevel(logging.WARNING)
        super().__init__(args=args, **kwargs)

    def read(
        self,
        indices: List[List[int]],
        labeler_type: str = "DUMMY",
        labeler_args: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Tuple[Tuple[List[ase.Atoms], ...], Tuple[Any, ...]]:
        if labeler_type in (None, "Dummy"):
            labeler_type = "DUMMY"
        if labeler_args is None:
            labeler_args = {}

        labeler = self.initialize_labeler(
            labeler_type=labeler_type,
            labeler_args=labeler_args,
        )
        self.label_list = labeler.get_label_names()
        self.log_debug(
            f"Initialized labeler '{labeler_type}' with args={labeler_args} -> "
            f"label_names={self.label_list}"
        )

        self.log_msg("Reading trajectories...")

        # Apply processors to prepare sequences
        prepared_indices = []
        for s_idx, seq in enumerate(indices):
            raw_list = [int(x) for x in seq]
            self.log_debug(
                f"Split/sequence {s_idx}: raw requested indices ({len(raw_list)}): {raw_list}"
            )
            processed_seq = seq
            for processor in self.processors:
                processed_seq = processor.prepare_seq(processed_seq)
            proc_list = [int(x) for x in processed_seq]
            if len(self.processors) > 0:
                self.log_debug(
                    f"Split/sequence {s_idx}: processor-expanded indices ({len(proc_list)}): {proc_list}"
                )
            prepared_indices.append(processed_seq)

        trajs, labels = (), ()
        self.last_split_frame_positions: List[np.ndarray] = []
        for seq_idx, index_list in enumerate(tqdm(prepared_indices,
                               position=0,
                               disable=not self.verbose,
                               leave=True,
                               desc="Processing sequences",
                               dynamic_ncols=True)):

            if len(index_list) == 0:
                self.log_debug(f"Split/sequence {seq_idx} is empty; skipping read.")
                traj, label, failed, surviving_slots = [], [], [], []
            elif not self.parallel or len(index_list) < 8:  # Threshold for parallel processing
                # Sequential read
                args = (0, self.u, self.selection, self.atns,
                        self.at_elements, index_list, labeler)
                self.log_debug(
                    f"Reading sequence {seq_idx} sequentially ({len(index_list)} frames): "
                    f"{[int(x) for x in index_list]}"
                )
                traj, label, failed, surviving_slots = _read_and_label_with_slots(args)
            else:
                # Parallel read
                n_workers = min(16, os.cpu_count() or 1, max(1, len(index_list)))
                chunks = [index_list[i::n_workers] for i in range(n_workers)]
                self.log_debug(
                    f"Reading sequence {seq_idx} in parallel across {n_workers} workers "
                    f"({len(index_list)} total frames): {[int(x) for x in index_list]}"
                )
                for w_i, w_chunk in enumerate(chunks):
                    self.log_debug(
                        f"Sequence {seq_idx} worker {w_i + 1} indices ({len(w_chunk)}): "
                        f"{[int(x) for x in w_chunk]}"
                    )

                args = [
                    (i+1, self.u.copy(), self.selection, self.atns,
                     self.at_elements, chunk, labeler)
                    for i, chunk in enumerate(chunks)
                ]

                with Pool(processes=len(args)) as pool:
                    chunk_results = pool.map(_read_and_label_with_slots, args)

                # Reassemble results into exact original slots
                n_seqs = len(index_list)
                traj_slots = [None] * n_seqs
                label_slots = [None] * n_seqs
                failed = []
                eff_workers = len(args)
                for worker_idx, result in enumerate(chunk_results):
                    w_traj, w_lbl, w_failed, w_slots = result
                    failed.extend(w_failed)
                    for local_slot, read_traj, read_label in zip(w_slots, w_traj, w_lbl):
                        original_idx = worker_idx + local_slot * eff_workers
                        traj_slots[original_idx] = read_traj
                        label_slots[original_idx] = read_label
                surviving_slots = [
                    idx for idx, item in enumerate(traj_slots) if item is not None
                ]
                traj = [traj_slots[idx] for idx in surviving_slots]
                label = [label_slots[idx] for idx in surviving_slots]

            self._validate_traj_length(
                indices=index_list,
                read_indices=traj,
                failed_indices=failed,
                idx=seq_idx,
            )

            # Apply post-processors and track surviving pre-filter frame positions
            # (preserving original slot gaps from any dropped/unreadable frames).
            split_positions = np.asarray(surviving_slots, dtype=int)
            for processor in self.processors:
                if (
                    hasattr(processor, "should_apply_to_split")
                    and not processor.should_apply_to_split(seq_idx)
                ):
                    continue
                traj, label = processor.postprocess_seq(traj, label)
                mask = getattr(processor, "last_mask", None)
                if mask is not None and len(mask) == len(split_positions):
                    split_positions = split_positions[np.asarray(mask, dtype=bool)]
                elif len(traj) != len(split_positions):
                    split_positions = np.arange(len(traj), dtype=int)
            self.last_split_frame_positions.append(split_positions)

            if isinstance(label, list) and (len(label) == 0 or isinstance(label[0], dict)):
                label = collate_frame_label_dicts(label, self.label_list)

            if isinstance(label, dict):
                self.log_debug(
                    f"Sequence {seq_idx}: read {len(traj)} structures, failed={failed}, "
                    f"collated label shapes={ {k: tuple(v.shape) for k, v in label.items()} }"
                )
            else:
                self.log_debug(
                    f"Sequence {seq_idx}: read {len(traj)} structures, failed={failed}"
                )

            trajs += (traj,)
            labels += (label,)

        self.log_msg("Finished reading trajectories.")
        return trajs, labels

    def read_trajectory(
        self,
        indices: List[List[int]],
        labeler_type: str = "DUMMY",
        labeler_args: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Tuple[List[ase.Atoms], ...], Tuple[Any, ...]]:
        """
        Backward-compatible alias for :meth:`read`.

        Parameters
        ----------
        indices : list of list of int
            List of index sequences to read (e.g. for train, val, test splits).
        labeler_type : str, optional
            Type of labeler to use, by default ``"DUMMY"``.
        labeler_args : dict, optional
            Arguments for the labeler.

        Returns
        -------
        tuple
            A 2-tuple ``(trajs, labels)`` returned by :meth:`read`.
        """
        return self.read(
            indices=indices,
            labeler_type=labeler_type,
            labeler_args=labeler_args,
        )

    def _inject_selection_into_labeler_args(
        self,
        labeler_type: str,
        labeler_args: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Propagate ``self.selection`` to labelers that accept ``selection``.

        Injects ``self.selection`` into ``labeler_args`` when the target labeler
        declares ``selection`` in ``_OPTIONAL_ARGS`` and no explicit selection
        was provided, recursively handling child labelers inside ``CONCAT``.

        Parameters
        ----------
        labeler_type : str
            Registered identifier of the labeler.
        labeler_args : dict, optional
            Configuration dictionary for the labeler.

        Returns
        -------
        dict
            Copy of ``labeler_args`` with ``selection`` populated where applicable.
        """
        resolved_args = dict(labeler_args or {})
        labeler_cls = get_module("datalabelers", labeler_type)
        if (
            "selection" in getattr(labeler_cls, "_OPTIONAL_ARGS", {})
            and "selection" not in resolved_args
        ):
            resolved_args["selection"] = self.selection

        if labeler_type == "CONCAT" and "labelers" in resolved_args:
            new_children = []
            for child_cfg in resolved_args["labelers"]:
                if isinstance(child_cfg, dict) and (
                    "labeler_type" in child_cfg or "type" in child_cfg
                ):
                    c_type = child_cfg.get("labeler_type") or child_cfg.get("type")
                    raw_c_args = (
                        child_cfg.get("labeler_args")
                        if "labeler_args" in child_cfg
                        else child_cfg.get("args")
                    )
                    c_args = self._inject_selection_into_labeler_args(
                        c_type, raw_c_args
                    )
                    updated_child = dict(child_cfg)
                    if "labeler_args" in updated_child or "type" not in updated_child:
                        updated_child["labeler_args"] = c_args
                    else:
                        updated_child["args"] = c_args
                    new_children.append(updated_child)
                else:
                    new_children.append(child_cfg)
            resolved_args["labelers"] = new_children
        return resolved_args

    def _initialize_labeler(self,
                          labeler_type: str,
                          labeler_args: dict) -> BaseLabeler:
        """
        Instantiate the labeler for this trajectory reader using ``self.u``.

        Injects ``self.selection`` into compatible labeler arguments before
        constructing the labeler instance with the reader's MDAnalysis universe.

        Parameters
        ----------
        labeler_type : str
            Registered identifier of the labeler to instantiate.
        labeler_args : dict
            Configuration arguments for the labeler.

        Returns
        -------
        BaseLabeler
            Initialized labeler bound to ``self.u``.
        """
        labeler_cls = get_module("datalabelers", labeler_type)
        resolved_args = self._inject_selection_into_labeler_args(
            labeler_type, labeler_args
        )
        return labeler_cls(universe=self.u, args=resolved_args, **self.get_run_args())

    def get_total_frames(self) -> int:
        """
        Get the total number of raw frames in the loaded MDAnalysis trajectory.

        Returns
        -------
        int
            Total number of frames in ``self.u.trajectory`` (or the cached
            frame count if :meth:`release_memory` has been called).
        """
        u = getattr(self, "u", None)
        if u is not None:
            self._total_frames = len(u.trajectory)
            return self._total_frames
        return int(getattr(self, "_total_frames", 0))

    def release_memory(self) -> None:
        u = getattr(self, "u", None)
        if u is not None:
            try:
                self._total_frames = len(u.trajectory)
            except Exception:
                pass
            try:
                if hasattr(u, "trajectory") and hasattr(u.trajectory, "close"):
                    u.trajectory.close()
            except Exception:
                pass
        self.u = None
        self.mol = None
        self.log_debug(
            f"Released MDAnalysis Universe and AtomGroup from {type(self).__name__} "
            f"(cached total_frames={getattr(self, '_total_frames', 0)})."
        )

    def get_atomic_numbers(self) -> List[int]:
        """
        Get the extracted atomic numbers.

        Returns
        -------
        list of int
            List of atomic numbers for selected atoms.
        """
        return self.atns

    def get_element_symbols(self) -> List[str]:
        """
        Get the extracted element symbols.

        Returns
        -------
        list of str
            List of element symbols for selected atoms.
        """
        return self.at_elements

    def get_atom_ids(self) -> List[int]:
        """
        Get the original atom IDs.

        Returns
        -------
        list of int
            List of 1-indexed atom IDs from the topology.
        """
        return self.atm_ids

    def get_bonds(self) -> List[Tuple[int, int]]:
        """
        Get the bond connectivity for selected atoms.

        Returns
        -------
        list of tuple
            List of (atom_i, atom_j) index pairs.
        """
        return self.bonds

    def select_atoms(self):
        """
        Select atoms from the MDAnalysis universe based on `self.selection`.

        Raises
        ------
        ValueError
            If the selection string is invalid or matches zero atoms.
        """
        try:
            mol = self.u.select_atoms(self.selection)
        except Exception as e:
            raise ValueError(f"Selection {self.selection} is not valid: {e}")
        if mol.n_atoms == 0:
            raise ValueError(f"Selection {self.selection} does not match any atoms in the trajectory")
        self.mol = mol
        self.log_debug(
            f"Atom selection '{self.selection}' matched {mol.n_atoms}/{self.u.atoms.n_atoms} atoms; "
            f"0-based indices={mol.atoms.indices.tolist()}"
        )

    def _add_default_transforms(self, universe, mol):
        """
        Add default transformations (unwrapping, centering) to the universe.

        Parameters
        ----------
        universe : MDAnalysis.Universe
            The MDAnalysis universe.
        mol : MDAnalysis.AtomGroup
            The selected atom group used for centering.

        Returns
        -------
        MDAnalysis.Universe
            The modified universe object.
        """
        transforms = [trans.unwrap(mol),
                      trans.center_in_box(mol, center='geometry', point=[0.0,0.0,0.0], wrap=False)]
        universe.trajectory.add_transformations(*transforms)
        return universe

    def _extract_topology_info(self):
        """
        Extract atomic numbers, elements, atom ids, and bonds from the MDAnalysis atom group.
        """
        self._extract_elements()
        self._extract_atomic_numbers()
        self._extract_atom_ids()
        self._extract_bonds()

        self.ce_log_dict("Extracted topology: ", {
            "Number of atoms": len(self.atns),
            "Number of bonds": len(self.bonds),
            "Element Counts": {
                a: self.at_elements.count(a) for a in set(self.at_elements)
            }
        })

    def _extract_elements(self):
        """
        Extract atomic elements from the MDAnalysis atom group.

        Falls back to ``self.type_to_elements`` if MDAnalysis cannot deduce them.

        Raises
        ------
        ValueError
            If atom elements are missing from the trajectory and
            ``self.type_to_elements`` is ``None``.
        """
        try:
            at_elements = [at.element for at in self.mol]
        except NoDataError:
            if self.type_to_elements is None:
                raise ValueError("Atom elements not found in trajectory. Please provide type_to_elements mapping.")
            at_types = self.mol.types
            at_elements = [self.type_to_elements[at] for at in at_types]
            # Add elements information back to the universe
            try:
                if hasattr(self.u.atoms, "types"):
                    all_elements = [self.type_to_elements.get(t, t) for t in self.u.atoms.types]
                    self.u.add_TopologyAttr("elements", all_elements)
            except Exception as e:
                self.log_warn(f"Could not add elements information to the universe: {e}",)
        self.at_elements = at_elements

    def _extract_atomic_numbers(self):
        """
        Get atomic numbers derived from elements.
        """
        from ase.data import atomic_numbers
        at_numbers = [atomic_numbers[el] for el in self.at_elements]
        self.atns = at_numbers

    def _extract_atom_ids(self):
        """
        Get 1-based atom IDs from the MDAnalysis atom group.
        """
        raw_ids = [int(at.id) for at in self.mol.atoms]
        if raw_ids and min(raw_ids) == 0:
            atm_ids = [i + 1 for i in raw_ids]
        else:
            atm_ids = raw_ids
        self.atm_ids = atm_ids

    def _extract_bonds(self):
        """
        Get bonds from the MDAnalysis atom group and remap indices relative to the selection.
        """
        bonds = self.mol.get_connections('bonds', outside=False).indices
        index_map = {int(idx): pos for pos, idx in enumerate(self.mol.atoms.indices)}
        for i in range(len(bonds)): # remap to mol atoms indices (without hydrogens)
            bonds[i] = (index_map[int(bonds[i][0])], index_map[int(bonds[i][1])])
        self.bonds = bonds
