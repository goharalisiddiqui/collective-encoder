import os
import tarfile
import urllib.request
import zipfile
from abc import ABC, abstractmethod
from multiprocessing import Pool
from typing import Any, Dict, List, Optional, Tuple

import ase
import MDAnalysis as mda
import numpy as np
import torch
from tqdm import tqdm

from collective_encoder.common.registry import get_module
from collective_encoder.datalabelers.base import BaseLabeler
from collective_encoder.datareaders.base_trajectory import (
    TrajectoryReaderBase,
    _read_and_label_with_slots,
    collate_frame_label_dicts,
)


def _build_atoms_fast_worker(args: Tuple[Any, ...]) -> List[ase.Atoms]:
    """
    Build a list of :class:`ase.Atoms` objects from a pre-centered NumPy
    positions array without stepping through an MDAnalysis trajectory.

    Parameters
    ----------
    args : tuple
        Ten-element tuple ``(positions_chunk, atns, residues, resids,
        atomnames, cell, periodic, bonds, mol_name, mol_idx)``.

    Returns
    -------
    list of ase.Atoms
        Constructed molecular structures with matching atom arrays and metadata.
    """
    (
        positions_chunk,
        atns,
        residues,
        resids,
        atomnames,
        cell,
        periodic,
        bonds,
        mol_name,
        mol_idx,
    ) = args
    structs: List[ase.Atoms] = []
    for pos in positions_chunk:
        structure = ase.Atoms(
            numbers=atns,
            positions=pos,
            cell=cell,
            pbc=periodic,
        )
        structure.set_array("residuenames", residues)
        structure.set_array("residuenumbers", resids)
        structure.set_array("atomtypes", atomnames)
        structure.info["bonds"] = bonds
        structure.info["molecule_name"] = mol_name
        structure.info["molecule_idx"] = mol_idx
        structs.append(structure)
    return structs

class ExternalDatasetReaderBase(TrajectoryReaderBase, ABC):
    """
    Base class for downloading and reading array-based trajectory datasets.

    This class handles downloading datasets (including archives like `.tar.bz2`),
    extracting atomic numbers and coordinates, constructing an in-memory MDAnalysis
    Universe, and exposing pre-computed labels via
    :class:`~collective_encoder.datalabelers.from_external.FromExternalLabeler`.

    Parameters
    ----------
    args : dict, optional
        Dictionary of configuration options. Valid keys include:
        - ``data_dir`` (str, optional): The directory where data should be downloaded.
          Defaults to ``./data/<dataset_name>``.
        - ``parallel`` (bool, optional): Whether to use multiprocessing.
    kwargs : dict
        Additional arguments forwarded to `TrajectoryReaderBase`.
    """
    _COMPATIBLE_LABELERS = TrajectoryReaderBase._COMPATIBLE_LABELERS + [
        "FROM_EXTERNAL"
    ]
    _IDENTIFIER = None  # To be defined by subclasses

    _OPTIONAL_ARGS = TrajectoryReaderBase._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        'data_dir': None,
    })

    def __init__(self, args: Dict[str, Any] = None, **kwargs):
        super().__init__(args=args, **kwargs)

        self._validate_molecule()
        self._setup_data_dir()
        self._download_and_load()
        self.select_atoms()
        self._extract_topology_info()

    @abstractmethod
    def _validate_molecule(self):
        """
        Validate the molecule name. To be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement _validate_molecule")

    @abstractmethod
    def _get_download_url(self) -> str:
        """
        Get the download URL for the requested molecule or archive. To be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement _get_download_url")

    def _get_download_urls(self) -> List[str]:
        """
        Return the download URL(s) corresponding to :meth:`_get_target_filepaths`.

        Defaults to repeating :meth:`_get_download_url` for every target file.
        Subclasses with per-molecule direct downloads can override this method.
        """
        filepaths = self._get_target_filepaths()
        url = self._get_download_url()
        return [url] * len(filepaths)

    def _get_target_filepath(self) -> str:
        """
        Return the local path to the target .npz data file.
        Subclasses can override this to point inside extracted archive directories.
        """
        url = self._get_download_url()
        filename = url.split('/')[-1]
        return os.path.join(self.data_dir, filename)

    def _get_target_filepaths(self) -> List[str]:
        """
        Return the local paths to all configured target .npz data files.
        """
        return [self._get_target_filepath()]

    def _setup_data_dir(self):
        """
        Set up the local directory for caching dataset files.
        Uses a stable directory without generating numbered run dirs.
        """
        if self.data_dir is None:
            self._create_dir("md17_data",
                             var_name="data_dir",
                             use_existing=True,
                             in_exec_dir=True)
        else:
            self._create_dir(self.data_dir,
                             var_name="data_dir",
                             use_existing=True,
                             base_type="absolute")
        self.log_debug(f"Resolved external dataset cache directory: {self.data_dir}")


    def _download_file(self, url: str, destination: str):
        """
        Download a file over HTTP using a custom User-Agent and streaming chunks.
        """
        self.log_msg(f"Downloading {os.path.basename(destination)} from {url}...")
        dest_dir = os.path.dirname(os.path.abspath(destination))
        if dest_dir:
            os.makedirs(dest_dir, exist_ok=True)
        tmp_destination = destination + ".tmp"
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (collective-encoder)"}
            )
            with urllib.request.urlopen(req) as resp, open(tmp_destination, "wb") as out_f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
            os.replace(tmp_destination, destination)
            self.log_msg(f"Download complete: {destination}")
        except Exception as e:
            if os.path.exists(tmp_destination):
                os.remove(tmp_destination)
            self.raise_error(f"Failed to download dataset from {url}: {e}")

    def _extract_archive(self, archive_path: str, extract_dir: str):
        """
        Extract an archive (.tar.bz2, .tar.gz, .tar, .zip) into extract_dir.
        """
        self.log_msg(f"Extracting {archive_path} to {extract_dir}...")
        try:
            if archive_path.endswith((".tar.bz2", ".tbz2", ".tar.gz", ".tgz", ".tar")):
                with tarfile.open(archive_path, "r:*") as tar:
                    if hasattr(tarfile, 'data_filter'):
                        tar.extractall(path=extract_dir, filter='data')
                    else:
                        tar.extractall(path=extract_dir)
            elif archive_path.endswith(".zip"):
                with zipfile.ZipFile(archive_path, "r") as zf:
                    zf.extractall(path=extract_dir)
            else:
                self.raise_error(f"Unsupported archive format: {archive_path}")
            self.log_msg("Extraction complete.")
        except Exception as e:
            self.raise_error(f"Failed to extract archive {archive_path}: {e}")

    def _download_and_load(self):
        """
        Ensure all dataset files exist (downloading and uncompressing once if necessary),
        load them into numpy, and construct the in-memory MDAnalysis Universe(s).
        """
        filepaths = self._get_target_filepaths()
        if any(not os.path.exists(fp) for fp in filepaths):
            url = self._get_download_url()
            url_filename = url.split('/')[-1]
            archive_path = os.path.join(self.data_dir, url_filename)
            is_archive = url_filename.endswith((".tar.bz2", ".tbz2", ".tar.gz", ".tgz", ".tar", ".zip"))

            if is_archive:
                if not os.path.exists(archive_path):
                    self._download_file(url, archive_path)
                self._extract_archive(archive_path, self.data_dir)
            else:
                urls = self._get_download_urls()
                for fp, fp_url in zip(filepaths, urls):
                    if not os.path.exists(fp):
                        self._download_file(fp_url, fp)

            filepaths = self._get_target_filepaths()
            for fp in filepaths:
                if not os.path.exists(fp):
                    self.raise_error(f"Target data file '{fp}' not found after downloading/extracting from {url}.")

        mol_names = getattr(self, "molecule_names", None)
        if mol_names is None:
            raw_name = getattr(self, "molecule_name", "molecule")
            mol_names = [raw_name] if isinstance(raw_name, str) else list(raw_name)

        self.molecules_data: List[Dict[str, Any]] = []
        self.raw_data_list: List[Dict[str, Any]] = []
        self.universes: List[mda.Universe] = []

        for mol_name, filepath in zip(mol_names, filepaths):
            self.log_msg(f"Using cached dataset for '{mol_name}': {filepath}")
            try:
                with np.load(filepath) as data:
                    raw_data = {k: data[k] for k in data.files}
            except Exception as e:
                self.raise_error(f"Failed to load .npz file {filepath}: {e}")
            self.log_debug(
                f"Loaded .npz for '{mol_name}' ({filepath}) with keys and shapes: "
                f"{ {k: getattr(v, 'shape', None) for k, v in raw_data.items()} }"
            )

            u = self._construct_universe_from_raw(raw_data, mol_name=mol_name)
            self.raw_data_list.append(raw_data)
            self.universes.append(u)
            self.molecules_data.append({
                "name": mol_name,
                "filepath": filepath,
                "raw_data": raw_data,
                "u": u,
                "n_frames": len(u.trajectory),
            })

        # Keep single-molecule attributes pointing to the first molecule for compatibility
        self.raw_data = self.raw_data_list[0]
        self.u = self.universes[0]

    def _construct_universe_from_raw(
        self, raw_data: Dict[str, Any], mol_name: str = ""
    ) -> mda.Universe:
        """
        Construct an empty MDAnalysis Universe and populate it with coordinates
        and atomic numbers from ``raw_data``.
        Looks for coordinates in 'coords' (or 'R') and atomic numbers in 'nuclear_charges' (or 'z').
        """
        coords = None
        for k in ('coords', 'R'):
            if k in raw_data:
                coords = raw_data[k]
                break
        if coords is None:
            self.raise_error("Dataset must contain coordinates under 'coords' or 'R'.")

        atomic_numbers = None
        for k in ('nuclear_charges', 'z'):
            if k in raw_data:
                atomic_numbers = raw_data[k]
                break
        if atomic_numbers is None:
            self.raise_error("Dataset must contain atomic numbers under 'nuclear_charges' or 'z'.")

        n_frames = coords.shape[0]
        n_atoms = coords.shape[1]

        label = f" for '{mol_name}'" if mol_name else ""
        self.log_msg(f"Constructing in-memory Universe{label} with {n_frames} frames and {n_atoms} atoms.")

        u = mda.Universe.empty(n_atoms,
                               n_residues=1,
                               atom_resindex=[0]*n_atoms,
                               residue_segindex=[0],
                               trajectory=True)

        from ase.data import chemical_symbols
        elements = [chemical_symbols[z] for z in atomic_numbers]

        u.add_TopologyAttr('name', elements)
        u.add_TopologyAttr('type', elements)
        u.add_TopologyAttr('element', elements)
        u.add_TopologyAttr('atomnum', atomic_numbers)
        u.add_TopologyAttr('id', list(range(1, n_atoms + 1)))
        u.add_TopologyAttr('resname', ['UNK'])
        u.add_TopologyAttr('resid', [1])
        u.add_TopologyAttr('segid', ['SYSTEM'])

        u.load_new(coords, format="MEMORY")
        u.atoms.guess_bonds()
        return u

    def _construct_universe(self):
        """
        Backward-compatible helper to construct ``self.u`` from ``self.raw_data``.
        """
        self.u = self._construct_universe_from_raw(self.raw_data)

    def select_atoms(self):
        """
        Select atoms from each molecule's MDAnalysis universe based on ``self.selection``.
        """
        for m in self.molecules_data:
            self.u = m["u"]
            super().select_atoms()
            m["mol"] = self.mol
        self.u = self.universes[0]
        self.mol = self.molecules_data[0]["mol"]

    def _extract_topology_info(self):
        """
        Extract atomic numbers, elements, atom IDs, and bonds for each loaded molecule.
        """
        for m in self.molecules_data:
            self.u = m["u"]
            self.mol = m["mol"]
            super()._extract_topology_info()
            m["at_elements"] = self.at_elements
            m["atns"] = self.atns
            m["atm_ids"] = self.atm_ids
            m["bonds"] = self.bonds
            self.log_debug(
                f"Topology for '{m['name']}': n_atoms={len(self.atns)}, "
                f"elements={self.at_elements}, atns={self.atns}, "
                f"atom_ids={self.atm_ids}, bonds={self.bonds}"
            )

        self.u = self.universes[0]
        self.mol = self.molecules_data[0]["mol"]

        if len(self.molecules_data) == 1:
            m0 = self.molecules_data[0]
            self.at_elements = m0["at_elements"]
            self.atns = m0["atns"]
            self.atm_ids = m0["atm_ids"]
            self.bonds = m0["bonds"]
        else:
            self.at_elements = [m["at_elements"] for m in self.molecules_data]
            self.atns = [m["atns"] for m in self.molecules_data]
            self.atm_ids = [m["atm_ids"] for m in self.molecules_data]
            self.bonds = [m["bonds"] for m in self.molecules_data]

    def get_total_frames(self) -> int:
        """
        Return the total number of frames across all loaded molecules.
        """
        return sum(m["n_frames"] for m in self.molecules_data)

    def get_total_datapoints(self) -> int:
        """
        Return the total number of valid datapoints across all loaded molecules,
        applying processor datapoint adjustments independently per molecule.

        Returns
        -------
        int
            Total valid datapoint count across all configured molecules.
        """
        total = 0
        for m in self.molecules_data:
            mol_total = int(m["n_frames"])
            for processor in self.get_processors():
                mol_total = processor.adjust_total_datapoints(mol_total)
            total += max(0, mol_total)
        return total

    def release_memory(self) -> None:
        super().release_memory()
        self.raw_data = None
        if hasattr(self, "raw_data_list"):
            self.raw_data_list = []
        if hasattr(self, "universes"):
            for u in self.universes:
                try:
                    if u is not None and hasattr(u, "trajectory") and hasattr(u.trajectory, "close"):
                        u.trajectory.close()
                except Exception:
                    pass
            self.universes = []
        if hasattr(self, "molecules_data"):
            for m in self.molecules_data:
                u = m.get("u", None)
                if u is not None:
                    try:
                        if hasattr(u, "trajectory") and hasattr(u.trajectory, "close"):
                            u.trajectory.close()
                    except Exception:
                        pass
                m["raw_data"] = None
                m["u"] = None
                m["mol"] = None
        self.log_debug(
            f"Released external dataset raw arrays and Universes from {type(self).__name__}."
        )

    def _initialize_labeler(self,
                          labeler_type: str,
                          labeler_args: dict,
                          raw_data: Optional[Dict[str, Any]] = None,
                          universe: Optional[mda.Universe] = None) -> BaseLabeler:
        """
        Instantiate the labeler for this external dataset reader, passing the dataset.
        """
        labeler_cls = get_module("datalabelers", labeler_type)
        run_args = self.get_run_args().copy()
        run_args.pop("dataset", None)
        run_args.pop("universe", None)
        ds = raw_data if raw_data is not None else self.raw_data
        u = universe if universe is not None else self.u
        resolved_args = self._inject_selection_into_labeler_args(
            labeler_type, labeler_args
        )
        return labeler_cls(dataset=ds,
                           universe=u,
                           args=resolved_args,
                           **run_args)

    def _get_processor_sequence_span(self) -> int:
        """
        Return the frame span required by configured processors for a single start index.
        """
        probe = [0]
        for processor in self.processors:
            probe = processor.prepare_seq(probe)
        if not probe:
            return 1
        return max(probe) - min(probe) + 1

    @staticmethod
    def _get_mol_coords_array(mol_info: Dict[str, Any]) -> Optional[np.ndarray]:
        """
        Return the raw NumPy coordinate array ``(n_frames, n_atoms, 3)`` from
        ``mol_info['raw_data']`` when present, otherwise ``None``.

        Parameters
        ----------
        mol_info : dict
            Molecule metadata dictionary from ``self.molecules_data``.

        Returns
        -------
        numpy.ndarray or None
            Coordinate array if found under ``'coords'`` or ``'R'``, else ``None``.
        """
        raw_data = mol_info.get("raw_data")
        if not isinstance(raw_data, dict):
            return None
        for key in ("coords", "R"):
            if key in raw_data and raw_data[key] is not None:
                return raw_data[key]
        return None

    def _read_mol_frames_fast_dummy(
        self,
        mol_idx: int,
        mol_info: Dict[str, Any],
        local_indices: List[int],
    ) -> List[ase.Atoms]:
        """
        Extract and center requested frames for a single molecule directly from
        its in-memory NumPy coordinate array (bypassing per-frame MDAnalysis
        iteration for ``DUMMY`` labelers on non-periodic systems).

        Parameters
        ----------
        mol_idx : int
            Index of the molecule in ``self.molecules_data``.
        mol_info : dict
            Molecule metadata dictionary.
        local_indices : list of int
            Frame indices to extract from this molecule's trajectory.

        Returns
        -------
        list of ase.Atoms
            Centered structures with metadata matching ``_read_and_label``.
        """
        coords = self._get_mol_coords_array(mol_info)
        mol = mol_info["mol"]
        atom_indices = mol.indices
        idx_arr = np.asarray(local_indices, dtype=np.int64)

        pos = np.asarray(coords[idx_arr][:, atom_indices, :], dtype=np.float64)
        # Match trans.center_in_box(mol, center='geometry', point=[0,0,0], wrap=False)
        pos -= pos.mean(axis=1, keepdims=True)

        atns = mol_info["atns"]
        at_elements = mol_info["at_elements"]
        try:
            residues = np.array([str(r.residue.resname) for r in mol.atoms])
        except Exception:
            residues = np.array(["UNK"] * mol.n_atoms)
        try:
            resids = np.array([r.residue.resid for r in mol.atoms])
        except Exception:
            resids = np.array([0] * mol.n_atoms)
        try:
            atomnames = np.array([str(a.name) for a in mol.atoms])
        except Exception:
            atomnames = np.array(at_elements)

        cell = mol.dimensions[:3].copy() if mol.dimensions is not None else np.zeros(3)
        periodic = not np.all(cell == 0)
        bonds = mol_info["bonds"]
        mol_name = mol_info["name"]

        n_items = len(local_indices)
        if self.parallel and n_items >= 4096:
            n_workers = min(16, os.cpu_count() or 1, max(1, n_items // 1024))
            if n_workers > 1:
                chunks = np.array_split(pos, n_workers)
                worker_args = [
                    (
                        chunk,
                        atns,
                        residues,
                        resids,
                        atomnames,
                        cell,
                        periodic,
                        bonds,
                        mol_name,
                        mol_idx,
                    )
                    for chunk in chunks
                    if len(chunk) > 0
                ]
                with Pool(processes=len(worker_args)) as pool:
                    chunk_results = pool.map(_build_atoms_fast_worker, worker_args)
                return [s for sub in chunk_results for s in sub]

        return _build_atoms_fast_worker(
            (
                pos,
                atns,
                residues,
                resids,
                atomnames,
                cell,
                periodic,
                bonds,
                mol_name,
                mol_idx,
            )
        )

    def _read_mol_frames_with_labeler(
        self,
        mol_idx: int,
        mol_info: Dict[str, Any],
        local_indices: List[int],
        labeler: BaseLabeler,
    ) -> Tuple[List[ase.Atoms], List[Any], List[int]]:
        """
        Read and label all requested frames for a single molecule in one batched
        sequential or multiprocessing call.

        Parameters
        ----------
        mol_idx : int
            Index of the molecule in ``self.molecules_data``.
        mol_info : dict
            Molecule metadata dictionary.
        local_indices : list of int
            Frame indices to read for this molecule.
        labeler : BaseLabeler
            Initialized labeler bound to this molecule's Universe.

        Returns
        -------
        tuple of (list of ase.Atoms, list, list of int)
            ``(mol_traj, mol_labels, failed_indices)``.
        """
        n_items = len(local_indices)
        if not self.parallel or n_items < 64:
            worker_args = (
                0,
                mol_info["u"],
                self.selection,
                mol_info["atns"],
                mol_info["at_elements"],
                local_indices,
                labeler,
            )
            traj, lbls, failed, valid_local_slots = _read_and_label_with_slots(worker_args)
        else:
            n_workers = min(16, os.cpu_count() or 1, max(1, n_items))
            chunks = [local_indices[i::n_workers] for i in range(n_workers)]
            chunks = [c for c in chunks if c]
            worker_args = [
                (
                    i + 1,
                    mol_info["u"].copy(),
                    self.selection,
                    mol_info["atns"],
                    mol_info["at_elements"],
                    chunk,
                    labeler,
                )
                for i, chunk in enumerate(chunks)
            ]
            with Pool(processes=len(worker_args)) as pool:
                chunk_results = pool.map(_read_and_label_with_slots, worker_args)

            traj_slots = [None] * n_items
            lbl_slots = [None] * n_items
            failed = []
            eff_workers = len(worker_args)
            for w_idx, (w_traj, w_lbl, w_failed, w_slots) in enumerate(chunk_results):
                failed.extend(w_failed)
                for local_slot, s_item, l_item in zip(w_slots, w_traj, w_lbl):
                    orig_pos = w_idx + local_slot * eff_workers
                    traj_slots[orig_pos] = s_item
                    lbl_slots[orig_pos] = l_item
            valid_local_slots = [i for i, s in enumerate(traj_slots) if s is not None]
            traj = [traj_slots[i] for i in valid_local_slots]
            lbls = [lbl_slots[i] for i in valid_local_slots]

        bonds = mol_info["bonds"]
        mol_name = mol_info["name"]
        for struct in traj:
            struct.info["bonds"] = bonds
            struct.info["molecule_name"] = mol_name
            struct.info["molecule_idx"] = mol_idx
        return traj, lbls, failed, valid_local_slots

    def read(
        self,
        indices: List[List[int]],
        labeler_type: str = "DUMMY",
        labeler_args: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Tuple[Tuple[List[ase.Atoms], ...], Tuple[Any, ...]]:
        """
        Read the requested frames and compute labels across one or multiple molecules.

        When multiple molecules are configured, each sequence/sample in ``indices``
        randomly selects one of the loaded molecules and reads its consecutive frames
        from that molecule's trajectory. Batches frame extraction per molecule across
        each split, using direct vectorized NumPy centering for ``DUMMY`` labelers
        on non-periodic systems and multiprocessing when ``self.parallel`` is enabled.
        """
        if labeler_type in (None, "Dummy"):
            labeler_type_resolved = "DUMMY"
        else:
            labeler_type_resolved = labeler_type
        if labeler_args is None:
            labeler_args = {}
        if labeler_type_resolved not in self._COMPATIBLE_LABELERS:
            raise ValueError(
                f"Labeler type '{labeler_type_resolved}' is not compatible with this data reader. "
                f"Compatible labelers: {self._COMPATIBLE_LABELERS}"
            )

        mol_labelers = [
            self._initialize_labeler(
                labeler_type=labeler_type_resolved,
                labeler_args=labeler_args,
                raw_data=m["raw_data"],
                universe=m["u"],
            )
            for m in self.molecules_data
        ]
        self.label_list = mol_labelers[0].get_label_names()

        self.log_msg("Reading trajectories...")
        seq_span = self._get_processor_sequence_span()
        n_molecules = len(self.molecules_data)
        self.log_debug(
            f"ExternalDatasetReaderBase.read: labeler='{labeler_type_resolved}', "
            f"labeler_args={labeler_args}, label_list={self.label_list}, "
            f"seq_span={seq_span}, n_molecules={n_molecules}"
        )

        # Determine if fast vectorized NumPy path is valid for every molecule
        can_use_fast_dummy = labeler_type_resolved == "DUMMY" and all(
            self._get_mol_coords_array(m) is not None
            and (
                m["mol"].dimensions is None
                or bool(np.all(m["mol"].dimensions[:3] == 0))
            )
            for m in self.molecules_data
        )
        has_non_trivial_postproc = any(
            getattr(p, "_IDENTIFIER", "") != "CHUNK" for p in self.processors
        )

        trajs, labels = (), ()
        self.last_split_frame_positions: List[np.ndarray] = []
        self.last_split_segment_ids: List[np.ndarray] = []
        for seq_idx, raw_seq in enumerate(
            tqdm(
                indices,
                position=0,
                disable=not self.verbose,
                leave=True,
                desc="Processing sequences",
                dynamic_ncols=True,
            )
        ):
            raw_seq_list = [int(x) for x in raw_seq]
            self.log_debug(
                f"Sequence {seq_idx}: requested raw indices ({len(raw_seq_list)}): {raw_seq_list}"
            )
            if len(raw_seq_list) == 0:
                self.log_debug(f"Sequence {seq_idx} is empty; skipping read.")
                trajs += ([],)
                labels += (collate_frame_label_dicts([], self.label_list),)
                self.last_split_frame_positions.append(np.zeros((0,), dtype=int))
                self.last_split_segment_ids.append(np.zeros((0,), dtype=int))
                continue

            # Resolve all (mol_idx, local_frame_idx) pairs for this split up front
            expected_indices_flat: List[int] = []
            resolved_samples_log: List[Tuple[str, int, List[int]]] = []
            mol_positions: Dict[int, List[int]] = {}
            mol_local_indices: Dict[int, List[int]] = {}
            slot_mol_ids: List[int] = []
            global_pos = 0

            mol_valid_counts = [
                max(0, m["n_frames"] - seq_span + 1) for m in self.molecules_data
            ]
            cum_valid = np.cumsum([0] + mol_valid_counts)
            total_valid = int(cum_valid[-1])
            if total_valid <= 0:
                self.raise_error(
                    f"No valid datapoints available across molecules for processor span {seq_span}."
                )

            for raw_idx in raw_seq_list:
                idx_int = int(raw_idx)
                if idx_int < 0 or idx_int >= total_valid:
                    self.raise_error(
                        f"Requested datapoint index {idx_int} is out of bounds for "
                        f"total_valid={total_valid} (per-molecule valid counts: {mol_valid_counts}).",
                        IndexError,
                    )
                if n_molecules == 1:
                    mol_idx = 0
                    local_start = idx_int
                else:
                    mol_idx = int(np.searchsorted(cum_valid, idx_int, side="right") - 1)
                    local_start = int(idx_int - cum_valid[mol_idx])
                mol_info = self.molecules_data[mol_idx]

                expanded_local = [local_start]
                for processor in self.processors:
                    expanded_local = processor.prepare_seq(expanded_local)
                expected_indices_flat.extend(expanded_local)
                resolved_samples_log.append(
                    (mol_info["name"], int(raw_idx), [int(x) for x in expanded_local])
                )

                pos_list = mol_positions.setdefault(mol_idx, [])
                idx_list = mol_local_indices.setdefault(mol_idx, [])
                for f_idx in expanded_local:
                    pos_list.append(global_pos)
                    idx_list.append(int(f_idx))
                    slot_mol_ids.append(mol_idx)
                    global_pos += 1

            n_total = global_pos
            split_traj_slots: List[Optional[ase.Atoms]] = [None] * n_total
            split_label_slots: Optional[List[Any]] = (
                None
                if (can_use_fast_dummy and not has_non_trivial_postproc)
                else [None] * n_total
            )
            split_failed: List[int] = []

            if can_use_fast_dummy:
                dummy_key = self.label_list[0] if self.label_list else "dummylabeler"
                zero_lbl_dict = {dummy_key: np.zeros((1, 1), dtype=float)}
                for mol_idx, local_idx_list in mol_local_indices.items():
                    mol_structs = self._read_mol_frames_fast_dummy(
                        mol_idx, self.molecules_data[mol_idx], local_idx_list
                    )
                    positions = mol_positions[mol_idx]
                    for dst_pos, struct in zip(positions, mol_structs):
                        split_traj_slots[dst_pos] = struct
                        if split_label_slots is not None:
                            split_label_slots[dst_pos] = zero_lbl_dict
            else:
                for mol_idx, local_idx_list in mol_local_indices.items():
                    mol_traj, mol_lbls, mol_failed, mol_valid_slots = (
                        self._read_mol_frames_with_labeler(
                            mol_idx,
                            self.molecules_data[mol_idx],
                            local_idx_list,
                            mol_labelers[mol_idx],
                        )
                    )
                    split_failed.extend(mol_failed)
                    positions = mol_positions[mol_idx]
                    for local_slot, struct, lbl in zip(
                        mol_valid_slots, mol_traj, mol_lbls
                    ):
                        dst_pos = positions[local_slot]
                        split_traj_slots[dst_pos] = struct
                        split_label_slots[dst_pos] = lbl

            surviving_slots = (
                [idx for idx, s in enumerate(split_traj_slots) if s is not None]
                if split_failed
                else list(range(n_total))
            )
            split_traj: List[ase.Atoms] = (
                [split_traj_slots[idx] for idx in surviving_slots]  # type: ignore[misc]
                if split_failed
                else split_traj_slots  # type: ignore[assignment]
            )
            if split_label_slots is None:
                dummy_key = self.label_list[0] if self.label_list else "dummylabeler"
                split_label: Any = {
                    dummy_key: torch.zeros(
                        (len(split_traj), 1), dtype=torch.get_default_dtype()
                    )
                }
            else:
                split_label = (
                    [split_label_slots[idx] for idx in surviving_slots]
                    if split_failed
                    else split_label_slots
                )

            self.log_debug(
                f"Sequence {seq_idx}: resolved per-sample (molecule, raw_idx, read_frames): "
                f"{resolved_samples_log}"
            )
            self.log_debug(
                f"Sequence {seq_idx}: flattened read frame indices ({len(expected_indices_flat)}): "
                f"{[int(x) for x in expected_indices_flat]}"
            )

            self._validate_traj_length(
                indices=expected_indices_flat,
                read_indices=split_traj,
                failed_indices=split_failed,
                idx=seq_idx,
            )

            split_positions = np.asarray(surviving_slots, dtype=int)
            split_segments = np.asarray(
                [slot_mol_ids[idx] for idx in surviving_slots], dtype=int
            )
            for processor in self.processors:
                if (
                    hasattr(processor, "should_apply_to_split")
                    and not processor.should_apply_to_split(seq_idx)
                ):
                    continue
                split_traj, split_label = processor.postprocess_seq(
                    split_traj, split_label
                )
                mask = getattr(processor, "last_mask", None)
                if mask is not None and len(mask) == len(split_positions):
                    mask_bool = np.asarray(mask, dtype=bool)
                    split_positions = split_positions[mask_bool]
                    split_segments = split_segments[mask_bool]
                elif len(split_traj) != len(split_positions):
                    split_positions = np.arange(len(split_traj), dtype=int)
                    split_segments = np.zeros(len(split_traj), dtype=int)
            self.last_split_frame_positions.append(split_positions)
            self.last_split_segment_ids.append(split_segments)

            if isinstance(split_label, list) and (
                len(split_label) == 0 or isinstance(split_label[0], dict)
            ):
                split_label = collate_frame_label_dicts(split_label, self.label_list)

            if isinstance(split_label, dict):
                self.log_debug(
                    f"Sequence {seq_idx}: finished reading {len(split_traj)} structures, "
                    f"failed={split_failed}, collated label shapes="
                    f"{ {k: tuple(v.shape) for k, v in split_label.items()} }"
                )
            else:
                self.log_debug(
                    f"Sequence {seq_idx}: finished reading {len(split_traj)} structures, "
                    f"failed={split_failed}"
                )

            trajs += (split_traj,)
            labels += (split_label,)

        self.log_msg("Finished reading trajectories.")
        return trajs, labels
