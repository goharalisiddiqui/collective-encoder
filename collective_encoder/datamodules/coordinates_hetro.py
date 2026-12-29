import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from collective_encoder.common.registry import get_module
from collective_encoder.datamodules.base import BaseDataModule
from collective_encoder.datamodules.coordinates import CoordinatesDataModule
from collective_encoder.datareaders.base import BaseDataReader
from collective_encoder.datasets.resolver import get_dataset_cls_dl

_DR_META_KEYS = {
    "datareader_type",
    "type",
    "datareader_args",
    "labeler_type",
    "labeler_args",
    "name",
    "species_name",
    "species_id",
    "weight",
    "max_datapoints",
}


class HeterogeneousCoordinatesDataModule(CoordinatesDataModule):
    """
    PyTorch Lightning DataModule for multi-species molecular coordinate datasets.

    Inherits from :class:`~collective_encoder.datamodules.coordinates.CoordinatesDataModule`
    and extends coordinate-based dataset preparation to heterogeneous collections of
    trajectories (different molecules/species). Reads coordinates and labels from
    multiple :class:`~collective_encoder.datareaders.base.BaseDataReader` instances,
    aligns label schemas into a unified target representation with ``species_id``
    appended, tags each structure with its per-molecule bond list and species metadata,
    and mixes frames across species into balanced or proportional splits.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary. Supported keys:
        - ``datareaders`` (list of dict or BaseDataReader, required): Specifications
          for each species/trajectory source.
        - ``dataset_type`` (str, required): Dataset type identifier (e.g. ``"BONDGRAPH"``).
        - ``train_size`` (int): Number of training samples across all species.
        - ``batch_size`` (int): Batch size for training.
        - ``validation_size`` (int, optional): Number of validation samples. Default is 0.
        - ``val_batch_size`` (int, optional): Batch size for validation. Default is 0.
        - ``test_size`` (int, optional): Number of test samples. Default is 0.
        - ``test_batch_size`` (int, optional): Batch size for testing. Default is 0.
        - ``predict_size`` (int, optional): Number of prediction samples. Default is 0.
        - ``predict_batch_size`` (int, optional): Batch size for prediction. Default is 0.
        - ``test_full_dataset`` (bool, optional): Whether to use all trajectory frames for testing.
        - ``sequential`` (bool, optional): Whether to slice splits sequentially or randomly.
        - ``max_datapoints`` (int, optional): Maximum total samples to read across all sources.
        - ``labeler_type`` (str, optional): Default labeler type used when not specified per datareader.
        - ``labeler_args`` (dict, optional): Default labeler arguments.
        - ``mixing_strategy`` (str, optional): Strategy for dividing split counts across species
          (``"balanced"`` or ``"proportional"``). Default is ``"balanced"``.
        - ``norm_type`` (str, optional): Type of normalization to apply ('standard' or 'minmax').
        - ``num_workers`` (int, optional): Number of DataLoader worker processes. Default is 1.
    kwargs : dict
        Additional keyword arguments forwarded to :class:`BaseDataModule`.
    """

    _IDENTIFIER = "HETEROGENEOUS_COORDINATES"
    _COMPATIBLE_DATAREADERS = ["COMPRESSED_TRAJECTORY", "XTC", "MD17"]
    _COMPATIBLE_DATASETS = [
        "BONDGRAPH",
        "BONDGRAPH_LATENT",
        "ATOMISTIC_DARTS",
    ]

    _REQUIRED_ARGS = BaseDataModule._REQUIRED_ARGS + [
        "datareaders",
        "dataset_type",
    ]

    _OPTIONAL_ARGS = CoordinatesDataModule._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "datareader_type": "COMPRESSED_TRAJECTORY",
        "mixing_strategy": "balanced",
        "max_frames": None,
    })

    def __init__(self, args: Optional[Dict[str, Any]] = None, **kwargs) -> None:
        """
        Initialize the heterogeneous coordinates DataModule.

        Parameters
        ----------
        args : dict, optional
            Configuration dictionary.
        **kwargs
            Runtime keyword arguments forwarded to :class:`BaseDataModule`.
        """
        self.save_hyperparameters()
        BaseDataModule.__init__(self, args, **kwargs)

        if self.dataset_args is None:
            self.dataset_args = {}
        if self.labeler_args is None:
            self.labeler_args = {}
        if self.max_datapoints is None and self.max_frames is not None:
            self.max_datapoints = self.max_frames

        if isinstance(self.stride, bool) or not isinstance(self.stride, int) or self.stride < 1:
            self.raise_error(
                f"'stride' must be a positive integer >= 1, got {self.stride!r}.",
                ValueError,
            )

        self._initialize_datareaders()

        seq_len = getattr(self, "sequence_length", 1) or 1
        stride = max(1, int(getattr(self, "stride", 1) or 1))
        dr_frame_budgets = [
            self._get_dr_max_frames(i) for i in range(len(self.datareaders))
        ]
        # Each datareader's _get_dr_max_frames(i) already reflects
        # ChunkProcessor.adjust_total_datapoints() and self.stride, so do not
        # double-divide by seq_len when a ChunkProcessor is active.
        chunk_step = max(1, (seq_len + stride - 1) // stride)
        dr_datapoint_budgets = [
            f if is_chunked else (f // chunk_step)
            for f, is_chunked in zip(dr_frame_budgets, self._dr_has_chunk_processor())
        ]
        total_datapoints = sum(dr_datapoint_budgets)
        self.log_debug(
            f"Heterogeneous frame budgets per datareader: {dr_frame_budgets}, "
            f"datapoint_budgets={dr_datapoint_budgets}, "
            f"sequence_length={seq_len}, total_datapoints={total_datapoints}"
        )
        if self.max_datapoints is None:
            self.max_datapoints = total_datapoints
        else:
            self.max_datapoints = min(self.max_datapoints, total_datapoints)
        self.log_debug(f"Resolved max_datapoints={self.max_datapoints}")

        if self.test_size > 0 and self.test_full_dataset:
            self.raise_error("test_size and test_full_dataset are mutually exclusive")

        req_size = (
            self.train_size
            + self.validation_size
            + self.predict_size
            + (0 if self.test_full_dataset else self.test_size)
        )
        self.log_debug(
            f"Requested total split size req_size={req_size} "
            f"(train={self.train_size}, val={self.validation_size}, "
            f"test={self.test_size}, predict={self.predict_size}, "
            f"test_full_dataset={self.test_full_dataset})"
        )
        if self.max_datapoints < req_size:
            self.raise_error(
                f"Not enough datapoints ({self.max_datapoints}) across trajectories "
                f"for the requested dataset sizes (train: {self.train_size}, "
                f"val: {self.validation_size}, test: {self.test_size}, "
                f"predict: {self.predict_size})"
            )

        if self.test_full_dataset:
            self.test_size = self.max_datapoints

        self._create_datasets()
        self._analyze_data()

    def _get_dr_available_indices(self, idx: int) -> np.ndarray:
        """
        Return the strided array of available datapoint indices for datareader ``idx``.

        Respects both ``datareader.get_total_datapoints()`` (accounting for
        processors such as ``ChunkProcessor``), ``self.stride``, and any
        per-reader ``max_datapoints`` cap.

        Parameters
        ----------
        idx : int
            Datareader index.

        Returns
        -------
        numpy.ndarray
            1-D integer array of available datapoint indices.
        """
        total = self.datareaders[idx].get_total_datapoints()
        stride = int(getattr(self, "stride", 1) or 1)
        available = np.arange(0, total, stride, dtype=int)
        cap = self.dr_max_datapoints[idx]
        if cap is not None:
            available = available[:int(cap)]
        return available

    def _get_dr_max_frames(self, idx: int) -> int:
        """
        Return the maximum strided datapoint budget for datareader ``idx``.

        Parameters
        ----------
        idx : int
            Datareader index.

        Returns
        -------
        int
            Maximum available strided datapoints for datareader ``idx``.
        """
        return len(self._get_dr_available_indices(idx))

    def _dr_has_chunk_processor(self) -> List[bool]:
        """
        Return a per-datareader boolean list indicating whether a ``CHUNK``
        processor is attached to each datareader.

        Returns
        -------
        list of bool
            ``True`` for each datareader with an active ``CHUNK`` processor.
        """
        flags: List[bool] = []
        for dr in self.datareaders:
            procs = dr.get_processors() if hasattr(dr, "get_processors") else []
            flags.append(
                any(
                    str(getattr(p, "_IDENTIFIER", "")).upper() == "CHUNK"
                    for p in procs
                )
            )
        return flags

    def _initialize_datareaders(self) -> None:
        """
        Instantiate datareaders and record species metadata and labeler configurations.
        """
        self.datareaders: List[BaseDataReader] = []
        self.species_names: List[str] = []
        self.species_ids: List[int] = []
        self.dr_labelers: List[Tuple[Optional[str], Dict[str, Any]]] = []
        self.dr_max_datapoints: List[Optional[int]] = []

        raw_readers = getattr(self, "datareaders_configs", None)
        if raw_readers is None:
            raw_readers = self.args.get("datareaders", [])
        self.datareaders_configs = raw_readers

        for idx, dr_cfg in enumerate(raw_readers):
            if isinstance(dr_cfg, BaseDataReader):
                dr_inst = dr_cfg
                dr_name = getattr(dr_inst, "name", f"species_{idx}")
                dr_sid = int(getattr(dr_inst, "species_id", idx))
                lbl_type = getattr(dr_inst, "labeler_type", self.labeler_type)
                lbl_args = getattr(dr_inst, "labeler_args", self.labeler_args or {})
                dr_max_dp = getattr(dr_inst, "max_datapoints", None)
            elif isinstance(dr_cfg, dict):
                dr_type = dr_cfg.get(
                    "datareader_type",
                    dr_cfg.get("type", self.datareader_type or "COMPRESSED_TRAJECTORY"),
                )
                self.check_datareader_compatibility(dr_type)
                if "datareader_args" in dr_cfg:
                    dr_args = dict(dr_cfg["datareader_args"])
                else:
                    dr_args = {
                        k: v for k, v in dr_cfg.items() if k not in _DR_META_KEYS
                    }
                dr_name = dr_cfg.get(
                    "species_name", dr_cfg.get("name", f"species_{idx}")
                )
                dr_sid = int(dr_cfg.get("species_id", idx))

                if "labeler_type" in dr_cfg:
                    lbl_type = dr_cfg["labeler_type"]
                    lbl_args = dict(dr_cfg.get("labeler_args") or {})
                else:
                    lbl_type = self.labeler_type
                    lbl_args = dict(self.labeler_args or {})

                dr_max_dp = dr_cfg.get("max_datapoints", None)
                dr_cls = get_module("datareaders", dr_type)
                dr_inst = dr_cls(args=dr_args, **self.run_args)
            else:
                self.raise_error(
                    f"Invalid datareader specification: {type(dr_cfg)}. Expected dict or BaseDataReader."
                )

            self.datareaders.append(dr_inst)
            self.species_names.append(dr_name)
            self.species_ids.append(dr_sid)
            self.dr_labelers.append((lbl_type, lbl_args))
            self.dr_max_datapoints.append(dr_max_dp)
            self.log_info(
                f"Initialized datareader {idx} ({dr_name}, species_id={dr_sid}): "
                f"{dr_inst.get_total_frames()} frames, labeler={lbl_type}"
            )
            self.log_debug(
                f"Datareader {idx} ({dr_name}, species_id={dr_sid}) details: "
                f"max_datapoints_cap={dr_max_dp}, labeler_args={lbl_args}, "
                f"n_atoms={len(dr_inst.get_atomic_numbers())}, "
                f"n_bonds={len(dr_inst.get_bonds())}, "
                f"elements={dr_inst.get_element_symbols()}"
            )

        # Keep first datareader as self.datareader for CoordinatesDataModule backward compatibility
        if self.datareaders:
            self.datareader = self.datareaders[0]
            self.atomic_numbers = self.datareader.get_atomic_numbers()
            self.element_symbols = self.datareader.get_element_symbols()
            self.bonds = self.datareader.get_bonds()

    def _allocate_counts(self, total_count: int) -> List[int]:
        """
        Divide a requested split count across datareaders based on mixing strategy.

        Parameters
        ----------
        total_count : int
            Total number of samples requested for the split.

        Returns
        -------
        list of int
            Sample count allocated to each datareader.
        """
        k = len(self.datareaders)
        if k == 0 or total_count <= 0:
            return [0] * k

        if self.mixing_strategy == "proportional":
            weights = []
            for idx in range(k):
                cfg = self.datareaders_configs[idx]
                w = (
                    cfg.get("weight", 1.0)
                    if isinstance(cfg, dict)
                    else getattr(cfg, "weight", 1.0)
                )
                weights.append(float(w) * self._get_dr_max_frames(idx))
            sum_w = sum(weights)
            if sum_w == 0:
                weights = [1.0] * k
                sum_w = float(k)
            counts = [int(np.round((w / sum_w) * total_count)) for w in weights]
            diff = total_count - sum(counts)
            if diff > 0:
                for i in range(diff):
                    counts[i % k] += 1
            elif diff < 0:
                remaining = -diff
                idx = 0
                while remaining > 0 and any(c > 0 for c in counts):
                    if counts[idx % k] > 0:
                        counts[idx % k] -= 1
                        remaining -= 1
                    idx += 1
            self.log_debug(
                f"Allocated {total_count} samples using 'proportional' strategy "
                f"(weights={weights}) -> {counts}"
            )
            return counts

        # Default: balanced allocation
        base = total_count // k
        remainder = total_count % k
        counts = [base + (1 if i < remainder else 0) for i in range(k)]
        self.log_debug(
            f"Allocated {total_count} samples using 'balanced' strategy -> {counts}"
        )
        return counts

    def _calculate_indices(self) -> None:
        """
        Calculate train, validation, test, and prediction frame/chunk indices for each datareader.
        """
        self.split_indices_per_dr: List[Dict[str, np.ndarray]] = []
        seq_len = getattr(self, "sequence_length", 1) or 1
        stride = max(1, int(getattr(self, "stride", 1) or 1))
        chunk_step = max(1, (seq_len + stride - 1) // stride)

        train_counts = self._allocate_counts(self.train_size)
        val_counts = self._allocate_counts(self.validation_size)
        if self.test_full_dataset:
            per_dr_caps = [
                f if is_chunked else (f // chunk_step)
                for f, is_chunked in zip(
                    [self._get_dr_max_frames(i) for i in range(len(self.datareaders))],
                    self._dr_has_chunk_processor(),
                )
            ]
            if self.test_size >= sum(per_dr_caps):
                test_counts = list(per_dr_caps)
            else:
                raw_alloc = self._allocate_counts(self.test_size)
                test_counts = [min(c, cap) for c, cap in zip(raw_alloc, per_dr_caps)]
                surplus = self.test_size - sum(test_counts)
                while surplus > 0:
                    progressed = False
                    for idx_dr in range(len(test_counts)):
                        if surplus <= 0:
                            break
                        if test_counts[idx_dr] < per_dr_caps[idx_dr]:
                            test_counts[idx_dr] += 1
                            surplus -= 1
                            progressed = True
                    if not progressed:
                        break
        else:
            test_counts = self._allocate_counts(self.test_size)
        predict_counts = self._allocate_counts(self.predict_size)
        self.log_debug(
            f"Per-species split allocations (species={self.species_names}): "
            f"train={train_counts}, val={val_counts}, test={test_counts}, predict={predict_counts}"
        )

        for i in range(len(self.datareaders)):
            avail_indices = self._get_dr_available_indices(i)
            n_frames = len(avail_indices)
            c_train = train_counts[i]
            c_val = val_counts[i]
            c_test = test_counts[i]
            c_pred = predict_counts[i]

            req_i = c_train + c_val + (0 if self.test_full_dataset else c_test) + c_pred
            max_start = n_frames - seq_len + 1
            if max_start <= 0:
                self.raise_error(
                    f"Datareader {i} ({self.species_names[i]}) has only {n_frames} available datapoints "
                    f"(stride={self.stride}), which is less than sequence_length={seq_len}."
                )

            non_overlap_pos = list(
                range(0, (n_frames // seq_len) * seq_len, seq_len)
            )
            if len(non_overlap_pos) >= req_i:
                candidate_pos = non_overlap_pos
            elif max_start >= req_i:
                candidate_pos = list(range(max_start))
            else:
                self.raise_error(
                    f"Datareader {i} ({self.species_names[i]}) has only {n_frames} available datapoints "
                    f"(stride={self.stride}), not enough for {req_i} sequence chunks of length {seq_len}."
                )

            if self.sequential:
                start = (
                    random.randint(0, len(candidate_pos) - req_i)
                    if len(candidate_pos) > req_i
                    else 0
                )
                selected_pos = candidate_pos[start : start + req_i]
                self.log_debug(
                    f"Species {i} ({self.species_names[i]}, id={self.species_ids[i]}): "
                    f"sequential sampling from start={start} (req_i={req_i}, "
                    f"candidates={len(candidate_pos)}, n_avail={n_frames}, stride={self.stride})"
                )
            else:
                selected_pos = random.sample(candidate_pos, req_i)
                self.log_debug(
                    f"Species {i} ({self.species_names[i]}, id={self.species_ids[i]}): "
                    f"random sampling req_i={req_i} from {len(candidate_pos)} candidates "
                    f"(n_avail={n_frames}, stride={self.stride})"
                )

            idx_train = avail_indices[np.array(selected_pos[:c_train], dtype=int)]
            idx_val = avail_indices[np.array(selected_pos[c_train : c_train + c_val], dtype=int)]
            if self.test_full_dataset:
                idx_test = avail_indices[np.array(candidate_pos[:c_test], dtype=int)]
            else:
                idx_test = avail_indices[
                    np.array(selected_pos[c_train + c_val : c_train + c_val + c_test], dtype=int)
                ]
            idx_pred = avail_indices[
                np.array(
                    selected_pos[
                        c_train + c_val + (0 if self.test_full_dataset else c_test) : req_i
                    ],
                    dtype=int,
                )
            ]

            self.log_debug(
                f"Species {i} ({self.species_names[i]}) selected train indices "
                f"({len(idx_train)}): {idx_train.tolist()}"
            )
            self.log_debug(
                f"Species {i} ({self.species_names[i]}) selected val indices "
                f"({len(idx_val)}): {idx_val.tolist()}"
            )
            self.log_debug(
                f"Species {i} ({self.species_names[i]}) selected test indices "
                f"({len(idx_test)}): {idx_test.tolist()}"
            )
            self.log_debug(
                f"Species {i} ({self.species_names[i]}) selected predict indices "
                f"({len(idx_pred)}): {idx_pred.tolist()}"
            )

            self.split_indices_per_dr.append({
                "train": idx_train,
                "val": idx_val,
                "test": idx_test,
                "predict": idx_pred,
            })

    def _align_labels(
        self,
        raw_labels: Optional[Union[Dict[str, torch.Tensor], List[Any]]],
        dr_idx: int,
        all_label_names: List[str],
        n_frames: int,
        key_max_dims: Optional[Dict[str, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Align a datareader's computed dictionary labels to the unified multi-species
        schema using ``NaN``-padding across varying feature dimensions.

        Padding missing entries with ``float("nan")`` avoids injecting spurious
        zero values into geometry distributions or masked losses when species
        have different numbers of internal coordinates or missing labels.

        Parameters
        ----------
        raw_labels : dict of str to torch.Tensor or list or None
            Raw label dictionary from the datareader for a split.
        dr_idx : int
            Index of the datareader.
        all_label_names : list of str
            Unified list of non-dummy label dictionary keys across all datareaders.
        n_frames : int
            Number of frames in the read split.
        key_max_dims : dict of str to int, optional
            Maximum feature dimension per label key across all species.

        Returns
        -------
        dict of str to torch.Tensor
            Dictionary mapping each unified label key (plus ``"species_id"``) to a
            ``NaN``-padded 2-D tensor of shape ``(n_frames, max_dim_key)``.
        """
        species_id = float(self.species_ids[dr_idx])
        key_max_dims = key_max_dims or {k: 1 for k in all_label_names}
        aligned: Dict[str, torch.Tensor] = {}

        target_dtype = torch.get_default_dtype()
        if isinstance(raw_labels, dict):
            for k in all_label_names:
                w = max(1, int(key_max_dims.get(k, 1)))
                padded = torch.full((n_frames, w), float("nan"), dtype=target_dtype)
                if k in raw_labels and n_frames > 0:
                    src = torch.as_tensor(raw_labels[k], dtype=target_dtype).reshape(
                        n_frames, -1
                    )
                    c = min(src.shape[1], w)
                    if c > 0:
                        padded[:, :c] = src[:, :c]
                aligned[k] = padded
        else:
            dr = self.datareaders[dr_idx]
            dr_lnames: List[str] = []
            try:
                dr_lnames = [
                    n for n in dr.get_label_names() if n not in ("dummy", "dummylabeler")
                ]
            except (AttributeError, Exception):
                pass
            has_raw = raw_labels is not None and len(raw_labels) > 0
            for k in all_label_names:
                w = max(1, int(key_max_dims.get(k, 1)))
                padded = torch.full((n_frames, w), float("nan"), dtype=target_dtype)
                if has_raw and k in dr_lnames:
                    col_idx = dr_lnames.index(k)
                    for f_idx in range(min(n_frames, len(raw_labels))):
                        val_arr = np.asarray(raw_labels[f_idx]).reshape(-1)
                        if col_idx < len(val_arr):
                            padded[f_idx, 0] = float(val_arr[col_idx])
                aligned[k] = padded

        aligned["species_id"] = torch.full(
            (n_frames, 1), species_id, dtype=target_dtype
        )
        return aligned

    def _combine_split(
        self,
        structures_per_dr: List[List[Any]],
        labels_per_dr: List[List[Dict[str, torch.Tensor]]],
        split_idx: int,
    ) -> Tuple[List[Any], Dict[str, torch.Tensor]]:
        """
        Combine and interleave structures and zero-padded dictionary labels from all
        datareaders for a single split.

        Subclasses (e.g. heterogeneous trajectory data modules) may override this method
        to preserve chunk contiguity per sequence while shuffling across species.

        Parameters
        ----------
        structures_per_dr : list of list of ase.Atoms
            Per-datareader structures for each split.
        labels_per_dr : list of list of dict of str to torch.Tensor
            Per-datareader aligned label dictionaries for each split.
        split_idx : int
            Split index (0=train, 1=val, 2=test, 3=predict).

        Returns
        -------
        tuple of (list of ase.Atoms, dict of str to torch.Tensor)
            Combined structures and aligned dictionary of label tensors.
        """
        combined_structs: List[Any] = []
        for i in range(len(self.datareaders)):
            combined_structs.extend(structures_per_dr[i][split_idx])

        all_keys: List[str] = []
        for i in range(len(self.datareaders)):
            for k in labels_per_dr[i][split_idx].keys():
                if k not in all_keys:
                    all_keys.append(k)

        combined_lbls: Dict[str, torch.Tensor] = {}
        for k in all_keys:
            parts = [
                labels_per_dr[i][split_idx][k]
                for i in range(len(self.datareaders))
                if k in labels_per_dr[i][split_idx]
                and labels_per_dr[i][split_idx][k].shape[0] > 0
            ]
            if parts:
                combined_lbls[k] = torch.cat(parts, dim=0)
            else:
                w = 1
                for i in range(len(self.datareaders)):
                    if (
                        k in labels_per_dr[i][split_idx]
                        and labels_per_dr[i][split_idx][k].ndim == 2
                    ):
                        w = labels_per_dr[i][split_idx][k].shape[1]
                        break
                combined_lbls[k] = torch.zeros((0, w), dtype=torch.get_default_dtype())

        if not self.sequential and len(combined_structs) > 0:
            perm = np.random.permutation(len(combined_structs))
            self.log_debug(
                f"Split {split_idx}: shuffled {len(combined_structs)} combined samples "
                f"with permutation indices: {perm.tolist()}"
            )
            perm_t = torch.as_tensor(perm, dtype=torch.long)
            combined_structs = [combined_structs[p] for p in perm]
            combined_lbls = {k: v[perm_t] for k, v in combined_lbls.items()}
        else:
            self.log_debug(
                f"Split {split_idx}: combined {len(combined_structs)} samples sequentially "
                f"with label shapes: { {k: tuple(v.shape) for k, v in combined_lbls.items()} }"
            )

        return combined_structs, combined_lbls

    def _create_datasets(self) -> None:
        """
        Read coordinates from all datareaders, align labels, tag structures, and instantiate splits.
        """
        self.log_info("Calculating heterogeneous split indices...")
        self._calculate_indices()
        self.log_info("Dataset split indices calculated.")

        self.log_msg(
            f"Heterogeneous dataset sizes: Train: {self.train_size}, "
            f"Validation: {self.validation_size}, Test: {self.test_size}, "
            f"Predict: {self.predict_size}"
        )

        trajs_per_dr: List[List[List[Any]]] = []
        raw_labels_per_dr: List[List[Any]] = []
        frame_positions_per_dr: List[List[np.ndarray]] = []
        self._species_fake_frames: List[Dict[str, Any]] = []

        for i, dr in enumerate(self.datareaders):
            lbl_type, lbl_args = self.dr_labelers[i]
            split_indices = [
                self.split_indices_per_dr[i]["train"],
                self.split_indices_per_dr[i]["val"],
                self.split_indices_per_dr[i]["test"],
                self.split_indices_per_dr[i]["predict"],
            ]
            self.log_info(
                f"Reading trajectory for species {i} ({self.species_names[i]}, id={self.species_ids[i]})..."
            )
            trajs_i, labels_i = dr.read(
                indices=split_indices,
                labeler_type=lbl_type,
                labeler_args=lbl_args,
            )
            dr_bonds = dr.get_bonds()
            sid = self.species_ids[i]
            sname = self.species_names[i]
            for s_split in trajs_i:
                for struct in s_split:
                    if "bonds" not in struct.info or struct.info["bonds"] is None:
                        struct.info["bonds"] = dr_bonds
                    struct.info["species_id"] = sid
                    struct.info["species_name"] = sname

            # Cache one lightweight sample frame snapshot per species before release_memory()
            sample_frame = None
            for s_split in trajs_i:
                if len(s_split) > 0:
                    sample_frame = s_split[0]
                    break
            atns_i = np.asarray(dr.get_atomic_numbers(), dtype=np.int32)
            if sample_frame is not None and hasattr(sample_frame, "positions"):
                cell_arr = np.asarray(sample_frame.get_cell(), dtype=np.float64)
                has_cell = bool(np.any(cell_arr != 0))
                raw_pbc = (
                    sample_frame.get_pbc()
                    if hasattr(sample_frame, "get_pbc")
                    else [has_cell, has_cell, has_cell]
                )
                pbc_flags = [bool(p) and has_cell for p in raw_pbc]
                self._species_fake_frames.append({
                    "atomic_numbers": atns_i.copy(),
                    "positions": np.asarray(sample_frame.positions, dtype=np.float64).copy(),
                    "cell": cell_arr.copy(),
                    "pbc": pbc_flags,
                })
            else:
                self._species_fake_frames.append({
                    "atomic_numbers": atns_i.copy(),
                    "positions": np.zeros((len(atns_i), 3), dtype=np.float64),
                    "cell": np.zeros((3, 3), dtype=np.float64),
                    "pbc": [False, False, False],
                })

            dr_pos = getattr(dr, "last_split_frame_positions", None)
            if dr_pos is not None and len(dr_pos) >= 4:
                frame_positions_per_dr.append([np.asarray(dr_pos[s], dtype=int) for s in range(4)])
            else:
                frame_positions_per_dr.append([np.arange(len(trajs_i[s]), dtype=int) for s in range(4)])

            trajs_per_dr.append(trajs_i)
            raw_labels_per_dr.append(labels_i)
            self.log_debug(
                f"Finished reading species {i} ({sname}, id={sid}): "
                f"split frame counts={[len(s) for s in trajs_i]}"
            )
            dr.release_memory()

        # Build unified label list across all species
        all_label_names: List[str] = []
        for dr in self.datareaders:
            try:
                lnames = dr.get_label_names()
                for name in lnames:
                    if (
                        name not in all_label_names
                        and name not in ("dummy", "dummylabeler", "species_id")
                    ):
                        all_label_names.append(name)
            except (AttributeError, Exception):
                pass

        if len(all_label_names) > 0:
            self.label_list = all_label_names + ["species_id"]
        else:
            self.label_list = ["species_id"]

        self.log_info(f"Unified label columns: {self.label_list}")

        # Determine maximum width per label key across all species and splits
        key_max_dims: Dict[str, int] = {k: 1 for k in all_label_names}
        for i in range(len(self.datareaders)):
            if raw_labels_per_dr[i] is None:
                continue
            for split_idx in range(4):
                split_lbls = raw_labels_per_dr[i][split_idx]
                if isinstance(split_lbls, dict):
                    for k in all_label_names:
                        if k in split_lbls:
                            t = torch.as_tensor(split_lbls[k])
                            width = int(np.prod(t.shape[1:])) if t.ndim >= 2 else 1
                            key_max_dims[k] = max(key_max_dims[k], width)
        self.log_debug(f"Maximum label feature dimensions across species: {key_max_dims}")

        # Align labels per datareader
        aligned_labels_per_dr: List[List[Dict[str, torch.Tensor]]] = []
        for i in range(len(self.datareaders)):
            dr_aligned = []
            for split_idx in range(4):
                n_f = len(trajs_per_dr[i][split_idx])
                raw_split_lbls = (
                    raw_labels_per_dr[i][split_idx]
                    if raw_labels_per_dr[i] is not None
                    else None
                )
                dr_aligned.append(
                    self._align_labels(
                        raw_split_lbls, i, all_label_names, n_f, key_max_dims
                    )
                )
            aligned_labels_per_dr.append(dr_aligned)

        # Resolve dataset class and DataLoader class
        dataset_class, dataset_args, self.dl_cls = get_dataset_cls_dl(
            self.dataset_type, self.dataset_args, self.datareaders[0]
        )

        # Apply processor wrappers if any
        for dr in self.datareaders:
            dps = dr.get_processors()
            for dp in dps:
                dataset_class = dp.get_dataset_wrapper(dataset_class, dataset_args)
                self.log_info(
                    f"Applied processor {dp.__class__.__name__} to dataset class."
                )
            if len(dps) > 0:
                break

        # Combine splits across species and track per-split frame/segment metadata
        # so TimeLaggedDataset never bridges species boundaries or filtered gaps.
        train_s, train_l = self._combine_split(trajs_per_dr, aligned_labels_per_dr, 0)
        val_s, val_l = self._combine_split(trajs_per_dr, aligned_labels_per_dr, 1)
        test_s, test_l = self._combine_split(trajs_per_dr, aligned_labels_per_dr, 2)
        pred_s, pred_l = self._combine_split(trajs_per_dr, aligned_labels_per_dr, 3)

        self._split_frame_indices: Dict[str, List[int]] = {}
        self._split_segment_ids: Dict[str, List[int]] = {}
        if self.sequential:
            for split_idx, split_name in enumerate(("train", "val", "test", "predict")):
                f_idx_combined: List[int] = []
                seg_combined: List[int] = []
                for dr_i in range(len(self.datareaders)):
                    pos_arr = frame_positions_per_dr[dr_i][split_idx]
                    n_s = len(trajs_per_dr[dr_i][split_idx])
                    if len(pos_arr) != n_s:
                        pos_arr = np.arange(n_s, dtype=int)
                    f_idx_combined.extend(pos_arr.tolist())
                    dr_segs = getattr(
                        self.datareaders[dr_i], "last_split_segment_ids", None
                    )
                    if (
                        dr_segs is not None
                        and len(dr_segs) > split_idx
                        and len(dr_segs[split_idx]) == n_s
                    ):
                        seg_combined.extend(
                            [(dr_i, int(s_id)) for s_id in dr_segs[split_idx]]
                        )
                    else:
                        seg_combined.extend([dr_i] * n_s)
                self._split_frame_indices[split_name] = f_idx_combined
                self._split_segment_ids[split_name] = seg_combined

        if self.train_size > 0 and len(train_s) > 0:
            self.train_data = dataset_class(
                structures=train_s,
                labels=train_l,
                args=dataset_args,
                **{**self.run_args, "tag": "train"},
            )
        else:
            self.train_data = []

        if self.validation_size > 0 and len(val_s) > 0:
            self.val_data = dataset_class(
                structures=val_s,
                labels=val_l,
                args=dataset_args,
                **{**self.run_args, "verbose": False, "tag": "val"},
            )
        else:
            self.val_data = []

        if self.test_size > 0 and len(test_s) > 0:
            self.test_data = dataset_class(
                structures=test_s,
                labels=test_l,
                args=dataset_args,
                **{**self.run_args, "verbose": False, "tag": "test"},
            )
        else:
            self.test_data = []

        if self.predict_size > 0 and len(pred_s) > 0:
            self.predict_data = dataset_class(
                structures=pred_s,
                labels=pred_l,
                args=dataset_args,
                **{**self.run_args, "verbose": False, "tag": "predict"},
            )
        else:
            self.predict_data = []

        self.num_frames = (
            len(self.train_data)
            + len(self.val_data)
            + len(self.test_data)
            + len(self.predict_data)
        )
        first_non_empty = next(
            (
                ds
                for ds in (self.train_data, self.predict_data, self.val_data, self.test_data)
                if ds is not None and len(ds) > 0
            ),
            None,
        )
        self.datapoint_shape = (
            first_non_empty.get_datapoint_shape() if first_non_empty is not None else ()
        )

        self.log_msg(
            f"Loaded heterogeneous dataset with {self.num_frames} total samples -> "
            f"Train: {len(self.train_data)}, Val: {len(self.val_data)}, "
            f"Test: {len(self.test_data)}, Predict: {len(self.predict_data)}"
        )
        self._check_batch_sizes()
        self.release_reader_memory()

    # ----------------------------------------------------------------------
    # Multi-Species Topology & Metadata Accessors
    # ----------------------------------------------------------------------

    def get_species_names(self) -> List[str]:
        """
        Return the list of species identifiers/names.

        Returns
        -------
        list of str
            Names assigned to each datareader species.
        """
        return list(self.species_names)

    def get_species_ids(self) -> List[int]:
        """
        Return the list of integer species IDs.

        Returns
        -------
        list of int
            Integer IDs assigned to each datareader species.
        """
        return list(self.species_ids)

    def get_num_species(self) -> int:
        """
        Return the total number of distinct species sources.

        Returns
        -------
        int
            Count of configured datareaders.
        """
        return len(self.species_names)

    def _resolve_species_idx(self, species: Union[int, str]) -> int:
        """
        Resolve a species identifier (name, species_id, or index) into a datareader list index.

        Parameters
        ----------
        species : int or str
            Species name or integer index/ID.

        Returns
        -------
        int
            Valid integer index into ``self.datareaders``.
        """
        if isinstance(species, int):
            if species in self.species_ids:
                return self.species_ids.index(species)
            if 0 <= species < len(self.datareaders):
                return species
            self.raise_error(
                f"Species index/ID {species} out of range [0, {len(self.datareaders)})."
            )
        if isinstance(species, str):
            if species in self.species_names:
                return self.species_names.index(species)
            self.raise_error(
                f"Unknown species name '{species}'. Available: {self.species_names}"
            )
        self.raise_error(f"Expected int or str for species, got {type(species).__name__}")

    def get_atns(
        self, species: Optional[Union[int, str]] = None
    ) -> Union[np.ndarray, List[np.ndarray]]:
        """
        Get atomic numbers for a specific species or all species.

        Parameters
        ----------
        species : int or str, optional
            Species name or index. If ``None``, returns a list of arrays across all species.

        Returns
        -------
        numpy.ndarray or list of numpy.ndarray
            Atomic numbers array(s).
        """
        if species is not None:
            idx = self._resolve_species_idx(species)
            return self.datareaders[idx].get_atomic_numbers()
        return [dr.get_atomic_numbers() for dr in self.datareaders]

    def get_bond_indices(
        self, species: Optional[Union[int, str]] = None
    ) -> Union[List[Tuple[int, int]], List[List[Tuple[int, int]]]]:
        """
        Get bond index pairs for a specific species or all species.

        Parameters
        ----------
        species : int or str, optional
            Species name or index. If ``None``, returns bond lists for all species.

        Returns
        -------
        list of tuple or list of list of tuple
            Bond index pairs.
        """
        if species is not None:
            idx = self._resolve_species_idx(species)
            return self.datareaders[idx].get_bonds()
        return [dr.get_bonds() for dr in self.datareaders]

    def get_element_symbols(
        self, species: Optional[Union[int, str]] = None
    ) -> Union[List[str], List[List[str]]]:
        """
        Get chemical element symbols for a specific species or all species.

        Parameters
        ----------
        species : int or str, optional
            Species name or index. If ``None``, returns symbols for all species.

        Returns
        -------
        list of str or list of list of str
            Element symbol lists.
        """
        if species is not None:
            idx = self._resolve_species_idx(species)
            return self.datareaders[idx].get_element_symbols()
        return [dr.get_element_symbols() for dr in self.datareaders]

    def get_fake_systems(self, dtype: Optional[torch.dtype] = None) -> List[Any]:
        """
        Get fake metatomic systems for testing purposes across species.

        Uses one cached sample structure snapshot per species collected before
        ``release_memory()``, with metatomic-compliant ``torch.int32`` atomic
        types and authentic cell / PBC flags.

        Parameters
        ----------
        dtype : torch.dtype, optional
            Floating-point dtype for ``positions`` and ``cell`` tensors.
            Defaults to ``torch.get_default_dtype()``.

        Returns
        -------
        list of metatomic.torch.System
            Fake systems created from one representative frame per species.
        """
        from metatomic.torch import System

        target_dtype = dtype if dtype is not None else torch.get_default_dtype()
        cached = getattr(self, "_species_fake_frames", None)
        if cached:
            return [
                System(
                    types=torch.tensor(snap["atomic_numbers"], dtype=torch.int32),
                    positions=torch.tensor(snap["positions"], dtype=target_dtype),
                    cell=torch.tensor(snap["cell"], dtype=target_dtype),
                    pbc=torch.tensor(snap["pbc"], dtype=torch.bool),
                )
                for snap in cached
            ]

        # Legacy fallback for older saved datamodules without _species_fake_frames
        systems = []
        species_structs = {}
        for ds in (self.train_data, self.val_data, self.test_data, self.predict_data):
            if hasattr(ds, "species_structures") and ds.species_structures:
                species_structs.update(ds.species_structures)
        for idx, dr in enumerate(self.datareaders):
            at_types = np.asarray(dr.get_atomic_numbers(), dtype=np.int32)
            sid = self.species_ids[idx] if idx < len(self.species_ids) else idx
            frame = species_structs.get(sid)
            if frame is not None and hasattr(frame, "positions"):
                cell_arr = np.asarray(frame.get_cell(), dtype=np.float64)
                has_cell = bool(np.any(cell_arr != 0))
                raw_pbc = (
                    frame.get_pbc()
                    if hasattr(frame, "get_pbc")
                    else [has_cell, has_cell, has_cell]
                )
                pbc_flags = [bool(p) and has_cell for p in raw_pbc]
                pos = frame.positions
            else:
                cell_arr = np.zeros((3, 3), dtype=np.float64)
                pbc_flags = [False, False, False]
                pos = np.zeros((len(at_types), 3), dtype=np.float64)
            systems.append(
                System(
                    types=torch.tensor(at_types, dtype=torch.int32),
                    positions=torch.tensor(pos, dtype=target_dtype),
                    cell=torch.tensor(cell_arr, dtype=target_dtype),
                    pbc=torch.tensor(pbc_flags, dtype=torch.bool),
                )
            )
        return systems


# Support both spellings
HetrogenousCoordinatesDataModule = HeterogeneousCoordinatesDataModule
