import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from collective_encoder.common.registry import get_module
from collective_encoder.datamodules.base import BaseDataModule
from collective_encoder.datasets.resolver import get_dataset_cls_dl


class CoordinatesDataModule(BaseDataModule):
    """
    PyTorch Lightning DataModule for molecular dynamics coordinate data.

    Handles data reading, dataset creation, normalization, and dataloader setup
    for coordinate-based data.

    Parameters
    ----------
    args : dict of str to Any, optional
        Configuration dictionary validated by :class:`~collective_encoder.common.module.CEModule`.
        Recognised keys include:

        - ``datareader_type`` (str): Type of datareader to use (e.g., ``'XTC'``,
          ``'COMPRESSED_TRAJECTORY'``, ``'MD17'``).
        - ``dataset_type`` (str): Type of dataset to use (e.g., ``'POSITIONS'``,
          ``'DISTANCES'``, ``'BONDGRAPH'``, ``'BONDGRAPH_LATENT'``, ``'SOAP'``, ``'SOAP_PS'``).
        - ``train_size`` (int): Number of training samples.
        - ``batch_size`` (int): Batch size for training.
        - ``datareader_args`` (dict of str to Any, optional): Arguments for the datareader.
          Default is ``{}``.
        - ``dataset_args`` (dict of str to Any, optional): Arguments for the dataset.
          Default is ``{}``.
        - ``validation_size`` (int, optional): Number of validation samples. Default is ``0``.
        - ``val_batch_size`` (int, optional): Batch size for validation. Default is ``0``.
        - ``test_size`` (int, optional): Number of test samples. Default is ``0``.
        - ``test_batch_size`` (int, optional): Batch size for testing. Default is ``0``.
        - ``test_full_dataset`` (bool, optional): Whether to use the full dataset for testing.
          Default is ``False``.
        - ``sequential`` (bool, optional): Whether to split the dataset sequentially or
          randomly. Default is ``False``.
        - ``stride`` (int, optional): Step size between consecutive sampled trajectory
          frames (e.g., ``10`` takes every 10th frame). Default is ``1``.
        - ``max_datapoints`` (int, optional): Maximum number of (post-stride) frames to
          read from the trajectory. Default is ``None`` (read all available strided frames).
        - ``labeler_type`` (str, optional): Type of labeler to use. Default is ``None``.
        - ``labeler_args`` (dict of str to Any, optional): Arguments for the labeler.
          Default is ``{}``.
        - ``norm_type`` (str, optional): Type of normalization to apply (``'standard'`` or
          ``'minmax'``). Default is ``'standard'``.
        - ``num_workers`` (int, optional): Number of workers for data loading. Default is ``1``.
        - ``data_analysers`` (list of dict, optional): Analyser specifications to run after
          dataset creation. Default is ``None``.
    **kwargs : Any
        Additional keyword arguments passed to base classes, dataset, and datareader.
    """

    # Compatible datareaders and datasets
    _IDENTIFIER = "COORDINATES"
    _COMPATIBLE_DATAREADERS = ["COMPRESSED_TRAJECTORY", "XTC", "MD17"]
    _COMPATIBLE_DATASETS = [
        "DISTANCES",
        "POSITIONS",
        "DEFAULT",
        "BONDGRAPH",
        "BONDGRAPH_LATENT",
        "SOAP",
        "SOAP_PS",
        "SOAP_POWER_SPECTRUM",
    ]

    _REQUIRED_ARGS = BaseDataModule._REQUIRED_ARGS + [
        "datareader_type",
        "dataset_type",
    ]

    _OPTIONAL_ARGS = BaseDataModule._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "labeler_type": None,
        "datareader_args": None,
        "dataset_args": None,
        "labeler_args": None,
        "test_full_dataset": False,
        "sequential": False,
        "stride": 1,
        "max_datapoints": None,
        "max_frames": None,  # Deprecated alias for max_datapoints
        "data_analysers": None,
    })

    def __init__(self,
                 args: Dict[str, Any] = None,
                 **kwargs,
                 ):
        self.save_hyperparameters()
        super().__init__(args, **kwargs)

        if self.max_frames is not None:
            if self.max_datapoints is None:
                self.log_warn(
                    "Argument 'max_frames' is deprecated in CoordinatesDataModule; "
                    "please use 'max_datapoints' instead."
                )
                self.max_datapoints = self.max_frames
            else:
                self.log_warn(
                    "Both 'max_datapoints' and deprecated 'max_frames' were provided; "
                    "using 'max_datapoints'."
                )

        if self.datareader_args is None:
            self.datareader_args = {}
        if self.dataset_args is None:
            self.dataset_args = {}
        if self.labeler_args is None:
            self.labeler_args = {}

        if isinstance(self.stride, bool) or not isinstance(self.stride, int) or self.stride < 1:
            self.raise_error(
                f"'stride' must be a positive integer >= 1, got {self.stride!r}.",
                ValueError,
            )

        self._initialize_datareader()

        strided_available = len(self._get_available_indices())
        if self.max_datapoints is None:
            self.max_datapoints = strided_available

        # Add test_full_dataset validation
        if self.test_size > 0 and self.test_full_dataset:
            self.raise_error("test_size and test_full_dataset are mutually exclusive")

        if self.max_datapoints < (self.train_size + self.validation_size + self.predict_size +
                         (0 if self.test_full_dataset else self.test_size)):
            raise ValueError(f"Not enough frames ({self.max_datapoints}) in trajectory "
                f"(stride={self.stride}) for the requested dataset sizes "
                f"(train: {self.train_size}, val: {self.validation_size}, test: {self.test_size})")

        if self.test_full_dataset:
            self.test_size = self.max_datapoints

        self._create_datasets()
        self._analyze_data()

    def _initialize_datareader(self):
        """
        Instantiate the configured trajectory datareader and cache topology metadata.

        Resolves ``self.datareader_type`` from the ``"datareaders"`` registry,
        initializes ``self.datareader`` with ``self.datareader_args`` and
        ``self.run_args``, and populates ``self.atomic_numbers``,
        ``self.element_symbols``, and ``self.bonds``.
        """
        # Initialize the trajectory reader
        datareader_cls = get_module("datareaders", self.datareader_type)
        self.datareader = datareader_cls(args=self.datareader_args,
                                         **self.run_args)
        self.log_info(f"Total frames in trajectory: {self.datareader.get_total_frames()}")

        # Store coordinate-specific information
        self.atomic_numbers = self.datareader.get_atomic_numbers()
        self.element_symbols = self.datareader.get_element_symbols()
        self.bonds = self.datareader.get_bonds()

    def _get_available_indices(self) -> np.ndarray:
        """
        Return the strided array of available raw frame indices from the datareader.

        Returns
        -------
        numpy.ndarray
            1-D integer array of raw trajectory frame indices spaced by ``self.stride``.
        """
        total_available = self.datareader.get_total_datapoints()
        return np.arange(0, total_available, self.stride, dtype=int)

    def _calculate_indices(self):
        """Calculate train, validation, and test indices based on split configuration."""
        available_indices = self._get_available_indices()
        if self.stride > 1:
            self.log_info(
                f"Using stride={self.stride}: {len(available_indices)} strided frames "
                f"from {self.datareader.get_total_datapoints()} total frames."
            )
        if self.max_datapoints > len(available_indices):
            raise ValueError(
                f"max_datapoints ({self.max_datapoints}) exceeds available datapoints "
                f"({len(available_indices)}) in trajectory with stride={self.stride}"
            )
        self._index_pool = available_indices[:self.max_datapoints]
        if self.sequential:
            self.log_debug("Calculating sequential split indices...")
            self._calculate_sequential_indices()
        else:
            self.log_debug("Calculating random split indices...")
            self._calculate_random_indices()

    def _calculate_sequential_indices(self):
        """Calculate indices for sequential data splitting."""
        required_size = self.train_size + self.validation_size + self.predict_size
        self.log_debug(f"Base required size (train + val + predict): {required_size}")
        if not self.test_full_dataset:
            required_size += self.test_size
        self.log_debug(f"Total required size (including test): {required_size}")

        pool = self._index_pool
        start = random.randint(0, self.max_datapoints - required_size)
        self.train_indices = pool[start : start + self.train_size]
        if len(self.train_indices) > 0:
            self.log_info(f"Train indices: {self.train_indices[0]} - {self.train_indices[-1]}")

        self.val_indices = pool[
            start + self.train_size : start + self.train_size + self.validation_size
        ]
        if len(self.val_indices) > 0:
            self.log_info(f"Validation indices: {self.val_indices[0]} - {self.val_indices[-1]}")

        if self.test_full_dataset:
            self.test_indices = pool.copy()
        else:
            self.test_indices = pool[
                start + self.train_size + self.validation_size :
                start + self.train_size + self.validation_size + self.test_size
            ]
        if len(self.test_indices) > 0:
            self.log_info(f"Test indices: {self.test_indices[0]} - {self.test_indices[-1]}")

        test_offset = 0 if self.test_full_dataset else self.test_size
        self.predict_indices = pool[
            start + self.train_size + self.validation_size + test_offset :
            start + required_size
        ]
        if len(self.predict_indices) > 0:
            self.log_info(f"Predict indices: {self.predict_indices[0]} - {self.predict_indices[-1]}")

    def _calculate_random_indices(self):
        """Calculate indices for random data splitting in O(N) time."""
        all_indices = self._index_pool.tolist()
        shuffled = all_indices.copy()
        random.shuffle(shuffled)

        offset = 0
        self.train_indices = shuffled[offset : offset + self.train_size]
        offset += self.train_size
        self.log_info(f"Selected {len(self.train_indices)} random train indices.")
        self.log_debug(f"Train indices: {self.train_indices[:10]}{'...' if len(self.train_indices) > 10 else ''}")

        self.val_indices = shuffled[offset : offset + self.validation_size]
        offset += self.validation_size
        self.log_info(f"Selected {len(self.val_indices)} random validation indices.")
        self.log_debug(f"Validation indices: {self.val_indices[:10]}{'...' if len(self.val_indices) > 10 else ''}")

        if self.test_full_dataset:
            self.test_indices = all_indices
        else:
            self.test_indices = shuffled[offset : offset + self.test_size]
            offset += self.test_size
        self.log_info(f"Selected {len(self.test_indices)} random test indices.")
        self.log_debug(f"Test indices: {self.test_indices[:10]}{'...' if len(self.test_indices) > 10 else ''}")

        self.predict_indices = shuffled[offset : offset + self.predict_size]
        self.log_info(f"Selected {len(self.predict_indices)} random predict indices.")
        self.log_debug(f"Predict indices: {self.predict_indices[:10]}{'...' if len(self.predict_indices) > 10 else ''}")

        self.log_msg(f"Random split selected. Train indices size: {len(self.train_indices)}, "
                     f"Validation indices size: {len(self.val_indices)}, "
                     f"Test indices size: {len(self.test_indices)}, "
                     f"Predict indices size: {len(self.predict_indices)}")

    def _create_datasets(self):
        """Create datasets for train, validation, and test splits."""

        # Calculate indices for data splitting
        self.log_info("Calculating dataset split indices...")
        self._calculate_indices()
        self.log_info("Dataset split indices calculated.")

        # Log sizes
        self.log_msg(f"Train size: {self.train_size}, "
                     f"Validation size: {self.validation_size}, "
                     f"Test size: {self.test_size}, "
                     f"Predict size: {self.predict_size}")

        # Read trajectory data
        self.log_info("Reading trajectory data and labels...")
        trajs, labels = self.datareader.read(
            indices=[self.train_indices, self.val_indices, self.test_indices, self.predict_indices],
            labeler_type=self.labeler_type,
            labeler_args=self.labeler_args,
        )
        self.log_info("Finished reading trajectory data and labels.")

        # Cache surviving pre-filter frame positions and segment IDs per split
        # for gap-safe and boundary-safe time-lagged pairing
        split_positions = getattr(self.datareader, "last_split_frame_positions", None)
        split_names = ("train", "val", "test", "predict")
        if split_positions is not None and len(split_positions) >= 4:
            self._split_frame_indices = {
                name: np.asarray(split_positions[i], dtype=int).tolist()
                for i, name in enumerate(split_names)
            }
        else:
            self._split_frame_indices = {}

        split_segments = getattr(self.datareader, "last_split_segment_ids", None)
        if split_segments is not None and len(split_segments) >= 4:
            self._split_segment_ids = {
                name: np.asarray(split_segments[i], dtype=int).tolist()
                for i, name in enumerate(split_names)
            }
        else:
            self._split_segment_ids = {}

        # Cache lightweight sample frame snapshots before release_reader_memory() so
        # get_fake_systems() works cleanly without requiring an open trajectory reader.
        self._sample_fake_frames: List[Dict[str, Any]] = []
        for split_traj in trajs:
            if isinstance(split_traj, list):
                for frame in split_traj:
                    if hasattr(frame, "positions") and hasattr(frame, "get_cell"):
                        cell_arr = np.asarray(frame.get_cell(), dtype=np.float64)
                        has_cell = bool(np.any(cell_arr != 0))
                        raw_pbc = (
                            frame.get_pbc()
                            if hasattr(frame, "get_pbc")
                            else [has_cell, has_cell, has_cell]
                        )
                        pbc_flags = [bool(p) and has_cell for p in raw_pbc]
                        frame_atns = (
                            np.asarray(frame.get_atomic_numbers(), dtype=np.int32).copy()
                            if hasattr(frame, "get_atomic_numbers")
                            else np.asarray(self.atomic_numbers, dtype=np.int32).copy()
                        )
                        self._sample_fake_frames.append({
                            "atomic_numbers": frame_atns,
                            "positions": np.asarray(frame.positions, dtype=np.float64).copy(),
                            "cell": cell_arr.copy(),
                            "pbc": pbc_flags,
                        })
                        if len(self._sample_fake_frames) >= 2:
                            break
            if len(self._sample_fake_frames) >= 2:
                break

        # Create datasets
        (dataset_class,
         dataset_args,
         self.dl_cls) = get_dataset_cls_dl(
                            self.dataset_type,
                            self.dataset_args,
                            self.datareader
                        )

        dps = self.datareader.get_processors()
        for dp in dps:
            dataset_class = dp.get_dataset_wrapper(dataset_class, dataset_args)
            self.log_info(f"Applied processor {dp.__class__.__name__} to dataset class.")

        if self.train_size > 0 and len(trajs[0]) > 0:
            self.log_info(f"Creating training dataset with {len(trajs[0])} frames...")
            self.train_data = dataset_class(
                structures=trajs[0],
                labels=labels[0],
                args=dataset_args,
                **{**self.run_args, "tag": 'train'},
                )
        else:
            if self.train_size > 0 and len(trajs[0]) == 0:
                self.log_warn("Training split has 0 frames after reading/filtering.")
            self.train_data = []

        if self.validation_size > 0 and len(trajs[1]) > 0:
            self.log_info(f"Creating validation dataset with {len(trajs[1])} frames...")
            self.val_data = dataset_class(
                structures=trajs[1],
                labels=labels[1],
                args=dataset_args,
                **{**self.run_args, "verbose": False, "tag": 'val'},  # Disable verbose logging for validation dataset creation
            )
        else:
            if self.validation_size > 0 and len(trajs[1]) == 0:
                self.log_warn("Validation split has 0 frames after reading/filtering.")
            self.val_data = []

        if self.test_size > 0 and len(trajs[2]) > 0:
            self.log_info(f"Creating test dataset with {len(trajs[2])} frames...")
            self.test_data = dataset_class(
                structures=trajs[2],
                labels=labels[2],
                args=dataset_args,
                **{**self.run_args, "verbose": False, "tag": 'test'},  # Disable verbose logging for test dataset creation
            )
        else:
            if self.test_size > 0 and len(trajs[2]) == 0:
                self.log_warn("Test split has 0 frames after reading/filtering.")
            self.test_data = []

        if self.predict_size > 0 and len(trajs[3]) > 0:
            self.log_info(f"Creating predict dataset with {len(trajs[3])} frames...")
            self.predict_data = dataset_class(
                structures=trajs[3],
                labels=labels[3],
                args=dataset_args,
                **{**self.run_args, "verbose": False, "tag": 'predict'},  # Disable verbose logging for predict dataset creation
            )
        else:
            if self.predict_size > 0 and len(trajs[3]) == 0:
                self.log_warn("Predict split has 0 frames after reading/filtering.")
            self.predict_data = []

        # Set common attributes
        self.num_frames = len(self.train_data) + len(self.val_data) + len(self.test_data) + len(self.predict_data)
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
        self.label_list = self.datareader.get_label_names()

        self.log_msg(f"Loaded dataset with {self.num_frames} frames -> "
                     f"Train: {len(self.train_data)}, "
                     f"Validation: {len(self.val_data)}, "
                     f"Test: {len(self.test_data)}, "
                     f"Predict: {len(self.predict_data)}")
        self.log_msg(f"Datapoint shape: {self.datapoint_shape}")

        # Check batch sizes
        self._check_batch_sizes()
        self.release_reader_memory()

    # Coordinate-specific methods
    def get_atns(self):
        """
        Get atomic numbers.

        Returns
        -------
        numpy.ndarray
            Array of atomic numbers for the structure.
        """
        return self.atomic_numbers

    def get_bond_indices(self):
        """
        Get bond indices.

        Returns
        -------
        list of tuple
            List of tuples representing bond pairs.
        """
        return self.bonds

    def get_element_symbols(self):
        """
        Get element symbols.

        Returns
        -------
        list of str
            List of chemical element symbols for the structure.
        """
        return self.element_symbols

    def get_fake_systems(self, dtype: Optional[torch.dtype] = None):
        """
        Get fake metatomic systems for sanity-checking exported models.

        Uses lightweight frame snapshots cached before
        :meth:`release_reader_memory` so this method works safely on saved or
        memory-released DataModules without requiring an open trajectory reader.

        Parameters
        ----------
        dtype : torch.dtype, optional
            Floating-point dtype for ``positions`` and ``cell`` tensors.
            Defaults to ``torch.get_default_dtype()``.

        Returns
        -------
        list of metatomic.torch.System
            List of ``metatomic.torch.System`` objects initialized with cached
            sample frames (or a synthetic fallback frame).
        """
        from metatomic.torch import System

        target_dtype = dtype if dtype is not None else torch.get_default_dtype()
        at_types = self.atomic_numbers
        default_at_types = (
            at_types[0]
            if isinstance(at_types, (list, tuple))
            and len(at_types) > 0
            and isinstance(at_types[0], (list, tuple, np.ndarray))
            else at_types
        )

        cached_snaps = getattr(self, "_sample_fake_frames", None)
        if cached_snaps:
            return [
                System(
                    types=torch.tensor(
                        snap.get("atomic_numbers", default_at_types), dtype=torch.int32
                    ),
                    positions=torch.tensor(snap["positions"], dtype=target_dtype),
                    cell=torch.tensor(snap["cell"], dtype=target_dtype),
                    pbc=torch.tensor(snap["pbc"], dtype=torch.bool),
                )
                for snap in cached_snaps
            ]

        # Legacy fallback for saved datamodules without _sample_fake_frames:
        # 1) check open datareader, 2) check in-memory dataset structures, 3) synthetic zeros.
        sample_frames = []
        if (
            self.datareader is not None
            and getattr(self.datareader, "u", None) is not None
        ):
            n_frames = min(2, self.datareader.get_total_frames())
            if n_frames > 0:
                trajs, _ = self.datareader.read([list(range(n_frames))], labeler_type="DUMMY")
                sample_frames = trajs[0]

        if not sample_frames:
            for ds in (self.train_data, self.val_data, self.test_data, self.predict_data):
                structs = getattr(ds, "structures", None)
                if structs:
                    sample_frames = list(structs[:2])
                    break

        if not sample_frames:
            n_atoms = len(default_at_types)
            return [
                System(
                    types=torch.tensor(default_at_types, dtype=torch.int32),
                    positions=torch.zeros((n_atoms, 3), dtype=target_dtype),
                    cell=torch.zeros((3, 3), dtype=target_dtype),
                    pbc=torch.tensor([False, False, False], dtype=torch.bool),
                )
            ]

        fake_systems = []
        for frame in sample_frames:
            cell_arr = np.asarray(frame.get_cell(), dtype=np.float64)
            has_cell = bool(np.any(cell_arr != 0))
            raw_pbc = (
                frame.get_pbc()
                if hasattr(frame, "get_pbc")
                else [has_cell, has_cell, has_cell]
            )
            pbc_flags = [bool(p) and has_cell for p in raw_pbc]
            frame_types = (
                frame.get_atomic_numbers()
                if hasattr(frame, "get_atomic_numbers")
                else default_at_types
            )
            fake_systems.append(
                System(
                    types=torch.tensor(frame_types, dtype=torch.int32),
                    positions=torch.tensor(frame.positions, dtype=target_dtype),
                    cell=torch.tensor(cell_arr, dtype=target_dtype),
                    pbc=torch.tensor(pbc_flags, dtype=torch.bool),
                )
            )
        return fake_systems


# For backward compatibility
DefaultDatamodule = CoordinatesDataModule
