from typing import Any, Dict, List, Optional, Tuple, Union

import gslibs.validation as gsv
import numpy as np
import torch
from gslibs.utils.plumed import plumed_outfile_reader

from collective_encoder.common.registry import get_module
from collective_encoder.datalabelers.base import BaseLabeler
from collective_encoder.datareaders.base import BaseDataReader


class PlumedOutputReader(BaseDataReader):
    """
    Data reader for PLUMED output files.

    Reads collective variable data from PLUMED output files using the
    plumed_outputfile_reader utility function. This reader is designed
    for analyzing collective variables and order parameters computed
    during molecular dynamics simulations.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary containing ``plumed_file`` and optional
        ``columns``, ``ignore_list``, and ``column_match``.
    plumed_file : str, optional
        Path to the PLUMED output file (can also be passed via ``args``).
    columns : list of str, optional
        Specific columns to read from the file. If None, reads all available columns.
    ignore_list : list of str, optional
        List of columns to ignore when reading. Default includes '#!' and 'FIELDS' tokens.
    column_match : str, optional
        String pattern to match column names. Only columns containing this pattern will be read.
    kwargs : dict
        Additional arguments passed to the parent class.
    """
    _IDENTIFIER = "PLUMED_OUTPUT"
    _COMPATIBLE_LABELERS = BaseDataReader._COMPATIBLE_LABELERS + ["COLUMN_SELECTOR"]
    _REQUIRED_ARGS = ["plumed_file"]
    _OPTIONAL_ARGS = BaseDataReader._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "columns": None,
        "ignore_list": None,
        "column_match": None,
    })

    def __init__(self,
                 args: Optional[Dict[str, Any]] = None,
                 plumed_file: Optional[str] = None,
                 columns: Optional[List[str]] = None,
                 ignore_list: Optional[List[str]] = None,
                 column_match: Optional[str] = None,
                 **kwargs):
        merged_args = dict(args) if args is not None else {}
        if plumed_file is not None:
            merged_args["plumed_file"] = plumed_file
        if columns is not None:
            merged_args["columns"] = columns
        if ignore_list is not None:
            merged_args["ignore_list"] = ignore_list
        if column_match is not None:
            merged_args["column_match"] = column_match

        super().__init__(args=merged_args, **kwargs)

        self.ignore_list = self.ignore_list or []

        # Check if file exists and validate column selection arguments
        gsv.check_exists(plumed_file=self.plumed_file)
        gsv.check_mutually_exclusive(
            columns=self.columns,
            column_match=self.column_match,
            require_one=False,
        )
        self.log_msg(f"Loading PLUMED output from file {self.plumed_file}")

        # Read the data using the utility functions
        try:
            self.data = plumed_outfile_reader(
                plumed_outfile=self.plumed_file,
                columns=self.columns,
                ignore_list=self.ignore_list,
                column_match=self.column_match,
                vstime=False
            )

        except Exception as e:
            raise ValueError(f"Failed to read PLUMED output file {self.plumed_file}: {e}")

        self.log_msg(f"Successfully loaded PLUMED data with shape {self.data.shape}")
        self.log_msg(f"Available columns: {list(self.data.columns)}")

        # Set up data properties
        self._setup_data_properties()

    def _setup_data_properties(self):
        """
        Set up properties (like label list, number of features, and frame count)
        from the loaded dataframe.
        """
        # Set up label information based on columns
        self.label_list = list(self.data.columns)
        self.n_features = len(self.label_list)
        self.n_frames = len(self.data)

    def get_total_frames(self) -> int:
        """
        Get the total number of frames (data points) in the PLUMED output.

        Returns
        -------
        int
            Number of frames (rows) in the dataset.
        """
        return self.n_frames

    def read(
        self,
        indices: List[List[int]],
        labeler_type: str = "DUMMY",
        labeler_args: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Tuple[List[np.ndarray], List[Dict[str, torch.Tensor]]]:
        self.log_msg("Reading PLUMED collective variable data...")

        if labeler_type in (None, "Dummy"):
            labeler_type = "DUMMY"

        labeler = self.initialize_labeler(
            labeler_type=labeler_type,
            labeler_args=labeler_args or {},
        )
        self.label_list = labeler.get_label_names()

        trajs, labels = [], []
        drop_cols_set = set()
        if hasattr(labeler, "columns") and labeler.columns:
            drop_cols_set.update(labeler.columns)
        elif hasattr(labeler, "child_labelers"):
            for child in labeler.child_labelers:
                if hasattr(child, "columns") and child.columns:
                    drop_cols_set.update(child.columns)
        if not drop_cols_set:
            drop_cols_set.update(self.label_list)
        drop_cols = list(drop_cols_set)

        self.last_split_frame_positions: List[np.ndarray] = []
        for seq_idx, seq_indices in enumerate(indices):
            processed_seq = list(seq_indices)
            for processor in self.processors:
                processed_seq = processor.prepare_seq(processed_seq)

            # Extract data for this sequence
            seq_data = self.data.iloc[processed_seq]

            # Exclude any columns used in labels
            seq_data = seq_data.drop(columns=drop_cols, errors='ignore')

            # Convert to numpy array
            traj_data = seq_data.values  # Shape: (n_frames, n_features)

            target_dtype = torch.get_default_dtype()
            if len(processed_seq) == 0:
                label_data = {
                    k: torch.zeros((0, 0), dtype=target_dtype)
                    for k in self.label_list
                }
            else:
                raw_dict = labeler.compute(processed_seq)
                label_data = {}
                for k, v in raw_dict.items():
                    arr = np.asarray(v, dtype=float)
                    if arr.ndim == 1:
                        arr = arr.reshape(len(processed_seq), -1)
                    label_data[k] = torch.as_tensor(arr, dtype=target_dtype)

            split_positions = np.arange(len(traj_data), dtype=int)
            for processor in self.processors:
                if (
                    hasattr(processor, "should_apply_to_split")
                    and not processor.should_apply_to_split(seq_idx)
                ):
                    continue
                traj_data, label_data = processor.postprocess_seq(traj_data, label_data)
                mask = getattr(processor, "last_mask", None)
                if mask is not None and len(mask) == len(split_positions):
                    split_positions = split_positions[np.asarray(mask, dtype=bool)]
                elif len(traj_data) != len(split_positions):
                    split_positions = np.arange(len(traj_data), dtype=int)
            self.last_split_frame_positions.append(split_positions)

            trajs.append(traj_data)
            labels.append(label_data)

        self.log_msg(f"Finished reading PLUMED data. "
                    f"Read {len(trajs)} sequences with shapes "
                    f"{[t.shape for t in trajs]}.")

        return trajs, labels

    def release_memory(self) -> None:
        """Release the in-memory PLUMED DataFrame after datasets are created."""
        self.data = None

    def _initialize_labeler(
        self,
        labeler_type: str,
        labeler_args: Dict[str, Any],
    ) -> BaseLabeler:
        labeler_cls = get_module("datalabelers", labeler_type)
        return labeler_cls(
            dataframe=self.data,
            args=labeler_args or {},
            **self.get_run_args(),
        )

    def read_trajectory(
        self,
        indices: List[List[int]],
        labeler_type: str = "DUMMY",
        labeler_args: Optional[Dict[str, Union[str, float, List[int]]]] = None,
    ) -> Tuple[List[np.ndarray], List[Dict[str, torch.Tensor]]]:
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
