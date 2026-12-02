from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple

from collective_encoder.common.module import CEModule
from collective_encoder.datalabelers.base import BaseLabeler
from collective_encoder.common.registry import get_module

class BaseDataReader(CEModule, ABC):
    """
    Abstract base class for data readers.

    Provides the common interface for reading raw trajectory or tabular data,
    initializing trajectory processors and labelers, validating read trajectory
    lengths, and exposing label metadata.

    Parameters
    ----------
    args : dict, optional
        Dictionary of configuration options. Optional keys include:
        - ``processors`` (list of dict, optional): List of processor
          configurations, each specifying ``'type'`` and optional ``'args'``.
          Defaults to ``[]``.
        - ``non_readability_tolerance`` (float, optional): Maximum allowed
          fraction of unreadable frames before raising a ``ValueError``.
          Defaults to ``0.02``.
    **kwargs : dict
        Additional keyword arguments forwarded to :class:`CEModule`.
    """
    _COMPATIBLE_LABELERS = ["CONCAT", "DUMMY"]

    _OPTIONAL_ARGS = {
        'processors': [],
        "non_readability_tolerance": 0.02,  # Allow up to 2% of frames to be unreadable before raising an error
    }
    
    def __init__(self, args: Dict[str, Any] = None, **kwargs):
        """
        Initialize the data reader and its configured processors.

        Parameters
        ----------
        args : dict, optional
            Configuration dictionary validated and bound by :class:`CEModule`.
        **kwargs : dict
            Additional keyword arguments forwarded to :class:`CEModule`.
        """
        super().__init__(args=args, **kwargs)
        self._add_processors()
    
    def get_processors(self) -> List[Any]:
        """
        Get the list of initialized data processors.

        Returns
        -------
        list
            List of initialized data processor instances.
        """
        return self.processors

    def release_memory(self) -> None:
        """
        Release heavy in-memory trajectory buffers (e.g., MDAnalysis universes
        and raw array datasets) once dataset extraction is complete.

        Subclasses should override this method to drop large in-memory objects
        while preserving lightweight topology and schema metadata such as atom
        numbers, bonds, element symbols, label names, and frame counts.
        """
        return None
    
    def _add_processors(self):
        """
        Instantiate all data processors configured in ``self.processors``.

        Resolves each processor class from the ``"dataprocessors"`` registry
        and replaces ``self.processors`` with the list of initialized processor
        instances.
        """
        processors = []
        for config in self.processors:
            processor_cls = get_module("dataprocessors", config['type'])
            processor_args = config.get('args', {})
            processors.append(
                processor_cls(
                    args=processor_args, 
                    **self.get_run_args()
                    )
                )
            self.log_msg(f"Initialized processor: {config['type']} with args {processor_args}")
        self.processors = processors
    
    def _validate_traj_length(self, 
        indices: List[int], 
        read_indices: List[Any],
        failed_indices: List[int],
        idx: int = None,
        ):
        
        """
        Validate that a read trajectory meets the expected frame count threshold.

        Logs a WARNING with the exact failed frame indices when frames are dropped,
        so downstream analysis tools can correlate the shortened trajectory.

        Parameters
        ----------
        indices : list of int
            Requested frame indices for the sequence.
        read_indices : list
            Successfully read frames or indices.
        failed_indices : list of int
            Frame indices that failed to load due to ``OSError``.
        idx : int, optional
            Sequence or split index (0: train, 1: val, 2: test, 3: predict),
            used for log and error messages.

        Raises
        ------
        ValueError
            If the number of successfully read frames is below
            ``len(indices) * (1 - self.non_readability_tolerance)``.
        """
        split_names = ['train', 'val', 'test', 'predict']
        if idx is None:
            split = "Unknown"
        elif 0 <= idx < len(split_names):
            split = split_names[idx]
        else:
            split = f'Sequence {idx}'
        if failed_indices:
            self.warn(
                f"[{split}] {len(failed_indices)} frame(s) could not be read "
                f"(OSError) and were skipped. Failed frame indices: {failed_indices}"
            )
        threshold = len(indices) * (1 - self.non_readability_tolerance)
        if len(read_indices) < threshold:
            self.raise_error(
                f"[{split}] Trajectory length {len(read_indices)} is less than the minimum expected "
                f"{threshold:.0f} frames (tolerance={self.non_readability_tolerance:.1%}). "
                f"Failed indices: {failed_indices}",
                ValueError
            )

    @abstractmethod
    def read(
        self,
        indices: List[List[int]],
        labeler_type: str = "DUMMY",
        labeler_args: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Tuple[Sequence[Any], Sequence[Any]]:
        """
        Read requested datapoint index splits and compute corresponding labels.

        Parameters
        ----------
        indices : list of list of int
            List of index sequences to read (e.g., train, val, test, predict splits).
        labeler_type : str, optional
            Registered labeler identifier used to compute target labels.
            Defaults to ``"DUMMY"``.
        labeler_args : dict, optional
            Configuration dictionary forwarded to the labeler. Defaults to ``None``.
        **kwargs : Any
            Optional reader-specific keyword arguments.

        Returns
        -------
        tuple of (Sequence, Sequence)
            A 2-tuple ``(data_splits, label_splits)`` where each sequence has the
            same length as ``indices`` and contains the extracted datapoints and
            corresponding labels for each split.

        Raises
        ------
        NotImplementedError
            If not implemented by a subclass.
        """
        raise NotImplementedError("Subclasses must implement read method")

    def get_total_datapoints(self) -> int:
        """
        Get the total number of datapoints the datareader can generate.

        Returns
        -------
        int
            The total number of datapoints or records available.
        """
        total = self.get_total_frames()
        for processor in self.get_processors():
            total = processor.adjust_total_datapoints(total)
        return total

    @abstractmethod
    def get_total_frames(self):
        """
        Method to get the total number of frames in the trajectory.

        Returns
        -------
        int
            The total number of frames or records available.

        Raises
        ------
        NotImplementedError
            If not implemented by a subclass.
        """
        raise NotImplementedError("Subclasses must implement get_total_frames method")
    
    def get_label_names(self) -> List[str]:
        """
        Get the names of the collective variables (labels).

        Returns
        -------
        list of str
            List of column names for the labels.

        Raises
        ------
        AttributeError
            If `label_list` has not been set (usually done during reading).
        """
        
        if not hasattr(self, 'label_list'):
            raise AttributeError(f"{type(self).__name__} does not have "
                                "'label_list' attribute. Ensure that the "
                                "trajectory has been read and labels have been "
                                "computed before calling get_label_names.")
        return self.label_list
    
    def initialize_labeler(self, labeler_type: str, labeler_args: dict) -> BaseLabeler:
        """
        Initialize the labeler based on the provided type and arguments.

        Parameters
        ----------
        labeler_type : str
            The type of labeler to use for computing labels. If ``None``,
            defaults to ``"DUMMY"``.
        labeler_args : dict
            Arguments to pass to the labeler for label computation.

        Returns
        -------
        BaseLabeler
            Initialized labeler instance.

        Raises
        ------
        ValueError
            If ``labeler_type`` is not in ``self._COMPATIBLE_LABELERS``.
        """
        if labeler_type is None:
            labeler_type = "DUMMY" 
        if labeler_type not in self._COMPATIBLE_LABELERS:
            raise ValueError(f"Labeler type '{labeler_type}' is not compatible with this data reader. "
                             f"Compatible labelers: {self._COMPATIBLE_LABELERS}")
        
        return self._initialize_labeler(labeler_type, labeler_args)
    
    @abstractmethod
    def _initialize_labeler(self, labeler_type: str, labeler_args: dict) -> BaseLabeler:
        """
        Internal method to initialize the labeler. Subclasses should implement this.

        Parameters
        ----------
        labeler_type : str
            The type of labeler to use for computing labels.
        labeler_args : dict
            Arguments to pass to the labeler for label computation.

        Returns
        -------
        BaseLabeler
            Initialized labeler instance.

        Raises
        ------
        NotImplementedError
            If not implemented by a subclass.
        """
        raise NotImplementedError("Subclasses must implement _initialize_labeler method")