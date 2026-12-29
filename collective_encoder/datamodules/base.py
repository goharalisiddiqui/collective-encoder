from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import gslibs.validation as gsv
import numpy as np
import pytorch_lightning as pl
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import ConcatDataset

from collective_encoder.common.module import CEModule


class BaseDataModule(CEModule, pl.LightningDataModule, ABC):
    """
    Base class for all PyTorch Lightning DataModules in the collective encoder framework.

    Provides common functionality for data normalization, dataloader creation,
    batch-size management, compatibility checking, and data analyser execution.
    This is a generic base class designed to work with any data modality
    (coordinates, COLVAR, KMC, etc.).

    Parameters
    ----------
    args : dict of str to Any, optional
        Configuration dictionary validated by :class:`~collective_encoder.common.module.CEModule`.
        Expected keys include:

        - ``train_size`` (int): Number of training samples (required).
        - ``batch_size`` (int, optional): Batch size for training (default ``1``; emits a warning when omitted).
        - ``validation_size`` (int, optional): Number of validation samples (default ``0``).
        - ``val_batch_size`` (int, optional): Batch size for validation (default ``0``).
        - ``test_size`` (int, optional): Number of test samples (default ``0``).
        - ``test_batch_size`` (int, optional): Batch size for testing (default ``0``).
        - ``predict_size`` (int, optional): Number of prediction samples (default ``0``).
        - ``predict_batch_size`` (int, optional): Batch size for prediction (default ``0``).
        - ``norm_type`` (str, optional): Normalization type, ``'standard'`` or ``'minmax'`` (default ``'standard'``).
        - ``num_workers`` (int, optional): Number of DataLoader worker processes (default ``1``).
        - ``persistent_workers`` (bool, optional): Whether to keep DataLoader worker processes alive across epochs when ``num_workers > 0`` (default ``True``).
        - ``lag`` (int, optional): Non-negative time lag (in dataset frames) for predictive time-lagged training ``x_t -> x_{t+lag}``. Default ``0`` (standard static reconstruction). Requires a sequential split when ``lag > 0``.
        - ``symmetric_lag`` (bool, optional): If ``True`` and ``lag > 0``, includes both forward ``(t -> t+lag)`` and backward ``(t+lag -> t)`` pairs in ``train_dataloader()`` for time-reversible equilibrium trajectories (default ``False``).
        - ``data_analysers`` (list of dict, optional): Analyser specifications run after data preparation (default ``None``).
    **kwargs : Any
        Additional runtime metadata keyword arguments forwarded to
        :class:`~collective_encoder.common.module.CEModule`.
    """

    # To be overridden by subclasses
    _IDENTIFIER: str = None
    _COMPATIBLE_DATAREADERS: List[str] = []
    _COMPATIBLE_DATASETS: List[str] = []
    _REQUIRED_ARGS = ['train_size']
    _OPTIONAL_ARGS = {
        'batch_size': 1,
        'validation_size': 0,
        'val_batch_size': 0,
        'test_size': 0,
        'test_batch_size': 0,
        'predict_size': 0,
        'predict_batch_size': 0,
        'norm_type': 'standard',
        'num_workers': 1,
        'persistent_workers': True,
        'drop_last': True,
        'lag': 0,
        'symmetric_lag': False,
        "data_analysers": None,
    }

    def __init__(self,
                 args: Dict[str, Any] = None,
                 **kwargs,
                 ):
        """
        Initialize the DataModule, validate dataset/batch sizes, and check compatibility.

        Parameters
        ----------
        args : dict of str to Any, optional
            Configuration dictionary containing split sizes, batch sizes,
            normalization settings, and optional data analyser definitions.
        **kwargs : Any
            Runtime metadata keyword arguments forwarded to
            :class:`~collective_encoder.common.module.CEModule`.

        Raises
        ------
        ValueError
            If both ``train_size`` and ``predict_size`` are zero, or if any
            configured datareader or dataset type is incompatible with this DataModule.
        """
        pl.LightningDataModule.__init__(self)
        CEModule.__init__(self, args, **kwargs)

        if args is None or "batch_size" not in args:
            self.log_warn(
                f"'batch_size' not specified for {self.__class__.__name__}; "
                f"defaulting to batch_size={self.batch_size}."
            )

        # Input validation
        gsv.check_int(
            non_negative=True,
            train_size=self.train_size,
            batch_size=self.batch_size,
            validation_size=self.validation_size,
            val_batch_size=self.val_batch_size,
            test_size=self.test_size,
            test_batch_size=self.test_batch_size,
            predict_size=self.predict_size,
            predict_batch_size=self.predict_batch_size,
            num_workers=self.num_workers,
            lag=self.lag,
        )
        if self.train_size + self.predict_size == 0:
            self.raise_error("At least one of train_size or predict_size must be greater than 0")
        self.save_hyperparameters()

        # Initialize common data attributes
        self.train_data = None
        self.val_data = None
        self.test_data = None
        self.predict_data = None
        self.target_scaler = None
        self.num_frames = 0
        self.datapoint_shape = None
        self.label_list = []

        # Dataloader class to be set by subclasses
        self.dl_cls = None
        self.check_module_compatibility()

    def _prepare_readers(self) -> None:
        """
        Optional lifecycle hook for initializing one or more data readers.

        Subclasses may override this hook (or implement single-/multi-reader
        helpers) to prepare their underlying :class:`BaseDataReader` instances
        before index calculation and dataset creation.
        """
        pass

    @abstractmethod
    def _calculate_indices(self) -> None:
        """
        Compute dataset split indices (train, val, test, predict).

        Subclasses must implement this method to populate split indices prior
        to reading datapoints and constructing dataset splits.
        """
        raise NotImplementedError("Subclasses must implement _calculate_indices")

    @abstractmethod
    def _create_datasets(self) -> None:
        """
        Read datapoints and instantiate train, validation, test, and predict datasets.

        Subclasses must implement this method to populate ``train_data``,
        ``val_data``, ``test_data``, ``predict_data``, ``datapoint_shape``,
        ``label_list``, and ``dl_cls``.
        """
        raise NotImplementedError("Subclasses must implement _create_datasets")

    def ext_analyse_data(
        self,
        data_analysers: List[Dict[str, Any]],
        metargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Run external data analysers on the prepared dataset splits.

        Parameters
        ----------
        data_analysers : list of dict
            List of analyser specification dictionaries, each containing
            ``analyser_type`` and optional ``analyser_args``.
        metargs : dict, optional
            Runtime metadata arguments (``run_dir``, ``verbose``,
            ``root_logger_name``) used to initialize the analysers. Defaults to
            ``self.get_run_args()`` when ``None``.
        """
        run_metargs = metargs if metargs is not None else self.get_run_args()
        self._call_analysers(data_analysers, metargs=run_metargs)

    def _analyze_data(self):
        """Run data analysis if data analysers are specified."""
        if self.data_analysers is None:
            return
        self._call_analysers(self.data_analysers, metargs=self.get_run_args())

    def _call_analysers(self,
                        data_analysers: List[Dict[str, Any]],
                        metargs: Dict[str, Any]):
        """
        Instantiate and execute registered data analysers across non-empty splits.

        Parameters
        ----------
        data_analysers : list of dict
            List of analyser specification dictionaries, each containing
            ``analyser_type`` and optional ``analyser_args``.
        metargs : dict of str to Any
            Runtime metadata arguments forwarded when initializing each analyser.
        """
        from collective_encoder.common.registry import get_module
        for analyser_info in data_analysers:
            analyser_type = analyser_info.get('analyser_type', None)
            analyser_args = dict(analyser_info.get('analyser_args') or {})
            if analyser_type is None:
                self.log_warn("Data analyser type not specified; skipping this analyser.")
                continue
            analyser_cls = get_module("dataanalysers", analyser_type)
            analyser_args['datamodule_args'] = self.get_args()
            analyser_args['datamodule_labels_list'] = self.get_label_names()
            analyser = analyser_cls(args=analyser_args,
                                    **metargs)
            if self.train_data is not None and len(self.train_data) > 0:
                analyser.write_data(self.train_data, label="train")
            if self.val_data is not None and len(self.val_data) > 0:
                analyser.write_data(self.val_data, label="val")
            if self.test_data is not None and len(self.test_data) > 0:
                analyser.write_data(self.test_data, label="test")
            if self.predict_data is not None and len(self.predict_data) > 0:
                analyser.write_data(self.predict_data, label="predict")

    def _get_lag_settings(self):
        """
        Return validated ``(lag, symmetric_lag)`` settings for this DataModule.

        Safe for older pickled checkpoints that do not define ``lag`` or
        ``symmetric_lag`` attributes.

        Returns
        -------
        tuple of (int, bool)
            ``(lag, symmetric_lag)`` pair.

        Raises
        ------
        ValueError
            If ``lag`` is not a non-negative integer, or if ``lag > 0`` on a
            non-sequential (randomly split) DataModule.
        """
        lag = getattr(self, "lag", 0)
        if lag is None:
            lag = 0
        if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
            self.raise_error(
                f"'lag' must be a non-negative integer >= 0, got {lag!r}.",
                ValueError,
            )
        if lag > 0 and getattr(self, "sequential", True) is False:
            self.raise_error(
                "Time-lagged training (lag > 0) requires a sequential DataModule "
                "split (sequential=True), because random splits destroy temporal ordering.",
                ValueError,
            )
        symmetric_lag = bool(getattr(self, "symmetric_lag", False))
        return lag, symmetric_lag

    def _wrap_time_lagged(
        self,
        data,
        apply_symmetric: bool = False,
        split_name: Optional[str] = None,
    ):
        """
        Wrap ``data`` in :class:`TimeLaggedDataset` when ``self.lag > 0``.

        Preserves per-split frame indices and segment/species IDs when present
        so time-lagged pairs never bridge across filtered frame gaps or
        multi-species boundaries.

        Parameters
        ----------
        data : torch.utils.data.Dataset
            Base split dataset to optionally wrap.
        apply_symmetric : bool, optional
            Whether to honor ``self.symmetric_lag`` for this split (enabled for
            training, disabled for validation/test). Default is ``False``.
        split_name : str, optional
            Split identifier (``"train"``, ``"val"``, ``"test"``, ``"predict"``)
            used to look up per-split frame/segment metadata.

        Returns
        -------
        torch.utils.data.Dataset
            ``data`` unchanged when ``lag == 0``, or a :class:`TimeLaggedDataset`.
        """
        lag, symmetric_lag = self._get_lag_settings()
        if lag == 0:
            return data
        from collective_encoder.datasets.time_lagged import TimeLaggedDataset

        frame_indices = None
        segment_ids = None
        if split_name is not None:
            split_frames = getattr(self, "_split_frame_indices", None)
            if isinstance(split_frames, dict) and split_name in split_frames:
                cand = split_frames[split_name]
                if cand is not None and len(cand) == len(data):
                    frame_indices = cand
            split_segs = getattr(self, "_split_segment_ids", None)
            if isinstance(split_segs, dict) and split_name in split_segs:
                cand_seg = split_segs[split_name]
                if cand_seg is not None and len(cand_seg) == len(data):
                    segment_ids = cand_seg

        # Fallback: extract species_id segment boundaries if present on dataset labels
        if segment_ids is None and hasattr(data, "labels") and isinstance(data.labels, dict):
            if "species_id" in data.labels and len(data.labels["species_id"]) == len(data):
                sid_t = data.labels["species_id"]
                if isinstance(sid_t, torch.Tensor):
                    segment_ids = sid_t.detach().cpu().reshape(-1).tolist()
                else:
                    segment_ids = np.asarray(sid_t).reshape(-1).tolist()

        return TimeLaggedDataset(
            data,
            lag=lag,
            symmetric=(symmetric_lag and apply_symmetric),
            frame_indices=frame_indices,
            segment_ids=segment_ids,
        )

    def _check_batch_sizes(self):
        """
        Default zero-valued optional batch sizes to their split sizes and validate bounds.

        Raises
        ------
        ValueError
            If any split's batch size is invalid or exceeds the corresponding dataset split size.
        """
        lag, symmetric_lag = self._get_lag_settings()

        if self.train_size > 0 and self.batch_size <= 0:
            self.raise_error(
                f"Batch size must be > 0 when train_size > 0, got {self.batch_size}."
            )

        if self.val_batch_size == 0:
            self.val_batch_size = self.validation_size
        if self.test_batch_size == 0:
            self.test_batch_size = self.test_size
        if self.predict_batch_size == 0:
            self.predict_batch_size = self.predict_size

        # Adjust defaulted eval batch sizes if post-processors (e.g. FilterProcessor) reduced split lengths
        if (
            self.val_data is not None
            and len(self.val_data) > 0
            and self.val_batch_size > len(self.val_data)
            and self.val_batch_size <= self.validation_size
        ):
            self.log_info(
                f"Adjusting val_batch_size from {self.val_batch_size} to {len(self.val_data)} "
                "to match filtered validation split length."
            )
            self.val_batch_size = len(self.val_data)
        if (
            self.test_data is not None
            and len(self.test_data) > 0
            and self.test_batch_size > len(self.test_data)
            and self.test_batch_size <= self.test_size
        ):
            self.log_info(
                f"Adjusting test_batch_size from {self.test_batch_size} to {len(self.test_data)} "
                "to match filtered test split length."
            )
            self.test_batch_size = len(self.test_data)
        if (
            self.predict_data is not None
            and len(self.predict_data) > 0
            and self.predict_batch_size > len(self.predict_data)
            and self.predict_batch_size <= self.predict_size
        ):
            self.predict_batch_size = len(self.predict_data)

        if lag > 0:
            if self.train_data is not None and len(self.train_data) > 0:
                if lag >= len(self.train_data):
                    self.raise_error(
                        f"lag ({lag}) must be smaller than training split length ({len(self.train_data)})."
                    )
                train_lagged = self._wrap_time_lagged(
                    self.train_data, apply_symmetric=True, split_name="train"
                )
                eff_train = len(train_lagged)
                if self.batch_size > eff_train:
                    self.raise_error(
                        f"Batch size ({self.batch_size}) exceeds effective time-lagged training size ({eff_train})."
                    )
            if self.val_data is not None and len(self.val_data) > 0:
                if lag >= len(self.val_data):
                    self.raise_error(
                        f"lag ({lag}) must be smaller than validation split length ({len(self.val_data)})."
                    )
                val_lagged = self._wrap_time_lagged(
                    self.val_data, apply_symmetric=False, split_name="val"
                )
                eff_val = len(val_lagged)
                if self.val_batch_size > eff_val and self.val_batch_size <= self.validation_size:
                    self.log_info(
                        f"Adjusting val_batch_size from {self.val_batch_size} to {eff_val} for lag={lag}."
                    )
                    self.val_batch_size = eff_val
            if self.test_data is not None and len(self.test_data) > 0:
                if lag >= len(self.test_data):
                    self.raise_error(
                        f"lag ({lag}) must be smaller than test split length ({len(self.test_data)})."
                    )
                test_lagged = self._wrap_time_lagged(
                    self.test_data, apply_symmetric=False, split_name="test"
                )
                eff_test = len(test_lagged)
                if self.test_batch_size > eff_test and self.test_batch_size <= self.test_size:
                    self.log_info(
                        f"Adjusting test_batch_size from {self.test_batch_size} to {eff_test} for lag={lag}."
                    )
                    self.test_batch_size = eff_test

        if self.train_size > 0 and self.batch_size > self.train_size:
            self.raise_error("Batch size must be less than or equal to the training size")
        if self.validation_size > 0 and self.val_batch_size > self.validation_size:
            self.raise_error("Validation batch size must be less than or equal to the validation size")
        if self.test_size > 0 and self.test_batch_size > self.test_size:
            self.raise_error("Test batch size must be less than or equal to the test size")
        if self.predict_size > 0 and self.predict_batch_size > self.predict_size:
            self.raise_error("Predict batch size must be less than or equal to the predict size")

    def set_batch_sizes(self, sizes: Dict[str, int]):
        """
        Update one or more split batch sizes and re-validate against split lengths.

        Parameters
        ----------
        sizes : dict of str to int
            Mapping with any subset of keys ``'batch_size'``, ``'val_batch_size'``,
            ``'test_batch_size'``, and ``'predict_batch_size'``.

        Raises
        ------
        ValueError
            If any updated batch size exceeds its corresponding split size.
        """
        if 'batch_size' in sizes:
            self.batch_size = sizes['batch_size']
        if 'val_batch_size' in sizes:
            self.val_batch_size = sizes['val_batch_size']
        if 'test_batch_size' in sizes:
            self.test_batch_size = sizes['test_batch_size']
        if 'predict_batch_size' in sizes:
            self.predict_batch_size = sizes['predict_batch_size']
        self._check_batch_sizes()

    def set_batch_size(self, batch_size: int):
        """
        Set the batch size for training.

        Parameters
        ----------
        batch_size : int
            New training batch size.
        """
        self.set_batch_sizes({'batch_size': batch_size})

    def set_val_batch_size(self, val_batch_size: int):
        """
        Set the batch size for validation.

        Parameters
        ----------
        val_batch_size : int
            New validation batch size.
        """
        self.set_batch_sizes({'val_batch_size': val_batch_size})

    def set_test_batch_size(self, test_batch_size: int):
        """
        Set the batch size for testing.

        Parameters
        ----------
        test_batch_size : int
            New test batch size.
        """
        self.set_batch_sizes({'test_batch_size': test_batch_size})

    def set_predict_batch_size(self, predict_batch_size: int):
        """
        Set the batch size for prediction.

        Parameters
        ----------
        predict_batch_size : int
            New prediction batch size.
        """
        self.set_batch_sizes({'predict_batch_size': predict_batch_size})

    def fit_target_scaler(self):
        """
        Fit the target scaler on available training, validation, and test data.

        No-op if ``self.target_scaler`` has already been fitted.

        Raises
        ------
        ValueError
            If ``self.norm_type`` is neither ``'standard'`` nor ``'minmax'``.
        """
        if self.target_scaler is not None:
            return

        if self.norm_type == 'standard':
            self.target_scaler = StandardScaler()
        elif self.norm_type == 'minmax':
            self.target_scaler = MinMaxScaler()
        else:
            raise ValueError(f"Normalization type {self.norm_type} not supported")

        def _to_scaler_numpy(arr: Any) -> np.ndarray:
            if isinstance(arr, torch.Tensor):
                t = arr.detach().cpu()
                if t.dtype == torch.bfloat16:
                    t = t.to(dtype=torch.float32)
                return t.numpy()
            return np.asarray(arr)

        # Fit target scaler strictly on training data to avoid val/test leakage.
        # Fall back to the first available non-empty split only when train_data is empty
        # (e.g., prediction-only datamodules with train_size=0).
        parts = []
        if self.train_data is not None and len(self.train_data) > 0:
            parts.append(_to_scaler_numpy(self.train_data.get_norm_data()))
        else:
            for fallback in (self.val_data, self.test_data, self.predict_data):
                if fallback is not None and len(fallback) > 0:
                    parts.append(_to_scaler_numpy(fallback.get_norm_data()))
                    break
        if not parts:
            self.raise_error("No non-empty dataset split available to fit target scaler.")
        data_to_normalize = np.vstack(parts)
        data_to_normalize = data_to_normalize.reshape(data_to_normalize.shape[0], -1)  # Flatten if necessary
        self.target_scaler.fit(data_to_normalize)

    def release_reader_memory(self) -> None:
        """
        Release heavy in-memory trajectory buffers held by attached datareaders.

        Invokes ``release_memory()`` on every unique datareader referenced by
        ``self.datareaders`` or ``self.datareader`` while preserving lightweight
        topology and schema metadata.
        """
        seen = set()
        readers = []
        if hasattr(self, "datareaders") and self.datareaders:
            readers.extend(self.datareaders)
        if hasattr(self, "datareader") and self.datareader is not None:
            readers.append(self.datareader)
        for dr in readers:
            if dr is None or id(dr) in seen:
                continue
            seen.add(id(dr))
            if hasattr(dr, "release_memory"):
                dr.release_memory()

    # Common dataloader methods
    def get_dataloader(
        self,
        data,
        batch_size,
        shuffle: bool = False,
        persistent_workers: Optional[bool] = None,
        drop_last: Optional[bool] = None,
    ):
        """
        Create a DataLoader for the given dataset using ``self.dl_cls`` or PyTorch's default.

        Parameters
        ----------
        data : torch.utils.data.Dataset
            Dataset instance to wrap.
        batch_size : int
            Number of samples per batch.
        shuffle : bool, optional
            Whether to shuffle samples each epoch. Defaults to ``False``.
        persistent_workers : bool, optional
            Whether to keep worker processes alive across epochs when
            ``self.num_workers > 0``. When ``None``, defaults to
            ``self.persistent_workers`` (``True``). Always forced to ``False``
            when ``self.num_workers == 0``.
        drop_last : bool, optional
            Whether to drop the final incomplete batch. Defaults to ``False``
            when ``None``.

        Returns
        -------
        torch.utils.data.DataLoader
            Configured DataLoader instance (or an instance of ``self.dl_cls``).
        """
        use_persistent = (
            bool(getattr(self, "persistent_workers", True))
            if persistent_workers is None
            else bool(persistent_workers)
        ) and self.num_workers > 0
        use_drop_last = False if drop_last is None else bool(drop_last)
        loader_cls = torch.utils.data.DataLoader if self.dl_cls is None else self.dl_cls
        return loader_cls(
            data,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=use_drop_last,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=use_persistent,
        )

    def train_dataloader(self):
        """
        Return the training DataLoader.

        Returns
        -------
        torch.utils.data.DataLoader
            Shuffled DataLoader over ``self.train_data`` (wrapped in
            :class:`TimeLaggedDataset` when ``lag > 0``).
        """
        use_drop_last = bool(getattr(self, "drop_last", True))
        train_ds = self._wrap_time_lagged(
            self.train_data, apply_symmetric=True, split_name="train"
        )
        if use_drop_last and 0 < len(train_ds) < self.batch_size:
            self.log_warn(
                f"Training dataset length ({len(train_ds)}) is smaller than "
                f"batch_size ({self.batch_size}); disabling drop_last to avoid 0 batches."
            )
            use_drop_last = False
        return self.get_dataloader(
            train_ds, self.batch_size, shuffle=True, drop_last=use_drop_last
        )

    def val_dataloader(self):
        """
        Return the validation DataLoader.

        Returns
        -------
        torch.utils.data.DataLoader
            Non-shuffled DataLoader over ``self.val_data`` (wrapped in
            :class:`TimeLaggedDataset` when ``lag > 0``).

        Raises
        ------
        ValueError
            If validation data is ``None`` or empty.
        """
        if self.val_data is None or len(self.val_data) == 0:
            raise ValueError("Validation data is not available")
        val_ds = self._wrap_time_lagged(
            self.val_data, apply_symmetric=False, split_name="val"
        )
        return self.get_dataloader(
            val_ds, self.val_batch_size, shuffle=False, drop_last=False
        )

    def test_dataloader(self):
        """
        Return the test DataLoader.

        Returns
        -------
        torch.utils.data.DataLoader
            Non-shuffled DataLoader over ``self.test_data`` (wrapped in
            :class:`TimeLaggedDataset` when ``lag > 0``).

        Raises
        ------
        ValueError
            If test data is ``None`` or empty.
        """
        if self.test_data is None or len(self.test_data) == 0:
            raise ValueError("Test data is not available")
        test_ds = self._wrap_time_lagged(
            self.test_data, apply_symmetric=False, split_name="test"
        )
        return self.get_dataloader(
            test_ds, self.test_batch_size, shuffle=False, drop_last=False
        )

    def predict_dataloader(self):
        """
        Return the prediction DataLoader over ``self.predict_data``.

        Uses ``self.predict_batch_size`` when positive, falling back to the
        full prediction split length.

        Returns
        -------
        torch.utils.data.DataLoader
            Non-shuffled DataLoader over ``self.predict_data``.

        Raises
        ------
        ValueError
            If prediction data is ``None`` or empty.
        """
        if self.predict_data is None or len(self.predict_data) == 0:
            raise ValueError("Predict data is not available")
        bs = int(getattr(self, "predict_batch_size", 0) or 0)
        if bs <= 0:
            bs = len(self.predict_data)
        return self.get_dataloader(
            self.predict_data, bs, shuffle=False, drop_last=False
        )

    def full_dataloader(self):
        """
        Return a single-batch DataLoader combining all available dataset splits.

        Returns
        -------
        torch.utils.data.DataLoader
            Non-shuffled DataLoader spanning train, validation, test, and
            prediction splits.
        """
        parts = [
            ds
            for ds in (self.train_data, self.val_data, self.test_data, self.predict_data)
            if ds is not None and len(ds) > 0
        ]
        if not parts:
            self.raise_error("No non-empty dataset splits are available for full_dataloader.")
        all_data = parts[0] if len(parts) == 1 else torch.utils.data.ConcatDataset(parts)
        return self.get_dataloader(
            all_data, len(all_data), shuffle=False, persistent_workers=False
        )

    def get_full_batch(self):
        """
        Retrieve a single batch containing all combined samples across splits.

        Returns
        -------
        Any
            The full batch yielded by :meth:`full_dataloader`.
        """
        dl = self.full_dataloader()
        return next(iter(dl))

    # Scaler methods
    def target_scaler_transform(self, X):
        """
        Transform data using the fitted target scaler.

        Parameters
        ----------
        X : array_like
            Input feature matrix to normalize.

        Returns
        -------
        numpy.ndarray
            Normalized data array.
        """
        self.fit_target_scaler()
        return self.target_scaler.transform(X)

    def target_inverse_scaler(self, X):
        """
        Inverse-transform normalized data back to the original scale.

        Parameters
        ----------
        X : array_like
            Normalized feature matrix.

        Returns
        -------
        numpy.ndarray
            Data array mapped back to original scale.
        """
        self.fit_target_scaler()
        return self.target_scaler.inverse_transform(X)

    def get_scaler_mean(self):
        """
        Return the location parameter of the fitted target scaler.

        Returns
        -------
        numpy.ndarray
            ``data_min_`` for ``'minmax'`` scaling, or ``mean_`` for ``'standard'`` scaling.
        """
        self.fit_target_scaler()
        if self.norm_type == 'minmax':
            return self.target_scaler.data_min_
        return self.target_scaler.mean_

    def get_scaler_var(self):
        """
        Return the per-feature variance (or squared scale) from the fitted target scaler.

        Returns
        -------
        numpy.ndarray
            ``target_scaler.var_`` for ``'standard'`` scaling, or
            ``target_scaler.data_range_ ** 2`` for ``'minmax'`` scaling.
        """
        self.fit_target_scaler()
        if self.norm_type == 'minmax':
            return self.target_scaler.data_range_ ** 2
        return self.target_scaler.var_

    def get_scaler_scale(self):
        """
        Return the per-feature scale divisor from the fitted target scaler.

        Returns
        -------
        numpy.ndarray
            ``data_range_`` (``max - min``, with ``0.0`` replaced by ``1.0`` for
            constant features to prevent division-by-zero ``NaN``s) for
            ``'minmax'`` scaling, or ``scale_`` (standard deviation) for
            ``'standard'`` scaling, so
            ``(x - get_scaler_mean()) / get_scaler_scale()`` normalizes inputs
            consistently for both scaler types.
        """
        self.fit_target_scaler()
        if self.norm_type == 'minmax':
            data_range = np.asarray(self.target_scaler.data_range_, dtype=np.float64)
            return np.where(data_range == 0.0, 1.0, data_range)
        return self.target_scaler.scale_

    # Dataset information methods
    def get_datapoint_shape(self):
        """
        Return the shape of a single datapoint in the dataset.

        Returns
        -------
        tuple of int or None
            Shape of a single datapoint, or ``None`` if not yet initialized.
        """
        return self.datapoint_shape

    def get_dataset(self):
        """
        Return the combined train, validation, and test dataset for full-data operations.

        Skips ``None`` or empty splits (e.g. ``[]``) so single-split DataModules
        return their raw :class:`BaseDataset` instance directly rather than a
        :class:`ConcatDataset` wrapper.

        Returns
        -------
        torch.utils.data.Dataset
            The single non-empty split dataset when only one split is populated,
            otherwise a :class:`torch.utils.data.ConcatDataset` of all non-empty
            splits.
        """
        parts = [
            ds
            for ds in (self.train_data, self.val_data, self.test_data)
            if ds is not None and len(ds) > 0
        ]
        if len(parts) == 1:
            return parts[0]
        if len(parts) > 1:
            return ConcatDataset(parts)
        return self.train_data

    def get_any_dataset(self):
        """
        Return the first non-empty dataset split among train, val, test, and predict.

        Returns
        -------
        torch.utils.data.Dataset
            The first available non-empty dataset split.

        Raises
        ------
        ValueError
            If all dataset splits are ``None`` or empty.
        """
        if self.train_data is not None and len(self.train_data) > 0:
            return self.train_data
        elif self.val_data is not None and len(self.val_data) > 0:
            return self.val_data
        elif self.test_data is not None and len(self.test_data) > 0:
            return self.test_data
        elif self.predict_data is not None and len(self.predict_data) > 0:
            return self.predict_data
        else:
            self.raise_error("No datasets are available to return")

    def get_train_dataset(self):
        """
        Return the training dataset.

        Returns
        -------
        torch.utils.data.Dataset or None
            The training dataset split.
        """
        return self.train_data

    def get_val_dataset(self):
        """
        Return the validation dataset.

        Returns
        -------
        torch.utils.data.Dataset or None
            The validation dataset split.
        """
        return self.val_data

    def get_test_dataset(self):
        """
        Return the test dataset.

        Returns
        -------
        torch.utils.data.Dataset or None
            The test dataset split.
        """
        return self.test_data

    def get_predict_dataset(self):
        """
        Return the prediction dataset.

        Returns
        -------
        torch.utils.data.Dataset or None
            The prediction dataset split.
        """
        return self.predict_data

    def set_num_workers(self, num_workers: int):
        """
        Set the number of worker processes used by DataLoaders.

        Parameters
        ----------
        num_workers : int
            Number of DataLoader worker processes.
        """
        self.num_workers = num_workers

    def get_label_names(self) -> List[str]:
        """
        Return the names of the label columns produced by the labeler.

        Returns
        -------
        list of str
            List of label names.
        """
        return self.label_list

    @classmethod
    def get_compatible_datareaders(cls) -> List[str]:
        """
        Return the list of datareader identifiers compatible with this DataModule.

        Returns
        -------
        list of str
            Supported datareader identifiers.
        """
        return cls._COMPATIBLE_DATAREADERS

    @classmethod
    def get_compatible_datasets(cls) -> List[str]:
        """
        Return the list of dataset identifiers compatible with this DataModule.

        Returns
        -------
        list of str
            Supported dataset identifiers.
        """
        return cls._COMPATIBLE_DATASETS

    def check_module_compatibility(self):
        """
        Check that configured ``datareader_type`` and ``dataset_type`` are compatible.

        Raises
        ------
        ValueError
            If the configured datareader or dataset identifier is not supported
            by this DataModule.
        """
        if hasattr(self, 'datareader_type') and self.datareader_type is not None:
            self.check_datareader_compatibility(self.datareader_type)
        if hasattr(self, 'dataset_type') and self.dataset_type is not None:
            self.check_dataset_compatibility(self.dataset_type)

    def check_datareader_compatibility(self, datareader_id : str):
        """
        Check if the provided datareader type is compatible with this DataModule.

        Parameters
        ----------
        datareader_id : str
            Identifier string of the datareader to validate.

        Raises
        ------
        ValueError
            If ``datareader_id`` is not in :meth:`get_compatible_datareaders`.
        """
        compatible_datareaders = self.get_compatible_datareaders()
        if datareader_id not in compatible_datareaders:
            raise ValueError(f"Datareader type {datareader_id} is not compatible "
                             f"with {type(self).__name__}, which supports "
                             f"{compatible_datareaders}")

    def check_dataset_compatibility(self, dataset_id : str):
        """
        Check if the provided dataset type is compatible with this DataModule.

        Parameters
        ----------
        dataset_id : str
            Identifier string of the dataset to validate.

        Raises
        ------
        ValueError
            If ``dataset_id`` is not in :meth:`get_compatible_datasets`.
        """
        compatible_datasets = self.get_compatible_datasets()
        if dataset_id not in compatible_datasets:
            raise ValueError(f"Dataset type {dataset_id} is not compatible "
                             f"with {type(self).__name__}, which supports "
                             f"{compatible_datasets}")
