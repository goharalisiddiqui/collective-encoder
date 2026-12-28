from typing import Dict, List, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from .base import BaseDataset


class ColvarDataset(Dataset, BaseDataset):
    """
    Dataset for collective variable data from PLUMED output files.

    Each data point is a 1-D feature vector produced by
    :class:`~collective_encoder.datareaders.plumed_output.PlumedOutputReader`.
    Unlike coordinate datasets this class accepts a 2-D numpy array
    ``(n_frames, n_features)`` rather than a list of ASE :class:`ase.Atoms`
    objects — the two formats share the same constructor keyword so that
    :class:`~collective_encoder.datamodules.coordinates.CoordinatesDataModule`'s
    ``_create_datasets()`` method works unchanged.

    Parameters
    ----------
    structures : numpy.ndarray or list of numpy.ndarray
        Array of features, shape (n_frames, n_features).
    labels : numpy.ndarray or list of numpy.ndarray
        Array of corresponding labels.
    dataset_args : dict, optional
        Configuration dictionary (empty for this dataset type).
    kwargs : dict
        Additional keyword arguments (e.g. ``tag``).
    """

    _IDENTIFIER = "COLVAR"
    _REQUIRED_ARGS: List[str] = []
    _OPTIONAL_ARGS: Dict[str, object] = {}

    def __init__(
        self,
        structures: Union[np.ndarray, List[np.ndarray]],
        labels: Union[np.ndarray, List[np.ndarray]],
        args: Dict[str, Union[float, int, str]] = None,
        dataset_args: Dict[str, Union[float, int, str]] = None,
        **kwargs,
    ):
        Dataset.__init__(self)
        resolved_args = args if args is not None else dataset_args
        BaseDataset.__init__(self, args=resolved_args, **kwargs)

        # structures: 2-D array (n_frames, n_features) or list of 1-D arrays
        if isinstance(structures, np.ndarray) and structures.ndim == 2:
            self.data = [
                torch.tensor(structures[i], dtype=self.dtype)
                for i in range(len(structures))
            ]
        else:
            self.data = [torch.tensor(s, dtype=self.dtype) for s in structures]

        self.labels = self._normalize_labels_to_list(labels, len(self.data), flatten=True)

    def __len__(self) -> int:
        """
        Return the number of samples in the dataset.

        Returns
        -------
        int
            Total number of samples.
        """
        return len(self.data)

    def __getitem__(self, index: int):
        """
        Get the sample at the specified index.

        Parameters
        ----------
        index : int
            Index of the sample to retrieve.

        Returns
        -------
        tuple
            Tuple of `(features, labels)` as PyTorch tensors.
        """
        return self.data[index], self.labels[index]

    def get_data(self):
        return (
            np.array([self._tensor_to_numpy(d) for d in self.data]),
            np.array([self._tensor_to_numpy(lbl) for lbl in self.labels]),
        )

    def get_norm_data(self) -> np.ndarray:
        """
        Return array of data used to fit normalizers (scalers).

        Returns
        -------
        numpy.ndarray
            Data to be normalized.
        """
        return np.array([self._tensor_to_numpy(d) for d in self.data])

    def get_datapoint_shape(self) -> tuple:
        """
        Return the shape of a single data point's features.

        Returns
        -------
        tuple
            The shape of the extracted features.
        """
        return tuple(self.data[0].shape)
