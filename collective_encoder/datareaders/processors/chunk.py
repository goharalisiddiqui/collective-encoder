from typing import Any, Dict, List

import einops
import numpy as np
import torch

from collective_encoder.datareaders.processors.base import BaseDataProcessor
from collective_encoder.datasets.base import BaseDataset


def _chunk(x, chunk_length, name):
    """
    Partition an array, tensor, list, or nested dictionary into fixed-length chunks.

    Parameters
    ----------
    x : numpy.ndarray, torch.Tensor, list, or dict
        Input data to reshape or slice into chunks of length ``chunk_length``.
        For arrays and tensors, the second-to-last axis is reshaped into
        ``(..., num_chunks, chunk_length, dim)``. Dictionaries are chunked
        recursively per key.
    chunk_length : int
        Number of consecutive elements per chunk.
    name : str
        Descriptive name of the input used in error messages.

    Returns
    -------
    numpy.ndarray, torch.Tensor, list, or dict
        Chunked data with the same container type as ``x``.

    Raises
    ------
    ValueError
        If an array or tensor cannot be rearranged cleanly by ``chunk_length``.
    TypeError
        If ``x`` is not a ``numpy.ndarray``, ``torch.Tensor``, ``list``, or ``dict``.
    """
    if isinstance(x, (np.ndarray, torch.Tensor)):
        try:
            return einops.rearrange(x, '... (a b) d -> ... a b d', b=chunk_length)
        except einops.EinopsError as e:
            raise ValueError(
                f"Error rearranging {name} with shape {tuple(x.shape)} "
                f"and chunk_length {chunk_length}: {e}"
            ) from e
    elif isinstance(x, list):
        return [x[i:i + chunk_length] for i in range(0, len(x), chunk_length)]
    elif isinstance(x, dict):
        return {k: _chunk(v, chunk_length, f"{name}[{k}]") for k, v in x.items()}
    else:
        raise TypeError(
            f"Unsupported type for {name}: {type(x)}. "
            f"Expected np.ndarray, torch.Tensor, or list."
        )

class ChunkMixin:
    """
    Mixin that chunks target sequences returned by a dataset and supports pickling.

    Combined dynamically with a dataset class by :func:`make_chunked_cls` so that
    each indexed sample's targets are reshaped into chunks of length
    ``chunk_length``.
    """
    _base_cls = None
    chunk_length = None

    def __getitem__(self, index):
        """
        Retrieve a dataset item and partition its targets into fixed-length chunks.

        Parameters
        ----------
        index : int
            Index of the sample to retrieve from the base dataset.

        Returns
        -------
        tuple
            A 2-tuple ``(targets, labels)`` where ``targets`` has been chunked
            using :func:`_chunk` with ``self.chunk_length``.
        """
        targets, labels = super().__getitem__(index)
        targets = _chunk(targets, self.chunk_length, "targets")
        return targets, labels

    def __reduce__(self):
        """
        Provide pickle reconstruction instructions for dynamically created chunked classes.

        Returns
        -------
        tuple
            A 3-tuple ``(_rebuild, (base_cls, chunk_length), state_dict)`` used
            by :mod:`pickle` to reconstruct the instance.
        """
        # (callable, args, state)
        return (_rebuild, (self._base_cls, self.chunk_length), self.__dict__)

def make_chunked_cls(base_cls, chunk_length):
    """
    Dynamically construct a dataset subclass that chunks targets via :class:`ChunkMixin`.

    Parameters
    ----------
    base_cls : type
        Base dataset class to wrap.
    chunk_length : int
        Number of consecutive frames per chunk.

    Returns
    -------
    type
        Dynamically created subclass named ``Chunked<base_cls.__name__>``
        inheriting from ``(ChunkMixin, base_cls)``.
    """
    return type(
        f"Chunked{base_cls.__name__}",
        (ChunkMixin, base_cls),
        {"_base_cls": base_cls, "chunk_length": chunk_length},
    )

def _rebuild(base_cls, chunk_length):
    """
    Reconstruct an uninitialized chunked dataset instance during unpickling.

    Parameters
    ----------
    base_cls : type
        Original dataset class that was wrapped with :class:`ChunkMixin`.
    chunk_length : int
        Chunk length stored on the dynamically generated class.

    Returns
    -------
    ChunkMixin
        Blank instance of the reconstructed chunked dataset class whose
        ``__dict__`` will be populated by :mod:`pickle`.
    """
    cls = make_chunked_cls(base_cls, chunk_length)
    return cls.__new__(cls)

class ChunkProcessor(BaseDataProcessor):
    """
    Turn a sequence of start indices into consecutive frame ranges of length `chunk_length`.
    """

    _IDENTIFIER = "CHUNK"
    _REQUIRED_ARGS = [
        'chunk_length',
    ]
    _COMPATIBLE_DATASETS = ["TIMESERIES", "ATOMISTIC_DARTS"]

    def get_dataset_wrapper(self,
        dataset_cls: BaseDataset,
        dataset_args: Dict[str, Any]
        ) -> BaseDataset:
        """
        Return a dataset wrapper class for the processed data.
        By default, it returns a simple wrapper that inherits from the provided dataset class.
        """
        if dataset_cls._IDENTIFIER not in self._COMPATIBLE_DATASETS:
            self.raise_error(
                f"{self._IDENTIFIER} Processor is not compatible with dataset {dataset_cls._IDENTIFIER}. "
                f"Compatible datasets: {self._COMPATIBLE_DATASETS}"
            )
        return make_chunked_cls(dataset_cls, self.chunk_length)

    def adjust_total_datapoints(self, total: int) -> int:
        """
        Return the maximum number of valid chunk start indices in a trajectory
        of ``total`` frames.
        """
        return max(0, int(total) - int(self.chunk_length) + 1)

    def prepare_seq(self, seq: List[int]) -> List[int]:
        """
        Expand start indices into consecutive frame ranges of length sequence_length.
        """
        return [j for i in seq for j in range(i, i + self.chunk_length)]
