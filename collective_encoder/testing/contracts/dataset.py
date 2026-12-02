"""Behavioral contract mixin for :class:`~collective_encoder.datasets.base.BaseDataset`."""

import numpy as np
import pytest
import torch

from collective_encoder.datasets.base import BaseDataset
from collective_encoder.testing.contracts.module import CEModuleContractMixin


class DatasetContractMixin(CEModuleContractMixin):
    """
    Reusable behavioral contract suite for :class:`BaseDataset` subclasses.

    Subclasses must provide a ``dataset_context`` fixture returning
    ``(dataset, extra_dict)`` where ``extra_dict`` contains ``"datareader"``,
    ``"expected_len"``, and ``"is_graph"``.
    """

    def test_prepare_dataset_returns_three_tuple(
        self, dataset_context: tuple, module_factory_spec: tuple
    ) -> None:
        """``_prepare_dataset(args, datareader)`` returns ``(cls, args_dict, dl_cls)``."""
        ds, extra = dataset_context
        cls, valid_args, _ = module_factory_spec
        out = cls._prepare_dataset(dict(valid_args), extra["datareader"])
        assert isinstance(out, tuple) and len(out) == 3
        ds_cls, prep_args, dl_cls = out
        assert issubclass(ds_cls, BaseDataset)
        assert isinstance(prep_args, dict)
        assert isinstance(dl_cls, type)

    def test_len_and_getitem_contract(self, dataset_context: tuple) -> None:
        """``__len__`` matches expected sample count; ``__getitem__`` works for valid indices and fails out of bounds."""
        ds, extra = dataset_context
        expected_len = extra["expected_len"]
        assert len(ds) == expected_len

        first = ds[0]
        last = ds[expected_len - 1]
        assert first is not None and last is not None
        if not extra.get("is_graph", False):
            assert isinstance(first, tuple) and len(first) == 2

        with pytest.raises(IndexError):
            _ = ds[expected_len + 10]

    def test_get_data_returns_aligned_pair(self, dataset_context: tuple) -> None:
        """``get_data()`` returns a 2-tuple ``(data, labels)`` with ``len(data) == len(ds)``."""
        ds, _ = dataset_context
        out = ds.get_data()
        assert isinstance(out, tuple) and len(out) == 2
        data, labels = out
        assert len(data) == len(ds)
        assert labels is not None

    def test_get_norm_data_is_finite_2d_ndarray(self, dataset_context: tuple) -> None:
        """``get_norm_data()`` returns a finite NumPy array with leading axis ``len(ds)``."""
        ds, _ = dataset_context
        norm_data = ds.get_norm_data()
        assert isinstance(norm_data, np.ndarray)
        assert norm_data.shape[0] == len(ds)
        assert norm_data.ndim >= 2
        assert np.all(np.isfinite(norm_data))

    def test_get_datapoint_shape_non_empty(self, dataset_context: tuple) -> None:
        """``get_datapoint_shape()`` returns a non-empty tuple or shape mapping."""
        ds, _ = dataset_context
        shape = ds.get_datapoint_shape()
        assert isinstance(shape, (tuple, dict))
        assert len(shape) > 0

    def test_dataloader_iteration_yields_batches(
        self, dataset_context: tuple, module_factory_spec: tuple
    ) -> None:
        """Iterating through the DataLoader class returned by ``_prepare_dataset`` succeeds."""
        ds, extra = dataset_context
        cls, valid_args, _ = module_factory_spec
        _, _, dl_cls = cls._prepare_dataset(dict(valid_args), extra["datareader"])
        dl = dl_cls(ds, batch_size=min(2, len(ds)), shuffle=False)
        batch = next(iter(dl))
        assert batch is not None
        if not extra.get("is_graph", False):
            assert isinstance(batch, (tuple, list)) and len(batch) == 2
            assert isinstance(batch[0], torch.Tensor)
