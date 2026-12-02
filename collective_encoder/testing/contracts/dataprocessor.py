"""Behavioral contract mixin for :class:`~collective_encoder.datareaders.processors.base.BaseDataProcessor`."""

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from collective_encoder.datareaders.processors.base import BaseDataProcessor
from collective_encoder.datasets.positions import PositionsDataset
from collective_encoder.testing.contracts.module import CEModuleContractMixin


class DataProcessorContractMixin(CEModuleContractMixin):
    """
    Reusable behavioral contract suite for :class:`BaseDataProcessor` subclasses.

    Subclasses must provide a ``processor_context`` fixture returning a
    ``(processor, extra_dict)`` pair alongside the ``CEModuleContractMixin``
    fixtures.
    """

    def test_adjust_total_datapoints_non_negative_and_bounded(
        self, processor_context: tuple
    ) -> None:
        """``adjust_total_datapoints(total)`` returns a non-negative int for arbitrary totals."""
        processor: BaseDataProcessor = processor_context[0]

        @settings(max_examples=25, deadline=None)
        @given(total=st.integers(min_value=0, max_value=500))
        def _check(total: int) -> None:
            adjusted = processor.adjust_total_datapoints(total)
            assert isinstance(adjusted, (int, np.integer))
            assert 0 <= int(adjusted) <= total

        _check()

    def test_prepare_seq_returns_integer_sequence(self, processor_context: tuple) -> None:
        """``prepare_seq`` transforms an index list into a list of non-negative ints."""
        processor, extra = processor_context
        seq = list(extra["sample_seq"])
        out = processor.prepare_seq(seq)
        assert isinstance(out, list)
        assert all(isinstance(i, (int, np.integer)) and int(i) >= 0 for i in out)

    def test_postprocess_seq_returns_aligned_two_tuple(
        self, processor_context: tuple
    ) -> None:
        """``postprocess_seq(targets, labels)`` returns a 2-tuple with matching sample counts."""
        processor, extra = processor_context
        targets = extra["sample_targets"]
        labels = extra["sample_labels"]
        result = processor.postprocess_seq(targets, labels)
        assert isinstance(result, tuple) and len(result) == 2
        proc_t, proc_l = result
        assert proc_t is not None and proc_l is not None
        if isinstance(proc_t, (list, np.ndarray, torch.Tensor)) and isinstance(
            proc_l, (list, np.ndarray, torch.Tensor)
        ):
            assert len(proc_t) == len(proc_l)

    def test_get_dataset_wrapper_returns_class_or_raises_incompatibility(
        self, processor_context: tuple
    ) -> None:
        """``get_dataset_wrapper`` either returns a dataset subclass or raises ``ValueError`` for incompatible datasets."""
        processor: BaseDataProcessor = processor_context[0]
        compat = getattr(processor, "_COMPATIBLE_DATASETS", None)
        if compat is not None and PositionsDataset._IDENTIFIER not in compat:
            with pytest.raises(ValueError):
                processor.get_dataset_wrapper(PositionsDataset, {})
        else:
            wrapped = processor.get_dataset_wrapper(PositionsDataset, {})
            assert isinstance(wrapped, type) and issubclass(wrapped, PositionsDataset)
