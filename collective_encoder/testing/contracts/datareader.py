"""Behavioral contract mixin for :class:`~collective_encoder.datareaders.base.BaseDataReader`."""

import pytest

from collective_encoder.datareaders.base import BaseDataReader
from collective_encoder.testing.contracts.module import CEModuleContractMixin


class DataReaderContractMixin(CEModuleContractMixin):
    """
    Reusable behavioral contract suite for :class:`BaseDataReader` subclasses.

    Subclasses must provide a ``datareader_context`` fixture returning
    ``(reader, extra_dict)`` where ``extra_dict`` contains ``"split_indices"``,
    ``"valid_labeler_type"``, ``"valid_labeler_args"``, and
    ``"invalid_labeler_type"``.
    """

    def test_frame_and_datapoint_counts_positive(
        self, datareader_context: tuple
    ) -> None:
        """Reader reports positive frame count and consistent datapoint count."""
        reader: BaseDataReader = datareader_context[0]
        total_frames = reader.get_total_frames()
        total_dp = reader.get_total_datapoints()
        assert isinstance(total_frames, int) and total_frames > 0
        assert isinstance(total_dp, int) and 0 <= total_dp <= total_frames

    def test_read_returns_aligned_two_tuple_and_sets_label_names(
        self, datareader_context: tuple
    ) -> None:
        """``read(indices, ...)`` returns a 2-tuple ``(splits, labels)`` aligned with ``indices``."""
        reader, extra = datareader_context
        splits_idx = extra["split_indices"]
        result = reader.read(
            indices=splits_idx,
            labeler_type=extra["valid_labeler_type"],
            labeler_args=extra["valid_labeler_args"],
        )
        assert isinstance(result, tuple) and len(result) == 2, (
            f"{type(reader).__name__}.read() must return a 2-tuple (data, labels), "
            f"got {type(result)} of len {len(result) if isinstance(result, tuple) else 'N/A'}"
        )
        data_splits, label_splits = result
        assert len(data_splits) == len(splits_idx)
        assert len(label_splits) == len(splits_idx)
        for req, d_split in zip(splits_idx, data_splits):
            assert len(d_split) == len(req)

        label_names = reader.get_label_names()
        assert isinstance(label_names, list) and len(label_names) > 0
        # Non-empty label splits should be dicts matching label_names
        for req, l_split in zip(splits_idx, label_splits):
            if len(req) > 0 and isinstance(l_split, dict):
                assert set(l_split.keys()) == set(label_names)

    def test_incompatible_labeler_raises_value_error(
        self, datareader_context: tuple
    ) -> None:
        """Requesting an incompatible labeler raises ``ValueError``."""
        reader, extra = datareader_context
        with pytest.raises(ValueError):
            reader.initialize_labeler(extra["invalid_labeler_type"], {})

    def test_release_memory_is_idempotent_and_preserves_frame_count(
        self, datareader_context: tuple
    ) -> None:
        """``release_memory()`` can be called multiple times safely while preserving frame count."""
        reader: BaseDataReader = datareader_context[0]
        frames_before = reader.get_total_frames()
        reader.release_memory()
        reader.release_memory()
        assert reader.get_total_frames() == frames_before
