"""Behavioral contract mixin for :class:`~collective_encoder.datalabelers.base.BaseLabeler`."""

import numpy as np

from collective_encoder.datalabelers.base import BaseLabeler
from collective_encoder.testing.contracts.module import CEModuleContractMixin


class DataLabelerContractMixin(CEModuleContractMixin):
    """
    Reusable behavioral contract suite for :class:`BaseLabeler` subclasses.

    Subclasses must provide a ``labeler_context`` fixture returning
    ``(labeler, extra_dict)`` where ``extra_dict`` contains ``"indices"``
    and ``"reinit_kwargs"``.
    """

    def test_get_label_names_returns_non_empty_list_of_strings(
        self, labeler_context: tuple
    ) -> None:
        """``get_label_names()`` returns a non-empty list of unique non-empty strings."""
        labeler: BaseLabeler = labeler_context[0]
        names = labeler.get_label_names()
        assert isinstance(names, list) and len(names) > 0
        assert all(isinstance(n, str) and len(n) > 0 for n in names)
        assert len(names) == len(set(names)), f"Duplicate label names: {names}"

    def test_compute_returns_dict_matching_label_names_and_indices(
        self, labeler_context: tuple
    ) -> None:
        """``compute(indices)`` returns a dict matching ``get_label_names()`` with aligned finite arrays."""
        labeler, extra = labeler_context
        indices = list(extra["indices"])
        names = labeler.get_label_names()

        out = labeler.compute(indices)
        assert isinstance(out, dict), (
            f"{type(labeler).__name__}.compute() must return a dict, got {type(out)}"
        )
        assert set(out.keys()) == set(names), (
            f"{type(labeler).__name__}.compute() keys {set(out.keys())} "
            f"!= get_label_names() {set(names)}"
        )
        for key, val in out.items():
            arr = np.asarray(val, dtype=float)
            assert arr.size > 0, f"Label '{key}' returned empty array for {len(indices)} indices"
            assert np.all(np.isfinite(arr)), f"Label '{key}' contains non-finite values"
            # Multi-frame compute returns leading axis == len(indices) or per-frame vector
            if arr.ndim >= 2:
                assert arr.shape[0] == len(indices) or len(indices) == 1

    def test_reinitialize_preserves_compute_contract(
        self, labeler_context: tuple
    ) -> None:
        """``reinitialize(**reinit_kwargs)`` succeeds and leaves ``compute()`` functional."""
        labeler, extra = labeler_context
        indices = list(extra["indices"])
        before = labeler.compute([indices[0]])
        labeler.reinitialize(**extra.get("reinit_kwargs", {}))
        after = labeler.compute([indices[0]])
        assert set(before.keys()) == set(after.keys())
        for k in before:
            np.testing.assert_allclose(
                np.asarray(before[k], dtype=float),
                np.asarray(after[k], dtype=float),
                rtol=1e-5,
                atol=1e-6,
            )
