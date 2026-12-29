"""Time-lagged dataset wrapper for predictive representation learning (x_t -> x_{t+lag})."""

from typing import Any, List, Optional, Sequence, Tuple

from torch.utils.data import Dataset


def _is_pyg_data(obj: Any) -> bool:
    """Return True if ``obj`` is a PyTorch Geometric ``Data`` / ``BaseData`` instance."""
    try:
        from torch_geometric.data import BaseData
        return isinstance(obj, BaseData)
    except ImportError:
        return False


class TimeLaggedDataset(Dataset):
    """
    Picklable dataset wrapper yielding time-lagged ``(x_t, labels_t, x_{t+lag})`` tuples.

    Wraps any sequential dataset whose ``__getitem__(idx)`` returns a 2-tuple
    ``(data, labels)`` and pairs each frame ``t`` with the future frame
    ``t + lag`` as the reconstruction target while keeping ``labels_t`` aligned
    with the encoded input frame ``x_t``.

    When ``frame_indices`` and/or ``segment_ids`` are supplied, pairs are
    constructed strictly within the same segment (e.g. molecular species or
    trajectory chunk) and only when the logical frame offset equals ``lag``,
    ensuring pairs never bridge across :class:`FilterProcessor` gaps or
    multi-species boundaries.

    When ``symmetric=True``, also appends the reverse-time pairs
    ``(x_{t+lag}, labels_{t+lag}, x_t)`` to enforce time-reversal symmetry on
    equilibrium trajectories.

    Parameters
    ----------
    base_dataset : torch.utils.data.Dataset
        Underlying sequential dataset returning ``(data, labels)`` per index.
    lag : int, optional
        Positive integer lag time (in dataset frame steps). Default is ``1``.
    symmetric : bool, optional
        If ``True``, yields both forward ``(t -> t + lag)`` and backward
        ``(t + lag -> t)`` pairs, doubling the effective length. Default is ``False``.
    frame_indices : sequence of int, optional
        Pre-filter sequential frame position for each item in ``base_dataset``.
        When provided, pair ``(i, j)`` is only valid if
        ``frame_indices[j] - frame_indices[i] == lag`` (within the same segment).
    segment_ids : sequence of Any, optional
        Segment / species identifier for each item in ``base_dataset``. Pairs
        never bridge across different segment IDs.

    Raises
    ------
    ValueError
        If ``lag`` is not a positive integer, ``lag >= len(base_dataset)``,
        metadata lengths do not match ``len(base_dataset)``, or no valid pairs
        remain after respecting frame gaps and segment boundaries.
    TypeError
        If ``base_dataset`` returns PyTorch Geometric ``Data`` objects or items
        that are not 2-tuples ``(data, labels)``.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        lag: int = 1,
        symmetric: bool = False,
        frame_indices: Optional[Sequence[int]] = None,
        segment_ids: Optional[Sequence[Any]] = None,
    ) -> None:
        if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
            raise ValueError(f"'lag' must be a positive integer >= 1, got {lag!r}.")
        n_base = len(base_dataset)
        if lag >= n_base:
            raise ValueError(
                f"Time lag ({lag}) must be strictly smaller than dataset length ({n_base})."
            )

        # Guard incompatible datasets (e.g. BondGraphDataset returning PyG Data)
        sample = base_dataset[0]
        if _is_pyg_data(sample) or not (
            isinstance(sample, (tuple, list)) and len(sample) == 2
        ):
            raise TypeError(
                f"TimeLaggedDataset requires base_dataset items to be 2-tuples (data, labels), "
                f"got {type(sample).__name__}. Graph datasets returning PyTorch Geometric Data "
                f"objects (e.g., BondGraphDataset) are not supported for time-lagged pairing."
            )

        if frame_indices is not None and len(frame_indices) != n_base:
            raise ValueError(
                f"frame_indices length ({len(frame_indices)}) must match "
                f"base_dataset length ({n_base})."
            )
        if segment_ids is not None and len(segment_ids) != n_base:
            raise ValueError(
                f"segment_ids length ({len(segment_ids)}) must match "
                f"base_dataset length ({n_base})."
            )

        self.base_dataset = base_dataset
        self.lag = lag
        self.symmetric = bool(symmetric)
        self._pairs: Optional[List[Tuple[int, int]]] = None

        if frame_indices is not None or segment_ids is not None:
            f_idx_list = (
                [int(x) for x in frame_indices]
                if frame_indices is not None
                else list(range(n_base))
            )
            seg_list = (
                list(segment_ids)
                if segment_ids is not None
                else [0] * n_base
            )
            pos_map = {}
            for pos, (seg, f_idx) in enumerate(zip(seg_list, f_idx_list)):
                key = (seg, f_idx)
                if key in pos_map:
                    raise ValueError(
                        f"Duplicate (segment_id, frame_index) key {key!r} at positions "
                        f"{pos_map[key]} and {pos} in TimeLaggedDataset. Ensure distinct "
                        f"trajectories use unique segment_ids and unique frame_indices."
                    )
                pos_map[key] = pos
            pairs: List[Tuple[int, int]] = []
            for pos, (seg, f_idx) in enumerate(zip(seg_list, f_idx_list)):
                dst_pos = pos_map.get((seg, f_idx + lag))
                if dst_pos is not None:
                    pairs.append((pos, dst_pos))
            if not pairs:
                raise ValueError(
                    f"No valid time-lagged pairs exist for lag={lag} after "
                    f"accounting for frame gaps and segment boundaries."
                )
            self._pairs = pairs
            self.n_pairs = len(pairs)
        else:
            self.n_pairs = n_base - lag

    def __len__(self) -> int:
        """
        Return the number of time-lagged pairs in the wrapped dataset.

        Returns
        -------
        int
            ``n_pairs`` when ``symmetric=False``, or ``2 * n_pairs`` when
            ``symmetric=True``.
        """
        return 2 * self.n_pairs if self.symmetric else self.n_pairs

    def __getitem__(self, index: int) -> Tuple[Any, Any, Any]:
        """
        Return the ``(x_input, labels_input, x_target)`` tuple for ``index``.

        Parameters
        ----------
        index : int
            Pair index in ``[-len(self), len(self) - 1]``.

        Returns
        -------
        tuple of (Any, Any, Any)
            ``(x_t, labels_t, x_{t+lag})`` for forward indices, or
            ``(x_{t+lag}, labels_{t+lag}, x_t)`` for backward indices when
            ``symmetric=True``.

        Raises
        ------
        IndexError
            If ``index`` is out of bounds.
        """
        total = len(self)
        if index < 0:
            index += total
        if index < 0 or index >= total:
            raise IndexError(f"Index {index} out of range for TimeLaggedDataset of length {total}.")

        if index < self.n_pairs:
            src_idx, dst_idx = (
                self._pairs[index] if self._pairs is not None else (index, index + self.lag)
            )
            data_t, labels_t = self.base_dataset[src_idx]
            data_lag, _ = self.base_dataset[dst_idx]
            return data_t, labels_t, data_lag

        pair_idx = index - self.n_pairs
        src_idx, dst_idx = (
            self._pairs[pair_idx] if self._pairs is not None else (pair_idx, pair_idx + self.lag)
        )
        data_lag, labels_lag = self.base_dataset[dst_idx]
        data_t, _ = self.base_dataset[src_idx]
        return data_lag, labels_lag, data_t

    def get_datapoint_shape(self) -> tuple:
        """Forward ``get_datapoint_shape()`` to the underlying base dataset."""
        return self.base_dataset.get_datapoint_shape()

    def get_norm_data(self):
        """Forward ``get_norm_data()`` to the underlying base dataset."""
        return self.base_dataset.get_norm_data()
