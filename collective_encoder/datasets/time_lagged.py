"""Time-lagged dataset wrapper for predictive representation learning (x_t -> x_{t+lag})."""

from typing import Any, Tuple

from torch.utils.data import Dataset


class TimeLaggedDataset(Dataset):
    """
    Picklable dataset wrapper yielding time-lagged ``(x_t, labels_t, x_{t+lag})`` tuples.

    Wraps any sequential dataset whose ``__getitem__(idx)`` returns a 2-tuple
    ``(data, labels)`` and pairs each frame ``t`` with the future frame
    ``t + lag`` as the reconstruction target while keeping ``labels_t`` aligned
    with the encoded input frame ``x_t``.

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

    Raises
    ------
    ValueError
        If ``lag`` is not a positive integer or ``lag >= len(base_dataset)``.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        lag: int = 1,
        symmetric: bool = False,
    ) -> None:
        if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
            raise ValueError(f"'lag' must be a positive integer >= 1, got {lag!r}.")
        n_base = len(base_dataset)
        if lag >= n_base:
            raise ValueError(
                f"Time lag ({lag}) must be strictly smaller than dataset length ({n_base})."
            )
        self.base_dataset = base_dataset
        self.lag = lag
        self.symmetric = bool(symmetric)
        self.n_pairs = n_base - lag

    def __len__(self) -> int:
        """
        Return the number of time-lagged pairs in the wrapped dataset.

        Returns
        -------
        int
            ``len(base_dataset) - lag`` when ``symmetric=False``, or
            ``2 * (len(base_dataset) - lag)`` when ``symmetric=True``.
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
            data_t, labels_t = self.base_dataset[index]
            data_lag, _ = self.base_dataset[index + self.lag]
            return data_t, labels_t, data_lag

        pair_idx = index - self.n_pairs
        data_lag, labels_lag = self.base_dataset[pair_idx + self.lag]
        data_t, _ = self.base_dataset[pair_idx]
        return data_lag, labels_lag, data_t

    def get_datapoint_shape(self) -> tuple:
        """Forward ``get_datapoint_shape()`` to the underlying base dataset."""
        return self.base_dataset.get_datapoint_shape()

    def get_norm_data(self):
        """Forward ``get_norm_data()`` to the underlying base dataset."""
        return self.base_dataset.get_norm_data()
