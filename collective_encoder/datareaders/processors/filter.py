from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch

from collective_encoder.datareaders.processors.base import BaseDataProcessor


class FilterProcessor(BaseDataProcessor):
    """
    Filters frames based on label values.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary. Required keys:
        - ``label_index`` (int or str): Column index or dictionary key of the label to filter on.
        - ``min_val`` (float): Lower bound of the interval ``(min_val, max_val)``.
        - ``max_val`` (float): Upper bound of the interval ``(min_val, max_val)``.
        Optional keys:
        - ``invert`` (bool, default False): When ``False``, retain frames strictly inside
          ``(min_val, max_val)``. When ``True``, exclude frames inside ``(min_val, max_val)``
          (useful for rare-state holdout experiments).
        - ``apply_to_splits`` (list of str or int, optional): Restrict filtering to specific
          splits (e.g. ``["train", "val"]`` or ``[0, 1]``). Default ``None`` applies to all splits.
    """

    _IDENTIFIER = "FILTER"
    _SPLIT_NAME_TO_IDX = {"train": 0, "val": 1, "validation": 1, "test": 2, "predict": 3}
    _REQUIRED_ARGS = [
        'label_index',
        'min_val',
        'max_val'
    ]
    _OPTIONAL_ARGS = {
        'invert': False,
        'apply_to_splits': None,
    }

    def __init__(self, args: Dict[str, Any] = None, **kwargs):
        super().__init__(args=args, **kwargs)
        self._allowed_split_indices = None
        if self.apply_to_splits is not None:
            resolved = set()
            for item in self.apply_to_splits:
                if isinstance(item, int):
                    resolved.add(item)
                elif isinstance(item, str):
                    key = item.strip().lower()
                    if key not in self._SPLIT_NAME_TO_IDX:
                        self.raise_error(
                            f"Unknown split name '{item}' in apply_to_splits. "
                            f"Expected one of {sorted(self._SPLIT_NAME_TO_IDX.keys())}."
                        )
                    resolved.add(self._SPLIT_NAME_TO_IDX[key])
                else:
                    self.raise_error(f"Invalid split specifier in apply_to_splits: {item!r}")
            self._allowed_split_indices = resolved

    def should_apply_to_split(self, split_idx: int) -> bool:
        """
        Return whether this filter should be applied to the given split index.

        Parameters
        ----------
        split_idx : int
            Zero-based split index (0: train, 1: val, 2: test, 3: predict).

        Returns
        -------
        bool
            ``True`` if filtering should run on ``split_idx``, else ``False``.
        """
        if self._allowed_split_indices is None:
            return True
        return split_idx in self._allowed_split_indices

    def _apply_interval(self, vals: Union[np.ndarray, torch.Tensor]):
        """Compute boolean inclusion mask for ``(min_val, max_val)``, respecting ``invert``."""
        in_range = (vals > self.min_val) & (vals < self.max_val)
        return ~in_range if self.invert else in_range

    def _apply_scalar(self, val: float) -> bool:
        """Compute scalar inclusion flag for ``(min_val, max_val)``, respecting ``invert``."""
        in_range = self.min_val < val < self.max_val
        return (not in_range) if self.invert else in_range

    def _filter_targets(self,
        targets: Union[List[Any], np.ndarray, torch.Tensor],
        mask: Union[np.ndarray, List[bool]]
        ) -> Union[List[Any], np.ndarray, torch.Tensor]:
        """
        Filter target items by applying a boolean selection mask.

        Parameters
        ----------
        targets : list of Any, numpy.ndarray, or torch.Tensor
            Sequence of target frames or feature rows to filter.
        mask : numpy.ndarray or list of bool
            Boolean mask of the same length as ``targets`` indicating which
            entries to retain.

        Returns
        -------
        list of Any, numpy.ndarray, or torch.Tensor
            Filtered targets preserving the container type of ``targets``.

        Raises
        ------
        ValueError
            If ``targets`` is not a ``list``, ``numpy.ndarray``, or ``torch.Tensor``.
        """

        if isinstance(targets, (np.ndarray, torch.Tensor)):
            return targets[mask]
        elif isinstance(targets, list):
            return [target for i, target in enumerate(targets) if mask[i]]
        else:
            self.raise_error(f"Unsupported target type for filtering: {type(targets)}")

    def postprocess_seq(
        self,
        targets: Union[List[Any], np.ndarray, torch.Tensor],
        labels: Union[List[Any], np.ndarray, torch.Tensor, Dict[str, Any]],
    ) -> Tuple[
        Union[List[Any], np.ndarray, torch.Tensor],
        Union[List[Any], np.ndarray, torch.Tensor, Dict[str, Any]],
    ]:
        if isinstance(labels, (np.ndarray, torch.Tensor)):
            if labels.ndim == 1:
                vals = labels
            elif labels.ndim >= 2:
                vals = labels[:, self.label_index]
            else:
                self.raise_error(
                    f"Unsupported label array dimensionality for filtering: {labels.ndim}"
                )
            mask = self._apply_interval(vals)
            filtered_labels = labels[mask]
            filtered_targets = self._filter_targets(targets, mask)
            return filtered_targets, filtered_labels
        elif isinstance(labels, list):
            if len(labels) == 0:
                return targets, labels
            if isinstance(labels[0], (float, int, np.floating, np.integer)):
                mask = [self._apply_scalar(float(lbl)) for lbl in labels]
            elif isinstance(labels[0], dict):
                key = self.label_index
                mask = [
                    self._apply_scalar(float(np.asarray(lbl[key]).reshape(-1)[0]))
                    for lbl in labels
                ]
            else:
                mask = [
                    self._apply_scalar(float(lbl[self.label_index]))
                    for lbl in labels
                ]
            filtered_labels = [lbl for i, lbl in enumerate(labels) if mask[i]]
            filtered_targets = self._filter_targets(targets, mask)
            return filtered_targets, filtered_labels
        elif isinstance(labels, dict):
            key = self.label_index
            if key not in labels:
                self.raise_error(
                    f"Label key '{key}' not found in labels dict: {list(labels.keys())}"
                )
            ref = labels[key]
            ref_vals = ref.reshape(-1) if ref.ndim == 1 else ref[:, 0]
            mask = self._apply_interval(ref_vals)
            filtered_labels = {k: v[mask] for k, v in labels.items()}
            filtered_targets = self._filter_targets(targets, mask)
            return filtered_targets, filtered_labels
        else:
            self.raise_error(f"Unsupported label type for filtering: {type(labels)}")
