from typing import Any, Dict, List, Optional, Tuple, Union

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
        self.last_mask: Optional[np.ndarray] = None
        self._allowed_split_indices = None
        if self.apply_to_splits is not None:
            resolved = set()
            for item in self.apply_to_splits:
                if isinstance(item, int) and not isinstance(item, bool):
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

    def should_apply_to_split(self, split_idx: Union[int, str]) -> bool:
        """
        Return whether this filter should be applied to the given split index or name.

        Parameters
        ----------
        split_idx : int or str
            Zero-based split index (0: train, 1: val, 2: test, 3: predict) or
            split name (``"train"``, ``"val"``, ``"validation"``, ``"test"``,
            ``"predict"``).

        Returns
        -------
        bool
            ``True`` if filtering should run on ``split_idx``, else ``False``.
        """
        if self._allowed_split_indices is None:
            return True
        if isinstance(split_idx, str):
            key = split_idx.strip().lower()
            if key not in self._SPLIT_NAME_TO_IDX:
                self.raise_error(
                    f"Unknown split name '{split_idx}'. "
                    f"Expected one of {sorted(self._SPLIT_NAME_TO_IDX.keys())}."
                )
            resolved_idx = self._SPLIT_NAME_TO_IDX[key]
        else:
            resolved_idx = int(split_idx)
        return resolved_idx in self._allowed_split_indices

    def _apply_interval(self, vals: Union[np.ndarray, torch.Tensor]):
        """Compute boolean inclusion mask for ``(min_val, max_val)``, respecting ``invert``."""
        in_range = (vals > self.min_val) & (vals < self.max_val)
        return ~in_range if self.invert else in_range

    def _apply_scalar(self, val: float) -> bool:
        """Compute scalar inclusion flag for ``(min_val, max_val)``, respecting ``invert``."""
        in_range = self.min_val < val < self.max_val
        return (not in_range) if self.invert else in_range

    def _extract_dict_column(
        self, labels: Dict[str, Any]
    ) -> Union[np.ndarray, torch.Tensor]:
        """
        Extract the 1-D reference values vector from a collated dictionary of labels.

        Supports both string dictionary keys and integer global column indices
        across ordered dictionary values.

        Parameters
        ----------
        labels : dict of str to Any
            Collated label dictionary mapping keys to arrays or tensors with
            leading frame dimension ``N``.

        Returns
        -------
        numpy.ndarray or torch.Tensor
            1-D array/tensor of length ``N`` to evaluate against ``(min_val, max_val)``.
        """
        key = self.label_index
        if key in labels:
            ref = labels[key]
            if ref.ndim == 1:
                return ref
            if ref.shape[1] == 0:
                self.raise_error(
                    f"Label key '{key}' has 0 columns and cannot be filtered."
                )
            return ref[:, 0]

        if isinstance(key, int) and not isinstance(key, bool):
            if key < 0:
                self.raise_error(
                    f"Integer label_index must be non-negative, got {key}."
                )
            col_offset = 0
            for k, val in labels.items():
                width = 1 if getattr(val, "ndim", 1) == 1 else int(val.shape[1])
                if key < col_offset + width:
                    local_col = key - col_offset
                    return val if getattr(val, "ndim", 1) == 1 else val[:, local_col]
                col_offset += width
            self.raise_error(
                f"Integer label_index {key} out of range for dict labels with "
                f"{col_offset} total column(s) across keys {list(labels.keys())}. "
                "Consider specifying a string label key."
            )

        self.raise_error(
            f"Label key '{key}' not found in labels dict: {list(labels.keys())}"
        )

    def _extract_frame_dict_scalar(self, lbl: Dict[str, Any]) -> float:
        """
        Extract a scalar reference value from a single-frame label dictionary.

        Parameters
        ----------
        lbl : dict of str to Any
            Per-frame label dictionary.

        Returns
        -------
        float
            Scalar value corresponding to ``self.label_index``.
        """
        key = self.label_index
        if key in lbl:
            arr = np.asarray(lbl[key]).reshape(-1)
            if arr.size == 0:
                self.raise_error(
                    f"Label key '{key}' is empty for frame and cannot be filtered."
                )
            return float(arr[0])

        if isinstance(key, int) and not isinstance(key, bool):
            flat_parts = [np.asarray(v).reshape(-1) for v in lbl.values()]
            combined = np.concatenate(flat_parts) if flat_parts else np.empty((0,))
            if 0 <= key < combined.size:
                return float(combined[key])
            self.raise_error(
                f"Integer label_index {key} out of range for frame dict labels "
                f"with {combined.size} total element(s) across keys {list(lbl.keys())}. "
                "Consider specifying a string label key."
            )

        self.raise_error(
            f"Label key '{key}' not found in frame labels dict: {list(lbl.keys())}"
        )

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

    @staticmethod
    def _mask_to_numpy(mask: Any) -> np.ndarray:
        """Convert a boolean list, NumPy array, or torch Tensor mask to 1-D bool ndarray."""
        if isinstance(mask, torch.Tensor):
            return mask.detach().cpu().numpy().astype(bool, copy=False)
        return np.asarray(mask, dtype=bool)

    def postprocess_seq(
        self,
        targets: Union[List[Any], np.ndarray, torch.Tensor],
        labels: Union[List[Any], np.ndarray, torch.Tensor, Dict[str, Any]],
        split: Optional[Union[int, str]] = None,
    ) -> Tuple[
        Union[List[Any], np.ndarray, torch.Tensor],
        Union[List[Any], np.ndarray, torch.Tensor, Dict[str, Any]],
    ]:
        self.last_mask = None
        if split is not None and not self.should_apply_to_split(split):
            return targets, labels

        if isinstance(labels, (np.ndarray, torch.Tensor)):
            if labels.shape[0] == 0 or len(targets) == 0:
                self.last_mask = np.zeros((0,), dtype=bool)
                return targets, labels
            if labels.ndim == 1:
                vals = labels
            elif labels.ndim >= 2:
                vals = labels[:, self.label_index]
            else:
                self.raise_error(
                    f"Unsupported label array dimensionality for filtering: {labels.ndim}"
                )
            mask = self._apply_interval(vals)
            self.last_mask = self._mask_to_numpy(mask)
            filtered_labels = labels[mask]
            filtered_targets = self._filter_targets(targets, mask)
            return filtered_targets, filtered_labels
        elif isinstance(labels, list):
            if len(labels) == 0 or len(targets) == 0:
                self.last_mask = np.zeros((0,), dtype=bool)
                return targets, labels
            if isinstance(labels[0], (float, int, np.floating, np.integer)):
                mask = [self._apply_scalar(float(lbl)) for lbl in labels]
            elif isinstance(labels[0], dict):
                mask = [
                    self._apply_scalar(self._extract_frame_dict_scalar(lbl))
                    for lbl in labels
                ]
            else:
                mask = [
                    self._apply_scalar(float(lbl[self.label_index]))
                    for lbl in labels
                ]
            self.last_mask = self._mask_to_numpy(mask)
            filtered_labels = [lbl for i, lbl in enumerate(labels) if mask[i]]
            filtered_targets = self._filter_targets(targets, mask)
            return filtered_targets, filtered_labels
        elif isinstance(labels, dict):
            if len(labels) == 0 or len(targets) == 0:
                self.last_mask = np.zeros((0,), dtype=bool)
                return targets, labels
            if any(
                (v.shape[0] == 0 if hasattr(v, "shape") else len(v) == 0)
                for v in labels.values()
            ):
                self.last_mask = np.zeros((0,), dtype=bool)
                return targets, labels
            ref_vals = self._extract_dict_column(labels)
            mask = self._apply_interval(ref_vals)
            self.last_mask = self._mask_to_numpy(mask)
            filtered_labels = {k: v[mask] for k, v in labels.items()}
            filtered_targets = self._filter_targets(targets, mask)
            return filtered_targets, filtered_labels
        else:
            self.raise_error(f"Unsupported label type for filtering: {type(labels)}")
