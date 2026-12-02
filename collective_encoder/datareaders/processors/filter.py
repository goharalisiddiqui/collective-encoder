from typing import List, Tuple, Any, Dict, Union
import numpy as np
import ase
import torch
from collective_encoder.datareaders.processors.base import BaseDataProcessor

class FilterProcessor(BaseDataProcessor):
    """
    Filters frames based on label values.
    """
    
    _IDENTIFIER = "FILTER"
    _REQUIRED_ARGS = [
        'label_index',
        'min_val',
        'max_val'
    ]
    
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
            mask = (vals > self.min_val) & (vals < self.max_val)
            filtered_labels = labels[mask]
            filtered_targets = self._filter_targets(targets, mask)
            return filtered_targets, filtered_labels
        elif isinstance(labels, list):
            if len(labels) == 0:
                return targets, labels
            if isinstance(labels[0], (float, int, np.floating, np.integer)):
                mask = [self.min_val < float(lbl) < self.max_val for lbl in labels]
            elif isinstance(labels[0], dict):
                key = self.label_index
                mask = [
                    self.min_val < float(np.asarray(lbl[key]).reshape(-1)[0]) < self.max_val
                    for lbl in labels
                ]
            else:
                mask = [
                    self.min_val < float(lbl[self.label_index]) < self.max_val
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
            mask = (ref_vals > self.min_val) & (ref_vals < self.max_val)
            filtered_labels = {k: v[mask] for k, v in labels.items()}
            filtered_targets = self._filter_targets(targets, mask)
            return filtered_targets, filtered_labels
        else:
            self.raise_error(f"Unsupported label type for filtering: {type(labels)}")
