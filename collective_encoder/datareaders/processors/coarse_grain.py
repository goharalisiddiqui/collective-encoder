from typing import Any, List, Tuple, Union

import ase
import einops
import numpy as np
import torch

from collective_encoder.datareaders.processors.base import BaseDataProcessor


class CoarseGrainProcessor(BaseDataProcessor):
    """
    Coarse-grains raw frames by averaging positions and labels over a window.
    """
    _IDENTIFIER = "COARSE_GRAIN"
    _REQUIRED_ARGS = [
        'cg_window',
    ]

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        if (
            isinstance(self.cg_window, bool)
            or not isinstance(self.cg_window, int)
            or self.cg_window < 1
        ):
            self.raise_error(
                f"'cg_window' must be a positive integer >= 1, got {self.cg_window!r}.",
                ValueError,
            )

    def adjust_total_datapoints(self, total: int) -> int:
        return total

    def _coarsen_atoms(self, atoms: List[ase.Atoms]) -> List[ase.Atoms]:
        """
        Coarsen a list of ase.Atoms objects by averaging positions over cg_window.
        """
        cg_window = self.cg_window
        cg_traj = []
        for i in range(0, len(atoms), cg_window):
            window_frames = atoms[i:i + cg_window]
            cg_frame = window_frames[0].copy()
            cg_frame.set_positions(
                np.mean([frame.get_positions() for frame in window_frames], axis=0)
            )
            cg_traj.append(cg_frame)
        return cg_traj

    def _coarsen_array(self, arr: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """
        Coarsen an array or tensor along its time/frame axis by averaging over ``cg_window``.

        For 2-D arrays ``(n_frames, n_features)``, averages along axis ``0``.
        For >=3-D arrays ``(..., n_frames, n_features)``, averages along axis ``-2``.
        Trailing frames not forming a full window are averaged into a final partial window,
        matching :meth:`_coarsen_atoms`.
        """
        cg_window = int(self.cg_window)
        if arr.ndim < 2:
            self.raise_error(f"Unsupported array shape for coarsening: {arr.shape}")

        time_axis = 0 if arr.ndim == 2 else arr.ndim - 2
        n_frames = arr.shape[time_axis]
        if n_frames == 0:
            return arr

        is_torch = isinstance(arr, torch.Tensor)
        n_full = (n_frames // cg_window) * cg_window
        chunks = []
        if n_full > 0:
            if arr.ndim == 2:
                full_part = arr[:n_full]
                reduced = einops.reduce(
                    full_part, '(a b) feature -> a feature', 'mean', b=cg_window
                )
            else:
                full_part = arr[..., :n_full, :]
                reduced = einops.reduce(
                    full_part, '... (a b) feature -> ... a feature', 'mean', b=cg_window
                )
            chunks.append(reduced)
        if n_full < n_frames:
            tail = arr[n_full:] if arr.ndim == 2 else arr[..., n_full:, :]
            if is_torch:
                chunks.append(tail.mean(dim=time_axis, keepdim=True))
            else:
                chunks.append(np.mean(tail, axis=time_axis, keepdims=True))

        if len(chunks) == 1:
            return chunks[0]
        return torch.cat(chunks, dim=time_axis) if is_torch else np.concatenate(chunks, axis=time_axis)

    def postprocess_seq(self,
        targets: Union[List[Any], np.ndarray, torch.Tensor],
        labels: Union[List[Any], np.ndarray, torch.Tensor]
        ) -> Tuple[Union[List[Any], np.ndarray, torch.Tensor], Union[List[Any], np.ndarray, torch.Tensor]]:
        """
        Average positions and labels over cg_window.
        """
        if isinstance(targets, list):
            if len(targets) > 0:
                if isinstance(targets[0], ase.Atoms):
                    targets = self._coarsen_atoms(targets)
                elif isinstance(targets[0], (np.ndarray, torch.Tensor)):
                    targets = [self._coarsen_array(t) for t in targets]
        elif isinstance(targets, (np.ndarray, torch.Tensor)):
            targets = self._coarsen_array(targets)
        else:
            self.raise_error(f"Unsupported type for targets: {type(targets)}")

        if isinstance(labels, list) and len(labels) > 0 and isinstance(labels[0], (np.ndarray, torch.Tensor)):
            if isinstance(labels[0], torch.Tensor):
                labels = self._coarsen_array(torch.stack(labels, dim=0))
            else:
                labels = self._coarsen_array(np.stack(labels, axis=0))
        elif isinstance(labels, list) and len(labels) > 0 and isinstance(labels[0], (float, int, np.floating, np.integer)):
            cg_window = self.cg_window
            labels = [
                float(np.mean(labels[i : i + cg_window]))
                for i in range(0, len(labels), cg_window)
            ]
        elif isinstance(labels, list) and len(labels) > 0 and isinstance(labels[0], dict):
            cg_window = self.cg_window
            cg_labels = []
            for i in range(0, len(labels), cg_window):
                window_dicts = labels[i : i + cg_window]
                merged_dict = {}
                for k in window_dicts[0].keys():
                    arrs = [np.asarray(d[k], dtype=float).reshape(-1) for d in window_dicts if k in d]
                    merged_dict[k] = np.mean(np.stack(arrs, axis=0), axis=0)
                cg_labels.append(merged_dict)
            labels = cg_labels
        elif isinstance(labels, dict):
            labels = {k: self._coarsen_array(v) for k, v in labels.items()}
        elif isinstance(labels, list) and len(labels) == 0:
            pass
        elif isinstance(labels, (np.ndarray, torch.Tensor)):
            labels = self._coarsen_array(labels)
        else:
            self.raise_error(f"Unsupported type for labels: {type(labels)}")

        return targets, labels
