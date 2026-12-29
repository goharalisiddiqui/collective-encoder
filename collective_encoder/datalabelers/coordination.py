from typing import Dict, List, Optional, Union

import MDAnalysis as mda
import numpy as np

from .base import BaseLabeler
from .mda import MDALabeler


class CoordinationCountLabeler(MDALabeler):
    """
    Count atoms within a cutoff distance for the current trajectory frame.

    For each center atom, counts how many neighbour atoms lie within
    ``cutoff_distance`` Å and compares the count against each threshold in
    ``bins``.

    Parameters
    ----------
    universe : MDAnalysis.Universe
        MDAnalysis Universe positioned at the target frame.
    args : dict
        Configuration dict with the following keys:
        - ``selection_centers`` (str, required): MDAnalysis selection string
          for center atoms.
        - ``selection_neighbors`` (str, required): MDAnalysis selection string
          for neighbour atoms.
        - ``cutoff_distance`` (float, optional): Distance cutoff in Å.
          Defaults to ``5.0``.
        - ``bins`` (list of int, optional): Coordination number thresholds to
          count against. Defaults to ``[6]``.
        - ``name`` (str, optional): Custom label dictionary key.
    kwargs : dict
        Additional keyword arguments forwarded to the base class.
    """

    _IDENTIFIER = "COORDINATION"
    _REQUIRED_ARGS = ["selection_centers", "selection_neighbors"]
    _OPTIONAL_ARGS = BaseLabeler._OPTIONAL_ARGS.copy()
    _OPTIONAL_ARGS.update({
        "cutoff_distance": 5.0,
        "bins": [6],
    })

    def __init__(self,
                 universe: mda.Universe,
                 args: Dict[str, Union[str, float, List[int]]],
                 **kwargs
                 ) -> None:
        super().__init__(args=args, **kwargs)
        if self.selection_centers is None:
            self.raise_error("'selection_centers' must be provided in args")
        if self.selection_neighbors is None:
            self.raise_error("'selection_neighbors' must be provided in args")
        self.universe = universe
        self.centers = universe.select_atoms(self.selection_centers)
        self.neighbors = universe.select_atoms(self.selection_neighbors)
        self.box = universe.dimensions

        if len(self.centers) == 0:
            self.raise_error(f"No atoms selected for centers \
                             with selection: {self.selection_centers}")
        if len(self.neighbors) == 0:
            self.raise_error(f"No atoms selected for neighbors \
                             with selection: {self.selection_neighbors}")

    def get_label_names(self) -> List[str]:
        """
        Return the dictionary key name for this labeler.

        Returns
        -------
        list of str
            Single-element list containing ``self.get_default_label_name()``.
        """
        return [self.get_default_label_name()]

    def compute(self, indices: Optional[List[int]] = None) -> Dict[str, np.ndarray]:
        """
        Compute the coordination count labels for the current frame.

        Parameters
        ----------
        indices : list of int, optional
            Unused frame indices argument for interface compatibility.

        Returns
        -------
        dict of str to numpy.ndarray
            Dictionary mapping the label name to a 1-D NumPy array of counts of
            central atoms meeting each coordination threshold.
        """
        centers = self.centers
        neighbors = self.neighbors
        if getattr(self, "universe", None) is not None:
            box = self._get_valid_pbc_box(self.universe, use_pbc=True)
        else:
            raw_box = self.box
            if raw_box is not None:
                arr = np.asarray(raw_box, dtype=np.float64)
                box = (
                    raw_box
                    if arr.size >= 3 and np.all(np.isfinite(arr[:3])) and np.all(arr[:3] > 0.0)
                    else None
                )
            else:
                box = None

        # Vectorized distance matrix of shape (n_centers, n_neighbors)
        dist_mat = mda.lib.distances.distance_array(
            centers.positions,
            neighbors.positions,
            box=box,
        )
        # Exclude self-interactions where a center atom also appears in neighbors
        same_atom = centers.indices[:, None] == neighbors.indices[None, :]
        within_cutoff = (dist_mat <= self.cutoff_distance) & (~same_atom)
        per_center_counts = within_cutoff.sum(axis=1)

        counts = [int((per_center_counts >= b).sum()) for b in self.bins]
        return {self.get_default_label_name(): np.array(counts, dtype=float)}

