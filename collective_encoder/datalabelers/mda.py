from abc import ABC
from typing import Optional

import MDAnalysis as mda
import numpy as np

from .base import BaseLabeler


class MDALabeler(BaseLabeler, ABC):
    """
    Abstract base class for MDAnalysis-based labelers.

    Extends :class:`BaseLabeler` for labelers that operate on an
    :class:`MDAnalysis.Universe`, providing worker-safe reinitialization
    when trajectories are processed across multiple processes.
    """

    @staticmethod
    def _get_valid_pbc_box(
        universe: Optional[mda.Universe],
        use_pbc: bool = True,
    ) -> Optional[np.ndarray]:
        """
        Return periodic box dimensions from ``universe`` only when valid and positive.

        MDAnalysis treats an all-zero box (e.g. ``[0, 0, 0, 0, 0, 0]``) as a
        degenerate periodic cell rather than non-periodic coordinates. Returns
        ``None`` when ``use_pbc`` is ``False``, ``universe`` has no dimensions,
        or any box edge length is non-positive or non-finite.

        Parameters
        ----------
        universe : MDAnalysis.Universe or None
            MDAnalysis Universe to inspect for box dimensions.
        use_pbc : bool, optional
            Whether periodic boundary conditions are requested. Default is ``True``.

        Returns
        -------
        numpy.ndarray or None
            Valid box dimensions array, or ``None`` for non-periodic systems.
        """
        if not use_pbc or universe is None:
            return None
        dims = getattr(universe, "dimensions", None)
        if dims is None:
            return None
        dims_arr = np.asarray(dims, dtype=np.float64)
        if (
            dims_arr.size < 3
            or not np.all(np.isfinite(dims_arr[:3]))
            or np.any(dims_arr[:3] <= 0.0)
        ):
            return None
        return dims

    def reinitialize(self, universe: Optional[mda.Universe] = None, **args) -> None:
        if universe is None:
            return
        self.log_debug(f"Reinitializing {self.__class__.__name__} with new universe")
        run_args = {**self.get_run_args(), "verbose": False}
        self.__init__(universe=universe, args=self.get_args(), **run_args)
