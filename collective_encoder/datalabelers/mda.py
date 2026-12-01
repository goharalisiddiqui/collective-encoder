from abc import ABC
import numpy as np
import MDAnalysis as mda
from typing import Optional, Dict, List, Union

from .base import BaseLabeler


class MDALabeler(BaseLabeler, ABC):
    """
    Abstract base class for MDAnalysis-based labelers.

    Extends :class:`BaseLabeler` for labelers that operate on an
    :class:`MDAnalysis.Universe`, providing worker-safe reinitialization
    when trajectories are processed across multiple processes.
    """

    def reinitialize(self, universe: mda.Universe) -> None:
        """
        Reinitialize the labeler with a new ``MDAnalysis.Universe`` instance.

        Re-invokes ``__init__`` using the provided universe, the labeler's
        stored configuration arguments, and runtime arguments with
        ``verbose=False`` to avoid redundant worker logging.

        Parameters
        ----------
        universe : MDAnalysis.Universe
            New MDAnalysis universe instance to bind to this labeler.
        """
        self.log_debug(f"Reinitializing {self.__class__.__name__} with new universe")
        run_args = {**self.get_run_args(), "verbose": False}
        self.__init__(universe=universe, args=self.get_args(), **run_args)
