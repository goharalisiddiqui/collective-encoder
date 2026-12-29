from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .base import BaseLabeler


class ColumnSelectorLabeler(BaseLabeler):
    """
    Extract specific columns from a PLUMED/tabular DataFrame as labels.

    Selects one or more named columns from a ``pd.DataFrame`` and returns
    the corresponding rows as a NumPy array.  Intended for use with
    :class:`~collective_encoder.datareaders.plumed_output.PlumedOutputReader`.

    Parameters
    ----------
    dataframe : pandas.DataFrame
        The full collective-variable DataFrame loaded from the
        PLUMED output file.
    args : dict
        Configuration dict with key ``columns`` (required) — a list of
        column names to use as labels (e.g. ``['phi', 'psi']``).
    kwargs : dict
        Additional keyword arguments forwarded to the base class.

    Raises
    ------
    ValueError
        If any column in ``columns`` is not present in ``dataframe``.
    """

    _IDENTIFIER = "COLUMN_SELECTOR"
    _REQUIRED_ARGS = ["columns"]
    _OPTIONAL_ARGS = BaseLabeler._OPTIONAL_ARGS.copy()

    def __init__(self,
                 dataframe: pd.DataFrame,
                 args: Dict[str, Union[str, List[str]]],
                 **kwargs,
                 ) -> None:
        super().__init__(args=args, **kwargs)

        self.dataframe = dataframe
        if len(self.columns) == 0:
            self.raise_error("'columns' must be provided in args")
        df_columns = set(dataframe.columns)
        missing_columns = [col for col in self.columns if col not in df_columns]
        if missing_columns:
            self.raise_error(f"The following specified "
                             f"columns are not present in the "
                             f"dataframe: {missing_columns}")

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
        Compute labels for the given DataFrame row indices.

        Parameters
        ----------
        indices : list of int
            Integer row indices to extract.

        Returns
        -------
        dict of str to numpy.ndarray
            Dictionary mapping the label name to a NumPy array of values from the
            selected columns for the given indices.
        """
        if indices is None:
            selected_data = self.dataframe[self.columns]
        else:
            selected_data = self.dataframe.iloc[indices][self.columns]
        return {self.get_default_label_name(): np.asarray(selected_data.values, dtype=float)}

