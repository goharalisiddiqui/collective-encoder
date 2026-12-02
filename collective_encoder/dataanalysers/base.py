from abc import ABC, abstractmethod
import os

from collective_encoder.common.plotter import BasePlotter

class BaseDataAnalyser(BasePlotter, ABC):
    """
    Abstract base class for data analysers.

    Used to perform data analysis on datasets during DataModule preparation and
    write plots or other analysis results to disk. Subclasses must define
    ``_COMPATIBLE_DATASET_TYPES`` and implement :meth:`write_data`.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary containing required keys:
        - ``datamodule_args`` (dict): Configuration dictionary of the parent
          DataModule (must include ``dataset_type``).
        - ``datamodule_labels_list`` (list of str): List of label names produced
          by the DataModule.
        And optional keys (in addition to :class:`BasePlotter` options):
        - ``data_selection`` (dict, optional): Selection mapping for dataset
          features. Defaults to ``None``.
        - ``labels_selection`` (dict, optional): Selection mapping for labels.
          Defaults to ``None``.
    **kwargs : dict
        Additional keyword arguments forwarded to :class:`BasePlotter` and
        :class:`~collective_encoder.common.module.CEModule`.
    """
    _IDENTIFIER = "BASE_DATA_ANALYSER"
    _COMPATIBLE_DATASET_TYPES = []
    _REQUIRED_ARGS = BasePlotter._REQUIRED_ARGS + [
      'datamodule_args',
      'datamodule_labels_list'
    ]
    _OPTIONAL_ARGS = BasePlotter._OPTIONAL_ARGS | {
        'data_selection': None,  
        'labels_selection': None,
    }
    _NO_LOG_ARGS = ["datamodule_args", "datamodule_labels_list"]
    _PLOTTER_TYPE = "data_analyser"
    
    
    def __init__(self,
                 args: dict = None,
                 **kwargs):
        """
        Initialize the data analyser and verify dataset type compatibility.

        Parameters
        ----------
        args : dict, optional
            Configuration dictionary validated by :class:`BasePlotter`.
        **kwargs : dict
            Additional keyword arguments forwarded to :class:`BasePlotter`.

        Raises
        ------
        ValueError
            If ``datamodule_args['dataset_type']`` is not in
            ``self._COMPATIBLE_DATASET_TYPES``.
        """
        super().__init__(args=args, **kwargs)
        
        ds_type = self.datamodule_args.get('dataset_type', None)
        if ds_type not in self._COMPATIBLE_DATASET_TYPES:
            self.raise_error(f"Dataset type '{ds_type}' is not compatible. "
                f"Expected one of: "
                f"{self._COMPATIBLE_DATASET_TYPES}")
        self.ds_type = ds_type

    @abstractmethod
    def write_data(self, data, label=""):
        """
        Abstract method to write data analysis results.

        Parameters
        ----------
        data : list or array-like
            The data collection to analyse.
        label : str, optional
            Optional label to distinguish the analysis subset (e.g. 'train', 'val').
            Default is empty string.

        Raises
        ------
        NotImplementedError
            If not implemented by a subclass.
        """
        raise NotImplementedError("Subclasses must implement write_data method")
        
