from abc import ABC, abstractmethod
from typing import Any, Dict, List

import numpy as np

from collective_encoder.common.plotter import BasePlotter


class BaseTestPlotter(BasePlotter, ABC):
    """
    Abstract base class for all test plotters.

    Test plotters accumulate data (inputs, latents, outputs, labels) during
    evaluation batches and generate visualizations and metrics at the end.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary for the plotter.
    kwargs : dict
        Additional keyword arguments (e.g. for `CEModule`).
    """

    _IDENTIFIER = "BASE_TEST_PLOTTER"
    _OPTIONAL_ARGS = BasePlotter._OPTIONAL_ARGS | {
        'data_selection': None,
        'labels_selection': None,
        'latents_selection': None,
        'pred_selection': None,
        'meta_selection': None,
    }
    _PLOTTER_TYPE = "test_plotter"

    def __init__(self, args: dict = None, **kwargs):
        """
        Initialize the test plotter and its recorded metrics storage.

        Parameters
        ----------
        args : dict, optional
            Configuration dictionary for the test plotter.
        **kwargs
            Additional keyword arguments forwarded to ``BasePlotter.__init__``.
        """
        super().__init__(args=args, **kwargs)
        self.metrics_dict: Dict[str, float] = {}
        self._collected_buffers: Dict[str, Any] = {}

    def start(self) -> None:
        """
        Reset internal batch collection buffers and recorded metrics.

        Called at the beginning of each test run so reusing a test plotter
        across multiple evaluation passes does not mix batches or metrics.
        """
        self.metrics_dict = {}
        self._collected_buffers = {}
        for name in ("data", "latent", "pred", "labels", "meta"):
            attr = f"collected_{name}"
            if hasattr(self, attr):
                delattr(self, attr)


    def set_metric(self, name: str, value: Any) -> None:
        """Records a scalar metric evaluated by this test plotter.

        Parameters
        ----------
        name : str
            Metric identifier name.
        value : float or torch.Tensor or numpy.number
            Scalar numeric value.
        """
        if value is not None:
            try:
                val_float = float(value.item() if hasattr(value, 'item') else value)
                self.metrics_dict[name] = val_float
            except Exception as e:
                self.log_warn(f"Failed to record metric '{name}': {e}")

    def get_metrics(self) -> Dict[str, float]:
        """
        Return a copy of all recorded scalar metrics from this test plotter.

        Returns
        -------
        dict of str to float
            Mapping from metric names to their recorded scalar float values.
        """
        return self.metrics_dict.copy()

    ############################################################################
    # Abstract Methods to be implemented by subclasses
    ############################################################################

    @abstractmethod
    def collection_list(self) -> List[str]:
        """
        Return the list of data types to collect during testing.

        Can include any combination of ``"data"``, ``"latent"``, ``"pred"``,
        ``"labels"``, and ``"meta"``.

        Returns
        -------
        list of str
            Names of batch fields to accumulate across test batches.
        """
        pass

    @abstractmethod
    def plot(self, data, latent, pred, labels, meta) -> None:
        """
        Generate plots and metrics based on the collected data.

        This method is called at the end of testing after all batches have been
        processed. Subclasses must implement this method to define how to plot
        or evaluate the collected data corresponding to the types specified in
        `collection_list`.

        Parameters
        ----------
        data : numpy.ndarray or dict of str to numpy.ndarray or None
            Collected input data, or ``None`` if ``"data"`` was not collected.
        latent : numpy.ndarray or dict of str to numpy.ndarray or None
            Collected latent representations, or ``None`` if ``"latent"`` was
            not collected.
        pred : numpy.ndarray or dict of str to numpy.ndarray or None
            Collected predictions, or ``None`` if ``"pred"`` was not collected.
        labels : numpy.ndarray or dict of str to numpy.ndarray or None
            Collected labels, or ``None`` if ``"labels"`` was not collected.
        meta : numpy.ndarray or dict of str to numpy.ndarray or None
            Collected metadata, or ``None`` if ``"meta"`` was not collected.
        """
        pass

    ############################################################################
    # Batch Data Collection
    ############################################################################

    def _collect_data(self, data, name):
        """
        Convert and buffer a batch of data in a Python list for O(N) concatenation.

        Stores per-batch converted NumPy arrays inside ``self._collected_buffers``
        and defers concatenation along axis 0 until :meth:`finish`. Skips ``None``
        inputs so encoder-only models (where ``pred=None``) finalize cleanly to
        ``None``.

        Parameters
        ----------
        data : Any
            Batch data as a tensor, array-like object, or dictionary mapping
            keys to tensors/arrays.
        name : str
            Identifier suffix for the target collection buffer.
        """
        if data is None:
            return
        if not hasattr(self, "_collected_buffers"):
            self._collected_buffers = {}

        if isinstance(data, dict):
            buf = self._collected_buffers.setdefault(name, {})
            for k, v in data.items():
                if v is None:
                    continue
                buf.setdefault(k, []).append(self._convert_data(v))
        else:
            buf = self._collected_buffers.setdefault(name, [])
            buf.append(self._convert_data(data))

    def _finalize_collection(self, name: str):
        """
        Concatenate buffered batches for ``name`` once along axis 0.

        Populates ``self.collected_<name>`` for backward compatibility with
        subclasses or callers inspecting collected attributes directly.

        Parameters
        ----------
        name : str
            Collection field name (``"data"``, ``"latent"``, ``"pred"``,
            ``"labels"``, or ``"meta"``).

        Returns
        -------
        numpy.ndarray or dict of str to numpy.ndarray or None
            Concatenated array or dict of arrays, or ``None`` if no batches
            were collected for ``name``.
        """
        buffers = getattr(self, "_collected_buffers", {})
        if name not in buffers:
            return getattr(self, f"collected_{name}", None)

        buf = buffers[name]
        if isinstance(buf, dict):
            finalized = {
                k: (chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0))
                for k, chunks in buf.items()
                if chunks
            }
        elif isinstance(buf, list) and buf:
            finalized = buf[0] if len(buf) == 1 else np.concatenate(buf, axis=0)
        else:
            finalized = None

        setattr(self, f"collected_{name}", finalized)
        return finalized

    def add_batch(self, data, latent, pred, labels, meta):
        """
        Accumulate data from a single evaluation batch.

        Only the fields listed in ``self.collection_list()`` are converted and
        stored.

        Parameters
        ----------
        data : Any
            Batch input data.
        latent : Any
            Batch latent representations.
        pred : Any
            Batch model predictions/reconstructions.
        labels : Any
            Batch ground-truth labels.
        meta : Any
            Batch auxiliary metadata.
        """
        collection_list = self.collection_list()
        if "data" in collection_list:
            self._collect_data(data, "data")
        if "latent" in collection_list:
            self._collect_data(latent, "latent")
        if "pred" in collection_list:
            self._collect_data(pred, "pred")
        if "labels" in collection_list:
            self._collect_data(labels, "labels")
        if "meta" in collection_list:
            self._collect_data(meta, "meta")

    def finish(self) -> None:
        """
        Finalize testing and trigger plotting on all collected batch data.

        Concatenates buffered batches once per collected field and passes each
        result (or ``None`` if a field was not collected) to :meth:`plot`.
        """
        self.plot(
            data=self._finalize_collection("data"),
            latent=self._finalize_collection("latent"),
            pred=self._finalize_collection("pred"),
            labels=self._finalize_collection("labels"),
            meta=self._finalize_collection("meta"),
        )
