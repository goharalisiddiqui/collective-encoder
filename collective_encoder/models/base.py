import os
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch_geometric.data import Data

from collective_encoder import TENSOR_PRECISION
from collective_encoder.common.module import CEModule
from collective_encoder.common.registry import get_module
from collective_encoder.metrics.mae import CEMetricMAE


class CEModelBase(nn.Module, CEModule, ABC):
    """Root base class for all representation learning models in collective_encoder.

    Inherits from :class:`torch.nn.Module`, :class:`CEModule`, and :class:`abc.ABC`.
    Encapsulates core model capabilities independent of training paradigm:
        - Normalization buffer management (Mean, Range, normIn, normSet)
        - Data encoding and decoding interfaces (forward, encoder, decoder)
        - Test plotter lifecycle management and evaluation dispatching
        - Checkpoint serialization and deserialization

    Subclasses must implement:
        - ``get_norm_len() -> int``
        - ``_normalize(x)``
        - ``_denormalize(x)``
    """

    _IDENTIFIER: str = None
    _REQUIRED_ARGS: List[str] = []
    _OPTIONAL_ARGS: Dict[str, Any] = {
        "normIn": False,
        "export_latent": False,
        "output_directory": "./ce_net_output/untitled_",
        "extra_test_metrics": [],
    }

    @staticmethod
    def extract_args_from_datamodule(datamodule, args: dict) -> dict:
        """
        Extract dataset-specific properties into the model arguments dictionary.

        Called before model instantiation to populate architecture arguments
        that depend on the prepared datamodule. Subclasses override this hook
        to inject fields such as feature dimensions or graph metadata.

        Parameters
        ----------
        datamodule : BaseDataModule
            Prepared datamodule instance containing dataset metadata.
        args : dict
            Model configuration arguments dictionary to update.

        Returns
        -------
        dict
            Updated model configuration arguments dictionary.
        """
        return args

    def __init__(self, args: Dict[str, Any] = None, **kwargs) -> None:
        """
        Initialize the base model, normalization buffers, and test evaluation hooks.

        Parameters
        ----------
        args : dict of str to Any, optional
            Model configuration dictionary validated by :class:`CEModule`.
            Optional keys include ``normIn``, ``export_latent``,
            ``output_directory``, and ``extra_test_metrics``.
        **kwargs
            Additional runtime keyword arguments forwarded to :class:`CEModule`
            and metric constructors.

        Raises
        ------
        RuntimeError
            If an extra test metric specified in ``extra_test_metrics`` fails
            to initialize.
        """
        nn.Module.__init__(self)
        CEModule.__init__(self, args=args, **kwargs)

        normIn = getattr(self, "normIn", False)
        if hasattr(self, "normIn"):
            delattr(self, "normIn")  # Delete attribute to register as PyTorch persistent buffer
        self.register_buffer("normIn", torch.tensor(normIn, dtype=torch.bool))
        self.register_buffer("normSet", torch.tensor(False, dtype=torch.bool))

        # Defined here so checkpoints can be loaded seamlessly
        norm_len = self.get_norm_len()
        self.register_buffer("Mean", torch.zeros(norm_len, dtype=TENSOR_PRECISION))
        self.register_buffer("Range", torch.ones(norm_len, dtype=TENSOR_PRECISION))

        self.test_metrics = {
            "mae": CEMetricMAE({}, **kwargs),
        }
        for metric in self.extra_test_metrics:
            try:
                metric_cls = get_module("metrics", metric['name'])
                self.test_metrics[metric['name']] = metric_cls(metric.get('args', {}), **kwargs)
                self.log_info(f"Initialized test metric '{metric['name']}' with args: {metric.get('args', {})}")
            except Exception as e:
                self.log_exception(f"Failed to initialize test metric '{metric['name']}': {e}", RuntimeError)
        self.test_plotters = []

    # ------------------------------------------------------------------
    # Normalization & Dtype Helpers
    # ------------------------------------------------------------------

    def _get_model_dtype(self) -> torch.dtype:
        """
        Infer the active floating-point dtype of the model's parameters or buffers.

        Inspects the first floating-point parameter in ``self.parameters()``,
        falling back to ``self.Mean.dtype`` and finally ``self.dtype``. This
        prevents Float/Double mismatches when ``LightningModule._dtype``
        defaults to ``torch.get_default_dtype()`` while submodules allocate
        parameters with ``TENSOR_PRECISION``.

        Returns
        -------
        torch.dtype
            Active floating-point dtype of the model.
        """
        for param in self.parameters():
            if param.is_floating_point():
                return param.dtype
        mean_buf = getattr(self, "Mean", None)
        if isinstance(mean_buf, torch.Tensor) and mean_buf.is_floating_point():
            return mean_buf.dtype
        dtype = getattr(self, "dtype", TENSOR_PRECISION)
        return dtype if isinstance(dtype, torch.dtype) else TENSOR_PRECISION

    @abstractmethod
    def get_norm_len(self) -> int:
        """
        Return the expected length of the ``Mean`` and ``Range`` normalization buffers.

        Returns
        -------
        int
            Number of elements required for the normalization buffers.
        """
        pass

    def set_norm(self, datamodule=None) -> None:
        """
        Load feature statistics from the datamodule scaler into normalization buffers.

        Reads the mean and scale arrays from the datamodule, replaces any zero
        scale entries with ``1.0`` to avoid division by zero, validates buffer
        dimensions via :meth:`_validate_norm_sizes`, and marks ``normSet`` as
        ``True``.

        Parameters
        ----------
        datamodule : BaseDataModule, optional
            Datamodule providing ``get_scaler_mean()`` and
            ``get_scaler_scale()``. If ``None``, retrieves the datamodule from
            the attached trainer or ``self.datamodule``.

        Raises
        ------
        RuntimeError
            If no datamodule is available to retrieve normalization statistics.
        """
        dm = datamodule
        if dm is None:
            trainer = getattr(self, "_trainer", None)
            if trainer is not None and getattr(trainer, "datamodule", None) is not None:
                dm = trainer.datamodule
            elif hasattr(self, "datamodule") and self.datamodule:
                dm = self.datamodule
            else:
                self.raise_error(
                    "Datamodule not available; cannot compute normalization. "
                    "Ensure datamodule is passed to set_norm() or attached to trainer.",
                    RuntimeError,
                )

        with torch.no_grad():
            Mean = dm.get_scaler_mean()
            Range = dm.get_scaler_scale()
            device = next(self.parameters()).device if list(self.parameters()) else self.Mean.device
            model_dtype = self._get_model_dtype()
            Mean = torch.tensor(Mean, device=device, dtype=model_dtype)
            Range = torch.tensor(Range, device=device, dtype=model_dtype)
            Range = Range.clone()
            Range[Range == 0.0] = 1.0
            self._validate_norm_sizes(Mean, Range)
            self.Mean = Mean
            self.Range = Range
            self.normSet = torch.tensor(True, dtype=torch.bool, device=device)
            self.log_msg("Normalization buffers set from datamodule scaler.")

    def normalize(self, x: Union[torch.Tensor, Data]) -> Union[torch.Tensor, Data]:
        """
        Normalize input data using the stored ``Mean`` and ``Range`` buffers.

        Returns ``x`` unchanged when ``normIn`` is ``False``. If normalization
        buffers have not yet been populated (``normSet`` is ``False``), calls
        :meth:`set_norm` before delegating to :meth:`_normalize`.

        Parameters
        ----------
        x : torch.Tensor or torch_geometric.data.Data
            Raw input data to normalize.

        Returns
        -------
        torch.Tensor or torch_geometric.data.Data
            Normalized data, or ``x`` unchanged if ``normIn`` is ``False``.
        """
        if not self.normIn:
            return x
        if not self.normSet:
            self.set_norm()
        return self._normalize(x)

    def denormalize(self, x: Union[torch.Tensor, Data]) -> Union[torch.Tensor, Data]:
        """
        Denormalize data using the stored ``Mean`` and ``Range`` buffers.

        Returns ``x`` unchanged when ``normIn`` is ``False``. If normalization
        buffers have not yet been populated (``normSet`` is ``False``), calls
        :meth:`set_norm` before delegating to :meth:`_denormalize`.

        Parameters
        ----------
        x : torch.Tensor or torch_geometric.data.Data
            Normalized data to map back to the original feature scale.

        Returns
        -------
        torch.Tensor or torch_geometric.data.Data
            Denormalized data, or ``x`` unchanged if ``normIn`` is ``False``.
        """
        if not self.normIn:
            return x
        if not self.normSet:
            self.set_norm()
        return self._denormalize(x)

    @abstractmethod
    def _normalize(self, x: Union[torch.Tensor, Data]) -> Union[torch.Tensor, Data]:
        """
        Apply model-specific normalization using ``self.Mean`` and ``self.Range``.

        Parameters
        ----------
        x : torch.Tensor or torch_geometric.data.Data
            Raw input data to normalize.

        Returns
        -------
        torch.Tensor or torch_geometric.data.Data
            Normalized input data.
        """
        pass

    @abstractmethod
    def _denormalize(self, x: Union[torch.Tensor, Data]) -> Union[torch.Tensor, Data]:
        """
        Apply model-specific denormalization using ``self.Mean`` and ``self.Range``.

        Parameters
        ----------
        x : torch.Tensor or torch_geometric.data.Data
            Normalized data to denormalize.

        Returns
        -------
        torch.Tensor or torch_geometric.data.Data
            Denormalized data.
        """
        pass

    def _validate_norm_sizes(self, Mean: torch.Tensor, Range: torch.Tensor) -> None:
        """
        Validate that normalization buffer dimensions match model expectations.

        Subclasses may override this hook to assert buffer shapes or element
        counts and raise an error on mismatch.

        Parameters
        ----------
        Mean : torch.Tensor
            Feature mean buffer loaded from the datamodule scaler.
        Range : torch.Tensor
            Feature scale buffer loaded from the datamodule scaler.

        Raises
        ------
        ValueError
            May be raised by subclasses if buffer sizes do not match the
            expected input feature dimensions.
        """
        pass

    # ------------------------------------------------------------------
    # Forward Pass & Encoding / Decoding
    # ------------------------------------------------------------------

    def _encode(self, data):
        """
        Normalize input and run the encoder network.

        Parameters
        ----------
        data : Any
            Raw input data from the dataset.

        Returns
        -------
        tuple
            (latent_tensor, metadata_dict).
        """
        data = self.normalize(data)
        z, meta = self.encoder(data)
        return z, meta

    def _decode(self, z: torch.Tensor):
        """
        Run the decoder network and denormalize the output.

        Parameters
        ----------
        z : torch.Tensor
            Latent representation tensor.

        Returns
        -------
        tuple
            (output_tensor, metadata_dict).
        """
        out, meta = self.decoder(z)
        if out is not None:
            out = self.denormalize(out)
        return out, meta

    def encoder(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Directly invoke the configured encoder network.

        Parameters
        ----------
        x : torch.Tensor
            Normalized input tensor.

        Returns
        -------
        tuple
            (latent_tensor, metadata_dict).
        """
        z = self.encoder_net(x)
        return z, {}

    def decoder(self, z: torch.Tensor) -> Tuple[Optional[torch.Tensor], dict]:
        """
        Directly invoke the configured decoder network (if one exists).

        Parameters
        ----------
        z : torch.Tensor
            Latent tensor.

        Returns
        -------
        tuple
            (output_tensor, metadata_dict).
        """
        if hasattr(self, "decoder_net") and self.decoder_net is not None:
            x_out = self.decoder_net(z)
            return x_out, {}
        return None, {}

    def latent_to_decoder_input(self, latent) -> Tuple:
        """
        Optional step between encoding and decoding (e.g., VAE reparameterization trick).

        Parameters
        ----------
        latent : torch.Tensor
            Initial latent output from the encoder.

        Returns
        -------
        tuple
            (processed_latent_tensor, metadata_dict).
        """
        return latent, {}

    @abstractmethod
    def forward(self, data) -> Tuple[Optional[torch.Tensor], torch.Tensor, dict]:
        """
        Compute and return the forward pass output for a given batch.

        Parameters
        ----------
        data : Any
            Batch of input data.

        Returns
        -------
        tuple
            A 3-tuple ``(output, latent, meta)`` where ``output`` is the
            reconstruction/prediction (or ``None`` for encoder-only models),
            ``latent`` is the latent representation tensor, and ``meta`` is a
            metadata dictionary.

        Raises
        ------
        NotImplementedError
            If not implemented by a subclass.
        """
        raise NotImplementedError("Subclasses must implement forward method")

    def get_latent(self, data: torch.Tensor) -> torch.Tensor:
        """
        Helper method to get just the latent representation for an input.

        Parameters
        ----------
        data : torch.Tensor
            Raw input data.

        Returns
        -------
        torch.Tensor
            Latent representation tensor.
        """
        return self.encoder(self.normalize(data))[0]

    def get_decoded(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Helper method to decode a latent tensor back into raw data space.

        Parameters
        ----------
        latent : torch.Tensor
            Latent representation tensor.

        Returns
        -------
        torch.Tensor
            Denormalized reconstructed output.
        """
        out = self.decoder(latent)[0]
        return self.denormalize(out) if out is not None else None

    # ------------------------------------------------------------------
    # Test Plotters & Metric Calculations
    # ------------------------------------------------------------------

    def add_test_plotter(self, plotter_name: str, plotter_args: dict = None) -> None:
        """
        Register a test plotter to be instantiated and run during testing.

        Parameters
        ----------
        plotter_name : str
            Registered identifier of the test plotter in the ``"testplotters"``
            plugin registry.
        plotter_args : dict, optional
            Configuration arguments passed to the test plotter upon
            initialization.
        """
        self.test_plotters.append((plotter_name, plotter_args))

    def _plot_test_start(self) -> None:
        """
        Instantiate all registered test plotters at the start of testing.

        Resolves each registered plotter name via the ``"testplotters"``
        registry, attaches ``self.logger`` when available, and replaces
        ``self.test_plotters`` with the initialized plotter instances.

        Raises
        ------
        RuntimeError
            If any registered test plotter fails to initialize.
        """
        from collective_encoder.common.registry import get_module

        initialized_plotters = []
        active_logger = None
        for lg in getattr(self, "loggers", None) or []:
            if type(lg).__name__ == "WandbLogger":
                active_logger = lg
                break
        if active_logger is None and hasattr(self, "logger"):
            active_logger = self.logger

        for entry in list(self.test_plotters):
            if not isinstance(entry, tuple):
                # Already instantiated from a previous test() invocation
                if hasattr(entry, "start") and callable(entry.start):
                    entry.start()
                initialized_plotters.append(entry)
                continue
            name, args = entry
            try:
                plotter_cls = get_module("testplotters", name)
                plotter_args = (args or {}).copy()
                if active_logger is not None:
                    plotter_args["logger"] = active_logger
                plotter = plotter_cls(plotter_args, **self.get_run_args())
                if hasattr(plotter, "start") and callable(plotter.start):
                    plotter.start()
                initialized_plotters.append(plotter)
            except Exception as e:
                self.log_exception(f"Test plotter '{name}' failed to initialize: {e}", RuntimeError)
        self.test_plotters = initialized_plotters

    def _plot_test_batch(self, inp, latent, output, labels, meta, datamodule=None) -> None:
        """
        Forward a single test batch to all initialized test plotters.

        Converts tensor labels into a dictionary keyed by the datamodule's
        label names before calling ``add_batch`` on each plotter.

        Parameters
        ----------
        inp : torch.Tensor or torch_geometric.data.Data
            Normalized model input batch.
        latent : torch.Tensor
            Latent representations produced by the model.
        output : torch.Tensor or None
            Reconstructed or predicted model outputs.
        labels : torch.Tensor or dict
            Ground-truth labels for the batch, either as a 2D tensor whose
            columns match the datamodule label names or as a pre-keyed dict.
        meta : dict of str to Any
            Metadata dictionary produced during the forward pass and metric
            evaluation.
        datamodule : BaseDataModule, optional
            Datamodule providing ``get_label_names()``. If ``None``, attempts
            to resolve it from the attached trainer or ``self.datamodule``.

        Raises
        ------
        ValueError
            If the number of label columns does not match the datamodule label
            names, or if ``labels`` is neither a tensor nor a dict.
        """
        dm = datamodule
        if dm is None:
            trainer = getattr(self, "_trainer", None)
            if trainer is not None and getattr(trainer, "datamodule", None) is not None:
                dm = trainer.datamodule
            elif hasattr(self, "datamodule") and self.datamodule:
                dm = self.datamodule

        label_names = dm.get_label_names() if dm else []
        if isinstance(labels, torch.Tensor):
            if labels.ndim == 1:
                labels = labels.unsqueeze(1)
            if len(label_names) != labels.shape[1]:
                self.raise_error(
                    f"Number of label names ({len(label_names)}) "
                    f"does not match number of label columns ({labels.shape[1]})."
                )
            labels_dict = {name: labels[:, i] for i, name in enumerate(label_names)}
        elif isinstance(labels, dict):
            labels_dict = labels
        else:
            self.raise_error(f"Unexpected labels type: {type(labels)}")

        for plotter in self.test_plotters:
            plotter.add_batch(inp, latent, output, labels_dict, meta)

    def _plot_test_finish(self) -> None:
        """
        Finalize all initialized test plotters after the test loop completes.

        Invokes ``finish()`` on each plotter and logs any exception raised
        without aborting remaining plotters.
        """
        for plotter in self.test_plotters:
            try:
                plotter.finish()
            except Exception as e:
                self.log_exception(f"Error occurred while finishing test plotter :[{type(plotter).__name__}] {e}")

    def get_test_plotter_metrics(self) -> Dict[str, float]:
        """
        Collect all scalar metrics recorded by initialized test plotters.

        Returns
        -------
        dict of str to float
            Aggregated mapping of metric names to scalar values from every
            test plotter that implements ``get_metrics()``.
        """
        metrics: Dict[str, float] = {}
        for plotter in getattr(self, "test_plotters", []):
            if hasattr(plotter, "get_metrics"):
                metrics.update(plotter.get_metrics())
        return metrics

    def _multiple_calculate(
        self,
        inp: Union[torch.Tensor, Data],
        latent: torch.Tensor,
        output: torch.Tensor,
        labels: torch.Tensor,
        meta: Dict[str, Any],
        funcs: Dict[str, Callable],
        stage: str,
        batch_size: int = None,
    ) -> dict:
        """
        Evaluate a collection of loss or metric callables and log scalar values.

        Iterates over ``funcs``, logs scalar outputs and scalar metadata entries
        when ``self.log`` is available, prefixes metadata keys with ``"test_"``
        during the ``"test"`` stage to avoid collisions, and updates ``meta``
        in place.

        Parameters
        ----------
        inp : torch.Tensor or torch_geometric.data.Data
            Normalized input batch.
        latent : torch.Tensor
            Latent representation tensor.
        output : torch.Tensor or None
            Model output tensor.
        labels : torch.Tensor or dict
            Target labels for the batch.
        meta : dict of str to Any
            Metadata dictionary updated in place with each callable's returned
            metadata.
        funcs : dict of str to Callable
            Mapping of metric/loss names to callables with signature
            ``func(inp, latent, output, labels, meta) -> (result, result_meta)``.
        stage : str
            Execution stage prefix used for logging (e.g., ``"train"``,
            ``"val"``, or ``"test"``).
        batch_size : int, optional
            Batch size forwarded to ``self.log`` for epoch aggregation.

        Returns
        -------
        dict of str to Any
            Mapping of each callable name to its computed primary result.
        """
        results = {}
        for name, func in funcs.items():
            result, result_meta = func(inp, latent, output, labels, meta)
            results[name] = result
            if hasattr(self, "log") and getattr(self, "_trainer", None) is not None:
                if isinstance(result, (int, float)) or (isinstance(result, torch.Tensor) and result.numel() == 1):
                    log_val = result.detach() if isinstance(result, torch.Tensor) else result
                    self.log(f"{stage}_{name}", log_val, prog_bar=(stage == "train"),
                             on_step=(stage == "train"), on_epoch=True, batch_size=batch_size)
                elif stage == "test":
                    self.log_warn(f"Metric '{name}' returned a non-scalar result during testing. Skipping logging for this metric.")
                for key, value in result_meta.items():
                    if isinstance(value, (int, float)) or (isinstance(value, torch.Tensor) and value.numel() == 1):
                        meta_log_val = value.detach() if isinstance(value, torch.Tensor) else value
                        self.log(f"{stage}_{name}_{key}", meta_log_val,
                                 prog_bar=False, on_step=(stage == "train"), on_epoch=True, batch_size=batch_size)
                    elif stage == "test":
                        self.log_warn(f"Metric '{name}' returned a non-scalar meta value for key '{key}' during testing. "
                                      "Skipping logging for this meta value.")
            if stage == "test":
                # Add 'test_' prefix to test meta to avoid name collisions with training/validation metrics
                result_meta = {f"test_{key}": value for key, value in result_meta.items()}
            meta.update(result_meta)
        return results

    def _batch_split(self, batch):
        """
        Unpack a dataloader batch into input data and target labels.

        Parameters
        ----------
        batch : tuple or list
            Two-element sequence of ``(data, labels)``.

        Returns
        -------
        tuple
            Unpacked ``(data, labels)`` pair.

        Raises
        ------
        ValueError
            If ``batch`` is not a 2-element tuple or list.
        """
        if not isinstance(batch, (tuple, list)) or len(batch) != 2:
            self.raise_error(
                f"Expected batch to be a tuple or list of (data, labels), got "
                f"{type(batch)} with length {len(batch) if isinstance(batch, (tuple, list)) else 'N/A'}"
            )
        data, labels = batch
        return data, labels

    def _unpack_batch(self, batch):
        """
        Unpack a dataloader batch into ``(data, labels, target)``.

        Supports both standard 2-element ``(data, labels)`` batches (where
        ``target`` is ``data`` itself) and 3-element time-lagged
        ``(data_t, labels_t, target_t_plus_lag)`` batches.

        Parameters
        ----------
        batch : tuple or list
            Two-element ``(data, labels)`` or three-element
            ``(data, labels, target)`` batch sequence.

        Returns
        -------
        tuple of (Any, Any, Any)
            ``(data, labels, target)`` tuple.
        """
        if isinstance(batch, (tuple, list)) and len(batch) == 3:
            return batch[0], batch[1], batch[2]
        data, labels = self._batch_split(batch)
        return data, labels, data

    def _align_targets(
        self,
        output: Any,
        labels: Any,
        meta: Dict[str, Any],
        stage: str = "train",
    ) -> Any:
        """
        Optionally align or canonicalize ground-truth targets against model outputs
        before computing metrics, test plots, and reconstruction losses.

        Why this hook exists
        --------------------
        When an encoder is strictly invariant to a symmetry group :math:`G` (for
        example, molecular graph automorphisms :math:`\\mathrm{Aut}(G)` on a
        symmetric ring such as benzene) while targets are stored with fixed
        indices, an index-aligned loss forces the decoder to predict the orbit
        average over :math:`G`. Subclasses can override this hook to select the
        symmetry-transformed target :math:`\\pi^* \\cdot y` that best matches
        ``output`` for each sample (via hard ``argmin`` under ``torch.no_grad()``).
        By the Envelope Theorem, differentiating the downstream loss with respect
        to ``output`` against the selected :math:`\\pi^* \\cdot y` yields exact
        gradients of :math:`\\min_{\\pi \\in G} \\mathcal{L}(\\hat{y}, \\pi \\cdot y)`
        while keeping losses, MAE metrics, and test parity plots mutually
        consistent.

        How to override
        ---------------
        - Perform discrete symmetry matching (e.g., ``argmin`` over permutations)
          under ``torch.no_grad()`` and return a new target object or dictionary
          with the same schema and shapes as ``labels`` (never mutate ``output``
          or detach its autograd graph).
        - Preserve auxiliary keys and padding (e.g., ``species_id``, ``NaN``
          masks) untouched.
        - Inspect ``stage`` (``"train"``, ``"val"``, ``"test"``) if evaluation
          should optionally skip alignment.

        The default implementation is an identity no-op that returns ``labels``
        unchanged for full backward compatibility.

        Parameters
        ----------
        output : Any
            Model predictions returned by :meth:`forward`.
        labels : Any
            Ground-truth targets extracted from the current batch.
        meta : dict of str to Any
            Metadata dictionary returned by :meth:`forward` (e.g., containing
            ``species_id``).
        stage : str, default="train"
            Execution stage name (``"train"``, ``"val"``, or ``"test"``).

        Returns
        -------
        Any
            Aligned target labels with the same schema as ``labels``.
        """
        return labels

    # ------------------------------------------------------------------
    # Universal Testing Loop for Non-Lightning / Analytical Evaluation
    # ------------------------------------------------------------------

    def test(self, datamodule) -> None:
        """
        Evaluate the model on the datamodule test set and run all test plotters.

        Intended for non-Lightning or analytical models that do not run through
        a PyTorch Lightning ``Trainer``. Initializes normalization buffers if
        needed, switches the model to evaluation mode, iterates over
        ``datamodule.test_dataloader()`` under ``torch.no_grad()``, and
        dispatches each batch to registered test plotters.

        Parameters
        ----------
        datamodule : BaseDataModule
            Prepared datamodule providing ``test_dataloader()`` and optional
            normalization statistics.
        """
        self.datamodule = datamodule
        if self.normIn and not self.normSet:
            self.set_norm(datamodule)

        self._plot_test_start()
        self.eval()
        device = next(self.parameters()).device if list(self.parameters()) else self.Mean.device

        def _to_device(obj):
            if isinstance(obj, torch.Tensor):
                return obj.to(device)
            if isinstance(obj, dict):
                return {k: _to_device(v) for k, v in obj.items()}
            if hasattr(obj, "to") and callable(obj.to):
                return obj.to(device)
            return obj

        with torch.no_grad():
            for batch in datamodule.test_dataloader():
                data, labels, target = self._unpack_batch(batch)
                is_lagged = target is not data
                data = _to_device(data)
                labels = _to_device(labels)
                target = _to_device(target) if is_lagged else data
                output, latent, meta = self(data)
                if is_lagged:
                    meta["target"] = target
                    meta["target_norm"] = self.normalize(target) if self.normIn else target
                labels = self._align_targets(output, labels, meta, stage="test")
                if getattr(self, "test_metrics", None):
                    active_metrics = (
                        self.test_metrics
                        if output is not None
                        else {
                            k: fn
                            for k, fn in self.test_metrics.items()
                            if not getattr(fn, "_REQUIRES_OUTPUT", False)
                        }
                    )
                    if active_metrics:
                        self._multiple_calculate(
                            data, latent, output, labels, meta, active_metrics, "test"
                        )
                if len(self.test_plotters) > 0:
                    self._plot_test_batch(data, latent, output, labels, meta, datamodule=datamodule)
        self._plot_test_finish()

    # ------------------------------------------------------------------
    # Checkpoint Serialization
    # ------------------------------------------------------------------

    def save_checkpoint(self, checkpoint_path: str) -> None:
        """
        Save the model state dictionary and hyperparameters to a checkpoint file.

        Creates parent directories if they do not exist and writes a serialized
        dictionary containing ``"state_dict"`` and ``"hyper_parameters"``.

        Parameters
        ----------
        checkpoint_path : str
            Destination filesystem path for the checkpoint file.
        """
        parent_dir = os.path.dirname(checkpoint_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "hyper_parameters": {"args": self.args},
            },
            checkpoint_path,
        )
        self.log_msg(f"Saved checkpoint to: {checkpoint_path}")

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str,
        args: Optional[dict] = None,
        map_location: Any = None,
        strict: bool = False,
        **kwargs,
    ) -> "CEModelBase":
        """
        Load a model instance and its weights from a checkpoint file.

        Reads saved hyperparameters from the checkpoint, optionally overrides
        them with ``args``, instantiates ``cls``, invokes
        ``model.on_load_checkpoint(ckpt)`` when available, strips any leading
        ``"model."`` key prefix from the state dictionary, loads weights, and
        moves the model to ``map_location`` when specified as a device or
        device string.

        Parameters
        ----------
        checkpoint_path : str
            Filesystem path to the saved checkpoint file.
        args : dict, optional
            Dictionary of model arguments to merge over the checkpoint's saved
            arguments before instantiation.
        map_location : torch.device or str or dict or callable, optional
            Target device or remapping specification passed to
            :func:`torch.load` (defaults to ``"cpu"`` when ``None``). When a
            :class:`torch.device` or ``str`` is provided, the loaded model is
            also moved to that device.
        strict : bool, default=False
            Whether to strictly enforce that keys in ``state_dict`` match the
            keys returned by ``model.state_dict()``.
        **kwargs
            Additional runtime keyword arguments forwarded to the model
            constructor.

        Returns
        -------
        CEModelBase
            Initialized model instance populated with checkpoint weights.
        """
        ckpt = torch.load(
            checkpoint_path,
            map_location=map_location or "cpu",
            weights_only=False,
        )
        hparams = ckpt.get("hyper_parameters") if isinstance(ckpt, dict) else None
        raw_saved_args = hparams.get("args") if isinstance(hparams, dict) else None
        saved_args = dict(raw_saved_args or {})
        if args is not None:
            saved_args.update(args)
        model = cls(args=saved_args, **kwargs)
        if (
            isinstance(ckpt, dict)
            and hasattr(model, "on_load_checkpoint")
            and callable(model.on_load_checkpoint)
        ):
            model.on_load_checkpoint(ckpt)
        state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        # Strip potential lightning module prefix
        state_dict = {k.removeprefix("model."): v for k, v in state_dict.items()}
        incompatible = model.load_state_dict(state_dict, strict=strict)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            model.log_warn(
                f"Checkpoint '{checkpoint_path}' loaded with key mismatches "
                f"(strict={strict}): missing_keys={incompatible.missing_keys}, "
                f"unexpected_keys={incompatible.unexpected_keys}"
            )
        if isinstance(map_location, (torch.device, str)):
            model.to(map_location)
        return model
