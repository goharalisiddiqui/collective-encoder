"""Behavioral contract mixins for :class:`~collective_encoder.dataanalysers.base.BaseDataAnalyser` and :class:`~collective_encoder.testplotters.base.BaseTestPlotter`."""

import copy
import math
import os

import pytest

from collective_encoder.dataanalysers.base import BaseDataAnalyser
from collective_encoder.testing.contracts.module import CEModuleContractMixin
from collective_encoder.testplotters.base import BaseTestPlotter

_VALID_COLLECTION_FIELDS = {"data", "latent", "pred", "labels", "meta"}


class DataAnalyserContractMixin(CEModuleContractMixin):
    """
    Reusable behavioral contract suite for :class:`BaseDataAnalyser` subclasses.

    Subclasses must provide a ``dataanalyser_context`` fixture returning
    ``(analyser, extra_dict)`` where ``extra_dict`` contains
    ``"sample_dataset"`` and ``"incompatible_dataset_type"``.
    """

    def test_incompatible_dataset_type_raises_value_error(
        self, dataanalyser_context: tuple, module_factory_spec: tuple
    ) -> None:
        """Initializing a data analyser with an incompatible ``dataset_type`` raises ``ValueError``."""
        _, extra = dataanalyser_context
        cls, valid_args, init_kwargs = module_factory_spec
        bad_args = copy.deepcopy(valid_args)
        bad_args["datamodule_args"] = {
            **bad_args["datamodule_args"],
            "dataset_type": extra["incompatible_dataset_type"],
        }
        with pytest.raises(ValueError):
            cls(args=bad_args, **init_kwargs)

    def test_write_data_runs_headlessly_and_writes_artifacts(
        self, dataanalyser_context: tuple
    ) -> None:
        """``write_data(dataset, label='train')`` executes headlessly and writes output files."""
        analyser: BaseDataAnalyser = dataanalyser_context[0]
        sample_ds = dataanalyser_context[1]["sample_dataset"]

        analyser.write_data(sample_ds, label="train")

        run_dir = analyser.run_dir
        assert run_dir is not None and os.path.isdir(run_dir)
        produced_files = []
        for _, _, files in os.walk(run_dir):
            produced_files.extend(files)
        assert len(produced_files) > 0, (
            f"{type(analyser).__name__}.write_data() produced no files under {run_dir}"
        )


class TestPlotterContractMixin(CEModuleContractMixin):
    """
    Reusable behavioral contract suite for :class:`BaseTestPlotter` subclasses.

    Subclasses must provide a ``testplotter_context`` fixture returning
    ``(plotter, extra_dict)`` where ``extra_dict`` contains ``"batches"`` —
    a list of 5-tuples ``(data, latent, pred, labels, meta)``.
    """

    __test__ = False

    def test_collection_list_is_valid_subset(self, testplotter_context: tuple) -> None:
        """``collection_list()`` returns a list whose entries are valid batch field names."""
        plotter: BaseTestPlotter = testplotter_context[0]
        fields = plotter.collection_list()
        assert isinstance(fields, list)
        invalid = set(fields) - _VALID_COLLECTION_FIELDS
        assert not invalid, (
            f"{type(plotter).__name__}.collection_list() returned invalid fields: {invalid}"
        )

    def test_multi_batch_add_finish_and_metrics_contract(
        self, testplotter_context: tuple
    ) -> None:
        """Accumulating multiple batches via ``add_batch()`` and calling ``finish()`` produces valid finite metrics."""
        plotter, extra = testplotter_context
        for data, latent, pred, labels, meta in extra["batches"]:
            plotter.add_batch(data, latent, pred, labels, meta)
        plotter.finish()

        metrics = plotter.get_metrics()
        assert isinstance(metrics, dict)
        for name, val in metrics.items():
            assert isinstance(name, str)
            assert isinstance(val, float)
            assert math.isfinite(val), f"Metric '{name}' is non-finite: {val}"

        # get_metrics() must return a defensive copy
        metrics["_mutation_probe"] = 123.0
        assert "_mutation_probe" not in plotter.get_metrics()
