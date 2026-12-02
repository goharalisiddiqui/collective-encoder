"""Reusable pytest behavioral contract mixins for Collective Encoder ABCs."""

from collective_encoder.testing.contracts.datalabeler import DataLabelerContractMixin
from collective_encoder.testing.contracts.datamodule import DataModuleContractMixin
from collective_encoder.testing.contracts.dataprocessor import (
    DataProcessorContractMixin,
)
from collective_encoder.testing.contracts.datareader import DataReaderContractMixin
from collective_encoder.testing.contracts.dataset import DatasetContractMixin
from collective_encoder.testing.contracts.loss_metric import (
    LossContractMixin,
    MetricContractMixin,
)
from collective_encoder.testing.contracts.model import ModelContractMixin
from collective_encoder.testing.contracts.module import CEModuleContractMixin
from collective_encoder.testing.contracts.plotter import (
    DataAnalyserContractMixin,
    TestPlotterContractMixin,
)

__all__ = [
    "CEModuleContractMixin",
    "DataProcessorContractMixin",
    "DataLabelerContractMixin",
    "DataReaderContractMixin",
    "DatasetContractMixin",
    "DataModuleContractMixin",
    "LossContractMixin",
    "MetricContractMixin",
    "ModelContractMixin",
    "DataAnalyserContractMixin",
    "TestPlotterContractMixin",
]
