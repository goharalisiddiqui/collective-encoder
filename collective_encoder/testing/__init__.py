"""Reusable interface contract testing utilities for Collective Encoder.

Downstream libraries that register plugins into
:mod:`collective_encoder.common.registry` (for example ``surrogate-dynamics``)
can import the Liskov Substitution / metadata checkers from
:mod:`collective_encoder.testing.lsp` and the behavioral contract mixins from
:mod:`collective_encoder.testing.contracts` to verify their own plugins against
the framework's base class interfaces.
"""

from collective_encoder.testing.contracts import (
    CEModuleContractMixin,
    DataAnalyserContractMixin,
    DataLabelerContractMixin,
    DataModuleContractMixin,
    DataProcessorContractMixin,
    DataReaderContractMixin,
    DatasetContractMixin,
    LossContractMixin,
    MetricContractMixin,
    ModelContractMixin,
    TestPlotterContractMixin,
)
from collective_encoder.testing.lsp import (
    assert_class_lsp_conformance,
    assert_method_signature_lsp,
    assert_plugin_metadata_contract,
)

__all__ = [
    "assert_class_lsp_conformance",
    "assert_method_signature_lsp",
    "assert_plugin_metadata_contract",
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
