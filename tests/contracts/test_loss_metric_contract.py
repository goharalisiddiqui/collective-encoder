"""Contract tests verifying every registered ``losses`` and ``metrics`` plugin."""

import pytest

from collective_encoder.testing.contracts.loss_metric import (
    LossContractMixin,
    MetricContractMixin,
)
from tests.contracts.factories import all_registered_for_kind, build_plugin_context


@pytest.mark.contract
@pytest.mark.parametrize("plugin_name", all_registered_for_kind("losses"))
class TestLossContract(LossContractMixin):
    """Verify every registered CELossBase plugin honors its interface contract."""

    @pytest.fixture
    def _ctx(self, plugin_name, tmp_path, synthetic_fixtures):
        return build_plugin_context("losses", plugin_name, tmp_path, synthetic_fixtures)

    @pytest.fixture
    def module_instance(self, _ctx):
        return _ctx.instance

    @pytest.fixture
    def module_factory_spec(self, _ctx):
        return _ctx.cls, _ctx.valid_args, _ctx.init_kwargs

    @pytest.fixture
    def loss_context(self, _ctx):
        return _ctx.instance, _ctx.extra


@pytest.mark.contract
@pytest.mark.parametrize("plugin_name", all_registered_for_kind("metrics"))
class TestMetricContract(MetricContractMixin):
    """Verify every registered CEMetricBase plugin honors its interface contract."""

    @pytest.fixture
    def _ctx(self, plugin_name, tmp_path, synthetic_fixtures):
        return build_plugin_context("metrics", plugin_name, tmp_path, synthetic_fixtures)

    @pytest.fixture
    def module_instance(self, _ctx):
        return _ctx.instance

    @pytest.fixture
    def module_factory_spec(self, _ctx):
        return _ctx.cls, _ctx.valid_args, _ctx.init_kwargs

    @pytest.fixture
    def metric_context(self, _ctx):
        return _ctx.instance, _ctx.extra
