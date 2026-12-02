"""Contract tests verifying every registered ``testplotters`` plugin."""

import pytest

from collective_encoder.testing.contracts.plotter import TestPlotterContractMixin
from tests.contracts.factories import all_registered_for_kind, build_plugin_context


@pytest.mark.contract
@pytest.mark.parametrize("plugin_name", all_registered_for_kind("testplotters"))
class TestTestPlotterContract(TestPlotterContractMixin):
    """Verify every registered BaseTestPlotter honors its interface contract."""

    __test__ = True

    @pytest.fixture
    def _ctx(self, plugin_name, tmp_path, synthetic_fixtures):
        return build_plugin_context(
            "testplotters", plugin_name, tmp_path, synthetic_fixtures
        )

    @pytest.fixture
    def module_instance(self, _ctx):
        return _ctx.instance

    @pytest.fixture
    def module_factory_spec(self, _ctx):
        return _ctx.cls, _ctx.valid_args, _ctx.init_kwargs

    @pytest.fixture
    def testplotter_context(self, _ctx):
        return _ctx.instance, _ctx.extra
