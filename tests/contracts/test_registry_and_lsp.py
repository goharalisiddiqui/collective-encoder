"""Registry integrity, 100% factory coverage guard, and LSP signature conformance tests."""

import importlib

import pytest

import collective_encoder  # noqa: F401
from collective_encoder.common import registry
from collective_encoder.common.module import CEModule
from collective_encoder.testing.lsp import (
    assert_class_lsp_conformance,
    assert_plugin_metadata_contract,
)
from tests.contracts.factories import CONTRACT_FACTORIES, all_registered_for_kind

EXPECTED_KINDS = {
    "dataanalysers",
    "datalabelers",
    "datamodules",
    "dataprocessors",
    "datareaders",
    "datasets",
    "losses",
    "metrics",
    "models",
    "testplotters",
}


def _all_builtin_registered_pairs():
    # Ensure dataprocessors subpackage is imported alongside top-level kinds
    importlib.import_module("collective_encoder.datareaders.processors")
    pairs = []
    for kind in sorted(EXPECTED_KINDS):
        for name in all_registered_for_kind(kind):
            pairs.append((kind, name))
    return pairs


@pytest.mark.contract
def test_expected_kinds_registered():
    """Verify all 10 core plugin kinds are registered."""
    importlib.import_module("collective_encoder.datareaders.processors")
    registered_kinds = set(registry.kinds())
    assert EXPECTED_KINDS.issubset(registered_kinds)


@pytest.mark.contract
def test_every_registered_plugin_has_contract_factory():
    """Fail CI if any built-in registered plugin is missing from CONTRACT_FACTORIES."""
    registered = set(_all_builtin_registered_pairs())
    factories = set(CONTRACT_FACTORIES.keys())
    missing = sorted(registered - factories)
    assert not missing, (
        f"Registered plugins missing contract test factories in "
        f"tests/contracts/factories.py: {missing}"
    )


@pytest.mark.contract
@pytest.mark.parametrize("kind,name", _all_builtin_registered_pairs())
def test_registered_plugin_metadata_and_lsp(kind: str, name: str):
    """Verify metadata contracts and Liskov Substitution across all registered plugins."""
    cls = registry.get_module(kind, name)
    base_cls = registry._BASES[kind]

    assert_plugin_metadata_contract(
        kind=kind,
        name=name,
        cls=cls,
        base_cls=base_cls,
        require_registered_identifier=True,
        check_lazy_export=(kind != "dataprocessors"),
    )
    assert_class_lsp_conformance(base_cls, cls)


@pytest.mark.contract
def test_registry_custom_plugin_and_filepath_loading(tmp_path):
    """Verify custom kind definition, `.py` filepath registration, duplicate guard, and base checking."""

    class CustomBase(CEModule):
        pass

    kind = "_test_custom_contract_kind"
    registry.define_kind(kind, CustomBase)
    try:
        assert kind in registry.kinds()

        plugin_file = tmp_path / "my_custom_plugin.py"
        plugin_file.write_text(
            "from collective_encoder.common import registry\n"
            f"Base = registry._BASES[{kind!r}]\n"
            "class FilePlugin(Base):\n"
            "    _IDENTIFIER = 'FROM_FILE'\n"
            "class InvalidPlugin:\n"
            "    pass\n"
        )

        registry.register(kind, "FROM_FILE", str(plugin_file), "FilePlugin")
        assert "FROM_FILE" in registry.available(kind)

        resolved = registry.get_module(kind, "FROM_FILE")
        assert resolved.__name__ == "FilePlugin"
        assert issubclass(resolved, CustomBase)

        with pytest.raises(ValueError, match="already registered"):
            registry.register(
                kind, "FROM_FILE", str(plugin_file), "FilePlugin", overwrite=False
            )

        registry.register(
            kind, "FROM_FILE", str(plugin_file), "FilePlugin", overwrite=True
        )

        registry.register(kind, "INVALID", str(plugin_file), "InvalidPlugin")
        with pytest.raises(TypeError, match="does not subclass"):
            registry.get_module(kind, "INVALID")

        with pytest.raises(KeyError, match="Unknown"):
            registry.get_module(kind, "NON_EXISTENT_PLUGIN")

        with pytest.raises(KeyError, match="Unknown plugin kind"):
            registry.get_module("non_existent_kind", "ANY")
    finally:
        registry._REGISTRY.pop(kind, None)
        registry._BASES.pop(kind, None)
