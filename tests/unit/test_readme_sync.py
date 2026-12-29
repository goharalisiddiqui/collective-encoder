"""Automated guard verifying registered plugin keys stay documented in module READMEs."""

from pathlib import Path

import pytest

import collective_encoder  # noqa: F401 — triggers built-in registrations
from collective_encoder.common import registry

_PKG_ROOT = Path(collective_encoder.__file__).resolve().parent

_KIND_TO_README = {
    "dataanalysers": _PKG_ROOT / "dataanalysers" / "README.md",
    "datalabelers": _PKG_ROOT / "datalabelers" / "README.md",
    "datamodules": _PKG_ROOT / "datamodules" / "README.md",
    "dataprocessors": _PKG_ROOT / "datareaders" / "README.md",
    "datareaders": _PKG_ROOT / "datareaders" / "README.md",
    "datasets": _PKG_ROOT / "datasets" / "README.md",
    "losses": _PKG_ROOT / "losses" / "README.md",
    "metrics": _PKG_ROOT / "metrics" / "README.md",
    "models": _PKG_ROOT / "models" / "README.md",
    "testplotters": _PKG_ROOT / "testplotters" / "README.md",
}


@pytest.mark.unit
@pytest.mark.parametrize("kind,readme_path", sorted(_KIND_TO_README.items()))
def test_registered_plugins_documented_in_module_readme(kind: str, readme_path: Path):
    """Every built-in registered plugin key for ``kind`` must be mentioned in its README."""
    assert readme_path.is_file(), f"Missing README for plugin kind '{kind}': {readme_path}"
    text = readme_path.read_text(encoding="utf-8")
    missing = [name for name in registry.available(kind) if name not in text]
    assert not missing, (
        f"Plugin(s) registered under '{kind}' are missing from {readme_path.name}: {missing}"
    )
