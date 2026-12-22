"""Deprecated processor resolver delegating to the central plugin registry."""

import warnings

from collective_encoder.common.registry import get_module

_LEGACY_ALIASES = {
    "Chunk": "CHUNK",
    "CoarseGrain": "COARSE_GRAIN",
    "Filter": "FILTER",
}


def get_processor(processor_type: str):
    """
    Return the processor class mapped to ``processor_type`` via the central registry.

    Parameters
    ----------
    processor_type : str
        Registered processor identifier (canonical uppercase or legacy PascalCase).

    Returns
    -------
    type
        The corresponding ``BaseDataProcessor`` subclass.
    """
    warnings.warn(
        "collective_encoder.datareaders.processors.resolver.get_processor is "
        "deprecated; use collective_encoder.common.registry.get_module('dataprocessors', name).",
        DeprecationWarning,
        stacklevel=2,
    )
    resolved = _LEGACY_ALIASES.get(processor_type, processor_type)
    try:
        return get_module("dataprocessors", resolved)
    except KeyError as exc:
        raise ValueError(f"Unknown processor type: '{processor_type}'.") from exc
