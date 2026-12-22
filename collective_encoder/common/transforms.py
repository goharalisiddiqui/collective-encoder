"""Dynamic data transformation utilities for plotting and test evaluation."""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

_log = logging.getLogger(__name__)


def transform_lv2std(args: List[str], vals: Dict[str, Any]) -> Optional[np.ndarray]:
    """
    Transform log-variance values into standard deviation.

    Parameters
    ----------
    args : list of str
        Single-element list containing the label key for the log-variance.
    vals : dict of str to numpy.ndarray
        Dictionary of available collected data arrays.

    Returns
    -------
    numpy.ndarray or None
        The computed standard deviation array, or ``None`` if validation fails.
    """
    if len(args) != 1:
        _log.error(
            "lv2std transformation requires exactly 1 argument: logvar. Found: %s.",
            args,
        )
        return None
    if args[0] not in vals:
        _log.error(
            "Log variance label '%s' not found in collected data for lv2std "
            "transformation. Available labels: %s.",
            args[0],
            list(vals.keys()),
        )
        return None
    logvar = vals[args[0]]
    if not isinstance(logvar, np.ndarray):
        _log.error(
            "Log variance label '%s' must be a numpy array for lv2std "
            "transformation. Found type: %s.",
            args[0],
            type(logvar),
        )
        return None
    return np.sqrt(np.exp(logvar))


def transform_sin_cos_to_angle(
    args: List[str], vals: Dict[str, Any]
) -> Optional[np.ndarray]:
    """
    Convert sine and cosine arrays into an angle in radians via ``arctan2``.

    Parameters
    ----------
    args : list of str
        Two-element list ``[sin_key, cos_key]``.
    vals : dict of str to numpy.ndarray
        Dictionary of available collected data arrays.

    Returns
    -------
    numpy.ndarray or None
        Angle array in ``[-pi, pi]``, or ``None`` if validation fails.
    """
    if len(args) != 2:
        _log.error(
            "sin_cos_to_angle transformation requires exactly 2 arguments: "
            "sin and cos. Found: %s.",
            args,
        )
        return None
    sin_key, cos_key = args
    if sin_key not in vals or cos_key not in vals:
        _log.error(
            "Keys '%s' and/or '%s' not found in collected data for "
            "sin_cos_to_angle transformation. Available labels: %s.",
            sin_key,
            cos_key,
            list(vals.keys()),
        )
        return None
    sin_val, cos_val = vals[sin_key], vals[cos_key]
    if not isinstance(sin_val, np.ndarray) or not isinstance(cos_val, np.ndarray):
        _log.error(
            "Both sin and cos values must be numpy arrays for sin_cos_to_angle "
            "transformation. Found types: %s, %s.",
            type(sin_val),
            type(cos_val),
        )
        return None
    return np.arctan2(sin_val, cos_val)


_TRANSFORMS_REGISTRY: Dict[str, Tuple[str, Callable[..., Optional[np.ndarray]]]] = {
    "lv2std": (
        "Transforms log-variance to standard deviation. Usage: 'lv2std:<logvar_key>'",
        transform_lv2std,
    ),
    "sin_cos_to_angle": (
        "Transforms sin and cos to angle in radians. "
        "Usage: 'sin_cos_to_angle:<sin_key>:<cos_key>'",
        transform_sin_cos_to_angle,
    ),
}


def add_transformed(
    tvals: Optional[Dict[str, str]], vals: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Apply registered transformations to dynamically generate new plotting variables.

    Parameters
    ----------
    tvals : dict of str to str, optional
        Mapping of output variable name to transformation spec string
        (e.g. ``'std': 'lv2std:logvar_latent'``).
    vals : dict of str to numpy.ndarray
        Dictionary of available collected data arrays to augment in-place.

    Returns
    -------
    dict
        The updated dictionary containing successfully computed transformed variables.
    """
    if tvals is None:
        return vals
    for name, transform in tvals.items():
        parts = transform.split(":")
        func = parts[0]
        args = parts[1:]

        if name in vals:
            _log.warning(
                "Transformed value '%s' already exists in collected data. "
                "Overwriting with new transformation.",
                name,
            )
        if func in _TRANSFORMS_REGISTRY:
            result = _TRANSFORMS_REGISTRY[func][1](args, vals)
            if result is not None:
                vals[name] = result
        else:
            transform_descriptions = "\n".join(
                f"  {tname}: {desc}" for tname, (desc, _) in _TRANSFORMS_REGISTRY.items()
            )
            _log.error(
                "Unknown transformation function '%s' for transformed value '%s'. "
                "Available transformations:\n%s\nSkipping transformation.",
                func,
                name,
                transform_descriptions,
            )
    return vals
