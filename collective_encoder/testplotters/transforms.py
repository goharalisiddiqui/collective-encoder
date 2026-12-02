import logging
import numpy as np
_log = logging.getLogger(__name__)

def transform_normalize(args, vals):
    """
    Normalizes a given array to the range [0, 1].

    Parameters
    ----------
    args : list of str
        List containing the label key for the array to normalize.
    vals : dict of str to numpy.ndarray
        Dictionary of available data.

    Returns
    -------
    numpy.ndarray or None
        The normalized array.
    """
    if len(args) != 1:
        logging.exception(f"normalize transformation requires exactly 1 argument: label. Found: {args}.")
        return None
    if args[0] not in vals:
        logging.exception(f"Label '{args[0]}' not found in collected data for normalization. Available labels: {list(vals.keys())}.")
        return None
    arr = vals[args[0]]
    if not isinstance(arr, np.ndarray):
        logging.exception(f"Label '{args[0]}' must be a numpy array for normalization. Found type: {type(arr)}.")
        return None
    normalized_arr = (arr - np.min(arr)) / (np.max(arr) - np.min(arr))
    return normalized_arr

def transform_lv2std(args, vals):
    """
    Transforms log-variance values to standard deviation.

    Parameters
    ----------
    args : list of str
        List containing the label key for the log-variance.
    vals : dict of str to numpy.ndarray
        Dictionary of available data.

    Returns
    -------
    numpy.ndarray or None
        The computed standard deviation array.
    """
    if len(args) != 1:
        logging.exception(f"lv2std transformation requires exactly 1 argument: logvar. Found: {args}.")
        return None
    if args[0] not in vals:
        logging.exception(f"Log variance label '{args[0]}' not found in collected data for lv2std transformation. Available labels: {list(vals.keys())}.")
        return None
    logvar = vals[args[0]]
    if not isinstance(logvar, np.ndarray):
        logging.exception(f"Log variance label '{args[0]}' must be a numpy array for lv2std transformation. Found type: {type(logvar)}.")
        return None
    std = np.sqrt(np.exp(logvar))
    return std

_TRANSFORMS_REGISTRY: dict = {
    "lv2std": ("Transforms log-variance values to standard deviation.", transform_lv2std),
    "normalize": ("Normalizes values to the range [0, 1].", transform_normalize)
}


def add_transformed(tvals, vals):
    """
    Applies registered transformations to dynamically generate new plotting variables.

    Parameters
    ----------
    tvals : dict of str to str, optional
        Mapping of new variable name to transformation string (e.g. ``'std': 'lv2std:logvar_latent'``).
    vals : dict of str to numpy.ndarray
        Dictionary of available data to augment.

    Returns
    -------
    dict
        The updated dictionary containing the new transformed variables.
    """
    
    if tvals is None:
        return vals
    for name, transform in tvals.items():
        func = transform.split(':')[0]
        args = transform.split(':')[1:]
        
        if name in vals:
            logging.warning(f"Transformed value '{name}' already exists in collected data. Overwriting with new transformation.")
            continue
        if func in _TRANSFORMS_REGISTRY:
            vals[name] = _TRANSFORMS_REGISTRY[func][1](args, vals)
        else:
            transform_descriptions = [f"{name}: {description}" for name, (description,_) in _TRANSFORMS_REGISTRY.items()]
            _log.exception(f"Unknown transformation function '{func}' for transformed value '{name}'. "
                              f"Available transformations: \n {'\n'.join(transform_descriptions)} \n"
                              f"Skipping transformation.")
    return vals