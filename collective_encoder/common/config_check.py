from typing import Any, Dict, List, Union

import yaml

REQUIRED_TOP_LEVEL = [
    "nepochs", "lrate", "network_type", "network_args", "datamodule_type", "datamodule_args"
]


class _DuplicateKeyLoader(yaml.SafeLoader):
    """
    Custom YAML ``SafeLoader`` subclass configured to reject duplicate mapping keys.
    """
    pass


def _construct_mapping(loader, node):
    """
    Construct a Python dictionary from a YAML mapping node while rejecting duplicate keys.

    Parameters
    ----------
    loader : yaml.SafeLoader
        Active YAML loader instance.
    node : yaml.MappingNode
        YAML mapping node to construct.

    Returns
    -------
    dict
        Constructed mapping with unique keys.

    Raises
    ------
    ValueError
        If duplicate keys are detected in the mapping node.
    """
    loader.flatten_mapping(node)
    pairs = loader.construct_pairs(node)
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        dupes = {k for k in keys if keys.count(k) > 1}
        raise ValueError(f"Duplicate keys in config: {dupes}")
    return dict(pairs)


_DuplicateKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


def validate_duplicate_keys(config_path: str) -> bool:
    """
    Check for duplicate keys in a YAML configuration file.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file to validate.

    Returns
    -------
    bool
        ``True`` if no duplicate keys are found.

    Raises
    ------
    ValueError
        If duplicate keys are found in the YAML file.
    RuntimeError
        If an error occurs while reading or parsing the file.
    """
    try:
        with open(config_path, 'r') as f:
            yaml.load(f, Loader=_DuplicateKeyLoader)
        return True
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"Error reading config: {e}")


def validate_required_fields(config: Dict[str, Any], fields: List[str] = REQUIRED_TOP_LEVEL) -> Union[List[str], bool]:
    """
    Validate that all required fields are present in a configuration dictionary.

    Parameters
    ----------
    config : dict of str to Any
        Configuration dictionary to validate.
    fields : list of str, optional
        List of required key names. Defaults to ``REQUIRED_TOP_LEVEL``.

    Returns
    -------
    bool or list of str
        ``True`` if all required fields are present (or if ``fields`` is empty),
        otherwise a list of missing field names.

    Raises
    ------
    ValueError
        If ``fields`` is non-empty and ``config`` is ``None`` or empty.
    """
    if len(fields) == 0:
        return True
    if config is None:
        raise ValueError("Config is None, expected a dictionary.")
    if len(config) == 0:
        raise ValueError(f"Config is empty, expected a dictionary with required fields: {fields}.")

    missing_fields = []
    for k in fields:
        if k not in config:
            missing_fields.append(k)
    if len(missing_fields) > 0:
        return missing_fields
    return True
