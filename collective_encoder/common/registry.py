# mylib/registry.py
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

_MISSING = object()


@dataclass
class _Entry:
    """
    Internal registry record representing a lazily loaded plugin entry.

    Attributes
    ----------
    source : str
        Dotted module import path (e.g., ``"package.module"``) or path to a
        Python source file (e.g., ``"/abs/path/file.py"``).
    attr : str
        Attribute (class or function) name inside ``source``.
    obj : Any
        Cached imported object, or ``_MISSING`` until first loaded.
    """
    source: str          # "/abs/path/file.py" or "package.module"
    attr: str            # class/function name inside that module
    obj: Any = _MISSING  # cached after first load


# {kind: {name: _Entry}}
_REGISTRY: dict[str, dict[str, _Entry]] = {}

# {kind: base class (or tuple of classes) that plugins must subclass, or None}
_BASES: dict[str, type | tuple[type, ...] | None] = {}


def register(kind: str, name: str, source: str | Path, attr: str | None = None,
             *, overwrite: bool = False) -> None:
    """
    Register a lazily imported plugin under a defined plugin kind.

    Parameters
    ----------
    kind : str
        Plugin category name previously declared via :func:`define_kind`.
    name : str
        Unique identifier for the plugin within ``kind``.
    source : str or pathlib.Path or tuple of (str, str)
        Dotted module path or filesystem path to a ``.py`` file. If ``attr`` is
        ``None``, ``source`` is unpacked as a ``(source, attr)`` pair.
    attr : str, optional
        Attribute name to look up inside ``source``. Defaults to ``None``.
    overwrite : bool, optional
        If ``True``, allow replacing an existing registration for ``name``.
        Defaults to ``False``.

    Raises
    ------
    KeyError
        If ``kind`` has not been declared with :func:`define_kind`.
    ValueError
        If ``name`` is already registered under ``kind`` and ``overwrite`` is ``False``.
    """
    if kind not in _BASES:
        raise KeyError(f"Unknown plugin kind {kind!r}. Call define_kind() first. "
                       f"Defined kinds: {sorted(_BASES)}")
    if attr is None:
        source, attr = source

    entries = _REGISTRY[kind]
    if name in entries and not overwrite:
        raise ValueError(f"{kind}/{name!r} is already registered "
                         f"(from {entries[name].source}); use overwrite=True")
    entries[name] = _Entry(source, attr)


def get(kind: str, name: str) -> Any:
    """
    Retrieve a registered plugin, importing and validating it lazily on first access.

    Parameters
    ----------
    kind : str
        Plugin category name.
    name : str
        Registered plugin identifier within ``kind``.

    Returns
    -------
    Any
        The imported and cached plugin object (typically a class).

    Raises
    ------
    KeyError
        If ``kind`` is unknown or ``name`` is not registered under ``kind``.
    ImportError
        If the configured attribute cannot be found in the plugin's source module.
    TypeError
        If the loaded object does not subclass the required base class for ``kind``.
    """
    if kind not in _BASES:
        raise KeyError(f"Unknown plugin kind {kind!r}. Kinds: {sorted(_BASES)}")
    try:
        entry = _REGISTRY[kind][name]
    except KeyError:
        raise KeyError(f"Unknown {kind} plugin {name!r}. "
                       f"Available: {sorted(_REGISTRY[kind])}") from None

    if entry.obj is _MISSING:
        module = _import_source(entry.source)
        try:
            obj = getattr(module, entry.attr)
        except AttributeError:
            raise ImportError(f"{entry.source} has no attribute {entry.attr!r}") from None

        _check_base(kind, name, entry, obj)   # raises before caching
        entry.obj = obj
    return entry.obj

get_module = get  # alias

def available(kind: str) -> list[str]:
    """
    Return the sorted list of registered plugin names for a given kind.

    Parameters
    ----------
    kind : str
        Plugin category name.

    Returns
    -------
    list of str
        Sorted plugin identifiers registered under ``kind`` (empty if ``kind`` is unknown).
    """
    return sorted(_REGISTRY.get(kind, {}))


def kinds() -> list[str]:
    """
    Return the sorted list of all defined plugin kinds.

    Returns
    -------
    list of str
        Sorted names of all plugin kinds in the registry.
    """
    return sorted(_REGISTRY)


# ---------- helpers ----------


def _is_file_path(source: str | Path) -> bool:
    """
    Determine whether a plugin source specification refers to a file path.

    Parameters
    ----------
    source : str or pathlib.Path
        Module import path or filesystem path.

    Returns
    -------
    bool
        ``True`` if ``source`` ends with ``".py"`` or contains path separators,
        otherwise ``False``.
    """
    if isinstance(source, Path):
        return True
    s = str(source)
    return s.endswith(".py") or "/" in s or "\\" in s


def _import_source(source: str | Path) -> ModuleType:
    """
    Import a module either by dotted module path or from a Python file path.

    Parameters
    ----------
    source : str or pathlib.Path
        Dotted module name or filesystem path to a ``.py`` file.

    Returns
    -------
    types.ModuleType
        The imported module object.

    Raises
    ------
    FileNotFoundError
        If ``source`` is a file path that does not exist.
    ImportError
        If an import spec or loader cannot be created for ``source``.
    """
    if not _is_file_path(source):
        return importlib.import_module(str(source))

    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Plugin file not found: {path}")

    # unique, stable module name so two files named "utils.py" don't collide
    digest = hashlib.sha1(str(path).encode()).hexdigest()[:8]
    mod_name = f"_ce_plugin_{digest}_{path.stem}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]

    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for plugin file: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module          # needed before exec for dataclasses, pickle, etc.
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(mod_name, None)
        raise
    return module


def define_kind(kind: str, base: type | tuple[type, ...] | None = None) -> None:
    """
    Declare a plugin kind and the base class its plugins must inherit from.

    Parameters
    ----------
    kind : str
        Unique plugin category name.
    base : type or tuple of type, optional
        Base class (or tuple of base classes) that plugins of this kind must
        subclass, or ``None`` to disable base-class validation. Defaults to ``None``.

    Raises
    ------
    ValueError
        If ``kind`` is already defined with a different ``base``.
    """
    if kind in _BASES and _BASES[kind] is not base:
        raise ValueError(f"Kind {kind!r} is already defined with base {_BASES[kind]!r}")
    _BASES[kind] = base
    _REGISTRY.setdefault(kind, {})

def _check_base(kind: str, name: str, entry: _Entry, obj: Any) -> None:
    """
    Validate that a loaded plugin object subclasses the base class declared for its kind.

    Parameters
    ----------
    kind : str
        Plugin category name.
    name : str
        Registered plugin identifier.
    entry : _Entry
        Registry entry metadata used in error reporting.
    obj : Any
        Loaded plugin object to validate.

    Raises
    ------
    TypeError
        If ``kind`` requires a base class and ``obj`` is not a subclass of it.
    """
    base = _BASES[kind]
    if base is None:
        return
    if not isinstance(obj, type) or not issubclass(obj, base):
        expected = (base.__name__ if isinstance(base, type)
                    else " | ".join(b.__name__ for b in base))
        actual = obj.__name__ if isinstance(obj, type) else type(obj).__name__
        raise TypeError(
            f"{kind}/{name!r} ({entry.source}:{entry.attr}) is {actual!r}, "
            f"which does not subclass {expected}"
        )

def lazy_exports(package: str, targets: dict[str, str]):
    """
    Create PEP 562 ``__getattr__`` and ``__dir__`` callables for lazy package exports.

    Parameters
    ----------
    package : str
        Fully qualified name of the package (typically ``__name__``).
    targets : dict of str to str
        Mapping from exported attribute name to ``"module.path:AttributeName"``.

    Returns
    -------
    tuple of (callable, callable)
        Pair ``(__getattr__, __dir__)`` intended to be assigned at module level
        in the package's ``__init__.py``.
    """
    def __getattr__(name: str):
        try:
            module_path, _, attr = targets[name].partition(":")
        except KeyError:
            raise AttributeError(f"module {package!r} has no attribute {name!r}") from None
        obj = getattr(importlib.import_module(module_path), attr)
        sys.modules[package].__dict__[name] = obj      # cache: next access skips __getattr__
        return obj

    def __dir__():
        return sorted(set(sys.modules[package].__dict__) | set(targets))

    return __getattr__, __dir__
