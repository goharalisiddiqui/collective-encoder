"""Structural, metadata, and Liskov Substitution Principle (LSP) checkers.

Provides reusable assertions verifying that any plugin class registered under
:mod:`collective_encoder.common.registry` conforms to its base class interface,
declarative :class:`~collective_encoder.common.module.CEModule` argument
metadata, and method parameter compatibility.
"""

import importlib
import inspect
from typing import Iterable, Optional, Set, Type

from collective_encoder.common import registry
from collective_encoder.common.module import CEModule

# Dunder methods that are part of public plugin interfaces (e.g. BaseDataset, CEMetricBase)
_PUBLIC_INTERFACE_DUNDERS: Set[str] = {"__call__", "__len__", "__getitem__"}


def assert_plugin_metadata_contract(
    kind: str,
    name: str,
    cls: Type[CEModule],
    base_cls: Type[CEModule],
    *,
    require_registered_identifier: bool = True,
    check_lazy_export: bool = True,
) -> None:
    """
    Assert that a registered plugin class satisfies structural and ``CEModule`` metadata contracts.

    Checks:
    1. ``cls`` is a concrete (non-abstract) class inheriting from ``base_cls`` and :class:`CEModule`.
    2. ``cls._IDENTIFIER`` is a non-empty string (and optionally registered under ``kind``).
    3. ``cls._REQUIRED_ARGS`` is a ``list`` and ``cls._OPTIONAL_ARGS`` is a ``dict`` with no overlap.
    4. Built-in ``collective_encoder.<kind>`` classes are lazily exported on their parent subpackage.

    Parameters
    ----------
    kind : str
        Plugin registry kind name (e.g. ``"models"``, ``"datareaders"``).
    name : str
        Registered plugin name under ``kind``.
    cls : type
        Resolved plugin class returned by :func:`collective_encoder.common.registry.get_module`.
    base_cls : type
        Expected base class for ``kind`` (``registry._BASES[kind]``).
    require_registered_identifier : bool, optional
        If ``True``, verify that ``cls._IDENTIFIER`` is registered as a valid
        key under ``kind`` resolving to ``cls``. Defaults to ``True``.
    check_lazy_export : bool, optional
        If ``True``, verify lazy package-level exports for classes defined under
        ``collective_encoder.<kind>``. Defaults to ``True``.
    """
    assert inspect.isclass(cls), f"{kind}/{name} did not resolve to a class"
    assert issubclass(
        cls, base_cls
    ), f"{cls.__name__} does not subclass {base_cls.__name__}"
    assert issubclass(cls, CEModule), f"{cls.__name__} does not subclass CEModule"
    assert not inspect.isabstract(cls), (
        f"{kind}/{name} ({cls.__name__}) is still abstract; "
        f"unimplemented methods: {getattr(cls, '__abstractmethods__', set())}"
    )

    ident = getattr(cls, "_IDENTIFIER", None)
    assert isinstance(ident, str) and len(ident.strip()) > 0, (
        f"{kind}/{name} ({cls.__name__}) must define a non-empty string _IDENTIFIER; "
        f"got {ident!r}"
    )
    if require_registered_identifier:
        available = set(registry.available(kind))
        assert ident in available, (
            f"{kind}/{name} ({cls.__name__}) defines _IDENTIFIER={ident!r}, "
            f"which is not registered under kind '{kind}'. Available: {sorted(available)}"
        )
        assert registry.get_module(kind, ident) is cls, (
            f"{kind}/{ident} does not resolve back to {cls.__name__}"
        )

    assert isinstance(
        cls._REQUIRED_ARGS, list
    ), f"{cls.__name__}._REQUIRED_ARGS must be a list"
    assert isinstance(
        cls._OPTIONAL_ARGS, dict
    ), f"{cls.__name__}._OPTIONAL_ARGS must be a dict"

    overlap = set(cls._REQUIRED_ARGS) & set(cls._OPTIONAL_ARGS.keys())
    assert not overlap, (
        f"{cls.__name__} has overlapping keys in _REQUIRED_ARGS and _OPTIONAL_ARGS: {overlap}"
    )

    if check_lazy_export and cls.__module__.startswith(f"collective_encoder.{kind}."):
        subpkg = importlib.import_module(f"collective_encoder.{kind}")
        assert cls.__name__ in dir(subpkg), (
            f"{cls.__name__} is missing from lazy exports of collective_encoder.{kind}"
        )
        assert getattr(subpkg, cls.__name__) is cls


def _unwrap_callable(cls: type, attr_name: str):
    """Extract the underlying Python function for a method/staticmethod/classmethod."""
    raw = cls.__dict__.get(attr_name)
    if raw is None:
        return None
    if isinstance(raw, (staticmethod, classmethod)):
        return raw.__func__
    if inspect.isfunction(raw):
        return raw
    return None


def assert_method_signature_lsp(
    base_cls: type,
    sub_cls: type,
    method_name: str,
) -> None:
    """
    Assert that ``sub_cls.<method_name>`` is Liskov-substitutable for ``base_cls.<method_name>``.

    Verifies that any valid call pattern accepted by ``base_cls.<method_name>``
    (positional or keyword arguments) is also accepted by ``sub_cls.<method_name>``:
    - Subclasses may add extra *optional* parameters (with defaults) or accept
      ``*args`` / ``**kwargs``.
    - Subclasses may NOT add new *required* parameters, drop base parameters, or
      rename positional-or-keyword / keyword-only parameters (unless ``**kwargs``
      covers them).

    Parameters
    ----------
    base_cls : type
        Parent or abstract base class declaring the reference signature.
    sub_cls : type
        Concrete or intermediate subclass whose override is checked.
    method_name : str
        Name of the method to inspect.
    """
    base_func = _unwrap_callable(base_cls, method_name)
    sub_func = _unwrap_callable(sub_cls, method_name)
    if base_func is None or sub_func is None:
        return

    base_sig = inspect.signature(base_func)
    sub_sig = inspect.signature(sub_func)

    base_params = list(base_sig.parameters.values())
    sub_params = list(sub_sig.parameters.values())

    # Strip leading self/cls for instance and class methods (both sides match descriptor kind)
    base_is_static = isinstance(base_cls.__dict__.get(method_name), staticmethod)
    sub_is_static = isinstance(sub_cls.__dict__.get(method_name), staticmethod)
    assert base_is_static == sub_is_static, (
        f"{sub_cls.__name__}.{method_name} staticmethod mismatch with {base_cls.__name__}.{method_name}"
    )
    if not base_is_static and base_params and sub_params:
        base_params = base_params[1:]
        sub_params = sub_params[1:]

    sub_has_var_pos = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sub_params
    )
    sub_has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sub_params)
    base_has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in base_params)

    base_positional = [
        p
        for p in base_params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    sub_positional = [
        p
        for p in sub_params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]

    # 1. Subclass must accept at least as many positional args as base
    if not sub_has_var_pos:
        assert len(sub_positional) >= len(base_positional), (
            f"LSP violation in {sub_cls.__name__}.{method_name}: accepts at most "
            f"{len(sub_positional)} positional args, but {base_cls.__name__}.{method_name} "
            f"accepts {len(base_positional)} ({base_sig} vs {sub_sig})"
        )

    # 2. Every base named parameter must remain callable by name in subclass
    sub_named = {
        p.name: p
        for p in sub_params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    base_named_names = set()
    for p in base_params:
        if p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            base_named_names.add(p.name)
            if p.name not in sub_named and not sub_has_var_kw:
                raise AssertionError(
                    f"LSP violation in {sub_cls.__name__}.{method_name}: missing or renamed "
                    f"parameter '{p.name}' from {base_cls.__name__}.{method_name} "
                    f"({base_sig} vs {sub_sig})"
                )

    # 3. Subclass must not require MORE parameters than base
    base_required_pos = sum(
        1 for p in base_positional if p.default is inspect.Parameter.empty
    )
    sub_required_pos = sum(
        1 for p in sub_positional if p.default is inspect.Parameter.empty
    )
    assert sub_required_pos <= base_required_pos, (
        f"LSP violation in {sub_cls.__name__}.{method_name}: requires {sub_required_pos} "
        f"positional args, more than {base_cls.__name__}.{method_name}'s {base_required_pos} "
        f"({base_sig} vs {sub_sig})"
    )

    for p in sub_params:
        if p.kind == inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty:
            if p.name not in base_named_names:
                raise AssertionError(
                    f"LSP violation in {sub_cls.__name__}.{method_name}: introduces new "
                    f"required keyword-only parameter '{p.name}' ({base_sig} vs {sub_sig})"
                )

    # 4. If base accepts **kwargs, subclass must also accept **kwargs
    if base_has_var_kw and not sub_has_var_kw:
        raise AssertionError(
            f"LSP violation in {sub_cls.__name__}.{method_name}: drops **kwargs from "
            f"{base_cls.__name__}.{method_name} ({base_sig} vs {sub_sig})"
        )


def assert_class_lsp_conformance(
    base_cls: type,
    sub_cls: type,
    *,
    ignore_methods: Optional[Iterable[str]] = None,
) -> None:
    """
    Assert that every overridden public/interface method on ``sub_cls`` satisfies LSP.

    Walks all public methods (and interface dunders ``__call__``, ``__len__``,
    ``__getitem__``) defined on ``base_cls`` and checks each override defined on
    ``sub_cls`` via :func:`assert_method_signature_lsp`.

    Parameters
    ----------
    base_cls : type
        Abstract base class defining the interface.
    sub_cls : type
        Concrete subclass to verify.
    ignore_methods : iterable of str, optional
        Optional method names to skip checking.
    """
    ignored = set(ignore_methods or ())
    for attr_name in base_cls.__dict__:
        if attr_name in ignored:
            continue
        if attr_name.startswith("__") and attr_name not in _PUBLIC_INTERFACE_DUNDERS:
            continue
        if attr_name.startswith("_") and attr_name not in _PUBLIC_INTERFACE_DUNDERS:
            # Also check abstract protected hooks (e.g. _normalize, _denormalize, _initialize_labeler)
            if attr_name not in getattr(base_cls, "__abstractmethods__", set()):
                continue
        if _unwrap_callable(base_cls, attr_name) is None:
            continue
        # Walk MRO between sub_cls and base_cls to find the effective override
        for owner in sub_cls.__mro__:
            if owner is base_cls:
                break
            if attr_name in owner.__dict__:
                assert_method_signature_lsp(base_cls, owner, attr_name)
                break
