"""Behavioral contract mixin for :class:`~collective_encoder.common.module.CEModule`."""

from typing import Any, Dict, Tuple, Type

import pytest

from collective_encoder.common.module import CEModule


class CEModuleContractMixin:
    """
    Reusable contract tests verifying :class:`~collective_encoder.common.module.CEModule` behavior.

    Subclasses must provide a ``module_instance`` fixture returning an initialized
    :class:`CEModule` instance, or override :meth:`make_module_cls_and_args`.
    """

    def test_identifier_and_args_accessors(self, module_instance: CEModule) -> None:
        """Module exposes non-empty identifier, args dict, and run_args dict."""
        ident = module_instance.get_identifier()
        assert isinstance(ident, str) and len(ident.strip()) > 0
        assert isinstance(module_instance.get_args(), dict)
        assert isinstance(module_instance.get_run_args(), dict)

    def test_defaults_bound_as_attributes(self, module_instance: CEModule) -> None:
        """Every key in ``_REQUIRED_ARGS`` and ``_OPTIONAL_ARGS`` is bound on the instance."""
        for key in module_instance.get_required_args():
            assert hasattr(module_instance, key), (
                f"{type(module_instance).__name__} missing bound required arg '{key}'"
            )
        for key in module_instance.get_optional_args():
            assert hasattr(module_instance, key), (
                f"{type(module_instance).__name__} missing bound optional arg '{key}'"
            )

    def test_missing_required_arg_raises(
        self, module_factory_spec: Tuple[Type[CEModule], Dict[str, Any], Dict[str, Any]]
    ) -> None:
        """Omitting any key in ``_REQUIRED_ARGS`` raises ``ValueError``."""
        cls, valid_args, init_kwargs = module_factory_spec
        req = cls.get_required_args()
        if not req:
            pytest.skip(f"{cls.__name__} has no required args")
        for missing_key in req:
            bad_args = {k: v for k, v in valid_args.items() if k != missing_key}
            with pytest.raises(ValueError):
                cls(args=bad_args, **init_kwargs)

    def test_optional_mutable_defaults_are_not_shared(
        self, module_factory_spec: Tuple[Type[CEModule], Dict[str, Any], Dict[str, Any]]
    ) -> None:
        """Mutable values in ``_OPTIONAL_ARGS`` are deep-copied per instance."""
        cls, valid_args, init_kwargs = module_factory_spec
        opt = cls.get_optional_args()
        mutable_keys = [
            k
            for k, v in opt.items()
            if isinstance(v, (list, dict, set)) and k not in valid_args
        ]
        if not mutable_keys:
            pytest.skip(f"{cls.__name__} has no un-overridden mutable optional defaults")
        inst_a = cls(args=dict(valid_args), **init_kwargs)
        inst_b = cls(args=dict(valid_args), **init_kwargs)
        for key in mutable_keys:
            val_a = getattr(inst_a, key)
            val_b = getattr(inst_b, key)
            if isinstance(val_a, (list, dict, set)) and isinstance(val_b, (list, dict, set)):
                assert val_a is not val_b, (
                    f"{cls.__name__}.{key} shares the same mutable default across instances"
                )
