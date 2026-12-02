"""Behavioral contract mixin for :class:`~collective_encoder.models.base.CEModelBase`,
:class:`~collective_encoder.models.neural_nets.base.CENetBase`, and
:class:`~collective_encoder.models.analytical_base.CEAnalyticalModelBase`.
"""

import copy
from typing import Any, List

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from collective_encoder import TENSOR_PRECISION
from collective_encoder.models.analytical_base import CEAnalyticalModelBase
from collective_encoder.models.base import CEModelBase
from collective_encoder.models.neural_nets.base import CENetBase
from collective_encoder.testing.contracts.module import CEModuleContractMixin
from collective_encoder.testplotters.base import BaseTestPlotter


class _SpyTestPlotter(BaseTestPlotter):
    """Minimal in-memory test plotter verifying ``CEModelBase.test()`` dispatch."""

    _IDENTIFIER = "_SpyTestPlotter"

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.batch_calls = 0
        self.finished = False

    def collection_list(self) -> List[str]:
        return ["latent"]

    def plot(self, data, latent, pred, labels, meta) -> None:
        self.finished = True
        self.set_metric("spy_batches", float(self.batch_calls))

    def add_batch(self, data, latent, pred, labels, meta):
        self.batch_calls += 1
        super().add_batch(data, latent, pred, labels, meta)


def _extract_primary_latent(raw_latent: Any) -> torch.Tensor:
    """Normalize tensor or ``(mu_np, logvar_np)`` latent outputs to a tensor."""
    if isinstance(raw_latent, tuple):
        raw_latent = raw_latent[0]
    if isinstance(raw_latent, np.ndarray):
        return torch.as_tensor(raw_latent, dtype=TENSOR_PRECISION)
    assert isinstance(raw_latent, torch.Tensor)
    return raw_latent


class ModelContractMixin(CEModuleContractMixin):
    """
    Reusable behavioral contract suite for :class:`CEModelBase` subclasses.

    Automatically applies additional contracts when the model subclasses
    :class:`CENetBase` (optimizer, LR scheduler, Lightning steps, gradient flow)
    or :class:`CEAnalyticalModelBase` (analytical ``fit`` and decoding).

    Subclasses must provide a ``model_context`` fixture returning
    ``(model, extra_dict)`` where ``extra_dict`` contains ``"datamodule"``,
    ``"sample_batch"``, ``"sample_x"``, ``"expected_batch_size"``,
    ``"expected_latent_dim"``, and ``"is_graph"``.
    """

    def _prepare_model_for_eval(self, model: CEModelBase, extra: dict) -> None:
        if isinstance(model, CEAnalyticalModelBase):
            model.fit(datamodule=extra["datamodule"])

    def test_extract_args_from_datamodule_returns_dict(
        self, model_context: tuple, module_factory_spec: tuple
    ) -> None:
        """``extract_args_from_datamodule(dm, args)`` returns a dict containing model config."""
        _, extra = model_context
        cls, valid_args, _ = module_factory_spec
        out = cls.extract_args_from_datamodule(extra["datamodule"], copy.deepcopy(valid_args))
        assert isinstance(out, dict)

    def test_forward_returns_three_tuple_with_finite_latent(
        self, model_context: tuple
    ) -> None:
        """``forward(data)`` returns ``(output, latent, meta)`` with finite latent of expected shape."""
        model, extra = model_context
        self._prepare_model_for_eval(model, extra)
        model.eval()
        sample_x = copy.deepcopy(extra["sample_x"])

        with torch.no_grad():
            res = model(sample_x)
        assert isinstance(res, tuple) and len(res) == 3, (
            f"{type(model).__name__}.forward() must return a 3-tuple (output, latent, meta)"
        )
        output, latent, meta = res
        assert isinstance(latent, torch.Tensor)
        assert latent.shape[0] == extra["expected_batch_size"]
        assert latent.shape[-1] == extra["expected_latent_dim"]
        assert torch.isfinite(latent).all()
        assert isinstance(meta, dict)
        if output is not None:
            if isinstance(output, torch.Tensor):
                assert torch.isfinite(output).all()
            elif isinstance(output, dict):
                for v in output.values():
                    if isinstance(v, torch.Tensor):
                        assert torch.isfinite(v).all()

    def test_get_latent_accepts_data_keyword_and_matches_shape(
        self, model_context: tuple
    ) -> None:
        """``get_latent(data=...)`` accepts keyword argument ``data`` and returns valid latent shape."""
        model, extra = model_context
        self._prepare_model_for_eval(model, extra)
        model.eval()
        sample_x = copy.deepcopy(extra["sample_x"])

        with torch.no_grad():
            raw = model.get_latent(data=sample_x)
        lat = _extract_primary_latent(raw)
        assert lat.shape[0] == extra["expected_batch_size"]
        assert lat.shape[-1] == extra["expected_latent_dim"]
        assert torch.isfinite(lat).all()

    def test_normalize_denormalize_roundtrip_property(
        self, model_context: tuple
    ) -> None:
        """``denormalize(normalize(x))`` recovers ``x`` (and is identity when ``normIn=False``)."""
        model, extra = model_context
        model.set_norm(extra["datamodule"])

        if extra.get("is_graph", False):
            g_orig = copy.deepcopy(extra["sample_x"])
            g_copy = copy.deepcopy(g_orig)
            normed = model.normalize(g_copy)
            denormed = model.denormalize(normed)
            torch.testing.assert_close(denormed.x, g_orig.x, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(
                denormed.edge_attr, g_orig.edge_attr, rtol=1e-5, atol=1e-6
            )
            return

        n_feat = int(model.get_norm_len())

        @settings(max_examples=15, deadline=None)
        @given(
            rows=st.lists(
                st.lists(
                    st.floats(
                        min_value=-1e3,
                        max_value=1e3,
                        allow_nan=False,
                        allow_infinity=False,
                    ),
                    min_size=n_feat,
                    max_size=n_feat,
                ),
                min_size=1,
                max_size=4,
            )
        )
        def _check(rows):
            x = torch.tensor(rows, dtype=TENSOR_PRECISION)
            x_rec = model.denormalize(model.normalize(x))
            torch.testing.assert_close(x_rec, x, rtol=1e-5, atol=1e-6)

        _check()

        # Verify identity when normIn is disabled
        prev_norm_in = bool(model.normIn.item()) if isinstance(model.normIn, torch.Tensor) else bool(model.normIn)
        try:
            if isinstance(model.normIn, torch.Tensor):
                model.normIn.fill_(False)
            else:
                model.normIn = False
            x = torch.randn(2, n_feat, dtype=TENSOR_PRECISION)
            torch.testing.assert_close(model.normalize(x), x)
            torch.testing.assert_close(model.denormalize(x), x)
        finally:
            if isinstance(model.normIn, torch.Tensor):
                model.normIn.fill_(prev_norm_in)
            else:
                model.normIn = prev_norm_in

    def test_checkpoint_save_and_load_numerical_equivalence(
        self, model_context: tuple, module_factory_spec: tuple, tmp_path
    ) -> None:
        """Saving and reloading a checkpoint reproduces identical latent representations."""
        model, extra = model_context
        cls, _, init_kwargs = module_factory_spec
        self._prepare_model_for_eval(model, extra)
        model.eval()

        ckpt_path = str(tmp_path / f"{cls.__name__}_contract.ckpt")
        model.save_checkpoint(ckpt_path)

        reloaded = cls.load_from_checkpoint(ckpt_path, **init_kwargs)
        reloaded.eval()

        x1 = copy.deepcopy(extra["sample_x"])
        x2 = copy.deepcopy(extra["sample_x"])
        with torch.no_grad():
            z_before = _extract_primary_latent(model.get_latent(data=x1))
            z_after = _extract_primary_latent(reloaded.get_latent(data=x2))
        torch.testing.assert_close(z_before, z_after, rtol=1e-5, atol=1e-6)

    def test_model_test_loop_invokes_test_plotters(
        self, model_context: tuple, tmp_path
    ) -> None:
        """``model.test(datamodule)`` iterates test batches and triggers test plotter hooks."""
        model, extra = model_context
        self._prepare_model_for_eval(model, extra)

        spy = _SpyTestPlotter(
            args={"save_plots": False},
            run_dir=str(tmp_path / "spy"),
            verbose=False,
            root_logger_name="collective_encoder_contract_test",
        )
        model.test_plotters = [spy]
        # Bypass _plot_test_start overwriting our injected spy instance
        orig_start = model._plot_test_start
        model._plot_test_start = lambda: None
        try:
            model.test(extra["datamodule"])
        finally:
            model._plot_test_start = orig_start

        assert spy.batch_calls > 0
        assert spy.finished is True
        assert spy.get_metrics().get("spy_batches", 0.0) == float(spy.batch_calls)

    # ------------------------------------------------------------------
    # Intermediate ABC contracts: CENetBase & CEAnalyticalModelBase
    # ------------------------------------------------------------------

    def test_neural_net_optimizer_and_lr_scheduler_contract(
        self, model_context: tuple, module_factory_spec: tuple
    ) -> None:
        """For ``CENetBase`` models: ``configure_optimizers`` supports default, valid LR scheduler, and rejects unknown schedulers."""
        model, _ = model_context
        if not isinstance(model, CENetBase):
            pytest.skip(f"{type(model).__name__} is not a CENetBase subclass")
        cls, valid_args, init_kwargs = module_factory_spec

        # Default (no scheduler) -> Optimizer
        opt = model.configure_optimizers()
        assert isinstance(opt, torch.optim.Optimizer)

        # Valid PyTorch scheduler -> Lightning dict
        sched_args = copy.deepcopy(valid_args)
        sched_args["lr_scheduler"] = "StepLR"
        sched_args["lr_scheduler_args"] = {
            "step_size": 5,
            "gamma": 0.5,
            "frequency": 2,
            "metric": "val_loss",
        }
        m_sched = cls(args=sched_args, **init_kwargs)
        cfg = m_sched.configure_optimizers()
        assert isinstance(cfg, dict)
        assert isinstance(cfg["optimizer"], torch.optim.Optimizer)
        assert isinstance(
            cfg["lr_scheduler"]["scheduler"], torch.optim.lr_scheduler.StepLR
        )
        assert cfg["lr_scheduler"]["frequency"] == 2
        assert cfg["lr_scheduler"]["monitor"] == "val_loss"

        # Invalid scheduler -> ValueError
        bad_args = copy.deepcopy(valid_args)
        bad_args["lr_scheduler"] = "NonExistentSchedulerXYZ"
        m_bad = cls(args=bad_args, **init_kwargs)
        with pytest.raises(ValueError):
            m_bad.configure_optimizers()

    def test_neural_net_training_step_and_gradient_flow(
        self, model_context: tuple
    ) -> None:
        """For ``CENetBase`` models: ``training_step`` yields finite differentiable loss and populates gradients."""
        model, extra = model_context
        if not isinstance(model, CENetBase):
            pytest.skip(f"{type(model).__name__} is not a CENetBase subclass")

        model.train()
        model.zero_grad()
        batch = copy.deepcopy(extra["sample_batch"])
        # Silence Lightning self.log when not attached to a Trainer
        orig_log = model.log
        setattr(model, "log", lambda *a, **kw: None)
        try:
            loss = model.training_step(batch, 0)
        finally:
            setattr(model, "log", orig_log)

        assert isinstance(loss, torch.Tensor) and loss.numel() == 1
        assert torch.isfinite(loss).all()
        assert loss.requires_grad
        loss.backward()

        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert len(grads) > 0, f"{type(model).__name__}.training_step() produced no parameter gradients"
        for g in grads:
            assert torch.isfinite(g).all()

    def test_analytical_model_fit_and_decode_contract(
        self, model_context: tuple
    ) -> None:
        """For ``CEAnalyticalModelBase`` models: ``fit(datamodule)`` and ``fit(X=...)`` succeed with valid decode."""
        model, extra = model_context
        if not isinstance(model, CEAnalyticalModelBase):
            pytest.skip(f"{type(model).__name__} is not a CEAnalyticalModelBase subclass")

        fitted = model.fit(datamodule=extra["datamodule"])
        assert fitted is model

        x = extra["sample_x"]
        _, z, _ = model(x)
        x_dec = model.get_decoded(z)
        assert isinstance(x_dec, torch.Tensor)
        assert x_dec.shape == x.shape
        assert torch.isfinite(x_dec).all()

        # Also verify direct tensor fit
        X_direct = torch.randn(16, int(model.get_norm_len()), dtype=TENSOR_PRECISION)
        assert model.fit(X=X_direct) is model
