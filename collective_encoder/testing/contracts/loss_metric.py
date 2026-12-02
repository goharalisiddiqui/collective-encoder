"""Behavioral contract mixins for :class:`~collective_encoder.losses.base.CELossBase` and :class:`~collective_encoder.metrics.base.CEMetricBase`."""

import copy

import torch

from collective_encoder.common.protocols import CEObjectiveProtocol
from collective_encoder.testing.contracts.module import CEModuleContractMixin


def _collect_grad_tensors(obj):
    """Recursively collect tensors with ``requires_grad=True`` from tensors/dicts."""
    found = []
    if isinstance(obj, torch.Tensor) and obj.requires_grad:
        found.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            found.extend(_collect_grad_tensors(v))
    return found


class LossContractMixin(CEModuleContractMixin):
    """
    Reusable behavioral contract suite for :class:`CELossBase` subclasses.

    Subclasses must provide a ``loss_context`` fixture returning
    ``(loss_instance, extra_dict)`` with ``inp``, ``latent``, ``output``,
    ``labels``, and ``meta``.
    """

    def test_satisfies_objective_protocol(self, loss_context: tuple) -> None:
        """Every loss satisfies the runtime-checkable :class:`CEObjectiveProtocol`."""
        loss = loss_context[0]
        assert isinstance(loss, CEObjectiveProtocol)

    def test_forward_returns_finite_scalar_and_meta_dict(
        self, loss_context: tuple
    ) -> None:
        """Calling the loss returns ``(scalar_tensor, meta_dict)`` with finite values."""
        loss, extra = loss_context
        val, meta_out = loss(
            extra["inp"],
            extra["latent"],
            extra["output"],
            extra["labels"],
            dict(extra["meta"]),
        )
        assert isinstance(val, torch.Tensor)
        assert val.numel() == 1, f"Expected scalar loss tensor, got shape {tuple(val.shape)}"
        assert torch.isfinite(val).all(), f"Loss produced non-finite value: {val}"
        assert isinstance(meta_out, dict)

    def test_backward_propagates_finite_gradients(self, loss_context: tuple) -> None:
        """Backpropagating through the loss succeeds and produces finite gradients."""
        loss, extra = loss_context
        val, _ = loss(
            extra["inp"],
            extra["latent"],
            extra["output"],
            extra["labels"],
            dict(extra["meta"]),
        )
        assert val.requires_grad, f"{type(loss).__name__} returned a non-differentiable tensor"
        val.backward()

        grad_tensors = (
            _collect_grad_tensors(extra["inp"])
            + _collect_grad_tensors(extra["latent"])
            + _collect_grad_tensors(extra["output"])
            + _collect_grad_tensors(extra["meta"])
            + [p for p in loss.parameters() if p.requires_grad]
        )
        populated = [t.grad for t in grad_tensors if t.grad is not None]
        assert len(populated) > 0, f"{type(loss).__name__}.backward() populated no gradients"
        for g in populated:
            assert torch.isfinite(g).all(), f"{type(loss).__name__} produced non-finite gradient"


class MetricContractMixin(CEModuleContractMixin):
    """
    Reusable behavioral contract suite for :class:`CEMetricBase` subclasses.

    Subclasses must provide a ``metric_context`` fixture returning
    ``(metric_instance, extra_dict)`` with ``inp``, ``latent``, ``output``,
    ``labels``, and ``meta``.
    """

    def test_satisfies_objective_protocol(self, metric_context: tuple) -> None:
        """Every metric satisfies the runtime-checkable :class:`CEObjectiveProtocol`."""
        metric = metric_context[0]
        assert isinstance(metric, CEObjectiveProtocol)

    def test_call_equals_calculate_and_returns_finite_scalar(
        self, metric_context: tuple
    ) -> None:
        """``metric(...)`` matches ``metric.calculate(...)`` and returns ``(scalar_tensor, meta_dict)``."""
        metric, extra = metric_context
        val_call, meta_call = metric(
            extra["inp"],
            extra["latent"],
            extra["output"],
            extra["labels"],
            dict(extra["meta"]),
        )
        val_calc, meta_calc = metric.calculate(
            extra["inp"],
            extra["latent"],
            extra["output"],
            extra["labels"],
            dict(extra["meta"]),
        )
        assert isinstance(val_call, torch.Tensor)
        assert val_call.numel() == 1
        assert torch.isfinite(val_call).all()
        assert isinstance(meta_call, dict)
        assert isinstance(meta_calc, dict)
        torch.testing.assert_close(val_call, val_calc)

    def test_does_not_mutate_input_tensors(self, metric_context: tuple) -> None:
        """Evaluating a metric must not mutate input tensors in-place."""
        metric, extra = metric_context
        inp_orig = extra["inp"].clone()
        out_orig = (
            {k: v.clone() for k, v in extra["output"].items()}
            if isinstance(extra["output"], dict)
            else extra["output"].clone()
        )
        _ = metric(
            extra["inp"],
            extra["latent"],
            extra["output"],
            extra["labels"],
            copy.deepcopy(extra["meta"]),
        )
        torch.testing.assert_close(extra["inp"], inp_orig)
        if isinstance(out_orig, dict):
            for k, v in out_orig.items():
                torch.testing.assert_close(extra["output"][k], v)
        else:
            torch.testing.assert_close(extra["output"], out_orig)
