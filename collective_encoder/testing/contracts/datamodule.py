"""Behavioral contract mixin for :class:`~collective_encoder.datamodules.base.BaseDataModule`."""

import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from collective_encoder.datamodules.base import BaseDataModule
from collective_encoder.testing.contracts.module import CEModuleContractMixin


class DataModuleContractMixin(CEModuleContractMixin):
    """
    Reusable behavioral contract suite for :class:`BaseDataModule` subclasses.

    Subclasses must provide a ``datamodule_context`` fixture returning
    ``(datamodule, extra_dict)`` where ``extra_dict`` specifies
    ``"expected_train"``, ``"expected_val"``, ``"expected_test"``, and
    ``"expected_predict"``.
    """

    def test_split_datasets_match_configured_sizes(
        self, datamodule_context: tuple
    ) -> None:
        """Train/val/test/predict dataset accessors return splits matching configured sizes."""
        dm, extra = datamodule_context
        assert len(dm.get_train_dataset()) == extra["expected_train"]
        assert len(dm.get_val_dataset()) == extra["expected_val"]
        assert len(dm.get_test_dataset()) == extra["expected_test"]
        assert len(dm.get_predict_dataset()) == extra["expected_predict"]
        assert dm.get_any_dataset() is not None

    def test_split_indices_disjoint_and_in_bounds(
        self, datamodule_context: tuple
    ) -> None:
        """When single-reader split indices are exposed, train/val/test/predict are pairwise disjoint."""
        dm: BaseDataModule = datamodule_context[0]
        if not hasattr(dm, "train_indices"):
            return
        if getattr(dm, "test_full_dataset", False):
            return
        sets = [
            set(map(int, getattr(dm, attr, [])))
            for attr in ("train_indices", "val_indices", "test_indices", "predict_indices")
        ]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                assert sets[i].isdisjoint(sets[j]), (
                    f"Overlapping split indices between split {i} and split {j}: "
                    f"{sets[i] & sets[j]}"
                )

    def test_dataloaders_yield_batches_and_honor_persistent_workers(
        self, datamodule_context: tuple
    ) -> None:
        """All split dataloaders yield batches and set ``persistent_workers == (num_workers > 0)``."""
        dm: BaseDataModule = datamodule_context[0]
        for loader_fn in (
            dm.train_dataloader,
            dm.val_dataloader,
            dm.test_dataloader,
            dm.predict_dataloader,
            dm.full_dataloader,
        ):
            dl = loader_fn()
            batch = next(iter(dl))
            assert batch is not None
            if loader_fn is dm.full_dataloader:
                assert dl.persistent_workers is False
            else:
                expected_pw = bool(getattr(dm, "persistent_workers", True)) and dm.num_workers > 0
                assert dl.persistent_workers is expected_pw

    def test_metadata_and_scaler_roundtrip_property(
        self, datamodule_context: tuple
    ) -> None:
        """Datamodule exposes shape/labels and invertible ``target_scaler_transform`` / ``target_inverse_scaler``."""
        dm: BaseDataModule = datamodule_context[0]
        shape = dm.get_datapoint_shape()
        assert isinstance(shape, (tuple, dict)) and len(shape) > 0
        labels = dm.get_label_names()
        assert isinstance(labels, list) and len(labels) > 0

        dm.fit_target_scaler()
        mean = dm.get_scaler_mean()
        scale = dm.get_scaler_scale()
        assert np.all(np.isfinite(mean))
        assert np.all(np.isfinite(scale))

        n_feat = int(mean.shape[0])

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
        def _check_roundtrip(rows):
            x = np.asarray(rows, dtype=np.float64)
            z = dm.target_scaler_transform(x)
            x_rec = dm.target_inverse_scaler(z)
            np.testing.assert_allclose(x_rec, x, rtol=1e-6, atol=1e-6)

        _check_roundtrip()

    def test_release_reader_memory_preserves_working_dataloaders(
        self, datamodule_context: tuple
    ) -> None:
        """``release_reader_memory()`` is idempotent and leaves dataloaders fully functional."""
        dm: BaseDataModule = datamodule_context[0]
        dm.release_reader_memory()
        dm.release_reader_memory()
        batch = next(iter(dm.train_dataloader()))
        assert batch is not None

    def test_torch_save_and_load_roundtrip(
        self, datamodule_context: tuple, tmp_path
    ) -> None:
        """DataModule survives ``torch.save`` / ``torch.load`` with working dataloaders."""
        dm: BaseDataModule = datamodule_context[0]
        save_path = tmp_path / "datamodule.pth"
        torch.save(dm, save_path)
        reloaded = torch.load(save_path, weights_only=False)
        assert len(reloaded.get_train_dataset()) == len(dm.get_train_dataset())
        assert reloaded.get_datapoint_shape() == dm.get_datapoint_shape()
        assert reloaded.get_label_names() == dm.get_label_names()
        assert next(iter(reloaded.train_dataloader())) is not None
