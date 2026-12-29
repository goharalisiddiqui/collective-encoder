
import os
import shutil
from typing import Dict, List, Optional, Tuple, Union

import ase
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch_geometric.data import Batch

from collective_encoder.common.registry import get_module
from collective_encoder.datareaders.base import BaseDataReader

from .bondgraph import BondGraphDataset


class BondGraphLatentDataset(BondGraphDataset):
    """
    BondGraphDataset variant that computes and stores latent graph embeddings.

    Loads a pre-trained encoder model, evaluates all structures to get their
    latent representations, and serves those representations directly, replacing
    the raw graph data.

    Parameters
    ----------
    structures : list of ase.Atoms
        A list of molecular structures.
    labels : list of list of float
        A list of target labels corresponding to each structure.
    dataset_args : dict, optional
        Configuration dictionary. Must include:
        - ``encoder_name`` (str): Name of the encoder model to instantiate.
        - ``encoder_ckpt`` (str): Path to the pre-trained checkpoint.
        In addition to all `BondGraphDataset` required args.
    kwargs : dict
        Additional keyword arguments (e.g. ``tag``).
    """
    _IDENTIFIER = "BONDGRAPH_LATENT"
    _REQUIRED_ARGS = BondGraphDataset._REQUIRED_ARGS + ["encoder_name", "encoder_ckpt"]

    @classmethod
    def _prepare_dataset(
        cls,
        dataset_args: Dict[str, Union[float, int, str]],
        datareader: BaseDataReader,
    ) -> Tuple[type, Dict[str, Union[float, int, str]], type]:
        return cls, {**dataset_args, "bond_indices": datareader.get_bonds()}, DataLoader

    def __init__(
        self,
        structures: List[ase.Atoms],
        labels: Optional[List[List[float]]] = None,
        args: Dict[str, Union[float, int, str]] = None,
        dataset_args: Dict[str, Union[float, int, str]] = None,
        **kwargs,
    ):
        resolved_args = dict(args if args is not None else (dataset_args or {}))
        resolved_args.setdefault("precompute_graphs", False)
        super().__init__(
            structures=structures,
            labels=labels,
            args=resolved_args,
            **kwargs,
        )

        self.encoder = get_module("models", self.encoder_name).load_from_checkpoint(
            self.encoder_ckpt,
            strict=False,
            map_location=torch.device('cpu'),
            weights_only=False,
        )
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad = False

        # Encode the graphs using batched PyG Data objects and public get_latent()
        self.log_msg("Encoding graphs with provided encoder...")
        enc_dtype = getattr(self.encoder, "dtype", None)
        encoded = []
        with torch.no_grad():
            for i in range(len(self)):
                item = self[i]
                graph = item[0] if isinstance(item, tuple) else item
                batched = Batch.from_data_list([graph])
                if isinstance(enc_dtype, torch.dtype) and enc_dtype.is_floating_point:
                    batched = batched.apply(
                        lambda t: t.to(dtype=enc_dtype)
                        if isinstance(t, torch.Tensor) and t.is_floating_point()
                        else t
                    )
                z = self.encoder.get_latent(batched)
                if isinstance(z, tuple):
                    z = z[0]
                encoded.append(z.flatten().to(dtype=self.dtype))
        self.encoded = encoded
        self.log_msg("Encoding complete.")
        self.encoder = None  # Free up memory

        # Clean up temporary precomputed graph files and excess raw structures
        precomp_dir = getattr(self, "precompute_graphs_dir", None)
        if precomp_dir and os.path.isdir(precomp_dir):
            shutil.rmtree(precomp_dir, ignore_errors=True)
            self.precompute_graphs_dir = None
        self.precompute_graphs = False
        if self.structures:
            self.structures = self.structures[:1]

    def __len__(self):
        if hasattr(self, "encoded"):
            return len(self.encoded)
        return super().__len__()

    def __getitem__(self, index: int):
        if not hasattr(self, "encoded"):
            return super().__getitem__(index)  # Return Graph while encoding
        if self.labels is None:
            return self.encoded[index], torch.zeros(1, dtype=self.encoded[index].dtype)
        if isinstance(self.labels, dict):
            lbl = torch.cat([v[index].reshape(-1) for v in self.labels.values()], dim=0)
            return self.encoded[index], lbl
        return self.encoded[index], self.labels[index]

    def get(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.__getitem__(idx)

    def get_data(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Get all encoded latent vectors and labels as NumPy arrays.

        Returns
        -------
        tuple
            Tuple of (latents_array, labels_array). ``labels_array`` is ``None``
            when no labels were provided.
        """
        latents_np = np.array([self._tensor_to_numpy(d) for d in self.encoded])
        if self.labels is None:
            return latents_np, None
        if isinstance(self.labels, dict):
            lbls = torch.cat(
                [v.reshape(len(self.encoded), -1) for v in self.labels.values()],
                dim=1,
            )
            return latents_np, self._tensor_to_numpy(lbls)
        return latents_np, np.array([self._tensor_to_numpy(lbl) for lbl in self.labels])

    def get_norm_data(self) -> np.ndarray:
        """
        Return array of data to be normalized.

        Returns
        -------
        numpy.ndarray
            Stacked latent vectors.
        """
        return np.vstack([self._tensor_to_numpy(d) for d in self.encoded])

    def get_datapoint_shape(self) -> tuple:
        """
        Return the shape of a single data point's features.

        Returns
        -------
        tuple
            The shape of the extracted latent features.
        """
        return tuple(self.encoded[0].shape)
