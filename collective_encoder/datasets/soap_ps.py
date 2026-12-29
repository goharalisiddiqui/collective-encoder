import warnings
from typing import Dict, List, Optional, Tuple, Union

import ase
import torch
from torch.utils.data import DataLoader, Dataset

from collective_encoder.datareaders.base import BaseDataReader

from .base import BaseDataset
from .utils.soap import soap_modifications


class SoapPowerSpectrumDataset(Dataset, BaseDataset):
    """
    Dataset for computing SOAP Power Spectrum descriptors.

    Uses `featomic` to compute rotationally invariant SOAP power spectrum
    features for the specified atomic centers.

    Parameters
    ----------
    structures : list of ase.Atoms
        List of molecular structures.
    labels : list of float
        Target labels for each structure.
    dataset_args : dict, optional
        Configuration dictionary with required and optional keys:
        - ``selected_atoms`` (required): List of atom indices to center descriptors on.
        - ``cutoff`` (required): SOAP cutoff radius in Å.
        - ``max_angular`` (int, default 6): Maximum spherical harmonics degree.
        - ``smoothing_width`` (float, default 1.5): Smoothing width for cutoff.
        - ``gaussian_width`` (float, default 1.0): Gaussian width for density.
        - ``n_radial`` (int, default 4): Number of radial basis functions.
        - ``excluded_types`` (list of int, default [1]): Atomic numbers to exclude (e.g. H=1).
    kwargs : dict
        Additional keyword arguments.
    """

    _IDENTIFIER = "SOAP_POWER_SPECTRUM"
    _REQUIRED_ARGS = ['selected_atoms', 'cutoff']
    _OPTIONAL_ARGS = {
        'max_angular': 6,
        'smoothing_width': 1.5,
        'gaussian_width': 1.0,
        'n_radial': 4,
        'excluded_types': [1],  # Exclude hydrogen by default
    }

    @classmethod
    def _prepare_dataset(cls,
                         dataset_args: Dict[str, Union[float, int, str]],
                         datareader: BaseDataReader) \
        -> Tuple[type, Dict[str, Union[float, int, str]], type]:
        """
        Prepare the dataset. This method is a placeholder for any preprocessing steps.

        Parameters
        ----------
        dataset_args : dict
            Configuration dictionary (not used in this dataset).
        datareader : BaseDataReader
            Data reader instance (to inject information into dataset args).
        """
        return cls, soap_modifications({**dataset_args}, datareader), DataLoader

    def __init__(
        self,
        structures: List[ase.Atoms],
        labels: List[float],
        args: Dict[str, Union[float, int, str]] = None,
        dataset_args: Dict[str, Union[float, int, str]] = None,
        **kwargs,
    ):
        Dataset.__init__(self)
        resolved_args = args if args is not None else dataset_args
        BaseDataset.__init__(self, args=resolved_args, **kwargs)
        if not _FEATOMIC_AVAILABLE:
            raise ImportError(
                "SoapPowerSpectrumDataset requires 'featomic-torch' and 'metatensor-torch'. "
                "Install the optional metatomic extras with `pip install collective-encoder[metatomic]`."
            )
        if any([atom >= len(structures[0]) for atom in self.selected_atoms]):
            raise ValueError(f"Selected atom indices {self.selected_atoms} "
                             f"are out of bounds for structure with "
                             f"{len(structures[0])} atoms.")

        # initialize and store the featomic calculator inside the class
        self.spex = featomic.torch.SoapPowerSpectrum(
            **{
                "cutoff": {
                    "radius": self.cutoff,
                    "smoothing": {"type": "ShiftedCosine", "width": self.smoothing_width},
                },
                "density": {"type": "Gaussian", "width": self.gaussian_width},
                "basis": {
                    "type": "TensorProduct",
                    "max_angular": self.max_angular,
                    "radial": {"type": "Gto", "max_radial": self.n_radial},
                },
            }
        )
        self.at_types = structures[0].get_atomic_numbers()
        self.included_types = sorted(set(int(t) for t in self.at_types) - set(self.excluded_types))
        pair_types = [
            [z1, z2]
            for i, z1 in enumerate(self.included_types)
            for z2 in self.included_types[i:]
        ]
        pair_types_tensor = torch.tensor(pair_types, dtype=torch.long).reshape(-1, 2)


        # Precompute all the systems
        systems = featomic.torch.systems_to_torch(structures)
        selected_atoms_label = mts.Labels(
            "atom", torch.tensor(self.selected_atoms, dtype=torch.long).reshape(-1, 1)
        )
        descriptors = self.spex(
            systems, selected_samples=selected_atoms_label
        )

        descriptors = descriptors.keys_to_properties("neighbor_1_type")
        descriptors = descriptors.keys_to_properties("neighbor_2_type")
        descriptors = descriptors.keys_to_samples("center_type")

        # We want to return a tensor of shape (n_structures, n_selected_atoms, *descriptor_dimensions)

        atom_desc = []
        for atom in self.selected_atoms:
            desc_block = []
            sel_map = mts.slice(
                            descriptors,
                            axis="samples",
                            selection=mts.Labels(
                                "atom", torch.tensor([atom], dtype=torch.long).reshape(-1, 1)
                            ),
                        )
            sel_map = mts.slice(
                            sel_map,
                            axis="properties",
                            selection=mts.Labels(
                                ["neighbor_1_type", "neighbor_2_type"],
                                pair_types_tensor,
                            ),
                        )
            for block in sel_map.blocks():
                desc = block.values
                desc_block.append(desc)
            atom_desc.append(torch.concatenate(desc_block, dim=-2))
        descriptors = torch.concatenate([d.unsqueeze(1) for d in atom_desc], dim=1)

        # descriptors shape: (n_structures, n_selected_atoms, sum of (2l+1) over l in angular_list), radial components * no of species
        self.descriptors = descriptors
        self.labels = self._normalize_labels_to_list(labels, len(structures))
        self.log_info(f"Loaded {self.descriptors.shape[0]} data points with {self.descriptors.shape[1]} selected atoms.")

        # flatten the last two dimensions
        # self.descriptors = self.descriptors.reshape(self.descriptors.shape[0], -1)

        # sum the atoms dimension
        self.descriptors = self.descriptors.sum(dim=1)
        self.descriptors = self.descriptors.to(dtype=self.dtype)

        self.num_inputs = self.descriptors.shape[-1]
        self.log_info(f"Each data point has input dimension {self.num_inputs}.")

    def __len__(self):
        """
        Return the number of samples in the dataset.

        Returns
        -------
        int
            Total number of samples.
        """
        return self.descriptors.shape[0]

    def __getitem__(self, index):
        """
        Get the sample at the specified index.

        Parameters
        ----------
        index : int
            Index of the sample to retrieve.

        Returns
        -------
        tuple
            Tuple of `(descriptors, labels)` as PyTorch tensors.
        """
        return self.descriptors[index], self.labels[index]

    def get_data(self):
        """
        Get all descriptors and labels.

        Returns
        -------
        tuple
            Tuple of (descriptors, labels).
        """
        return self.descriptors, self.labels

    def get_norm_data(self):
        """
        Return array of data used to fit normalizers (scalers).

        Returns
        -------
        torch.Tensor
            Data to be normalized.
        """
        return self.descriptors

    def get_datapoint_shape(self):
        """
        Return the shape of a single data point's features.

        Returns
        -------
        tuple
            The shape of the extracted features.
        """
        return self.descriptors.shape[1:]

    def get_metatomic_dataprocessor(self):
        """
        Get the Metatomic data processor for SOAP power spectrum datasets.

        Returns
        -------
        MetatomicSoapPowerSpectrumDataset
            A dataset wrapper compatible with Metatomic pipelines.
        """
        if not _FEATOMIC_AVAILABLE:
            raise ImportError(
                "SoapPowerSpectrumDataset.get_metatomic_dataprocessor() requires 'featomic-torch', "
                "'metatensor-torch', and 'metatomic'."
            )
        return MetatomicSoapPowerSpectrumDataset(self.spex,
                                                 self.selected_atoms,
                                                 included_types=self.included_types)

# ------------------------------------------------------------------
# Matatomic interface
# ------------------------------------------------------------------

_FEATOMIC_AVAILABLE = False
featomic = None
mts = None

try:
    import featomic.torch
    import metatensor.torch as mts
    from metatensor.torch import Labels
    from metatomic.torch import ModelOutput, System

    _FEATOMIC_AVAILABLE = True

    class MetatomicSoapPowerSpectrumDataset(torch.nn.Module):
        def __init__(self, spex,
                    selected_atoms: List[int],
                    included_types: List[int]
                    ):
            super().__init__()

            self.spex = spex
            self.selected_atoms = selected_atoms
            # self.selected_atoms = self.register_buffer(
            #     "selected_atoms",
            #     torch.tensor(selected_atoms, dtype=torch.int32) if selected_atoms is not None else None
            # )
            self.register_buffer(
                "included_types",
                torch.tensor(included_types, dtype=torch.int32)
            )

        def get_atomic_types(self):
            return [a for a in range(0, 119)]  # all elements

        def get_interaction_range(self):
            return torch.inf

        def get_length_unit(self):
            return "angstrom"

        def forward(
            self,
            systems: List[System],
            outputs: Dict[str, ModelOutput],
            selected_atoms: Optional[Labels],
        ) -> torch.Tensor:

            # FIXME: Cannot compile this as TorchScript
            # if selected_atoms is not None:
            #     # Check consistency
            #     for label in selected_atoms:
            #         if int(label["atom"]) not in self.selected_atoms:
            #             raise ValueError(
            #                 f"selected_atoms contains atom index {label['atom'].item()}, "
            #                 f"which is not in the predefined selected_atoms {self.selected_atoms}"
            #             )

            device = systems[0].positions.device
            if selected_atoms is None:
                warnings.warn(
                    "No selected_atoms provided to MetatomicSoapPowerSpectrumDataset, "
                    "using predefined selected_atoms which can be incorrect."
                )
                selected_cores: mts.Labels = mts.Labels(
                    "atom",
                    torch.tensor(
                        self.selected_atoms, dtype=torch.int32, device=device
                    ).reshape(-1, 1),
                )
            else:
                selected_cores: mts.Labels = selected_atoms

            # computes the spherical expansion
            spex = self.spex(
                systems, selected_samples=selected_cores
            )

            # then manipulate the tensormap to remove some of the sparsity
            spex = spex.keys_to_properties("neighbor_1_type")
            spex = spex.keys_to_properties("neighbor_2_type")
            spex = spex.keys_to_samples("center_type")

            atom_desc = []
            selected_atom_indices: torch.Tensor = selected_cores.values
            if selected_atom_indices.shape[1] > 1:
                selected_atom_indices = selected_atom_indices[:, 1]
            selected_atom_indices = selected_atom_indices.flatten()
            selected_atom_indices_list: List[int] = selected_atom_indices.to(torch.int64).tolist()
            included_types = self.included_types.to(device=device, dtype=torch.int32)
            for atom in selected_atom_indices_list:
                desc_block = []
                sel_map = mts.slice(
                                spex,
                                axis="samples",
                                selection=mts.Labels(
                                    "atom",
                                    torch.tensor(
                                        [atom], dtype=torch.int32, device=device
                                    ).reshape(-1, 1),
                                ),
                            )
                n_types = included_types.shape[0]
                pair_rows: List[torch.Tensor] = []
                for i in range(n_types):
                    for j in range(i, n_types):
                        pair_rows.append(
                            torch.stack([included_types[i], included_types[j]])
                        )
                pair_tensor = (
                    torch.stack(pair_rows, dim=0)
                    if len(pair_rows) > 0
                    else torch.empty((0, 2), dtype=torch.int32, device=device)
                )
                sel_map = mts.slice(
                                sel_map,
                                axis="properties",
                                selection=mts.Labels(
                                    ["neighbor_1_type", "neighbor_2_type"],
                                    pair_tensor,
                                ),
                            )
                for block in sel_map.blocks():
                    desc = block.values
                    desc_block.append(desc)
                atom_desc.append(torch.concatenate(desc_block, dim=-2))
            descriptors = torch.concatenate([d.unsqueeze(1) for d in atom_desc], dim=1)

            # flatten the descriptor dimensions
            # descriptors = descriptors.reshape(descriptors.shape[0], -1) #FIXME: flatten for now

            # sum the atoms dimension
            descriptors = descriptors.sum(dim=1)


            return descriptors

except ImportError:
    pass
