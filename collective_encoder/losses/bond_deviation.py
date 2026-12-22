from typing import Any, Dict, Tuple

import torch
from ase.data import covalent_radii

from .base import CELossBase

EPSILON = 1e-7

class CELossBondDeviation(CELossBase):
    """
    Physics-informed loss to penalize non-physical bond lengths.

    Computes the Mean Squared Error between predicted bond lengths and
    the sum of the covalent radii of the bonded atoms.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary. Required keys:
        - ``atomic_numbers`` (list of int): Atomic numbers for the atoms in the structure.
        - ``bond_indices`` (list of tuple): Index pairs defining the bonds.
    kwargs : dict
        Additional keyword arguments forwarded to the parent module.
    """
    _IDENTIFIER = "CELossBondDeviation"
    _REQUIRED_ARGS = ['atomic_numbers', 'bond_indices']

    def __init__(self,
                args: Dict[str, Any] = None,
                **kwargs) -> None:
        super().__init__(args, **kwargs)

        cov_radii = [covalent_radii[el] for el in self.atomic_numbers]
        cov_radii = torch.tensor(cov_radii).float()
        cov_radii = cov_radii.unsqueeze(0)
        cd_t = cov_radii.transpose(0, 1)
        cov_mat = cov_radii.unsqueeze(0) + cd_t.unsqueeze(1)
        self.cov_mat = cov_mat.squeeze(1)

    def forward(self,
                inp: torch.Tensor,
                latent: torch.Tensor,
                output: torch.Tensor,
                labels: torch.Tensor,
                meta: Dict[str, torch.Tensor],
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute the bond deviation loss.

        Parameters
        ----------
        inp : torch.Tensor
            The input atomic coordinates, expected shape ``(batch, n_atoms * 3)``
            or ``(batch, n_atoms, 3)``.
        latent : torch.Tensor
            Latent representation (unused).
        output : torch.Tensor
            Reconstructed coordinates (unused).
        labels : torch.Tensor
            Ground truth labels (unused).
        meta : dict
            Metadata (unused).

        Returns
        -------
        tuple
            (bond_deviation_loss, empty_dict).
        """

        bonded_indices = self.bond_indices
        coordinates = output.reshape(output.shape[0], -1, 3)
        n_atoms = coordinates.shape[-2]

        if len(bonded_indices) == 0:
            return coordinates.sum() * 0.0, {}

        mask1_list = []
        mask2_list = []
        cov_list = []
        for i, j in bonded_indices:
            if i >= n_atoms or j >= n_atoms:
                self.raise_error(f"Invalid bond indices: ({i}, {j}) for {n_atoms} atoms")
            mask1_list.append(int(i))
            mask2_list.append(int(j))
            cov_list.append(float(self.cov_mat[i, j]))

        mask1 = torch.tensor(mask1_list, dtype=torch.long, device=coordinates.device)
        mask2 = torch.tensor(mask2_list, dtype=torch.long, device=coordinates.device)
        cov_distances = torch.tensor(
            cov_list, dtype=coordinates.dtype, device=coordinates.device
        ).unsqueeze(0)

        set1 = coordinates[:, mask1, :]
        set2 = coordinates[:, mask2, :]
        dist = torch.linalg.norm(set1 - set2, dim=-1)
        deviation = (dist - cov_distances) ** 2
        return deviation.mean(), {}
