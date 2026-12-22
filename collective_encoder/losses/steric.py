from typing import Any, Dict, Tuple

import torch
from ase.data import covalent_radii

from .base import CELossBase

EPSILON = 1e-7

class CELossSteric(CELossBase):
    """
    Physics-informed loss to penalize steric clashes (atoms too close).

    Computes a penalty if the distance between any two non-bonded atoms
    falls below 50% of the sum of their covalent radii.

    Parameters
    ----------
    args : dict, optional
        Configuration dictionary. Required keys:
        - ``atomic_numbers`` (list of int): Atomic numbers for the atoms.
    kwargs : dict
        Additional keyword arguments.
    """
    _IDENTIFIER = "CELossSteric"
    _REQUIRED_ARGS = ['atomic_numbers']
    _OPTIONAL_ARGS = {
        'bond_indices': None,
    }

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
        Compute the steric clash penalty.

        Parameters
        ----------
        inp : torch.Tensor
            The input atomic coordinates.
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
            (steric_loss, empty_dict).
        """
        coordinates = output.reshape(output.shape[0], -1, 3)
        n_atoms = coordinates.shape[-2]

        bonded_pairs = set()
        if getattr(self, "bond_indices", None):
            for i, j in self.bond_indices:
                bonded_pairs.add((min(int(i), int(j)), max(int(i), int(j))))

        mask1_list = []
        mask2_list = []
        cov_list = []
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                if (i, j) in bonded_pairs:
                    continue
                mask1_list.append(i)
                mask2_list.append(j)
                cov_list.append(float(self.cov_mat[i, j]))

        if not mask1_list:
            return coordinates.sum() * 0.0, {}

        mask1 = torch.tensor(mask1_list, dtype=torch.long, device=coordinates.device)
        mask2 = torch.tensor(mask2_list, dtype=torch.long, device=coordinates.device)
        cov_distances = torch.tensor(
            cov_list, dtype=coordinates.dtype, device=coordinates.device
        ).unsqueeze(0)

        set1 = coordinates[:, mask1, :]
        set2 = coordinates[:, mask2, :]
        dist = torch.linalg.norm(set1 - set2, dim=-1)
        steric_mask = (dist <= 0.5 * cov_distances).to(dtype=coordinates.dtype)
        strain = ((dist - cov_distances) ** 2) * steric_mask
        return strain.mean(), {}
