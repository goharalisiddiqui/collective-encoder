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

        cov_radii = torch.tensor(
            [covalent_radii[el] for el in self.atomic_numbers],
            dtype=torch.float64,
        )
        cov_mat = cov_radii.unsqueeze(0) + cov_radii.unsqueeze(1)
        self.cov_mat = cov_mat.float()

        n_atoms = len(self.atomic_numbers)
        tri_i, tri_j = torch.triu_indices(n_atoms, n_atoms, offset=1)

        if getattr(self, "bond_indices", None):
            bonded_mask = torch.zeros((n_atoms, n_atoms), dtype=torch.bool)
            for i, j in self.bond_indices:
                a, b = min(int(i), int(j)), max(int(i), int(j))
                if 0 <= a < n_atoms and 0 <= b < n_atoms:
                    bonded_mask[a, b] = True
            keep = ~bonded_mask[tri_i, tri_j]
            tri_i = tri_i[keep]
            tri_j = tri_j[keep]

        pair_cov = cov_mat[tri_i, tri_j]
        self.register_buffer("_pair_i", tri_i.to(dtype=torch.long), persistent=False)
        self.register_buffer("_pair_j", tri_j.to(dtype=torch.long), persistent=False)
        self.register_buffer("_pair_cov", pair_cov, persistent=False)

    def forward(self,
                inp: torch.Tensor,
                latent: torch.Tensor,
                output: torch.Tensor,
                labels: torch.Tensor,
                meta: Dict[str, torch.Tensor],
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute the smooth steric clash penalty.

        Applies a continuous quadratic hinge ``max(0, 0.5 * R_cov - d)^2`` over
        all non-bonded atom pairs so both the loss value and its gradient
        vanish smoothly at the ``0.5 * R_cov`` cutoff.

        Parameters
        ----------
        inp : torch.Tensor
            The input atomic coordinates (unused).
        latent : torch.Tensor
            Latent representation (unused).
        output : torch.Tensor
            Reconstructed atomic coordinates.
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

        if self._pair_i.numel() == 0:
            return coordinates.sum() * 0.0, {}

        pair_i = self._pair_i.to(device=coordinates.device)
        pair_j = self._pair_j.to(device=coordinates.device)
        cov_distances = self._pair_cov.to(
            dtype=coordinates.dtype, device=coordinates.device
        ).unsqueeze(0)

        set1 = coordinates[:, pair_i, :]
        set2 = coordinates[:, pair_j, :]
        dist = torch.linalg.norm(set1 - set2, dim=-1)
        overlap = torch.clamp(0.5 * cov_distances - dist, min=0.0)
        strain = overlap ** 2
        return strain.mean(), {}
