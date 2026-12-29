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

        cov_radii = torch.tensor(
            [covalent_radii[el] for el in self.atomic_numbers],
            dtype=torch.float64,
        )
        cov_mat = cov_radii.unsqueeze(0) + cov_radii.unsqueeze(1)
        self.cov_mat = cov_mat.float()

        n_atoms = len(self.atomic_numbers)
        if len(self.bond_indices) > 0:
            pairs = torch.tensor(
                [[int(i), int(j)] for i, j in self.bond_indices],
                dtype=torch.long,
            )
            if int(pairs.max().item()) >= n_atoms or int(pairs.min().item()) < 0:
                self.raise_error(
                    f"Invalid bond indices for {n_atoms} atoms: {self.bond_indices}"
                )
            pair_i = pairs[:, 0]
            pair_j = pairs[:, 1]
            pair_cov = cov_mat[pair_i, pair_j]
        else:
            pair_i = torch.empty(0, dtype=torch.long)
            pair_j = torch.empty(0, dtype=torch.long)
            pair_cov = torch.empty(0, dtype=torch.float64)

        self.register_buffer("_pair_i", pair_i, persistent=False)
        self.register_buffer("_pair_j", pair_j, persistent=False)
        self.register_buffer("_pair_cov", pair_cov, persistent=False)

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
            The input atomic coordinates (unused).
        latent : torch.Tensor
            Latent representation (unused).
        output : torch.Tensor
            Reconstructed atomic coordinates, expected shape ``(batch, n_atoms * 3)``
            or ``(batch, n_atoms, 3)``.
        labels : torch.Tensor
            Ground truth labels (unused).
        meta : dict
            Metadata (unused).

        Returns
        -------
        tuple
            (bond_deviation_loss, empty_dict).
        """
        coordinates = output.reshape(output.shape[0], -1, 3)
        n_atoms = coordinates.shape[-2]

        if self._pair_i.numel() == 0:
            return coordinates.sum() * 0.0, {}

        if int(max(self._pair_i.max().item(), self._pair_j.max().item())) >= n_atoms:
            self.raise_error(
                f"Bond indices exceed coordinate atom count ({n_atoms})."
            )

        pair_i = self._pair_i.to(device=coordinates.device)
        pair_j = self._pair_j.to(device=coordinates.device)
        cov_distances = self._pair_cov.to(
            dtype=coordinates.dtype, device=coordinates.device
        ).unsqueeze(0)

        set1 = coordinates[:, pair_i, :]
        set2 = coordinates[:, pair_j, :]
        dist = torch.linalg.norm(set1 - set2, dim=-1)
        deviation = (dist - cov_distances) ** 2
        return deviation.mean(), {}
