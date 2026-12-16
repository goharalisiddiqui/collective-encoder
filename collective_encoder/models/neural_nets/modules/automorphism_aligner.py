"""GPU-vectorized automorphism alignment module for bond-graph reconstruction targets."""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from collective_encoder.datasets.utils.automorphisms import (
    build_internal_coord_permutations,
)


class AutomorphismAligner(nn.Module):
    """Align internal-coordinate reconstruction targets over molecular automorphisms.

    Precomputes permutation gather tables from template graphs and internal-coordinate
    index lists, registering them as non-persistent PyTorch buffers so they move
    automatically with ``.to(device)`` without inflating checkpoints.

    During forward evaluation, :meth:`align_targets` evaluates every automorphism
    :math:`\\pi \\in \\mathrm{Aut}(G)` jointly across all four internal-coordinate
    components (bond distances, angles, torsion cosines, and torsion sines) under
    ``torch.no_grad()`` and selects the single winning permutation :math:`\\pi^*`
    minimizing the weighted reconstruction loss for each sample.

    Parameters
    ----------
    template_data : torch_geometric.data.Data
        Default molecular template graph whose ``x[:, 0]`` holds atomic numbers.
    label_indices : tuple of (bond_index, angle_index, torsion_index)
        Default internal-coordinate atom-index tuples.
    out_labels : sequence of str
        Ordered four-element list of output dictionary keys corresponding to
        ``[bond_dist, angle, dihedral_cos, dihedral_sin]``.
    species_templates : dict of int to torch_geometric.data.Data, optional
        Per-species template graphs for multi-species models.
    species_label_indices : dict of int to tuple, optional
        Per-species ``(bond_index, angle_index, torsion_index)`` mappings.
    max_automorphisms : int, default=64
        Maximum number of automorphisms retained per species before falling back
        to heavy-skeleton automorphisms or truncating.
    ignore_terminal_h : bool, default=False
        If ``True``, enumerate only heavy-atom skeleton automorphisms.
    """

    def __init__(
        self,
        template_data: Any,
        label_indices: tuple,
        out_labels: Sequence[str],
        species_templates: Optional[Dict[int, Any]] = None,
        species_label_indices: Optional[Dict[int, tuple]] = None,
        max_automorphisms: int = 64,
        ignore_terminal_h: bool = False,
    ) -> None:
        super().__init__()
        if len(out_labels) != 4:
            raise ValueError(
                f"out_labels must contain exactly 4 keys, got {len(out_labels)}"
            )
        self.out_labels: List[str] = list(out_labels)
        self.max_automorphisms = int(max_automorphisms)
        self.ignore_terminal_h = bool(ignore_terminal_h)
        self.warnings: List[str] = []

        # Default template permutation buffers
        default_z = self._extract_atomic_numbers(template_data)
        default_perms, warn_msg = build_internal_coord_permutations(
            atomic_numbers=default_z,
            label_indices=label_indices,
            max_automorphisms=self.max_automorphisms,
            ignore_terminal_h=self.ignore_terminal_h,
        )
        if warn_msg is not None:
            self.warnings.append(f"default template: {warn_msg}")

        self.register_buffer(
            "_default_bond_perm", default_perms["bond_perm"], persistent=False
        )
        self.register_buffer(
            "_default_angle_perm", default_perms["angle_perm"], persistent=False
        )
        self.register_buffer(
            "_default_torsion_perm", default_perms["torsion_perm"], persistent=False
        )
        self.default_num_automorphisms: int = int(default_perms["bond_perm"].size(0))

        # Per-species permutation buffers for multi-species mode
        self.species_num_automorphisms: Dict[int, int] = {}
        self.is_multispecies: bool = bool(
            species_templates is not None
            and species_label_indices is not None
            and len(species_templates) > 1
        )
        if species_templates and species_label_indices:
            for sid, s_tmpl in species_templates.items():
                sid_int = int(sid)
                s_z = self._extract_atomic_numbers(s_tmpl)
                s_perms, s_warn = build_internal_coord_permutations(
                    atomic_numbers=s_z,
                    label_indices=species_label_indices[sid],
                    max_automorphisms=self.max_automorphisms,
                    ignore_terminal_h=self.ignore_terminal_h,
                )
                if s_warn is not None:
                    self.warnings.append(f"species {sid_int}: {s_warn}")
                self.register_buffer(
                    f"_sp_{sid_int}_bond_perm", s_perms["bond_perm"], persistent=False
                )
                self.register_buffer(
                    f"_sp_{sid_int}_angle_perm", s_perms["angle_perm"], persistent=False
                )
                self.register_buffer(
                    f"_sp_{sid_int}_torsion_perm",
                    s_perms["torsion_perm"],
                    persistent=False,
                )
                self.species_num_automorphisms[sid_int] = int(
                    s_perms["bond_perm"].size(0)
                )

    @staticmethod
    def _extract_atomic_numbers(template_data: Any) -> List[int]:
        """Extract integer atomic numbers from column 0 of ``template_data.x``.

        Parameters
        ----------
        template_data : torch_geometric.data.Data
            Molecular template graph.

        Returns
        -------
        list of int
            Atomic numbers for each atom in ``template_data``.
        """
        return template_data.x[:, 0].detach().cpu().round().long().tolist()

    def _get_perm_tensors(
        self,
        species_id: Optional[int],
        device: torch.device,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Retrieve ``(bond_perm, angle_perm, torsion_perm)`` buffers on ``device``.

        Parameters
        ----------
        species_id : int, optional
            Species identifier; falls back to default template buffers if
            ``None`` or unregistered.
        device : torch.device
            Target device for the returned tensors.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor, torch.Tensor)
            Permutation gather tensors for bonds, angles, and torsions.
        """
        if species_id is not None:
            sid_int = int(species_id)
            b_attr = f"_sp_{sid_int}_bond_perm"
            if hasattr(self, b_attr):
                return (
                    getattr(self, b_attr).to(device),
                    getattr(self, f"_sp_{sid_int}_angle_perm").to(device),
                    getattr(self, f"_sp_{sid_int}_torsion_perm").to(device),
                )
        return (
            self._default_bond_perm.to(device),
            self._default_angle_perm.to(device),
            self._default_torsion_perm.to(device),
        )

    @staticmethod
    def _mean_elem_loss_over_coords(
        elem_loss_fn: Callable[[Tensor, Tensor], Tensor],
        out_exp: Tensor,
        y_perm: Tensor,
    ) -> Tensor:
        """Compute NaN-safe per-sample, per-automorphism mean loss over coordinates.

        Parameters
        ----------
        elem_loss_fn : callable
            Element-wise loss callable with ``reduction='none'``.
        out_exp : torch.Tensor
            Predicted tensor expanded to ``(B_s, K, N_k)``.
        y_perm : torch.Tensor
            Permuted ground-truth tensor of shape ``(B_s, K, N_k)``.

        Returns
        -------
        torch.Tensor
            Mean coordinate loss of shape ``(B_s, K)``.
        """
        if torch.isnan(y_perm).any() or torch.isnan(out_exp).any():
            valid = ~torch.isnan(y_perm) & ~torch.isnan(out_exp)
            safe_out = torch.where(valid, out_exp, torch.zeros_like(out_exp))
            safe_y = torch.where(valid, y_perm, torch.zeros_like(y_perm))
            elem = elem_loss_fn(safe_out, safe_y) * valid.to(out_exp.dtype)
            denom = valid.sum(dim=-1).clamp(min=1).to(out_exp.dtype)
            return elem.sum(dim=-1) / denom
        return elem_loss_fn(out_exp, y_perm).mean(dim=-1)

    def _align_subset(
        self,
        output: Dict[str, Tensor],
        aligned_labels: Dict[str, Tensor],
        mask: Tensor,
        perms: Tuple[Tensor, Tensor, Tensor],
        per_key_elem_loss_fns: Dict[str, Callable[[Tensor, Tensor], Tensor]],
        key_weights: Sequence[float],
    ) -> Tensor:
        """Align all four internal-coordinate targets in place for a homogeneous species mask.

        Parameters
        ----------
        output : dict of str to torch.Tensor
            Predicted internal-coordinate tensors.
        aligned_labels : dict of str to torch.Tensor
            Cloned target dictionary updated in place at ``mask``.
        mask : torch.Tensor
            Boolean sample mask of shape ``(B,)``.
        perms : tuple of (torch.Tensor, torch.Tensor, torch.Tensor)
            ``(bond_perm, angle_perm, torsion_perm)`` gather tables for this species.
        per_key_elem_loss_fns : dict of str to callable
            Mapping from output key to element-wise (``reduction='none'``) loss function.
        key_weights : sequence of float
            Effective scalar weight per key in ``self.out_labels``.

        Returns
        -------
        torch.Tensor
            Winning automorphism index ``best_m`` of shape ``(B_s,)``.
        """
        bond_perm, angle_perm, torsion_perm = perms
        n_aut = int(bond_perm.size(0))
        b_s = int(mask.sum().item())
        device = mask.device

        if n_aut <= 1 or b_s == 0:
            return torch.zeros(b_s, dtype=torch.long, device=device)

        ref_t = next(output[k] for k in self.out_labels if k in output)
        dtype = ref_t.dtype
        total_cost = torch.zeros((b_s, n_aut), dtype=dtype, device=device)
        permuted_targets: Dict[str, Tuple[int, Tensor]] = {}

        key_perms = (
            (self.out_labels[0], bond_perm),
            (self.out_labels[1], angle_perm),
            (self.out_labels[2], torsion_perm),
            (self.out_labels[3], torsion_perm),
        )

        for (key, perm), weight in zip(key_perms, key_weights):
            n_k = int(perm.size(1))
            if n_k == 0 or key not in output or key not in aligned_labels:
                continue
            out_sub = output[key][mask, :n_k]
            lbl_sub = aligned_labels[key][mask, :n_k]
            if out_sub.size(1) != n_k or lbl_sub.size(1) != n_k:
                continue
            y_perm = lbl_sub[:, perm]  # (B_s, K, n_k)
            permuted_targets[key] = (n_k, y_perm)
            out_exp = out_sub.unsqueeze(1).expand(-1, n_aut, -1)
            cost_k = self._mean_elem_loss_over_coords(
                per_key_elem_loss_fns[key], out_exp, y_perm
            )
            total_cost = total_cost + float(weight) * cost_k

        best_m = total_cost.argmin(dim=1)
        row_idx = torch.arange(b_s, device=device)
        for key, (n_k, y_perm) in permuted_targets.items():
            aligned_labels[key][mask, :n_k] = y_perm[row_idx, best_m]

        return best_m

    @torch.no_grad()
    def align_targets(
        self,
        output: Dict[str, Tensor],
        labels: Dict[str, Tensor],
        species_id: Optional[Tensor],
        per_key_elem_loss_fns: Dict[str, Callable[[Tensor, Tensor], Tensor]],
        key_weights: Sequence[float],
    ) -> Tuple[Dict[str, Tensor], Tensor]:
        """Select the best-matching automorphism per sample and return aligned targets.

        Runs strictly under ``torch.no_grad()`` so the discrete ``argmin`` does
        not interfere with autograd on ``output``. Auxiliary keys in ``labels``
        (such as ``species_id``) and ``NaN`` padding columns are preserved
        unchanged.

        Parameters
        ----------
        output : dict of str to torch.Tensor
            Predicted internal-coordinate dictionary from the decoder.
        labels : dict of str to torch.Tensor
            Ground-truth label dictionary for the batch.
        species_id : torch.Tensor, optional
            Per-sample species identifiers of shape ``(B,)`` or ``(B, 1)``.
        per_key_elem_loss_fns : dict of str to callable
            Mapping from key in ``self.out_labels`` to an element-wise
            (``reduction='none'``) PyTorch loss module.
        key_weights : sequence of float
            Effective scalar weighting factor per key in ``self.out_labels``.

        Returns
        -------
        tuple of (dict, torch.Tensor)
            ``(aligned_labels, best_perm_indices)`` where ``aligned_labels`` has
            identical keys and shapes to ``labels``, and ``best_perm_indices``
            has shape ``(B,)`` with the chosen automorphism index per sample.
        """
        ref_t = next(
            (output[k] for k in self.out_labels if k in output and output[k] is not None),
            None,
        )
        if ref_t is None or not isinstance(labels, dict):
            empty = torch.empty(0, dtype=torch.long)
            return labels, empty

        batch_size = int(ref_t.size(0))
        device = ref_t.device
        aligned: Dict[str, Tensor] = dict(labels)
        for key in self.out_labels:
            if key in labels and torch.is_tensor(labels[key]):
                aligned[key] = labels[key].clone()

        best_perms = torch.zeros(batch_size, dtype=torch.long, device=device)

        if self.is_multispecies and species_id is not None:
            sids = species_id.view(-1).to(dtype=torch.long, device=device)
            if sids.numel() == 1 and batch_size > 1:
                sids = sids.expand(batch_size)
            for uniq_sid in torch.unique(sids):
                sid_int = int(uniq_sid.item())
                mask = sids == uniq_sid
                perms = self._get_perm_tensors(sid_int, device)
                best_perms[mask] = self._align_subset(
                    output=output,
                    aligned_labels=aligned,
                    mask=mask,
                    perms=perms,
                    per_key_elem_loss_fns=per_key_elem_loss_fns,
                    key_weights=key_weights,
                )
        else:
            mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            sid_single = None
            if species_id is not None and species_id.numel() > 0:
                sid_single = int(species_id.view(-1)[0].item())
            perms = self._get_perm_tensors(sid_single, device)
            best_perms = self._align_subset(
                output=output,
                aligned_labels=aligned,
                mask=mask,
                perms=perms,
                per_key_elem_loss_fns=per_key_elem_loss_fns,
                key_weights=key_weights,
            )

        return aligned, best_perms
