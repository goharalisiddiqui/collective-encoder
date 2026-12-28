"""Unit and convergence tests for automorphism-invariant BGE reconstruction loss."""

from typing import List, Tuple

import ase
import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

from collective_encoder import TENSOR_PRECISION
from collective_encoder.datasets.utils.automorphisms import (
    build_internal_coord_permutations,
    compute_molecular_automorphisms,
)
from collective_encoder.datasets.utils.bondgraph import (
    angle_and_torsion_edges,
    assemble_bonds,
    bond_node_features,
    build_template_graph,
)
from collective_encoder.models.neural_nets.bge import BondGraphEncoderDecoder
from collective_encoder.models.neural_nets.modules.automorphism_aligner import (
    AutomorphismAligner,
)
from collective_encoder.models.neural_nets.modules.graph_encoder import BondGraphEncoder

pytestmark = pytest.mark.unit


# ------------------------------------------------------------------
# Synthetic 3D molecule builders
# ------------------------------------------------------------------


def _benzene_topology() -> Tuple[List[int], List[Tuple[int, int]]]:
    """Return atomic numbers and covalent bonds for C6H6 benzene (12 atoms, 12 bonds)."""
    z_nums = [6] * 6 + [1] * 6
    bonds = [(i, (i + 1) % 6) for i in range(6)] + [(i, i + 6) for i in range(6)]
    return z_nums, bonds


def _make_benzene_atoms(
    c_radii: np.ndarray,
    c_z_offsets: np.ndarray,
    h_bond_lengths: np.ndarray,
) -> ase.Atoms:
    """Build a 3D benzene ``ase.Atoms`` conformation from radial/vertical perturbations."""
    z_nums, _ = _benzene_topology()
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    pos = np.zeros((12, 3), dtype=np.float64)
    for i in range(6):
        pos[i, 0] = c_radii[i] * np.cos(angles[i])
        pos[i, 1] = c_radii[i] * np.sin(angles[i])
        pos[i, 2] = c_z_offsets[i]
        r_h = c_radii[i] + h_bond_lengths[i]
        pos[i + 6, 0] = r_h * np.cos(angles[i])
        pos[i + 6, 1] = r_h * np.sin(angles[i])
        pos[i + 6, 2] = c_z_offsets[i] * 1.2
    return ase.Atoms(numbers=z_nums, positions=pos)


def _atoms_to_bge_graph(
    atoms: ase.Atoms,
    bond_indices: List[Tuple[int, int]],
    species_id: int = 0,
) -> Tuple[Data, tuple]:
    """Convert an ``ase.Atoms`` structure to a PyG bond graph with topology labels."""
    assembled = assemble_bonds(atoms, bond_indices)
    x = bond_node_features(atoms, assembled, dtype=TENSOR_PRECISION)
    edge_index, edge_attr, _, angle_atoms, torsion_atoms = angle_and_torsion_edges(
        atoms, assembled, dtype=TENSOR_PRECISION
    )

    bonds_arr = torch.tensor([b[2] for b in assembled], dtype=TENSOR_PRECISION)
    ea_np = edge_attr.detach().cpu().numpy()
    angle_mask = ea_np[:, 0] == 1.0
    torsion_mask = ea_np[:, 1] == 1.0
    angles_arr = torch.tensor(ea_np[angle_mask, 2], dtype=TENSOR_PRECISION)
    cos_t = torch.tensor(ea_np[torsion_mask, 3], dtype=TENSOR_PRECISION)
    sin_t = torch.tensor(ea_np[torsion_mask, 4], dtype=TENSOR_PRECISION)

    g = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_bonds=bonds_arr,
        y_angles=angles_arr,
        y_cos_torsions=cos_t,
        y_sin_torsions=sin_t,
        species_id=torch.tensor([species_id], dtype=torch.long),
    )
    label_indices = (
        [[i, j] for (i, j, _) in assembled],
        angle_atoms,
        torsion_atoms,
    )
    return g, label_indices


def _ethanol_topology() -> Tuple[List[int], List[Tuple[int, int]]]:
    """Return atomic numbers and covalent bonds for ethanol CH3-CH2-OH."""
    # 0: C(methyl), 1: C(methylene), 2: O, 3-5: methyl H, 6-7: methylene H, 8: hydroxyl H
    z_nums = [6, 6, 8, 1, 1, 1, 1, 1, 1]
    bonds = [
        (0, 1),
        (1, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (1, 6),
        (1, 7),
        (2, 8),
    ]
    return z_nums, bonds


# ------------------------------------------------------------------
# 1. Automorphism enumeration & permutation table tests
# ------------------------------------------------------------------


def test_compute_automorphisms_benzene_asymmetric_ethanol_and_caps() -> None:
    """Verify exact automorphism counts, identity placement, ignore_terminal_h, and caps."""
    # Benzene: D6h -> 12 automorphisms
    z_benz, b_benz = _benzene_topology()
    auts, warn = compute_molecular_automorphisms(z_benz, b_benz)
    assert warn is None
    assert len(auts) == 12
    assert auts[0] == list(range(12))

    # Asymmetric substituted benzene (replace H6 with F, H7 with Cl) -> 1 automorphism
    z_asym = list(z_benz)
    z_asym[6] = 9
    z_asym[7] = 17
    auts_asym, warn_asym = compute_molecular_automorphisms(z_asym, b_benz)
    assert warn_asym is None
    assert auts_asym == [list(range(12))]

    # Ethanol: 3! * 2! = 12 full automorphisms, 1 heavy-skeleton automorphism
    z_eth, b_eth = _ethanol_topology()
    auts_eth, warn_eth = compute_molecular_automorphisms(z_eth, b_eth)
    assert warn_eth is None
    assert len(auts_eth) == 12

    auts_eth_heavy, warn_eth_h = compute_molecular_automorphisms(
        z_eth, b_eth, ignore_terminal_h=True
    )
    assert warn_eth_h is None
    assert auts_eth_heavy == [list(range(9))]

    # Cap triggers automatic heavy-skeleton fallback on ethanol
    auts_eth_fb, warn_fb = compute_molecular_automorphisms(
        z_eth, b_eth, max_automorphisms=4
    )
    assert warn_fb is not None and "heavy-skeleton" in warn_fb
    assert auts_eth_fb == [list(range(9))]

    # Cap truncates benzene heavy skeleton to max_automorphisms with identity first
    auts_benz_cap, warn_cap = compute_molecular_automorphisms(
        z_benz, b_benz, max_automorphisms=4
    )
    assert warn_cap is not None and "truncated" in warn_cap
    assert len(auts_benz_cap) == 4
    assert auts_benz_cap[0] == list(range(12))


# ------------------------------------------------------------------
# 2. Encoder invariance & zero aligned loss across all 12 D6 perms
# ------------------------------------------------------------------


def test_encoder_invariance_and_zero_aligned_loss_under_d6() -> None:
    """Permuting a 3D benzene conformation by any pi in D6 preserves encoder z and gives 0 aligned loss."""
    torch.manual_seed(0)
    z_benz, b_benz = _benzene_topology()
    atoms_base = _make_benzene_atoms(
        c_radii=np.array([1.52, 1.38, 1.39, 1.41, 1.37, 1.40]),
        c_z_offsets=np.array([0.08, -0.05, 0.03, -0.06, 0.04, -0.04]),
        h_bond_lengths=np.array([1.14, 1.07, 1.09, 1.08, 1.11, 1.06]),
    )
    g_base, lbl_idx = _atoms_to_bge_graph(atoms_base, b_benz, species_id=0)
    tmpl = build_template_graph(z_benz, b_benz, k=2, dtype=TENSOR_PRECISION)

    perms, warn = build_internal_coord_permutations(z_benz, lbl_idx)
    assert warn is None
    assert perms["bond_perm"].shape == (12, 12)
    assert perms["angle_perm"].shape == (12, 36)
    assert perms["torsion_perm"].shape == (12, 48)

    # Verify BondGraphEncoder is strictly invariant across all 12 D6 permutations
    encoder = BondGraphEncoder(
        node_feat=3,
        edge_feat=5,
        latent_dim=8,
        node_embed_dim=16,
        edge_embed_dim=16,
        hidden_dim=16,
        num_layers=2,
        heads=2,
        set2set_steps=2,
        update_edges=True,
    )
    encoder.eval()

    auts, _ = compute_molecular_automorphisms(z_benz, b_benz)
    out_labels = ["bond_dist", "angle", "dihedral_cos", "dihedral_sin"]
    aligner = AutomorphismAligner(
        template_data=tmpl,
        label_indices=lbl_idx,
        out_labels=out_labels,
    )
    elem_fns = {k: torch.nn.SmoothL1Loss(reduction="none", beta=0.05) for k in out_labels}

    base_out = {
        "bond_dist": g_base.y_bonds.view(1, -1).clone(),
        "angle": g_base.y_angles.view(1, -1).clone(),
        "dihedral_cos": g_base.y_cos_torsions.view(1, -1).clone(),
        "dihedral_sin": g_base.y_sin_torsions.view(1, -1).clone(),
    }

    with torch.no_grad():
        z_ref = encoder(g_base)

    for pi in auts:
        # Relabel atoms by pi (same 3D geometry, permuted atom indices)
        inv_pos = atoms_base.get_positions()[pi]
        atoms_pi = ase.Atoms(numbers=z_benz, positions=inv_pos)
        g_pi, _ = _atoms_to_bge_graph(atoms_pi, b_benz, species_id=0)

        with torch.no_grad():
            z_pi = encoder(g_pi)
        torch.testing.assert_close(z_pi, z_ref, rtol=1e-9, atol=1e-9)

        lbl_pi = {
            "bond_dist": g_pi.y_bonds.view(1, -1).clone(),
            "angle": g_pi.y_angles.view(1, -1).clone(),
            "dihedral_cos": g_pi.y_cos_torsions.view(1, -1).clone(),
            "dihedral_sin": g_pi.y_sin_torsions.view(1, -1).clone(),
            "species_id": g_pi.species_id.view(1, 1),
        }
        aligned, _ = aligner.align_targets(
            output=base_out,
            labels=lbl_pi,
            species_id=lbl_pi["species_id"],
            per_key_elem_loss_fns=elem_fns,
            key_weights=[1.0, 1.0, 1.0, 1.0],
        )
        for k in out_labels:
            torch.testing.assert_close(aligned[k], base_out[k], rtol=1e-9, atol=1e-9)


# ------------------------------------------------------------------
# 3. Multi-species alignment, NaN padding, gradients, and checkpoints
# ------------------------------------------------------------------


def _build_multispecies_bge(
    automorphism_loss: bool = True,
    uncertainty_weighting: bool = True,
    align_test: bool = True,
):
    """Create a 2-species (asymmetric ring sp=0, benzene sp=1) BGE model and mixed batch."""
    z_benz, b_benz = _benzene_topology()
    z_asym = list(z_benz)
    z_asym[6] = 9
    z_asym[7] = 17
    # Drop one H from species 0 so species 0 and 1 have different bond/angle/torsion counts
    z_sp0 = z_asym[:-1]
    b_sp0 = [b for b in b_benz if b[0] < 11 and b[1] < 11]

    atoms_sp1 = _make_benzene_atoms(
        c_radii=np.array([1.48, 1.39, 1.40, 1.38, 1.41, 1.39]),
        c_z_offsets=np.array([0.05, -0.03, 0.02, -0.04, 0.03, -0.03]),
        h_bond_lengths=np.array([1.12, 1.08, 1.09, 1.07, 1.10, 1.08]),
    )
    atoms_sp0 = ase.Atoms(numbers=z_sp0, positions=atoms_sp1.get_positions()[:11])

    g0, lbl0 = _atoms_to_bge_graph(atoms_sp0, b_sp0, species_id=0)
    g1, lbl1 = _atoms_to_bge_graph(atoms_sp1, b_benz, species_id=1)

    tmpl0 = build_template_graph(z_sp0, b_sp0, k=2, dtype=TENSOR_PRECISION)
    tmpl1 = build_template_graph(z_benz, b_benz, k=2, dtype=TENSOR_PRECISION)

    args = {
        "normIn": False,
        "loss_weights": [0.4, 0.4, 0.1, 0.1],
        "uncertainty_weighting": uncertainty_weighting,
        "automorphism_loss": automorphism_loss,
        "automorphism_loss_args": {
            "max_automorphisms": 64,
            "ignore_terminal_h": False,
            "align_test": align_test,
        },
        "encoder_args": {
            "node_feat": 3,
            "edge_feat": 5,
            "latent_dim": 8,
            "node_embed_dim": 16,
            "edge_embed_dim": 16,
            "hidden_dim": 16,
            "num_layers": 2,
            "heads": 2,
            "set2set_steps": 2,
            "update_edges": True,
        },
        "decoder_args": {
            "template_khop": 2,
            "template_data": tmpl0,
            "label_indices": lbl0,
            "species_templates": {0: tmpl0, 1: tmpl1},
            "species_label_indices": {0: lbl0, 1: lbl1},
            "node_embed_dim": 16,
            "edge_embed_dim": 16,
            "hidden_dim": 16,
            "num_layers": 2,
            "heads": 2,
            "final_mlp_layers": 2,
            "use_atom_id_embedding": True,
        },
    }
    model = BondGraphEncoderDecoder(args=args)
    mixed = Batch.from_data_list([g0, g1])
    return model, mixed


def test_multispecies_alignment_nan_padding_gradients_and_checkpoint(tmp_path) -> None:
    """Verify multi-species NaN preservation, gradient flow, align_test toggle, and ckpt roundtrip."""
    torch.manual_seed(42)
    model, mixed = _build_multispecies_bge(
        automorphism_loss=True, uncertainty_weighting=True, align_test=True
    )
    assert model.automorphism_aligner is not None
    assert model.automorphism_aligner.species_num_automorphisms == {0: 1, 1: 12}

    # Check non-persistent buffers are excluded from state_dict
    sd_keys = set(model.state_dict().keys())
    assert not any("_bond_perm" in k or "_angle_perm" in k or "_torsion_perm" in k for k in sd_keys)

    # Verify NaN padding on smaller species (sp=0) is preserved by _align_targets
    data, raw_labels = model._batch_split(mixed)
    output, _, meta = model(data)
    aligned = model._align_targets(output, raw_labels, meta, stage="train")
    assert torch.isnan(aligned["bond_dist"][0, -1])
    assert not torch.isnan(aligned["bond_dist"][1]).any()
    assert torch.equal(aligned["species_id"], raw_labels["species_id"])

    # Verify full gradient flow through encoder, decoder, atom_id_embed, and Kendall log_vars
    loss = model.training_step(mixed, 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.encdec_loss.log_vars.grad is not None
    assert model.decoder_net.species_atom_id_embeds["1"].weight.grad is not None
    assert any(p.grad is not None for p in model.encoder_net.parameters())

    # Verify align_test=False skips alignment during stage="test"
    model_no_test_align, _ = _build_multispecies_bge(
        automorphism_loss=True, uncertainty_weighting=False, align_test=False
    )
    out_nt, _, meta_nt = model_no_test_align(data)
    test_labels = model_no_test_align._align_targets(
        out_nt, raw_labels, meta_nt, stage="test"
    )
    for k in model_no_test_align.out_labels:
        torch.testing.assert_close(test_labels[k], raw_labels[k], equal_nan=True)

    # Checkpoint save & reload preserves automorphism_aligner and exact predictions
    ckpt_path = str(tmp_path / "bge_aut.ckpt")
    model.save_checkpoint(ckpt_path)
    reloaded = BondGraphEncoderDecoder.load_from_checkpoint(ckpt_path)
    assert reloaded.automorphism_loss is True
    assert reloaded.automorphism_aligner is not None
    assert reloaded.automorphism_aligner.species_num_automorphisms == {0: 1, 1: 12}

    model.eval()
    reloaded.eval()
    with torch.no_grad():
        out1, z1, _ = model(mixed)
        out2, z2, _ = reloaded(mixed)
    torch.testing.assert_close(z1, z2)
    for k in out1:
        torch.testing.assert_close(out1[k], out2[k], equal_nan=True)


# ------------------------------------------------------------------
# 4. Convergence breakthrough test on D6-symmetrized benzene dataset
# ------------------------------------------------------------------


def test_benzene_automorphism_loss_breaks_orbit_average_collapse() -> None:
    """automorphism_loss=True breaks D6 orbit-average collapse on asymmetric benzene frames."""
    z_benz, b_benz = _benzene_topology()
    auts, _ = compute_molecular_automorphisms(z_benz, b_benz)
    tmpl = build_template_graph(z_benz, b_benz, k=2, dtype=TENSOR_PRECISION)

    # Two distinct strongly asymmetric benzene conformations, replicated across all 12 D6 perms
    base_patterns = [
        _make_benzene_atoms(
            c_radii=np.array([1.56, 1.35, 1.38, 1.42, 1.36, 1.39]),
            c_z_offsets=np.array([0.08, -0.05, 0.02, -0.06, 0.04, -0.03]),
            h_bond_lengths=np.array([1.18, 1.04, 1.08, 1.12, 1.05, 1.09]),
        ),
        _make_benzene_atoms(
            c_radii=np.array([1.34, 1.54, 1.36, 1.50, 1.35, 1.39]),
            c_z_offsets=np.array([-0.06, 0.09, -0.04, 0.07, -0.05, -0.01]),
            h_bond_lengths=np.array([1.03, 1.17, 1.06, 1.15, 1.05, 1.08]),
        ),
    ]

    graphs = []
    lbl_idx = None
    for atoms_base in base_patterns:
        for pi in auts:
            atoms_pi = ase.Atoms(numbers=z_benz, positions=atoms_base.get_positions()[pi])
            g_pi, lbl_idx = _atoms_to_bge_graph(atoms_pi, b_benz, species_id=0)
            graphs.append(g_pi)
    batch = Batch.from_data_list(graphs)

    def _train_and_eval_bond_mae(use_automorphism: bool) -> Tuple[float, float]:
        torch.manual_seed(7)
        args = {
            "normIn": False,
            "lrate": 1e-2,
            "loss_weights": [1.0, 0.5, 0.2, 0.2],
            "automorphism_loss": use_automorphism,
            "encoder_args": {
                "node_feat": 3,
                "edge_feat": 5,
                "latent_dim": 8,
                "node_embed_dim": 16,
                "edge_embed_dim": 16,
                "hidden_dim": 24,
                "num_layers": 2,
                "heads": 2,
                "set2set_steps": 2,
            },
            "decoder_args": {
                "template_khop": 2,
                "template_data": tmpl,
                "label_indices": lbl_idx,
                "node_embed_dim": 16,
                "edge_embed_dim": 16,
                "hidden_dim": 24,
                "num_layers": 2,
                "heads": 2,
                "final_mlp_layers": 2,
                "use_atom_id_embedding": True,
            },
        }
        model = BondGraphEncoderDecoder(args=args).float()
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        batch_f32 = model._cast_floating_tensors(batch.clone(), torch.float32)
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            model.train()
            for _ in range(220):
                opt.zero_grad()
                loss = model.training_step(batch_f32, 0)
                loss.backward()
                opt.step()

            model.eval()
            aligner = AutomorphismAligner(
                template_data=tmpl,
                label_indices=lbl_idx,
                out_labels=model.out_labels,
            )
            elem_fns = {
                k: torch.nn.SmoothL1Loss(reduction="none", beta=0.05)
                for k in model.out_labels
            }
            with torch.no_grad():
                data, labels = model._batch_split(batch_f32)
                out, _, meta = model(data)
                aligned, _ = aligner.align_targets(
                    output=out,
                    labels=labels,
                    species_id=meta.get("species_id"),
                    per_key_elem_loss_fns=elem_fns,
                    key_weights=[1.0, 0.5, 0.2, 0.2],
                )
                bond_mae = (out["bond_dist"] - aligned["bond_dist"]).abs().mean().item()
                ring_cc_std = out["bond_dist"][:, :6].std(dim=1).mean().item()
        finally:
            torch.set_num_threads(prev_threads)
        return bond_mae, ring_cc_std

    baseline_mae, baseline_cc_std = _train_and_eval_bond_mae(use_automorphism=False)
    automorphism_mae, automorphism_cc_std = _train_and_eval_bond_mae(
        use_automorphism=True
    )

    # Baseline collapses to the orbit mean across all 6 C-C bonds (std ~ 0, MAE ~ 0.04 Å);
    # automorphism_loss=True breaks symmetry and recovers per-bond asymmetry.
    assert baseline_cc_std < 0.005, (
        f"Expected baseline orbit collapse, got std={baseline_cc_std:.4f}"
    )
    assert automorphism_cc_std > 0.015 and automorphism_cc_std > 5.0 * baseline_cc_std, (
        f"Expected asymmetric C-C predictions, got aut_std={automorphism_cc_std:.4f} "
        f"vs base_std={baseline_cc_std:.4f}"
    )
    assert automorphism_mae < 0.022, (
        f"Expected low aligned bond MAE, got {automorphism_mae:.4f}"
    )
    assert automorphism_mae < baseline_mae * 0.55, (
        f"Expected ~2x+ reduction over baseline ({baseline_mae:.4f}), "
        f"got {automorphism_mae:.4f}"
    )


def test_continuous_torsion_edge_features_across_pi_branch_cut() -> None:
    """5-column edge_attr encodes torsions continuously as (cos, sin) across ±pi."""
    import MDAnalysis as mda

    from collective_encoder.datalabelers.topology import TopologyLabeler

    def _butane_chain(phi: float) -> ase.Atoms:
        pos = np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [1.5, np.cos(phi), np.sin(phi)],
            ],
            dtype=np.float64,
        )
        return ase.Atoms(numbers=[6, 6, 6, 6], positions=pos)

    bonds = [(0, 1), (1, 2), (2, 3)]
    eps = 0.01
    atoms_pos = _butane_chain(np.pi - eps)
    atoms_neg = _butane_chain(-np.pi + eps)

    _, ea_pos, _, _, _ = angle_and_torsion_edges(
        atoms_pos, assemble_bonds(atoms_pos, bonds), dtype=TENSOR_PRECISION
    )
    _, ea_neg, _, _, _ = angle_and_torsion_edges(
        atoms_neg, assemble_bonds(atoms_neg, bonds), dtype=TENSOR_PRECISION
    )

    assert ea_pos.shape[1] == 5
    ang_mask = ea_pos[:, 0] == 1.0
    tor_mask = ea_pos[:, 1] == 1.0
    assert ang_mask.any() and tor_mask.any()

    # Orthogonal layout checks
    assert torch.all(ea_pos[ang_mask, 3:] == 0.0)
    assert torch.all(ea_pos[tor_mask, 2] == 0.0)
    unit_norm = ea_pos[tor_mask, 3].pow(2) + ea_pos[tor_mask, 4].pow(2)
    torch.testing.assert_close(unit_norm, torch.ones_like(unit_norm))

    # Continuity across ±pi: distance must be O(2 * eps), NOT ~2*pi
    max_diff = (ea_pos[tor_mask] - ea_neg[tor_mask]).abs().max().item()
    assert max_diff < 0.03, f"Expected continuous torsion edge_attr across ±pi, got {max_diff}"

    # Verify TopologyLabeler matches the 5-column edge_attr directly
    u = mda.Universe.empty(4, n_residues=1, atom_resindex=[0, 0, 0, 0], trajectory=True)
    u.add_TopologyAttr("bonds", bonds)
    u.atoms.positions = atoms_pos.get_positions()
    labeler = TopologyLabeler(u, args={})
    lbl = labeler.compute()
    assert np.allclose(lbl["cos_torsions"], np.cos(np.pi - eps), atol=1e-6)
    assert np.allclose(np.abs(lbl["sin_torsions"]), np.sin(eps), atol=1e-6)
