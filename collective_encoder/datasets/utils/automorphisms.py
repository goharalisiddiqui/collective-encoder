"""Molecular graph automorphism enumeration and internal-coordinate permutation tables."""

from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
from networkx.algorithms import isomorphism


def _normalize_atomic_numbers(atomic_numbers: Sequence[int]) -> List[int]:
    """Convert atomic numbers from any tensor/array/sequence into plain Python ints.

    Parameters
    ----------
    atomic_numbers : sequence of int or float
        Per-atom atomic numbers.

    Returns
    -------
    list of int
        Rounded integer atomic numbers.
    """
    if torch.is_tensor(atomic_numbers):
        return [int(round(float(z))) for z in atomic_numbers.detach().cpu().tolist()]
    if isinstance(atomic_numbers, np.ndarray):
        return [int(round(float(z))) for z in atomic_numbers.tolist()]
    return [int(round(float(z))) for z in atomic_numbers]


def _build_molecular_graph(
    atomic_numbers: List[int],
    bond_indices: Sequence[Sequence[int]],
) -> nx.Graph:
    """Construct an undirected NetworkX molecular graph labeled by atomic number.

    Parameters
    ----------
    atomic_numbers : list of int
        Atomic number for each atom ``0 .. N - 1``.
    bond_indices : sequence of sequence of int
        Pairs ``(i, j)`` of covalently bonded atom indices.

    Returns
    -------
    networkx.Graph
        Undirected graph with node attribute ``"z"`` set to each atom's atomic number.
    """
    graph = nx.Graph()
    for idx, z_val in enumerate(atomic_numbers):
        graph.add_node(idx, z=int(z_val))
    for pair in bond_indices:
        u, v = int(pair[0]), int(pair[1])
        graph.add_edge(u, v)
    return graph


def _enumerate_graph_automorphisms(
    graph: nx.Graph,
    node_order: List[int],
    max_automorphisms: int,
) -> Tuple[List[Dict[int, int]], bool]:
    """Enumerate node-labeled automorphisms up to ``max_automorphisms``.

    Parameters
    ----------
    graph : networkx.Graph
        Graph whose nodes carry an integer ``"z"`` attribute.
    node_order : list of int
        Ordered list of nodes present in ``graph``.
    max_automorphisms : int
        Maximum number of automorphisms to retain before stopping early.

    Returns
    -------
    tuple of (list of dict, bool)
        List of node mapping dicts (with the identity mapping placed first)
        and a boolean flag indicating whether enumeration hit the cap.
    """
    identity = {n: n for n in node_order}
    results: List[Dict[int, int]] = [identity]
    seen = {tuple(node_order)}
    truncated = False

    matcher = isomorphism.GraphMatcher(
        graph,
        graph,
        node_match=lambda a, b: a["z"] == b["z"],
    )
    for mapping in matcher.isomorphisms_iter():
        key = tuple(mapping[n] for n in node_order)
        if key in seen:
            continue
        if len(results) >= max_automorphisms:
            truncated = True
            break
        seen.add(key)
        results.append(dict(mapping))

    return results, truncated


def _compute_heavy_skeleton_automorphisms(
    graph: nx.Graph,
    atomic_numbers: List[int],
    max_automorphisms: int,
) -> Tuple[List[List[int]], bool]:
    """Enumerate automorphisms of the heavy-atom skeleton, keeping terminal H order fixed.

    Terminal degree-1 hydrogens attached to a heavy atom (``Z > 1``) are mapped
    deterministically in ascending index order according to their parent heavy
    atom's image under each skeleton automorphism.

    Parameters
    ----------
    graph : networkx.Graph
        Full molecular graph.
    atomic_numbers : list of int
        Per-atom atomic numbers.
    max_automorphisms : int
        Maximum number of automorphisms to retain.

    Returns
    -------
    tuple of (list of list of int, bool)
        Full atom-index permutation lists and a boolean indicating whether the
        skeleton automorphism group exceeded ``max_automorphisms``.
    """
    n_atoms = len(atomic_numbers)
    parent_terminal_hs: Dict[int, List[int]] = {}
    terminal_h_set = set()

    for node in range(n_atoms):
        if atomic_numbers[node] == 1 and graph.degree(node) == 1:
            nbr = next(iter(graph.neighbors(node)))
            if atomic_numbers[nbr] > 1:
                terminal_h_set.add(node)
                parent_terminal_hs.setdefault(nbr, []).append(node)

    for hs in parent_terminal_hs.values():
        hs.sort()

    core_nodes = [i for i in range(n_atoms) if i not in terminal_h_set]
    core_graph = graph.subgraph(core_nodes).copy()
    for node in core_nodes:
        # Include terminal-H count in the node label so parents with different
        # numbers of attached hydrogens cannot map to one another.
        core_graph.nodes[node]["h_cnt"] = len(parent_terminal_hs.get(node, ()))

    identity = {n: n for n in core_nodes}
    core_maps: List[Dict[int, int]] = [identity]
    seen = {tuple(core_nodes)}
    truncated = False

    matcher = isomorphism.GraphMatcher(
        core_graph,
        core_graph,
        node_match=lambda a, b: a["z"] == b["z"] and a["h_cnt"] == b["h_cnt"],
    )
    for mapping in matcher.isomorphisms_iter():
        key = tuple(mapping[n] for n in core_nodes)
        if key in seen:
            continue
        if len(core_maps) >= max_automorphisms:
            truncated = True
            break
        seen.add(key)
        core_maps.append(dict(mapping))

    full_perms: List[List[int]] = []
    for c_map in core_maps:
        perm = list(range(n_atoms))
        for src_node, dst_node in c_map.items():
            perm[src_node] = dst_node
        for src_parent, src_hs in parent_terminal_hs.items():
            dst_parent = c_map[src_parent]
            dst_hs = parent_terminal_hs[dst_parent]
            for h_src, h_dst in zip(src_hs, dst_hs):
                perm[h_src] = h_dst
        full_perms.append(perm)

    return full_perms, truncated


def compute_molecular_automorphisms(
    atomic_numbers: Sequence[int],
    bond_indices: Sequence[Sequence[int]],
    *,
    max_automorphisms: int = 64,
    ignore_terminal_h: bool = False,
) -> Tuple[List[List[int]], Optional[str]]:
    """Compute molecular graph automorphisms preserving atomic numbers and bonds.

    Always places the identity permutation ``[0, 1, ..., N - 1]`` at index ``0``.
    When ``ignore_terminal_h=False`` and the full automorphism group exceeds
    ``max_automorphisms`` (for example, due to many independent methyl groups),
    this function automatically falls back to heavy-skeleton automorphisms and
    returns a descriptive warning message.

    Parameters
    ----------
    atomic_numbers : sequence of int
        Atomic number for each atom in the molecule.
    bond_indices : sequence of sequence of int
        Covalent bond index pairs ``(i, j)``.
    max_automorphisms : int, default=64
        Upper bound on the number of automorphisms returned. Must be ``>= 1``.
    ignore_terminal_h : bool, default=False
        If ``True``, compute only heavy-atom skeleton automorphisms and map
        terminal degree-1 hydrogens deterministically with their parent atom.

    Returns
    -------
    tuple of (list of list of int, str or None)
        ``(automorphisms, warning_message)``, where each entry in
        ``automorphisms`` is a permutation ``pi`` of ``0 .. N - 1`` mapping
        atom ``i`` to ``pi[i]``.
    """
    if max_automorphisms < 1:
        raise ValueError(f"max_automorphisms must be >= 1, got {max_automorphisms}")

    z_list = _normalize_atomic_numbers(atomic_numbers)
    n_atoms = len(z_list)
    if n_atoms == 0:
        return [[]], None

    graph = _build_molecular_graph(z_list, bond_indices)

    if ignore_terminal_h:
        perms, truncated = _compute_heavy_skeleton_automorphisms(
            graph, z_list, max_automorphisms
        )
        warn_msg = (
            f"Heavy-skeleton automorphism count exceeded max_automorphisms="
            f"{max_automorphisms}; truncated to {len(perms)} permutations."
            if truncated
            else None
        )
        return perms, warn_msg

    node_order = list(range(n_atoms))
    raw_maps, truncated = _enumerate_graph_automorphisms(
        graph, node_order, max_automorphisms
    )
    if not truncated:
        perms = [[m[i] for i in node_order] for m in raw_maps]
        return perms, None

    # Fallback to heavy-atom skeleton automorphisms to avoid combinatorial blowup
    heavy_perms, heavy_truncated = _compute_heavy_skeleton_automorphisms(
        graph, z_list, max_automorphisms
    )
    if heavy_truncated:
        warn_msg = (
            f"Full and heavy-skeleton automorphism counts exceeded "
            f"max_automorphisms={max_automorphisms}; truncated heavy-skeleton "
            f"automorphisms to {len(heavy_perms)} permutations."
        )
    else:
        warn_msg = (
            f"Full automorphism count exceeded max_automorphisms="
            f"{max_automorphisms}; fell back to {len(heavy_perms)} "
            f"heavy-skeleton automorphisms."
        )
    return heavy_perms, warn_msg


def _build_coord_perm_tensor(
    automorphisms: List[List[int]],
    coord_indices: np.ndarray,
    canonicalize_fn,
) -> torch.Tensor:
    """Map atom automorphisms to internal-coordinate gather indices.

    Handles duplicate undirected entries (for example, paired directed angle
    and torsion edges in ``BondGraphDataset``) by matching occurrence indices
    bijectively.

    Parameters
    ----------
    automorphisms : list of list of int
        Atom permutations ``pi`` of length ``N``.
    coord_indices : numpy.ndarray
        2-D integer array of atom index tuples defining the internal
        coordinates (shape ``(M, tuple_len)``).
    canonicalize_fn : callable
        Function mapping an atom index tuple to a hashable canonical key
        invariant to tuple reversal.

    Returns
    -------
    torch.Tensor
        Integer gather tensor of shape ``(K, M)`` where entry ``[k, src]`` is
        the target index corresponding to ``pi_k(coord_indices[src])``.
    """
    n_aut = len(automorphisms)
    arr = np.asarray(coord_indices, dtype=np.int64)
    if arr.size == 0:
        return torch.empty((n_aut, 0), dtype=torch.long)

    n_coords = arr.shape[0]
    key_to_slots: Dict[Tuple[int, ...], List[int]] = {}
    src_keys: List[Tuple[int, ...]] = []
    src_occs: List[int] = []

    for idx in range(n_coords):
        key = canonicalize_fn(arr[idx])
        slots = key_to_slots.setdefault(key, [])
        src_occs.append(len(slots))
        slots.append(idx)
        src_keys.append(key)

    perm_table = np.empty((n_aut, n_coords), dtype=np.int64)
    for k_idx, pi in enumerate(automorphisms):
        for src_i in range(n_coords):
            mapped_tuple = [pi[int(a)] for a in arr[src_i]]
            dst_key = canonicalize_fn(mapped_tuple)
            dst_slots = key_to_slots.get(dst_key)
            if dst_slots is None or src_occs[src_i] >= len(dst_slots):
                raise ValueError(
                    f"Automorphism {k_idx} mapped coordinate tuple "
                    f"{arr[src_i].tolist()} to {mapped_tuple}, which has no "
                    f"matching entry in label_indices."
                )
            perm_table[k_idx, src_i] = dst_slots[src_occs[src_i]]

    return torch.from_numpy(perm_table)


def build_internal_coord_permutations(
    atomic_numbers: Sequence[int],
    label_indices: Tuple[Sequence[Sequence[int]], Sequence[Sequence[int]], Sequence[Sequence[int]]],
    *,
    max_automorphisms: int = 64,
    ignore_terminal_h: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Optional[str]]:
    """Build internal-coordinate permutation gather tensors for a molecule.

    Each atom automorphism ``pi`` induces simultaneous bijections on the
    molecule's bond distances, bond angles, and torsions (since reversing a
    dihedral tuple ``(i, j, k, l) -> (l, k, j, i)`` leaves the signed dihedral
    unchanged).

    Parameters
    ----------
    atomic_numbers : sequence of int
        Atomic number for each atom ``0 .. N - 1``.
    label_indices : tuple of (bond_index, angle_index, torsion_index)
        Atom-index tuples defining bonds ``(N_bonds, 2)``, angles
        ``(N_angles, 3)``, and torsions ``(N_torsions, 4)``.
    max_automorphisms : int, default=64
        Upper bound on the number of automorphisms enumerated.
    ignore_terminal_h : bool, default=False
        If ``True``, restrict to heavy-atom skeleton automorphisms.

    Returns
    -------
    tuple of (dict, str or None)
        Dictionary containing ``"bond_perm"`` ``(K, N_bonds)``,
        ``"angle_perm"`` ``(K, N_angles)``, ``"torsion_perm"``
        ``(K, N_torsions)`` as ``torch.long`` tensors, plus an optional warning
        message if automorphism enumeration fell back or truncated.
    """
    bond_index, angle_index, torsion_index = label_indices
    automorphisms, warn_msg = compute_molecular_automorphisms(
        atomic_numbers=atomic_numbers,
        bond_indices=bond_index,
        max_automorphisms=max_automorphisms,
        ignore_terminal_h=ignore_terminal_h,
    )

    def _canon_bond(t) -> Tuple[int, int]:
        a, b = int(t[0]), int(t[1])
        return (a, b) if a <= b else (b, a)

    def _canon_angle(t) -> Tuple[int, int, int]:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        return (a, b, c) if a <= c else (c, b, a)

    def _canon_torsion(t) -> Tuple[int, int, int, int]:
        fwd = (int(t[0]), int(t[1]), int(t[2]), int(t[3]))
        rev = (fwd[3], fwd[2], fwd[1], fwd[0])
        return fwd if fwd <= rev else rev

    perms = {
        "bond_perm": _build_coord_perm_tensor(
            automorphisms, np.asarray(bond_index), _canon_bond
        ),
        "angle_perm": _build_coord_perm_tensor(
            automorphisms, np.asarray(angle_index), _canon_angle
        ),
        "torsion_perm": _build_coord_perm_tensor(
            automorphisms, np.asarray(torsion_index), _canon_torsion
        ),
    }
    return perms, warn_msg
