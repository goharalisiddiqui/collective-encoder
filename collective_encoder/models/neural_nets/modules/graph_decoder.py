from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch import Tensor, nn

from collective_encoder import TENSOR_PRECISION

from .mp_modules import (
    AttentionMP,
    ScalarFeatureEmbedding,
    apply_norm,
    build_activation,
    build_norm_layer,
)


class BondGraphDecoder(nn.Module):
    """Bond-based message passing GNN decoder with multi-head attention.

    Steps:
      1. During initialization, a molecular template graph (or per-species
         templates) is stored as device-portable buffers.
      2. The distance feature of the edge attributes is embedded using radial
         basis functions.
      3. All node and edge features are embedded using individual MLPs, and
         node embeddings are linearly projected to ``hidden_dim`` (optionally
         augmented with learnable per-atom ID embeddings to break 1-WL
         symmetry).
      4. L Pre-Norm residual attention message passing layers are evaluated
         dynamically during ``forward`` with gradients enabled so the template
         GNN is trained end-to-end.
      5. The latent vector for the batch is concatenated with the encoded
         template node features for selected bond, angle, and dihedral tuples.
      6. Separate MLP heads map each concatenated representation to scalar
         predictions for bond distances, angles, and dihedral cosines/sines.

    Parameters
    ----------
    template_data : torch_geometric.data.Data
        Template graph (atom-level or bond-level) containing node features
        ``x``, edge indices ``edge_index``, and edge attributes ``edge_attr``.
    latent_dim : int
        Dimension of the input latent embedding.
    label_indices : tuple of array-like, optional
        Three-tuple ``(bond_index, angle_index, torsion_index)`` specifying
        node index tuples for bonds, angles, and dihedrals.
    node_embed_dim : int, default=10
        Output dimension of the node feature embedding module.
    edge_embed_dim : int, default=2
        Output dimension of the edge feature embedding module.
    hidden_dim : int, default=128
        Hidden embedding dimension for message passing and prediction heads.
    num_layers : int, default=4
        Number of attention message passing layers (L).
    heads : int, default=4
        Number of multi-head attention heads.
    dropout_mp : float, default=0.0
        Dropout rate applied to attention coefficients in message passing.
    dropout_mlp : float, default=0.0
        Dropout rate applied in the final MLP prediction heads.
    final_mlp_layers : int, default=3
        Number of hidden linear layers in each prediction head MLP.
    rbf_dim : int, default=16
        Number of radial basis functions for edge distance embedding.
    rbf_min : float, default=0.0
        Minimum center value for radial basis functions.
    rbf_max : float, default=4.0
        Maximum center value for radial basis functions.
    rbf_gamma : float, default=10.0
        Width (inverse variance) parameter for radial basis functions.
    out_labels : list of str, default=['bond_dist', 'angle', 'dihedral_cos', 'dihedral_sin']
        Output dictionary keys corresponding to bond distance, angle,
        dihedral cosine, and dihedral sine predictions.
    dtype : torch.dtype, default=TENSOR_PRECISION
        Tensor precision for model parameters and buffers.
    species_templates : dict of int to torch_geometric.data.Data, optional
        Mapping from species identifier to species-specific template graph
        for multi-species decoding.
    species_label_indices : dict of int to tuple, optional
        Mapping from species identifier to ``(bond_index, angle_index,
        torsion_index)`` tuples for multi-species decoding.
    norm_type : str, default="layer"
        Normalization type for template GNN layers (``"layer"``, ``"graph"``,
        ``"batch"``, or ``"none"``).
    activation : str, default="silu"
        Activation function name used across the template GNN and MLP heads.
    use_atom_id_embedding : bool, default=True
        Whether to add learnable per-atom ID embeddings to break 1-WL
        topological symmetry.
    """
    def __init__(
        self,
        template_data,  # PyG Data object (atom-level or bond-level template graph)
        latent_dim: int,
        label_indices: Optional[tuple],  # (bond_index, angle_index, torsion_index)
        node_embed_dim: int = 10,
        edge_embed_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 4,
        heads: int = 4,
        dropout_mp: float = 0.0,
        dropout_mlp: float = 0.0,
        final_mlp_layers: int = 3,
        rbf_dim: int = 16,
        rbf_min: float = 0.0,
        rbf_max: float = 4.0,
        rbf_gamma: float = 10.0,
        out_labels: Optional[List[str]] = None,
        dtype=TENSOR_PRECISION,
        species_templates: Optional[Dict[int, Any]] = None,
        species_label_indices: Optional[Dict[int, tuple]] = None,
        norm_type: str = "layer",
        activation: str = "silu",
        use_atom_id_embedding: bool = True,
    ):
        """Initialize the bond-graph decoder, template buffers, and MLP heads.

        Template graphs are always encoded dynamically during :meth:`forward`
        with gradients enabled using Pre-Norm residual attention layers so the
        decoder GNN is trained end-to-end.

        Parameters
        ----------
        template_data : torch_geometric.data.Data
            Template graph containing ``x``, ``edge_index``, and ``edge_attr``.
        latent_dim : int
            Dimension of the input latent embedding.
        label_indices : tuple of array-like, optional
            Three-tuple ``(bond_index, angle_index, torsion_index)`` specifying
            node index tuples for bonds, angles, and dihedrals.
        node_embed_dim : int, default=10
            Output dimension of the node feature embedding module.
        edge_embed_dim : int, default=2
            Output dimension of the edge feature embedding module.
        hidden_dim : int, default=128
            Hidden embedding dimension for message passing and prediction heads.
        num_layers : int, default=4
            Number of attention message passing layers.
        heads : int, default=4
            Number of attention heads in each message passing layer.
        dropout_mp : float, default=0.0
            Dropout probability applied to message passing attention weights.
        dropout_mlp : float, default=0.0
            Dropout probability applied within the output MLP heads.
        final_mlp_layers : int, default=3
            Number of hidden layers in each output MLP head.
        rbf_dim : int, default=16
            Number of radial basis functions used to embed edge distances.
        rbf_min : float, default=0.0
            Minimum center value for radial basis functions.
        rbf_max : float, default=4.0
            Maximum center value for radial basis functions.
        rbf_gamma : float, default=10.0
            Width parameter controlling the decay rate of the RBFs.
        out_labels : list of str, default=['bond_dist', 'angle', 'dihedral_cos', 'dihedral_sin']
            Keys used in the output dictionary for bond distance, angle,
            dihedral cosine, and dihedral sine predictions.
        dtype : torch.dtype, default=TENSOR_PRECISION
            Data type for model parameters and processed template tensors.
        species_templates : dict of int to torch_geometric.data.Data, optional
            Per-species template graphs for multi-species decoding.
        species_label_indices : dict of int to tuple, optional
            Per-species ``(bond_index, angle_index, torsion_index)`` mappings
            for multi-species decoding.
        norm_type : str, default="layer"
            Normalization type for template GNN layers (``"layer"``,
            ``"graph"``, ``"batch"``, or ``"none"``).
        activation : str, default="silu"
            Activation function name used across the template GNN and MLP
            prediction heads.
        use_atom_id_embedding : bool, default=True
            If ``True``, add learnable per-atom index embeddings (per species
            when running in multi-species mode) to break 1-WL topological
            symmetry on automorphic atoms such as aromatic rings and methyl
            hydrogens.
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.bond_index = np.array(label_indices[0])
        self.angle_index = np.array(label_indices[1])
        self.torsion_index = np.array(label_indices[2])
        self.node_embed_dim = node_embed_dim
        self.edge_embed_dim = edge_embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.heads = heads
        self.dropout_mp = dropout_mp
        self.dropout_mlp = dropout_mlp
        self.final_mlp_layers = final_mlp_layers
        self.rbf_dim = rbf_dim
        self.register_buffer(
            'rbf_centers', torch.linspace(rbf_min, rbf_max, rbf_dim, dtype=dtype)
        )
        self.rbf_gamma = rbf_gamma
        self.out_labels = (
            list(out_labels)
            if out_labels is not None
            else ['bond_dist', 'angle', 'dihedral_cos', 'dihedral_sin']
        )
        self.dtype = dtype
        self.norm_type = norm_type
        self.activation_name = activation
        self.use_atom_id_embedding = bool(use_atom_id_embedding)

        # ---------- Template graph processing ----------
        edge_features = self._extract_template_edge_features(template_data)

        # Per-feature MLP embedding for nodes and edges
        self.node_embed = ScalarFeatureEmbedding(
            in_dim=template_data.x.size(1),
            out_dim=node_embed_dim,
            activation=build_activation(activation),
            dtype=dtype,
        )
        self.edge_embed = ScalarFeatureEmbedding(
            in_dim=edge_features.size(1),
            out_dim=edge_embed_dim,
            activation=build_activation(activation),
            dtype=dtype,
        )

        self.node_dim = node_embed_dim
        self.edge_dim = edge_embed_dim

        self.input_proj = nn.Linear(self.node_dim, hidden_dim, dtype=dtype)
        self.mp_layers = nn.ModuleList([
            AttentionMP(
                node_feat_dim=hidden_dim,
                edge_feat_dim=self.edge_dim,
                hidden_dim=hidden_dim,
                heads=heads,
                dropout=dropout_mp,
                dtype=dtype,
            )
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList(
            [build_norm_layer(norm_type, hidden_dim, dtype=dtype) for _ in range(num_layers)]
        )
        self.final_norm = build_norm_layer(norm_type, hidden_dim, dtype=dtype)
        self.act = build_activation(activation)

        # Always store template graph buffers for end-to-end dynamic encoding
        self.register_buffer(
            'template_x', template_data.x.clone().detach().to(dtype)
        )
        self.register_buffer('template_edge_features', edge_features)
        self.register_buffer('template_edge_index', template_data.edge_index.clone())

        # ---------- Multi-species template setup ----------
        self.species_bond_index: Dict[int, np.ndarray] = {}
        self.species_angle_index: Dict[int, np.ndarray] = {}
        self.species_torsion_index: Dict[int, np.ndarray] = {}
        self.is_multispecies = bool(
            species_templates is not None
            and species_label_indices is not None
            and len(species_templates) > 1
        )

        # Instantiate only the active atom-ID embedding table(s) to avoid
        # unused parameters in DDP (find_unused_parameters=False).
        if self.use_atom_id_embedding and not self.is_multispecies:
            self.atom_id_embed = nn.Embedding(
                template_data.x.size(0), hidden_dim, dtype=dtype
            )
            nn.init.normal_(self.atom_id_embed.weight, mean=0.0, std=0.02)
        else:
            self.atom_id_embed = None

        if self.use_atom_id_embedding and self.is_multispecies:
            self.species_atom_id_embeds = nn.ModuleDict()
        else:
            self.species_atom_id_embeds = None

        if species_templates and species_label_indices:
            for sid, s_tmpl in species_templates.items():
                sid_int = int(sid)
                s_lbl = species_label_indices[sid]
                self.species_bond_index[sid_int] = np.array(s_lbl[0])
                self.species_angle_index[sid_int] = np.array(s_lbl[1])
                self.species_torsion_index[sid_int] = np.array(s_lbl[2])
                s_edge_feats = self._extract_template_edge_features(s_tmpl)
                self.register_buffer(
                    f"template_x_sp_{sid_int}",
                    s_tmpl.x.clone().detach().to(dtype),
                )
                self.register_buffer(
                    f"template_edge_features_sp_{sid_int}", s_edge_feats
                )
                self.register_buffer(
                    f"template_edge_index_sp_{sid_int}",
                    s_tmpl.edge_index.clone(),
                )
                if self.species_atom_id_embeds is not None:
                    emb = nn.Embedding(s_tmpl.x.size(0), hidden_dim, dtype=dtype)
                    nn.init.normal_(emb.weight, mean=0.0, std=0.02)
                    self.species_atom_id_embeds[str(sid_int)] = emb

            self.max_bonds = max(len(v) for v in self.species_bond_index.values())
            self.max_angles = max(len(v) for v in self.species_angle_index.values())
            self.max_torsions = max(len(v) for v in self.species_torsion_index.values())
            self._largest_species_id = max(
                self.species_bond_index.keys(),
                key=lambda k: len(self.species_bond_index[k]),
            )
        else:
            self.max_bonds = len(self.bond_index)
            self.max_angles = len(self.angle_index)
            self.max_torsions = len(self.torsion_index)
            self._largest_species_id = None

        # ---------- Prediction heads ----------
        bond_in = 2 * hidden_dim + latent_dim
        angle_in = 3 * hidden_dim + latent_dim
        dihedral_in = 4 * hidden_dim + latent_dim

        def head(in_dim, n_layers=2):
            layers = []
            cur_dim = in_dim
            for _ in range(n_layers):
                layers.append(nn.Linear(cur_dim, hidden_dim, dtype=dtype))
                layers.append(build_activation(activation))
                layers.append(nn.Dropout(dropout_mlp))
                cur_dim = hidden_dim
            layers.append(nn.Linear(cur_dim, 1, dtype=dtype))
            return nn.Sequential(*layers)

        self.bond_head = head(bond_in, final_mlp_layers)
        self.angle_head = head(angle_in, final_mlp_layers)
        self.dih_cos_head = head(dihedral_in, final_mlp_layers)
        self.dih_sin_head = head(dihedral_in, final_mlp_layers)

    def _extract_template_edge_features(self, template_data) -> Tensor:
        """Extract one-hot bond-hop features and RBF-embedded edge distances.

        Parameters
        ----------
        template_data : torch_geometric.data.Data
            Template graph with ``edge_attr`` containing at least 6 columns:
            5 one-hot bond-type/hop indicators followed by the edge length.

        Returns
        -------
        torch.Tensor
            Concatenated edge features of shape ``(E, 5 + rbf_dim)``.

        Raises
        ------
        AssertionError
            If ``template_data`` lacks ``edge_attr`` or has fewer than 6 edge
            attribute columns.
        """
        assert hasattr(template_data, 'edge_attr'), "template_data must have edge_attr"
        edge_attr_raw: Tensor = template_data.edge_attr.clone().detach()
        assert edge_attr_raw.size(1) >= 6, "edge_attr must contain 5 bond-type one-hot + length"
        bond_types = edge_attr_raw[:, :5].to(self.dtype)
        bond_len = edge_attr_raw[:, 5].to(self.dtype)
        bond_rbf = self._rbf_embed(bond_len)
        return torch.cat([bond_types, bond_rbf], dim=-1)

    def _get_atom_id_embedding(
        self,
        num_atoms: int,
        device: torch.device,
        species_id: Optional[int] = None,
    ) -> Optional[Tensor]:
        """Return learnable per-atom index embeddings for symmetry breaking.

        Parameters
        ----------
        num_atoms : int
            Number of atoms in the template graph.
        device : torch.device
            Device on which to place atom index embeddings.
        species_id : int, optional
            Species identifier used to select a species-specific embedding
            table in multi-species mode.

        Returns
        -------
        torch.Tensor or None
            Atom index embeddings of shape ``(num_atoms, hidden_dim)`` when
            ``use_atom_id_embedding=True``, else ``None``.
        """
        if not self.use_atom_id_embedding:
            return None
        emb_layer = None
        if (
            species_id is not None
            and self.species_atom_id_embeds is not None
            and str(int(species_id)) in self.species_atom_id_embeds
        ):
            emb_layer = self.species_atom_id_embeds[str(int(species_id))]
        elif self.atom_id_embed is not None:
            emb_layer = self.atom_id_embed
        if emb_layer is None:
            return None
        atom_ids = torch.arange(num_atoms, device=device, dtype=torch.long)
        return emb_layer(atom_ids)

    def _run_template_mp(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_features: Tensor,
        species_id: Optional[int] = None,
    ) -> Tensor:
        """Run template embeddings and Pre-Norm residual message passing layers.

        Parameters
        ----------
        x : torch.Tensor
            Template node features of shape ``(N, node_in_dim)``.
        edge_index : torch.Tensor
            Template connectivity in COO format of shape ``(2, E)``.
        edge_features : torch.Tensor
            Processed edge features of shape ``(E, 5 + rbf_dim)``.
        species_id : int, optional
            Species identifier for selecting species-specific atom-ID
            embeddings when ``use_atom_id_embedding=True``.

        Returns
        -------
        torch.Tensor
            Encoded template node embeddings of shape ``(N, hidden_dim)``.
        """
        h = self.input_proj(self.node_embed(x))
        e = self.edge_embed(edge_features)
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        atom_emb = self._get_atom_id_embedding(
            x.size(0), x.device, species_id=species_id
        )
        if atom_emb is not None:
            h = h + atom_emb

        for mp, norm in zip(self.mp_layers, self.norms):
            h_in = self.act(apply_norm(norm, h, batch))
            h = h + mp(h_in, edge_index, e)
        h = apply_norm(self.final_norm, h, batch)
        return h

    # ------------------------------------------------------------------
    def _rbf_embed(self, distances: Tensor) -> Tensor:
        """Embed scalar edge distances using Gaussian radial basis functions.

        Parameters
        ----------
        distances : torch.Tensor
            One-dimensional tensor of edge distances of shape ``(E,)``.

        Returns
        -------
        torch.Tensor
            RBF-expanded distance features of shape ``(E, rbf_dim)``.
        """
        # distances: (E,)
        diff = distances.unsqueeze(-1) - self.rbf_centers  # (E, rbf_dim)
        return torch.exp(-self.rbf_gamma * diff * diff)

    # ------------------------------------------------------------------
    def _compute_template_repr(self, device, species_id: Optional[int] = None):
        """Dynamically compute differentiable template node embeddings on ``device``.

        Parameters
        ----------
        device : torch.device or str
            Target device on which template node embeddings are computed.
        species_id : int, optional
            Species identifier used to select a species-specific template
            buffer when available.

        Returns
        -------
        torch.Tensor
            Template node embeddings of shape ``(N, hidden_dim)`` located on
            ``device``.
        """
        if species_id is not None and hasattr(self, f"template_x_sp_{int(species_id)}"):
            sid_int = int(species_id)
            t_x = getattr(self, f"template_x_sp_{sid_int}").to(device)
            t_ei = getattr(self, f"template_edge_index_sp_{sid_int}").to(device)
            t_ef = getattr(self, f"template_edge_features_sp_{sid_int}").to(device)
            return self._run_template_mp(t_x, t_ei, t_ef, species_id=sid_int)

        t_x = self.template_x.to(device)
        t_ei = self.template_edge_index.to(device)
        t_ef = self.template_edge_features.to(device)
        return self._run_template_mp(t_x, t_ei, t_ef, species_id=None)

    def _decode_with_template(
        self,
        latent: Tensor,
        template_h: Tensor,
        bond_idx: np.ndarray,
        angle_idx: np.ndarray,
        dih_idx: np.ndarray,
    ) -> Dict[str, Tensor]:
        """Decode a homogeneous batch of latent vectors using a single template.

        Parameters
        ----------
        latent : torch.Tensor
            Batch of latent vectors of shape ``(B, latent_dim)``.
        template_h : torch.Tensor
            Encoded template node embeddings of shape ``(N, hidden_dim)``.
        bond_idx : numpy.ndarray
            Node index pairs of shape ``(N_bonds, 2)`` defining bonds.
        angle_idx : numpy.ndarray
            Node index triples of shape ``(N_angles, 3)`` defining angles.
        dih_idx : numpy.ndarray
            Node index quadruples of shape ``(N_dihedrals, 4)`` defining
            dihedrals.

        Returns
        -------
        dict of str to torch.Tensor
            Mapping from each label in ``self.out_labels`` to its predicted
            tensor of shape ``(B, N_items)``.
        """
        B = latent.size(0)
        preds: Dict[str, Tensor] = {}

        if bond_idx.size > 0:
            h_bi = template_h[bond_idx[:, 0]]
            h_bj = template_h[bond_idx[:, 1]]
            bond_feat = torch.cat([h_bi, h_bj], dim=-1).unsqueeze(0).expand(B, -1, -1)
            latent_exp = latent.unsqueeze(1).expand(-1, bond_feat.size(1), -1)
            bond_in = torch.cat([bond_feat, latent_exp], dim=-1)
            bond_out = self.bond_head(bond_in.view(-1, bond_in.size(-1))).view(B, -1)
        else:
            bond_out = latent.new_empty((B, 0))
        preds[self.out_labels[0]] = bond_out

        if angle_idx.size > 0:
            h_i = template_h[angle_idx[:, 0]]
            h_j = template_h[angle_idx[:, 1]]
            h_k = template_h[angle_idx[:, 2]]
            ang_feat = torch.cat([h_i, h_j, h_k], dim=-1).unsqueeze(0).expand(B, -1, -1)
            latent_exp = latent.unsqueeze(1).expand(-1, ang_feat.size(1), -1)
            ang_in = torch.cat([ang_feat, latent_exp], dim=-1)
            angle_out = self.angle_head(ang_in.view(-1, ang_in.size(-1))).view(B, -1)
        else:
            angle_out = latent.new_empty((B, 0))
        preds[self.out_labels[1]] = angle_out

        if dih_idx.size > 0:
            h_i = template_h[dih_idx[:, 0]]
            h_j = template_h[dih_idx[:, 1]]
            h_k = template_h[dih_idx[:, 2]]
            h_l = template_h[dih_idx[:, 3]]
            dih_feat = torch.cat([h_i, h_j, h_k, h_l], dim=-1).unsqueeze(0).expand(B, -1, -1)
            latent_exp = latent.unsqueeze(1).expand(-1, dih_feat.size(1), -1)
            dih_in = torch.cat([dih_feat, latent_exp], dim=-1)
            cos_out = self.dih_cos_head(dih_in.view(-1, dih_in.size(-1))).view(B, -1)
            sin_out = self.dih_sin_head(dih_in.view(-1, dih_in.size(-1))).view(B, -1)
        else:
            cos_out = latent.new_empty((B, 0))
            sin_out = latent.new_empty((B, 0))
        preds[self.out_labels[2]] = cos_out
        preds[self.out_labels[3]] = sin_out

        return preds

    # ------------------------------------------------------------------
    def forward(
        self,
        latent: Tensor,
        species_id: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Decode latent vector(s) into structural predictions.

        Parameters
        ----------
        latent : torch.Tensor
            Latent embeddings of shape ``(B, latent_dim)``.
        species_id : torch.Tensor, optional
            Per-sample species identifiers of shape ``(B,)`` or ``(B, 1)``.
            When provided on a multi-species decoder, decodes each sample using its
            species template and pads outputs to ``(B, max_dim)`` with ``NaN``.

        Returns
        -------
        dict of str to torch.Tensor
            Predicted ``bond_dist``, ``angle``, ``dihedral_cos``, and ``dihedral_sin``.
        """
        device = latent.device
        B = latent.size(0)

        if not self.is_multispecies:
            template_h = self._compute_template_repr(device)
            return self._decode_with_template(
                latent,
                template_h,
                self.bond_index,
                self.angle_index,
                self.torsion_index,
            )

        if species_id is None:
            sid = self._largest_species_id
            template_h = self._compute_template_repr(device, species_id=sid)
            return self._decode_with_template(
                latent,
                template_h,
                self.species_bond_index[sid],
                self.species_angle_index[sid],
                self.species_torsion_index[sid],
            )

        sids = species_id.view(-1).to(dtype=torch.long, device=device)
        if sids.numel() == 1 and B > 1:
            sids = sids.expand(B)

        preds = {
            self.out_labels[0]: torch.full((B, self.max_bonds), float("nan"), dtype=latent.dtype, device=device),
            self.out_labels[1]: torch.full((B, self.max_angles), float("nan"), dtype=latent.dtype, device=device),
            self.out_labels[2]: torch.full((B, self.max_torsions), float("nan"), dtype=latent.dtype, device=device),
            self.out_labels[3]: torch.full((B, self.max_torsions), float("nan"), dtype=latent.dtype, device=device),
        }

        for uniq_sid in torch.unique(sids):
            sid_int = int(uniq_sid.item())
            mask = sids == uniq_sid
            if sid_int in self.species_bond_index:
                t_h = self._compute_template_repr(device, species_id=sid_int)
                b_idx = self.species_bond_index[sid_int]
                a_idx = self.species_angle_index[sid_int]
                d_idx = self.species_torsion_index[sid_int]
            else:
                t_h = self._compute_template_repr(device)
                b_idx, a_idx, d_idx = self.bond_index, self.angle_index, self.torsion_index

            sub_preds = self._decode_with_template(latent[mask], t_h, b_idx, a_idx, d_idx)
            for k, v in sub_preds.items():
                if v.size(1) > 0:
                    preds[k][mask, : v.size(1)] = v.to(dtype=preds[k].dtype)

        return preds
