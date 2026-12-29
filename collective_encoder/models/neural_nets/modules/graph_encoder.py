import torch
from torch import Tensor, nn
from torch_geometric.nn import MetaLayer, Set2Set

from collective_encoder import TENSOR_PRECISION

from .mp_modules import (
    AttentionMP,
    EdgeModel,
    ScalarFeatureEmbedding,
    apply_norm,
    build_activation,
    build_norm_layer,
)


class BondGraphEncoder(nn.Module):
    """Bond-based message passing GNN encoder with multi-head attention and Set2Set pooling.

    Steps:
      1. Per-scalar feature MLP embeddings summed to initial node and edge embeddings.
      2. Linear input projection of node embeddings to ``hidden_dim``.
      3. L Pre-Norm residual attention message passing layers followed by a final norm.
      4. Set2Set pooling over nodes for T processing steps.
      5. Final linear layer maps the pooled embedding to ``latent_dim``.

    Parameters
    ----------
    node_feat : int
        Number of input scalar node features.
    edge_feat : int
        Number of input scalar edge features.
    latent_dim : int
        Dimension of the output latent embedding.
    node_embed_dim : int, default=10
        Output dimension of the node feature embedding module.
    edge_embed_dim : int, default=2
        Output dimension of the edge feature embedding module.
    hidden_dim : int, default=128
        Hidden embedding dimension used in message passing and pooling.
    num_layers : int, default=4
        Number of message passing layers (L).
    heads : int, default=4
        Number of multi-head attention heads.
    set2set_steps : int, default=3
        Number of processing steps (T) for Set2Set graph pooling.
    dropout : float, default=0.0
        Dropout rate applied to attention coefficients.
    dtype : torch.dtype, default=TENSOR_PRECISION
        Data type for model parameters.
    norm_type : str, default="layer"
        Normalization type for message passing layers (``"layer"``, ``"graph"``,
        ``"batch"``, or ``"none"``).
    activation : str, default="silu"
        Activation function name (``"silu"``, ``"gelu"``, ``"elu"``, ``"relu"``,
        or ``"tanh"``).
    update_edges : bool, default=False
        If ``True``, wrap each message passing layer with an :class:`EdgeModel`
        inside PyTorch Geometric's ``MetaLayer`` (with Pre-Norm residual edge
        updates) so edge embeddings are updated alongside node embeddings at
        every layer.
    """
    def __init__(
        self,
        node_feat: int,
        edge_feat: int,
        latent_dim: int,
        node_embed_dim: int = 10,
        edge_embed_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 4,
        heads: int = 4,
        set2set_steps: int = 3,
        dropout: float = 0.0,
        dtype: torch.dtype = TENSOR_PRECISION,
        norm_type: str = "layer",
        activation: str = "silu",
        update_edges: bool = False,
    ):
        """Initialize the bond-graph encoder modules.

        Parameters
        ----------
        node_feat : int
            Number of input scalar node features.
        edge_feat : int
            Number of input scalar edge features.
        latent_dim : int
            Dimension of the output latent embedding.
        node_embed_dim : int, default=10
            Output dimension of the node feature embedding module.
        edge_embed_dim : int, default=2
            Output dimension of the edge feature embedding module.
        hidden_dim : int, default=128
            Hidden embedding dimension used in message passing and pooling.
        num_layers : int, default=4
            Number of message passing layers.
        heads : int, default=4
            Number of attention heads in each message passing layer.
        set2set_steps : int, default=3
            Number of processing steps for Set2Set pooling.
        dropout : float, default=0.0
            Dropout rate applied to attention coefficients.
        dtype : torch.dtype, default=TENSOR_PRECISION
            Data type for model parameters.
        norm_type : str, default="layer"
            Normalization type for message passing layers (``"layer"``,
            ``"graph"``, ``"batch"``, or ``"none"``).
        activation : str, default="silu"
            Activation function name (``"silu"``, ``"gelu"``, ``"elu"``,
            ``"relu"``, or ``"tanh"``).
        update_edges : bool, default=False
            If ``True``, enable residual edge feature updates via
            :class:`EdgeModel` inside ``MetaLayer`` blocks.
        """
        super().__init__()
        self.node_embed_dim = node_embed_dim
        self.edge_embed_dim = edge_embed_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.dtype = dtype
        self.heads = heads
        self.dropout = dropout
        self.num_layers = num_layers
        self.norm_type = norm_type
        self.activation_name = activation
        self.update_edges = bool(update_edges)

        self.node_embed = ScalarFeatureEmbedding(
            node_feat,
            node_embed_dim,
            activation=build_activation(activation),
            dtype=dtype,
        )
        self.edge_embed = ScalarFeatureEmbedding(
            edge_feat,
            edge_embed_dim,
            activation=build_activation(activation),
            dtype=dtype,
        )
        self.node_dim = node_embed_dim
        self.edge_dim = edge_embed_dim

        self.input_proj = nn.Linear(self.node_dim, hidden_dim, dtype=dtype)
        self._setup_attention_layers()
        self.norms = nn.ModuleList(
            [build_norm_layer(norm_type, hidden_dim, dtype=dtype) for _ in range(num_layers)]
        )
        if self.update_edges:
            self.edge_norms = nn.ModuleList(
                [build_norm_layer(norm_type, self.edge_dim, dtype=dtype) for _ in range(num_layers)]
            )
        else:
            self.edge_norms = None
        self.final_norm = build_norm_layer(norm_type, hidden_dim, dtype=dtype)
        self.act = build_activation(activation)
        self.set2set = Set2Set(hidden_dim, processing_steps=set2set_steps, num_layers=1, dtype=dtype)
        self.readout = nn.Linear(2 * hidden_dim, latent_dim, dtype=dtype)

    def _setup_attention_layers(self):
        """Initialize the sequence of attention message passing layers in ``self.layers``."""
        if self.update_edges:
            self.layers = nn.ModuleList([
                MetaLayer(
                    EdgeModel(
                        self.hidden_dim,
                        self.edge_dim,
                        activation=build_activation(self.activation_name),
                        dtype=self.dtype,
                    ),
                    AttentionMP(
                        node_feat_dim=self.hidden_dim,
                        edge_feat_dim=self.edge_dim,
                        hidden_dim=self.hidden_dim,
                        heads=self.heads,
                        dropout=self.dropout,
                        dtype=self.dtype,
                    ),
                    None,
                )
                for _ in range(self.num_layers)
            ])
        else:
            self.layers = nn.ModuleList([
                AttentionMP(
                    node_feat_dim=self.hidden_dim,
                    edge_feat_dim=self.edge_dim,
                    hidden_dim=self.hidden_dim,
                    heads=self.heads,
                    dropout=self.dropout,
                    dtype=self.dtype,
                )
                for _ in range(self.num_layers)
            ])

    def _mp(self, h, e, edge_index, batch):
        """Run the Pre-Norm residual message passing stack.

        Parameters
        ----------
        h : torch.Tensor
            Initial node embeddings of shape ``(N, node_dim)``.
        e : torch.Tensor
            Initial edge embeddings of shape ``(E, edge_dim)``.
        edge_index : torch.Tensor
            Graph connectivity in COO format of shape ``(2, E)``.
        batch : torch.Tensor
            Batch assignment vector mapping each node to its graph index,
            of shape ``(N,)``.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            Updated node embeddings of shape ``(N, hidden_dim)`` and edge
            embeddings of shape ``(E, edge_dim)``.
        """
        h = self.input_proj(h)
        if self.update_edges:
            edge_batch = (
                batch[edge_index[0]]
                if edge_index.size(1) > 0
                else batch.new_empty((0,))
            )
            for mp, norm, e_norm in zip(self.layers, self.norms, self.edge_norms):
                h_in = self.act(apply_norm(norm, h, batch))
                e_in = (
                    self.act(apply_norm(e_norm, e, edge_batch))
                    if e.size(0) > 0
                    else e
                )
                h_out, e_out, _ = mp(h_in, edge_index, e_in, None, batch)
                h = h + h_out
                e = e + e_out
        else:
            for mp, norm in zip(self.layers, self.norms):
                h_in = self.act(apply_norm(norm, h, batch))
                h = h + mp(h_in, edge_index, e)
        h = apply_norm(self.final_norm, h, batch)
        return h, e

    def forward(self, data) -> Tensor:
        """Encode a graph or batch of graphs into latent vectors.

        Parameters
        ----------
        data : torch_geometric.data.Data or torch_geometric.data.Batch
            Input graph object with attributes ``x``, ``edge_index``, and
            optional ``edge_attr`` and ``batch``.

        Returns
        -------
        torch.Tensor
            Latent graph representations of shape ``(batch_size, latent_dim)``.
        """
        x, edge_index, edge_attr = data.x, data.edge_index, getattr(data, 'edge_attr', None)
        if edge_attr is None:
            # create zero edge features if missing
            in_edge_dim = getattr(self.edge_embed, 'in_dim', self.edge_dim)
            edge_attr = torch.zeros(edge_index.size(1), in_edge_dim, device=x.device, dtype=x.dtype)
        batch = getattr(data, 'batch', None)
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)

        h = self.node_embed(x)
        e = self.edge_embed(edge_attr)
        h, e = self._mp(h, e, edge_index, batch)

        pooled = self.set2set(h, batch)  # (batch_size, 2*hidden_dim)
        latent = self.readout(pooled)
        return latent
