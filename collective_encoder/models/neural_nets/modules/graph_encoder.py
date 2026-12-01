import torch
from torch import nn, Tensor
from torch_geometric.nn import Set2Set, MetaLayer

from .mp_modules import ScalarFeatureEmbedding, AttentionMP, EdgeModel
from collective_encoder import TENSOR_PRECISION

class BondGraphEncoder(nn.Module):
    """Bond-based message passing GNN encoder with multi-head attention and Set2Set pooling.

    Steps:
      1. Per-scalar feature MLP embeddings summed to initial node and edge embeddings.
      2. L attention message passing layers (each with BatchNorm and ELU).
      3. Set2Set pooling over nodes for T processing steps.
      4. Final linear layer maps the pooled embedding to ``latent_dim``.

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
        dtype: torch.dtype = TENSOR_PRECISION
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

        self.node_embed = ScalarFeatureEmbedding(node_feat, node_embed_dim, dtype=dtype)
        self.edge_embed = ScalarFeatureEmbedding(edge_feat, edge_embed_dim, dtype=dtype)
        self.node_dim = node_embed_dim #* node_feat
        self.edge_dim = edge_embed_dim #* edge_feat

        self._setup_attention_layers()
        self.bns = nn.ModuleList([nn.BatchNorm1d(hidden_dim, dtype=dtype) for _ in range(num_layers)])
        self.elu = nn.ELU()
        self.set2set = Set2Set(hidden_dim, processing_steps=set2set_steps, num_layers=1, dtype=dtype)
        self.readout = nn.Linear(2 * hidden_dim, latent_dim, dtype=dtype)
    
    def _setup_attention_layers(self):
        """Initialize the sequence of attention message passing layers in ``self.layers``."""
        self.layers = nn.ModuleList([
            AttentionMP(node_feat_dim=self.node_dim if i == 0 else self.hidden_dim, 
                    edge_feat_dim=self.edge_dim, 
                    hidden_dim=self.hidden_dim, 
                    heads=self.heads, 
                    dropout=self.dropout,
                    dtype=self.dtype
                    )
            for i in range(self.num_layers)
        ])
    
    def _mp(self, h, e, edge_index, batch):
        """Run the message passing stack with batch normalization and ELU activations.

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
        for mp, bn in zip(self.layers, self.bns):
            h = mp(h, edge_index, e)
            h = bn(h)
            h = self.elu(h)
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
            edge_attr = torch.zeros(edge_index.size(1), self.edge_dim, device=x.device, dtype=x.dtype)
        batch = getattr(data, 'batch', None)
        if batch is None:
            batch = x.new_zeros(x.size(0), dtype=torch.long)
            
        h = self.node_embed(x)
        e = self.edge_embed(edge_attr)
        h, e = self._mp(h, e, edge_index, batch)

        pooled = self.set2set(h, batch)  # (batch_size, 2*hidden_dim)
        latent = self.readout(pooled)
        return latent

class BondGraphEncoderV2(BondGraphEncoder):
    """Bond-graph encoder with edge feature updates in message passing layers.

    Extends :class:`BondGraphEncoder` by wrapping each :class:`AttentionMP`
    layer and an :class:`EdgeModel` inside a PyTorch Geometric ``MetaLayer`` so
    both edge and node embeddings are updated at every message passing step.
    """
    def _setup_attention_layers(self):
        self.layers = nn.ModuleList([
            MetaLayer(
                EdgeModel(self.node_dim if i == 0 else self.hidden_dim, 
                          self.edge_dim, 
                          dtype=self.dtype),
                AttentionMP(node_feat_dim=self.node_dim if i == 0 else self.hidden_dim, 
                        edge_feat_dim=self.edge_dim, 
                        hidden_dim=self.hidden_dim, 
                        heads=self.heads, 
                        dropout=self.dropout,
                        dtype=self.dtype
                        ),
                None,
            )
            for i in range(self.num_layers)
        ])
    
    def _mp(self, h, e, edge_index, batch):
        for mp, bn in zip(self.layers, self.bns):
            h, e, _ = mp(h, edge_index, e, None, batch)
            h = bn(h)
            h = self.elu(h)
        return h, e