import math
from typing import Optional

import torch
from torch import Tensor, nn
from torch_geometric.nn import GraphNorm, MessagePassing
from torch_geometric.utils import softmax

from collective_encoder import TENSOR_PRECISION


def build_activation(name: str) -> nn.Module:
    """Construct a PyTorch activation module from its string identifier.

    Parameters
    ----------
    name : str
        Activation name (case-insensitive). Supported values are ``"elu"``,
        ``"silu"`` / ``"swish"``, ``"gelu"``, ``"relu"``, and ``"tanh"``.

    Returns
    -------
    torch.nn.Module
        Instantiated activation module.

    Raises
    ------
    ValueError
        If ``name`` is not a supported activation identifier.
    """
    key = str(name).strip().lower()
    if key == "elu":
        return nn.ELU()
    if key in ("silu", "swish"):
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    raise ValueError(
        f"Unsupported activation '{name}'. Expected one of "
        "'elu', 'silu', 'gelu', 'relu', 'tanh'."
    )


def build_norm_layer(
    norm_type: Optional[str],
    dim: int,
    dtype: torch.dtype = TENSOR_PRECISION,
) -> nn.Module:
    """Construct a node normalization layer from its string identifier.

    Parameters
    ----------
    norm_type : str or None
        Normalization type (case-insensitive). Supported values are
        ``"batch"`` (:class:`torch.nn.BatchNorm1d`), ``"layer"``
        (:class:`torch.nn.LayerNorm`), ``"graph"``
        (:class:`torch_geometric.nn.GraphNorm`), and ``"none"`` / ``None``
        (:class:`torch.nn.Identity`).
    dim : int
        Feature dimension to normalize.
    dtype : torch.dtype, default=TENSOR_PRECISION
        Data type for normalization parameters.

    Returns
    -------
    torch.nn.Module
        Instantiated normalization module.

    Raises
    ------
    ValueError
        If ``norm_type`` is not a supported normalization identifier.
    """
    if norm_type is None:
        return nn.Identity()
    key = str(norm_type).strip().lower()
    if key == "batch":
        return nn.BatchNorm1d(dim, dtype=dtype)
    if key == "layer":
        return nn.LayerNorm(dim, dtype=dtype)
    if key == "graph":
        return GraphNorm(dim).to(dtype=dtype)
    if key in ("none", "identity", ""):
        return nn.Identity()
    raise ValueError(
        f"Unsupported norm_type '{norm_type}'. Expected one of "
        "'batch', 'layer', 'graph', 'none'."
    )


def apply_norm(
    norm: nn.Module,
    h: Tensor,
    batch: Optional[Tensor] = None,
) -> Tensor:
    """Apply a normalization module to node features, forwarding ``batch`` for ``GraphNorm``.

    Parameters
    ----------
    norm : torch.nn.Module
        Normalization module created by :func:`build_norm_layer`.
    h : torch.Tensor
        Node feature tensor of shape ``(N, D)``.
    batch : torch.Tensor, optional
        Graph assignment vector of shape ``(N,)`` used when ``norm`` is a
        :class:`torch_geometric.nn.GraphNorm`.

    Returns
    -------
    torch.Tensor
        Normalized node feature tensor of shape ``(N, D)``.
    """
    if isinstance(norm, GraphNorm):
        return norm(h, batch)
    return norm(h)


class ScalarFeatureEmbedding(nn.Module):
    """Applies one independent MLP per scalar feature dimension and sums outputs.

    Given input ``x`` of shape ``(N, F)``, creates ``F`` small MLPs each
    processing ``x[:, f:f+1]``. Each MLP outputs ``(N, out_dim)``, and the
    final embedding ``h`` is the sum scaled by ``1 / sqrt(in_dim)``.
    """
    def __init__(self,
                 in_dim: int,
                 out_dim: int,
                 hidden_dim: int = 128,
                 activation: Optional[nn.Module] = None,
                 dtype=TENSOR_PRECISION):
        """Initialize per-feature scalar embedding MLPs.

        Parameters
        ----------
        in_dim : int
            Number of scalar input features ``F``.
        out_dim : int
            Output embedding dimension produced by each MLP.
        hidden_dim : int, default=128
            Hidden layer width of each per-feature two-layer MLP.
        activation : torch.nn.Module, optional
            Activation module inserted between the two linear layers. Defaults
            to :class:`torch.nn.ELU` when ``None``.
        dtype : torch.dtype, default=TENSOR_PRECISION
            Data type for linear layer parameters.
        """
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.dtype = dtype
        act = activation if activation is not None else nn.ELU()
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, hidden_dim, dtype=dtype),
                act,
                nn.Linear(hidden_dim, out_dim, dtype=dtype),
            )
            for _ in range(in_dim)
        ])

    def forward(self, x: Tensor) -> Tensor:
        """Embed each scalar feature independently and return the scaled sum.

        Parameters
        ----------
        x : torch.Tensor
            Input feature tensor of shape ``(N, in_dim)``.

        Returns
        -------
        torch.Tensor
            Embedded tensor of shape ``(N, out_dim)``.
        """
        # x: (N, F)
        outs = []
        for f, mlp in enumerate(self.mlps):
            outs.append(mlp(x[:, f:f+1]))
        h = torch.stack(outs, dim=0).sum(dim=0)  # (N, hidden_dim)
        h = h / math.sqrt(self.in_dim)  # scale
        return h


class AttentionMP(MessagePassing):
    """Multi-head dot-product attention message passing layer with edge features.

    Attention score per head: a_ij^h = (q_i^h · k_j^h)/sqrt(d) + b_e^h
    where b_e^h is a learned scalar bias from transformed edge features.
    Message: m_ij^h = a_ij^h * (v_j^h + e_msg_ij^h)
    Aggregation: sum over j -> i
    Output: residual + linear projection + optional norm & activation handled externally.
    """
    def __init__(self,
                 node_feat_dim: int,
                 edge_feat_dim: int,
                 hidden_dim: int = 128,
                 heads: int = 4,
                 dropout: float = 0.0,
                 dtype=TENSOR_PRECISION):
        """Initialize the multi-head attention message passing layer.

        Parameters
        ----------
        node_feat_dim : int
            Input node feature dimension.
        edge_feat_dim : int
            Input edge feature dimension.
        hidden_dim : int, default=128
            Total hidden/output dimension across all attention heads.
            Must be divisible by ``heads``.
        heads : int, default=4
            Number of attention heads.
        dropout : float, default=0.0
            Dropout probability applied to normalized attention weights.
        dtype : torch.dtype, default=TENSOR_PRECISION
            Data type for linear projection parameters.

        Raises
        ------
        AssertionError
            If ``hidden_dim`` is not divisible by ``heads``.
        """
        super().__init__(aggr='add', node_dim=0)
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        self.node_feat_dim = node_feat_dim
        self.edge_feat_dim = edge_feat_dim
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.d_head = hidden_dim // heads
        self.dropout = dropout

        self.q_proj = nn.Linear(node_feat_dim, hidden_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(node_feat_dim, hidden_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(node_feat_dim, hidden_dim, bias=False, dtype=dtype)

        self.node_msg = nn.Linear(node_feat_dim, hidden_dim, bias=False, dtype=dtype)
        self.edge_msg = nn.Linear(edge_feat_dim, hidden_dim, bias=False, dtype=dtype)

        self.beta = nn.Sequential(
            nn.Linear(hidden_dim*3, 1, bias=False, dtype=dtype),
            nn.Sigmoid()
        )

        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor],
        u: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        """Propagate attention-weighted messages across the graph.

        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix of shape ``(N, node_feat_dim)``.
        edge_index : torch.Tensor
            Graph connectivity in COO format of shape ``(2, E)``.
        edge_attr : torch.Tensor, optional
            Edge feature matrix of shape ``(E, edge_feat_dim)``.
        u : torch.Tensor, optional
            Optional global graph attributes (accepted for PyG ``MetaLayer``
            compatibility; unused).
        batch : torch.Tensor, optional
            Optional node-to-graph batch vector (accepted for PyG ``MetaLayer``
            compatibility; unused).

        Returns
        -------
        torch.Tensor
            Updated node features of shape ``(N, hidden_dim)``, or the input
            ``x`` unchanged when ``edge_index`` is empty.
        """
        if edge_index.numel() == 0:
            return x  # no edges

        return self.propagate(edge_index, x=x, edge_attr=edge_attr, x_orig=x)

    def message(self, x_i: Tensor, x_j: Tensor, edge_attr: Tensor, index: Tensor) -> Tensor:
        """Compute multi-head attention-weighted edge messages.

        Parameters
        ----------
        x_i : torch.Tensor
            Target node features per edge of shape ``(E, node_feat_dim)``.
        x_j : torch.Tensor
            Source node features per edge of shape ``(E, node_feat_dim)``.
        edge_attr : torch.Tensor
            Edge features of shape ``(E, edge_feat_dim)``.
        index : torch.Tensor
            Target node indices for each edge of shape ``(E,)``, used for
            per-node softmax normalization.

        Returns
        -------
        torch.Tensor
            Weighted edge messages of shape ``(E, hidden_dim)``.
        """
        # x_i, x_j: (E, hidden_dim)
        q = self.q_proj(x_i).view(-1, self.heads, self.d_head)
        k = self.k_proj(x_j).view(-1, self.heads, self.d_head)
        v = self.v_proj(x_j).view(-1, self.heads, self.d_head)

        e_msg = self.edge_msg(edge_attr).view(-1, self.heads, self.d_head)  # (E, heads, d_head)

        k_e = k + e_msg  # (E, heads, d_head)

        logits = (q * k_e).sum(dim=-1) / math.sqrt(self.d_head)  # (E, heads)

        alpha = softmax(logits, index)  # softmax over incoming edges per target node
        alpha = self.attn_drop(alpha)
        alpha = alpha.unsqueeze(-1)  # (E, heads, 1)

        msg = alpha * (v + e_msg)  # (E, heads, d_head)

        msg = msg.view(-1, self.hidden_dim)  # (E, hidden_dim)

        return msg

    def update(self, aggr_out: Tensor, x_orig: Tensor) -> Tensor:
        """Combine aggregated neighbor messages with projected node features via a learned gate.

        Parameters
        ----------
        aggr_out : torch.Tensor
            Sum-aggregated incoming messages per node of shape
            ``(N, hidden_dim)``.
        x_orig : torch.Tensor
            Original per-node features of shape ``(N, node_feat_dim)``,
            projected once per node to avoid degree-proportional scaling.

        Returns
        -------
        torch.Tensor
            Gated updated node embeddings of shape ``(N, hidden_dim)``.
        """
        n_msg = self.node_msg(x_orig)
        beta = self.beta(torch.cat([n_msg, aggr_out, n_msg - aggr_out], dim=-1))
        out = beta * n_msg + (1 - beta) * aggr_out
        out = out.view(-1, self.hidden_dim)
        return out

class EdgeModel(nn.Module):
    """Edge feature update module for PyTorch Geometric ``MetaLayer`` blocks.

    Updates edge representations using a two-layer MLP applied to the
    concatenation of source node features, destination node features, and
    current edge attributes.
    """
    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        activation: Optional[nn.Module] = None,
        dtype: torch.dtype = TENSOR_PRECISION,
    ):
        """Initialize the edge update MLP.

        Parameters
        ----------
        node_in_dim : int
            Feature dimension of the source and destination nodes.
        edge_in_dim : int
            Input and output feature dimension of the edges.
        activation : torch.nn.Module, optional
            Activation module inserted between linear layers. Defaults to
            :class:`torch.nn.Tanh` when ``None``.
        dtype : torch.dtype, default=TENSOR_PRECISION
            Data type for linear layer parameters.
        """
        super(EdgeModel, self).__init__()
        act = activation if activation is not None else nn.Tanh()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * node_in_dim + edge_in_dim, edge_in_dim, dtype=dtype),
            act,
            nn.Linear(edge_in_dim, edge_in_dim, dtype=dtype),
        )

    def forward(self, src, dest, edge_attr, u, batch):
        """Compute updated edge features from incident nodes and edge attributes.

        Parameters
        ----------
        src : torch.Tensor
            Source node features for each edge of shape ``(E, node_in_dim)``.
        dest : torch.Tensor
            Destination node features for each edge of shape
            ``(E, node_in_dim)``.
        edge_attr : torch.Tensor
            Current edge attributes of shape ``(E, edge_in_dim)``.
        u : torch.Tensor or None
            Global graph-level attributes (unused; accepted for ``MetaLayer``
            interface compatibility).
        batch : torch.Tensor or None
            Batch vector mapping edges/nodes to graphs (unused; accepted for
            ``MetaLayer`` interface compatibility).

        Returns
        -------
        torch.Tensor
            Updated edge attributes of shape ``(E, edge_in_dim)``.
        """
        # Concatenate source and destination node features and edge attributes
        out = torch.cat([src, dest, edge_attr], dim=1)
        return self.edge_mlp(out)
