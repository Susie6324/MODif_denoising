import functools
import math

import torch
import torch.nn.functional as F
from torch import nn
from models.monn import (
    linear,
    zero_module,
    normalization,
    timestep_embedding,
    mu_embedding,
)

class EdgeFiLMLayer(nn.Module):
    """仅针对边特征e的FiLM调制层：输入mup/muw，输出适配e维度的γ/β"""

    def __init__(self, input_dim, hidden_dim):
        super(EdgeFiLMLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim
        # MLP将权重向量（input_dim）映射为γ和β（各hidden_dim维度）
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2)
        )
    
    def forward(self, mu):
        """
        Args:
            mu: 权重向量 (B x 1 x H) → 压缩为 (B x H)
        Returns:
            gamma: 缩放系数 (B x 1 x 1 x H)（匹配e的维度 B x V x V x H）
            beta: 偏移系数 (B x 1 x 1 x H)
        """
        mu_flat = mu.squeeze(1)  # B x 1 x H → B x H
        film_params = self.mlp(mu_flat)  # B x 2H
        gamma = film_params[:, :self.hidden_dim]  # B x H
        gamma = film_params[:, :self.hidden_dim]  # B x H
        beta = film_params[:, self.hidden_dim:]   # B x H
        # 扩展维度：B x H → B x 1 x 1 x H（适配e的维度）
        gamma = gamma.unsqueeze(1).unsqueeze(1)
        beta = beta.unsqueeze(1).unsqueeze(1)
        return gamma, beta

class GNNLayer(nn.Module):
    """Configurable GNN Layer
    Implements the Gated Graph ConvNet layer:
        h_i = ReLU ( U*h_i + Aggr.( sigma_ij, V*h_j) ),
        sigma_ij = sigmoid( A*h_i + B*h_j + C*e_ij ),
        e_ij = ReLU ( A*h_i + B*h_j + C*e_ij ),
        where Aggr. is an aggregation function: sum/mean/max.
    References:
        - X. Bresson and T. Laurent. An experimental study of neural networks for variable graphs. In International Conference on Learning Representations, 2018.
        - V. P. Dwivedi, C. K. Joshi, T. Laurent, Y. Bengio, and X. Bresson. Benchmarking graph neural networks. arXiv preprint arXiv:2003.00982, 2020.
    """

    def __init__(self, hidden_dim, aggregation="sum", norm="batch", learn_norm=True, track_norm=False, gated=True):
        """
        Args:
            hidden_dim: Hidden dimension size (int)
            aggregation: Neighborhood aggregation scheme ("sum"/"mean"/"max")
            norm: Feature normalization scheme ("layer"/"batch"/None)
            learn_norm: Whether the normalizer has learnable affine parameters (True/False)
            track_norm: Whether batch statistics are used to compute normalization mean/std (True/False)
            gated: Whether to use edge gating (True/False)
        """
        super(GNNLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.aggregation = aggregation
        self.norm = norm
        self.learn_norm = learn_norm
        self.track_norm = track_norm
        self.gated = gated
        assert self.gated, "Use gating with GCN, pass the `--gated` flag"

        self.U1 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.U2 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.V11 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.V12 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.V21 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.V22 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.E1 = nn.Linear(hidden_dim, hidden_dim, bias=True)
        # self.B = nn.Linear(hidden_dim, hidden_dim, bias=True)
        # self.C = nn.Linear(hidden_dim, hidden_dim, bias=True)
        # self.D = nn.Linear(hidden_dim, hidden_dim, bias=True)

        self.p_film = EdgeFiLMLayer(hidden_dim, hidden_dim)
        self.w_film = EdgeFiLMLayer(hidden_dim, hidden_dim)

        self.norm_h = {
            "layer": nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
            "batch": nn.BatchNorm1d(hidden_dim, affine=learn_norm, track_running_stats=track_norm)
        }.get(self.norm, None)

        self.norm_w = {
            "layer": nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
            "batch": nn.BatchNorm1d(hidden_dim, affine=learn_norm, track_running_stats=track_norm)
        }.get(self.norm, None)

        self.norm_e = {
            "layer": nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
            "batch": nn.BatchNorm1d(hidden_dim, affine=learn_norm, track_running_stats=track_norm)
        }.get(self.norm, None)

    def forward(self, h, w, e, graph, mup, muw, mode="residual", edge_index=None):
        """
        Args:
            In Dense version:
              h: Input node features (B x V x H)
              w: Input weight features (B x V x V x H)
              e: Input edge features (B x V x V x H)
              graph: Graph adjacency matrices (B x V x V)
              mup: mo (B x 1 x H)
              muw: mo (B x 1 x H)
              mode: str
        Returns:
            Updated node and edge features
        """
        batch_size, num_nodes, hidden_dim = h.shape
        # B x V x H
        h_in = h
        w_in = w
        e_in = e

        # Linear transformations for node update
        U1h = self.U1(h)  # B x V x H
        U2w = self.U2(w)  # B x V x H
        e11h = self.V11(h)  # B x V x H
        e12w = self.V12(w)  # B x V x H
        e21h = self.V21(h)  # B x V x H
        e22w = self.V22(w)  # B x V x H
        E = self.E1(e)

        V11h = e11h.unsqueeze(1).expand(-1, num_nodes, -1, -1) # B x V x V x H
        V12w = e12w.unsqueeze(1).expand(-1, num_nodes, -1, -1) # B x V x V x H
        V21h = e21h.unsqueeze(1).expand(-1, num_nodes, -1, -1)  # B x V x V x H
        V22w = e22w.unsqueeze(1).expand(-1, num_nodes, -1, -1)  # B x V x V x H

        gamma_p, beta_p = self.p_film(mup)
        gamma_w, beta_w = self.w_film(muw)

        # Update weight features and compute edge gates
        e = (e11h.unsqueeze(1) + e21h.unsqueeze(2)) * gamma_p + beta_p \
            + (e12w.unsqueeze(1) + e22w.unsqueeze(2))  * gamma_w + beta_w \
            + E
        gates = torch.sigmoid(e)
        # Update node features
        h = U1h + self.aggregate(V11h, graph, gates, edge_index=edge_index) \
            + self.aggregate(V12w, graph, gates, edge_index=edge_index)   # B x V x H
        w = U2w + self.aggregate(V21h, graph, gates, edge_index=edge_index) \
            + self.aggregate(V22w, graph, gates, edge_index=edge_index)   # B x V x H

        # Normalize point features
        h = self.norm_h(
            h.view(batch_size * num_nodes, hidden_dim)
        ).view(batch_size, num_nodes, hidden_dim) if self.norm_h else h

        # Normalize edge features
        w = self.norm_w(
            w.view(batch_size * num_nodes, hidden_dim)
        ).view(batch_size, num_nodes, hidden_dim) if self.norm_w else w

        # Normalize x features
        e = self.norm_e(
            e.view(batch_size * num_nodes * num_nodes, hidden_dim)
        ).view(batch_size, num_nodes, num_nodes, hidden_dim) if self.norm_e else e

        # Apply non-linearity
        h = F.relu(h)
        w = F.relu(w)
        e = F.relu(e)

        # Make residual connection
        if mode == "residual":
            h = h_in + h
            w = w_in + w
            e = e_in + e

        return h, w, e


    def aggregate(self, Vh, graph, gates, mode=None, edge_index=None):
        """
        Args:
            In Dense version:
              Vh: Neighborhood features (B x V x V x H)
              graph: Graph adjacency matrices (B x V x V)
              gates: Edge gates (B x V x V x H)
              mode: str
            In Sparse version:
              Vh: Neighborhood features (E x H)
              graph: torch_sparse.SparseTensor (E edges for V x V adjacency matrix)
              gates: Edge gates (E x H)
              mode: str
              edge_index: Edge indices (2 x E)
            sparse: Whether to use sparse tensors (True/False)
        Returns:
            Aggregated neighborhood features (B x V x H)
        """
        # Perform feature-wise gating mechanism
        Vh = gates * Vh  # two B x V x V x H

        # Enforce graph structure through masking
        # Vh[graph.unsqueeze(-1).expand_as(Vh)] = 0

        # Aggregate neighborhood features
        if (mode or self.aggregation) == "mean":
            return torch.sum(Vh, dim=2) / (torch.sum(graph, dim=2).unsqueeze(-1).type_as(Vh))
        elif (mode or self.aggregation) == "max":
            return torch.max(Vh, dim=2)[0]
        else:
            return torch.sum(Vh, dim=2)


class PositionEmbeddingSine(nn.Module):
    """
    This is a more standard version of the position embedding, very similar to the one
    used by the Attention is all you need paper, generalized to work on images.
    """

    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        # node embedding 的特征信息 = 每个位置的维度是多少
        self.num_pos_feats = num_pos_feats
        # 缩放因子，控制位置间相对距离大小
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        # 缩放因子默认 2π，调整sin的周期
        self.scale = scale

    def forward(self, x):
        # 分别取得 n 个节点的 x y 位置嵌入信息, shape = (1, nodes)
        y_embed = x[:, :, 0]
        x_embed = x[:, :, 1]
        if self.normalize:
            # eps = 1e-6
            y_embed = y_embed * self.scale
            x_embed = x_embed * self.scale

        # 等差数列t，从 0 到 num_pos_feats - 1
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        # 正弦位置编码的频率参数，其中 div 除以2再取整，实际的i应为[0, num_pos_feats/2-1]，并且有两个，是为了cos sin各一个
        # dim_t 的值为 wk = 1/(tem ^ (2k/num_pos_feats))，与公式一样，k = [0, num_pos_feats/2-1]
        dim_t = self.temperature ** (2.0 * (torch.div(dim_t, 2, rounding_mode='trunc')) / self.num_pos_feats)

        # PE(pos, 2i) = sin(pos/dim_t), shape = (1, nodes, num_pos_feats)，两个相邻的值是一样的
        pos_x = x_embed[:, :, None] / dim_t
        pos_y = y_embed[:, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
        pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
        # x y 各有 num_pos_feats 个sin与cos信息
        # 由 1 x n x 2 变为 1 x n x 2*num_pos_feats
        pos = torch.cat((pos_y, pos_x), dim=2).contiguous()
        return pos


class ScalarEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x):
        # 输入的是 xt，即 train 过程中得到的一个加噪后的邻接矩阵
        x_embed = x
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode='trunc') / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        # 整体与节点位置嵌入比较像，结果的最后一个维度大小为 num_pos_feats
        return pos_x


class ScalarEmbeddingSine1D(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x):
        x_embed = x
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode='trunc') / self.num_pos_feats)

        pos_x = x_embed[:, None] / dim_t
        pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2).flatten(1)
        return pos_x


class GNNEncoder(nn.Module):
    """Configurable GNN Encoder
    """

    def __init__(self, n_layers, hidden_dim, out_channels=1, aggregation="sum", norm="layer",
                 learn_norm=True, track_norm=False, gated=True,
                 sparse=False, use_activation_checkpoint=False, node_feature_only=False,
                 *args, **kwargs):
        super(GNNEncoder, self).__init__()
        self.sparse = sparse
        self.node_feature_only = node_feature_only
        self.hidden_dim = hidden_dim
        time_embed_dim = hidden_dim // 2
        mu_embed_dim = hidden_dim
        self.node_embed = nn.Linear(hidden_dim, hidden_dim)
        self.weight_embed = nn.Linear(hidden_dim, hidden_dim)
        self.adj_embed = nn.Linear(hidden_dim, hidden_dim)
        self.final_node_embed = nn.Linear(hidden_dim, hidden_dim)

        # 默认会进行边的嵌入
        # 1 x n x (2 * (hidden_dim // 2))
        self.pos_embed = PositionEmbeddingSine(hidden_dim // 2, normalize=True)
        # 1 x n x n x (hidden_dim)
        self.edge_pos_embed = ScalarEmbeddingSine(hidden_dim, normalize=False)

        self.time_embed = nn.Sequential(
            linear(hidden_dim, time_embed_dim),
            nn.ReLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        self.mu_embed = nn.Sequential(
            linear(hidden_dim, mu_embed_dim),
            # nn.ReLU(),
            linear(mu_embed_dim, mu_embed_dim),
        )

        self.out = nn.Sequential(
            normalization(hidden_dim),
            nn.ReLU(),
            # zero_module(
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=True)
            # ),
        )

        self.layers = nn.ModuleList([
            GNNLayer(hidden_dim, aggregation, norm, learn_norm, track_norm, gated)
            for _ in range(n_layers)
        ])

        self.time_embed_layers = nn.ModuleList([
            nn.Sequential(
                nn.ReLU(),
                linear(
                    time_embed_dim,
                    hidden_dim,
                ),
            ) for _ in range(n_layers)
        ])

        self.mu_embed_layers = nn.ModuleList([
            nn.Sequential(
                nn.ReLU(),
                linear(
                    mu_embed_dim,
                    hidden_dim,
                ),
            ) for _ in range(n_layers)
        ])

        # self.mu_mo_layers = nn.ModuleList([
        #     nn.Sequential(
        #         nn.ReLU(),
        #         linear(
        #             mu_embed_dim,
        #             hidden_dim,
        #         ),
        #     ) for _ in range(n_layers)
        # ])

        self.per_layer_out = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim, elementwise_affine=learn_norm),
                nn.SiLU(),
                zero_module(
                    nn.Linear(hidden_dim, hidden_dim)
                ),
            ) for _ in range(n_layers)
        ])
        self.use_activation_checkpoint = use_activation_checkpoint

    def dense_forward(self, points, weights, adj, mu, timesteps, edge_index=None):
        """
        Args:
            points: Input node coordinates (B x V x 2)
            weights: Input edge weights (B x V x V)
            adj: Graph adjacency matrices (B x V x V)
            mu: Input mu (B x 1)
            timesteps: Input node timesteps (B)
            edge_index: Edge indices (2 x E)
        Returns:
            Updated edge features (B x V x V)
        """
        # Embed edge features
        del edge_index
        # b × n × n × h
        p = self.node_embed(self.pos_embed(points))
        w = self.weight_embed(self.pos_embed(weights))
        e = self.adj_embed(self.edge_pos_embed(adj))

        time_emb = self.time_embed(timestep_embedding(timesteps, self.hidden_dim))
        # mu1 = torch.cat([mu, 1 - mu], -1).unsqueeze(1)
        # mu_emb = self.pos_embed(mu1)
        mu_emb = mu_embedding(mu, self.hidden_dim)
        mup_emb = self.mu_embed(mu_emb)
        muw_emb = self.mu_embed(mu_embedding(1-mu, self.hidden_dim))
        graph = torch.ones_like(adj).long()

        for layer, time_layer, mu_layer, out_layer in zip(self.layers, self.time_embed_layers,
                                                                      self.mu_embed_layers,
                                                                      self.per_layer_out):
            p_in, w_in, e_in = p, w, e

            if self.use_activation_checkpoint:
                raise NotImplementedError
            p, w, e = layer(p, w, e, graph, mup_emb, muw_emb, mode="direct")
            e = e + time_layer(time_emb)[:, None, None, :] + mu_layer(mup_emb)[:, :, None, :]
            p = p_in + p
            w = w_in + w
            e = e_in + out_layer(e)
        e = self.out(e.permute((0, 3, 1, 2)))
        return e

    def forward(self, points, weights, adj, mu, timesteps, edge_index=None):
        return self.dense_forward(points, weights, adj, mu, timesteps, edge_index)


if __name__ == '__main__':
    a = torch.tensor([[[0.11, 0.21, 0.31]],
                      [[-0.1, -0.2, -0.3]]])
    a = a.unsqueeze(1)
    print(a.shape)
    b = torch.tensor([1, 1, 1])
    b = b.repeat(2, 4, 4, 1)
    print(b.shape)
    print(a*b)
