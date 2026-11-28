"""
Universal PDE Transformer with k-NN Unpooling (UPDET-KNN) - Clean Release Version.

This module provides the clean, production-ready implementation of UPDET-KNN
for steady-state and query-based 3D point cloud PDE simulations.

Architecture Highlights:
    - Position Encoding : Rotary Positional Embedding (RoPE) across spatial dimensions.
    - Self/Cross Attn   : FlashAttention (flash_attn_qkvpacked_func and flash_attn_func).
    - Hierarchy Pooling : Multi-head ball cross-attention down-pooling to centroids.
    - Hierarchy Unpooling: Coarse-to-fine k-NN cross-attention with relative position bias.
    - Parameter Mod     : Zero-initialized residual affine modulation (x + scale*x + shift)
                          conditioned on global physical simulation parameters.
    - Query Init        : Modulated Positional Embedding for sensor query coordinates.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

try:
    from omegaconf import ListConfig
except ImportError:
    ListConfig = None

try:
    from balltree import build_balltree_with_rotations
except ImportError:
    build_balltree_with_rotations = None

try:
    from flash_attn import flash_attn_func, flash_attn_qkvpacked_func
except ImportError:
    flash_attn_func = None
    flash_attn_qkvpacked_func = None


# =============================================================================
# Positional Embeddings
# =============================================================================

class ModulatedPositionalEmbedding(nn.Module):
    """
    Fourier-based spatial positional embedding with MLP modulation.

    Used to initialize arbitrary query tokens (e.g., surface and volume sensor
    coordinates) with coordinate-aware features modulated by a learned MLP.
    """

    def __init__(self, dim: int, spatial_dim: int = 3, max_seq_length: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.spatial_dim = spatial_dim

        max_dim_per_spatial_dim = dim // spatial_dim
        dim_per_spatial_dim = max_dim_per_spatial_dim & ~1
        self.dim_per_spatial_dim = dim_per_spatial_dim

        self.total_padding = dim - (dim_per_spatial_dim * spatial_dim)
        self.register_buffer("padding", torch.zeros(1, 1, self.total_padding))

        # Geometric frequency bands
        div_term = torch.exp(
            torch.arange(0, dim_per_spatial_dim, 2)
            * (-math.log(max_seq_length) / dim_per_spatial_dim)
        )
        self.register_buffer("div_term", div_term)

        # Modulation MLP predicting scale and shift for sine and cosine components
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim_per_spatial_dim * spatial_dim * 2),
        )

    def compute_embedding(
        self,
        pos: torch.Tensor,
        shift_sin: torch.Tensor | None = None,
        scale_sin: torch.Tensor | None = None,
        shift_cos: torch.Tensor | None = None,
        scale_cos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.autocast(device_type=str(pos.device).split(":")[0], enabled=False):
            pos = pos.float()
            sin_cos_arg = pos[..., None] @ self.div_term[None, ...]

            embedding = torch.zeros(
                (*sin_cos_arg.shape[:-1], self.dim_per_spatial_dim),
                device=sin_cos_arg.device,
                dtype=sin_cos_arg.dtype,
            )
            if (
                shift_sin is not None
                and scale_sin is not None
                and shift_cos is not None
                and scale_cos is not None
            ):
                embedding[..., 0::2] = scale_sin * torch.sin(sin_cos_arg + shift_sin)
                embedding[..., 1::2] = scale_cos * torch.cos(sin_cos_arg + shift_cos)
            else:
                embedding[..., 0::2] = torch.sin(sin_cos_arg)
                embedding[..., 1::2] = torch.cos(sin_cos_arg)

        embedding = rearrange(embedding, "b n spatial_dim d -> b n (spatial_dim d)")

        if self.total_padding > 0:
            embedding = torch.concat(
                [embedding, self.padding.expand(*embedding.shape[:-1], -1)],
                dim=-1,
            )

        return embedding

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        """
        Embed spatial coordinates into modulated feature vectors.

        Args:
            pos: (B, N, spatial_dim) point coordinates.
        Returns:
            (B, N, dim) modulated positional embeddings.
        """
        initial_embedding = self.compute_embedding(pos)
        shift_scale = self.mlp(initial_embedding)
        shift_sin, scale_sin, shift_cos, scale_cos = torch.unbind(
            rearrange(
                shift_scale,
                "b n (d shift_scale spatial_dim) -> b n spatial_dim d shift_scale",
                shift_scale=4,
                spatial_dim=self.spatial_dim,
            ),
            -1,
        )
        return self.compute_embedding(
            pos,
            shift_sin=shift_sin,
            scale_sin=scale_sin,
            shift_cos=shift_cos,
            scale_cos=scale_cos,
        )


class RotaryPositionalEmbedding(nn.Module):
    """
    Multi-dimensional Rotary Positional Embedding (RoPE).

    Encodes relative coordinates into the attention query and key vectors
    via complex plane rotations per spatial dimension.
    """

    def __init__(self, dim: int, spatial_dim: int = 3, max_seq_length: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, "dim must be even for rotary embeddings"

        max_dim_per_spatial_dim = dim // spatial_dim
        dim_per_spatial_dim = max_dim_per_spatial_dim & ~1
        self.total_padding = dim - (dim_per_spatial_dim * spatial_dim)
        self.register_buffer("padding", torch.zeros(1, 1, self.total_padding // 2))

        div_term = torch.exp(
            torch.arange(0, dim_per_spatial_dim, 2)
            * (-math.log(max_seq_length) / dim_per_spatial_dim)
        )
        self.register_buffer("div_term", div_term)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """
        Apply spatial rotary embedding to tensor x based on coordinates pos.

        Args:
            x: (B, H, N, D) or (B, N, H, D) query or key tensor.
            pos: (B, N, spatial_dim) point coordinates.
        Returns:
            Rotated tensor matching the shape and dtype of x.
        """
        with torch.autocast(device_type=str(pos.device).split(":")[0], enabled=False):
            pos = pos.float()
            theta = pos[..., None] @ self.div_term[None, ...]

        theta = rearrange(theta, "b n spatial_dim d -> b n (spatial_dim d)")
        theta = torch.concat([theta, self.padding.expand(*theta.shape[:-1], -1)], dim=-1)

        rotation = torch.polar(torch.ones_like(theta), theta)
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        embedded = torch.view_as_real(x_complex * rotation[:, None, ...]).flatten(3)
        return embedded.type_as(x)


# =============================================================================
# Modulation & Activation Utilities
# =============================================================================

def get_activation(activation_name: str) -> nn.Module:
    """Instantiate activation function by name."""
    activation_name = activation_name.lower()
    if activation_name == "gelu":
        return nn.GELU()
    if activation_name == "relu":
        return nn.ReLU()
    if activation_name == "silu":
        return nn.SiLU()
    if activation_name == "leaky_relu":
        return nn.LeakyReLU()
    raise ValueError(f"Unknown activation: {activation_name}")


class Modulator(nn.Module):
    """
    Adaptive affine modulation (scale and shift) conditioned on global physical parameters.

    Uses residual modulation with zero-initialization:
        y = x + scale * x + shift
    which initializes as an exact identity function, stabilizing early training dynamics.
    """

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        hidden_dim: int = 128,
        use_residual: bool = True,
        activation: str = "gelu",
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            get_activation(activation),
            nn.Linear(hidden_dim, dim * 2),
        )
        self.use_residual = use_residual
        if self.use_residual:
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        if params is None:
            raise ValueError("params must be provided when cond_dim > 0.")
        params = params.unsqueeze(1)
        scale, shift = torch.tensor_split(self.mlp(params), 2, dim=-1)
        if self.use_residual:
            return x + scale * x + shift
        return scale * x + shift


class SimulationParamModulatedMLP(nn.Module):
    """
    Feed-forward network modulated by physical simulation parameters (e.g. Reynolds number).
    Modulation is applied to the hidden activation after the first projection.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        out_dim: int,
        cond_dim: int,
        dropout: float = 0.1,
        use_residual: bool = True,
        activation: str = "gelu",
    ):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.linear1 = nn.Linear(dim, hidden_dim)
        self.non_linearity = get_activation(activation)
        self.linear2 = nn.Linear(hidden_dim, out_dim)
        self.modulator = Modulator(hidden_dim, cond_dim, use_residual=use_residual, activation=activation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        x = self.modulator(self.non_linearity(self.linear1(self.norm(x))), params)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x


class PlainMLP(nn.Module):
    """Standard feed-forward network when no external condition parameters are provided."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.linear1 = nn.Linear(dim, hidden_dim)
        self.non_linearity = get_activation(activation)
        self.linear2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, params: torch.Tensor | None = None) -> torch.Tensor:
        x = self.linear2(self.dropout(self.non_linearity(self.linear1(self.norm(x)))))
        x = self.dropout(x)
        return x


# =============================================================================
# Tree Partitioning & Geometry Helpers
# =============================================================================

@torch.no_grad()
def prepare_tree(
    pos: torch.Tensor,
    batch_idx: torch.Tensor,
    strides: list[int],
    ball_sizes: list[int],
    rotate: bool,
):
    """
    Construct hierarchical ball tree groupings using the C++ balltree extension.
    Returns:
        tree_idx: Global index permutation ordering points into ball clusters.
        tree_mask: Boolean mask indicating valid non-padding points.
        tree_idx_rot: Rotated coordinate indices for alternating layers.
        tree_bwd_idx: Inverse permutation to restore original point ordering.
    """
    if build_balltree_with_rotations is None:
        raise ImportError("The balltree extension is required for UPDET ball partitioning.")
    tree_idx, tree_mask, tree_idx_rot = build_balltree_with_rotations(
        pos,
        batch_idx,
        strides,
        ball_sizes,
        rotate,
    )
    tree_mask = tree_mask.bool()
    tree_bwd_idx = torch.argsort(tree_idx[tree_mask])
    return tree_idx, tree_mask, tree_idx_rot, tree_bwd_idx


def compute_knn(database: torch.Tensor, queries: torch.Tensor, k: int) -> torch.Tensor:
    """
    Finds the k nearest neighbors in database for each point in queries.

    Args:
        database: (B, N_db, D) coarse parent centers.
        queries: (B, N_q, D) fine child points.
        k: int, number of neighbors.
    Returns:
        neighbor_idx: (B, N_q, k) indices in [0, N_db - 1] for each batch.
    """
    B, N_db, D = database.shape
    _, N_q, _ = queries.shape
    k = min(k, N_db)

    device = queries.device
    if device.type == "cuda":
        try:
            from torch_cluster import knn as tc_knn

            db_flat = database.reshape(-1, D)
            q_flat = queries.reshape(-1, D)
            batch_db = torch.arange(B, device=device).repeat_interleave(N_db)
            batch_q = torch.arange(B, device=device).repeat_interleave(N_q)
            edge_index = tc_knn(db_flat, q_flat, k=k, batch_x=batch_db, batch_y=batch_q)
            batch_offsets = (torch.arange(B, device=device) * N_db).view(B, 1, 1)
            neighbor_idx = edge_index[1].view(B, N_q, k) - batch_offsets
            return neighbor_idx
        except Exception:
            pass

    # Memory-efficient chunked Euclidean distance fallback
    chunk_size = 4096
    idx_list = []
    db_sq = (database ** 2).sum(dim=-1, keepdim=True).transpose(1, 2)
    for i in range(0, N_q, chunk_size):
        q_chunk = queries[:, i : i + chunk_size, :]
        q_sq = (q_chunk ** 2).sum(dim=-1, keepdim=True)
        dist_sq = q_sq - 2.0 * torch.bmm(q_chunk, database.transpose(1, 2)) + db_sq
        _, topk_idx = torch.topk(dist_sq, k=k, dim=-1, largest=False, sorted=False)
        idx_list.append(topk_idx)
    return torch.cat(idx_list, dim=1)


def to_level_list(value, name: str) -> list:
    """Ensure configuration parameter is a python list."""
    if isinstance(value, (list, tuple)) or (ListConfig is not None and isinstance(value, ListConfig)):
        if len(value) == 0:
            raise ValueError(f"{name} must contain at least one level.")
        return list(value)
    return [value]


def expand_level_list(value, name: str, num_levels: int) -> list:
    """Broadcast scalar configuration across all hierarchy levels."""
    values = to_level_list(value, name)
    if len(values) == 1 and num_levels > 1:
        values = values * num_levels
    if len(values) != num_levels:
        raise ValueError(f"{name} must have one entry or {num_levels} entries.")
    return values


def expand_transition_list(value, name: str, num_transitions: int) -> list:
    """Broadcast scalar configuration across all hierarchy transitions."""
    if num_transitions == 0:
        return []
    values = to_level_list(value, name)
    if len(values) == 1 and num_transitions > 1:
        values = values * num_transitions
    if len(values) != num_transitions:
        raise ValueError(f"{name} must have one entry or {num_transitions} entries.")
    return values


# =============================================================================
# Hierarchical Pooling & Unpooling (Cross-Attention + k-NN)
# =============================================================================

class BallCrossAttentionPooling(nn.Module):
    """
    Down-samples point clouds by pooling points in each ball into its centroid
    via multi-head cross-attention. Also pre-computes k-NN indices for coarse-to-fine
    unpooling.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        stride: int,
        spatial_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        k_neighbors: int = 4,
        pos_scaler: float = 1000.0,
    ):
        super().__init__()
        assert out_dim % num_heads == 0, "out_dim must be divisible by num_heads"
        self.stride = stride
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.k_neighbors = k_neighbors
        self.pos_scaler = pos_scaler

        self.norm_x = nn.LayerNorm(in_dim, eps=1e-6)
        self.q_pos = nn.Linear(spatial_dim, out_dim)
        self.k_pos = nn.Linear(spatial_dim, out_dim)
        self.v = nn.Linear(in_dim, out_dim)
        self.proj = nn.Linear(out_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm_out = nn.LayerNorm(out_dim, eps=1e-6)

    def forward(self, x: torch.Tensor, pos: torch.Tensor):
        """
        Down-pool points within stride-sized clusters to ball centroid queries.
        """
        B, N, D = pos.shape
        group_pos = rearrange(pos, "b (n s) d -> (b n) s d", s=self.stride)
        group_x = rearrange(x, "b (n s) c -> (b n) s c", s=self.stride)
        centers = group_pos.mean(dim=1)

        scale = getattr(self, "pos_scaler", 1000.0)
        q = rearrange(self.q_pos(centers / scale), "g (h d) -> g h 1 d", h=self.num_heads, d=self.head_dim)
        k = rearrange(self.k_pos(group_pos / scale), "g s (h d) -> g h s d", h=self.num_heads, d=self.head_dim)
        v = rearrange(self.v(self.norm_x(group_x)), "g s (h d) -> g h s d", h=self.num_heads, d=self.head_dim)

        if self.stride < 4:
            with sdpa_kernel(SDPBackend.MATH):
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    dropout_p=self.dropout.p if self.training else 0.0,
                )
        else:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout.p if self.training else 0.0,
            )

        out = rearrange(out, "g h 1 d -> g (h d)")
        out = self.norm_out(self.dropout(self.proj(out)))
        coarse_pos = centers.view(B, -1, D)
        coarse_x = out.view(B, -1, out.shape[-1])

        with torch.no_grad():
            knn_idx = compute_knn(coarse_pos, pos, self.k_neighbors)

        cache = {
            "skip_group_x": group_x,
            "group_pos": group_pos,
            "centers": centers,
            "knn_idx": knn_idx,
            "pos_scaler": scale,
        }
        return coarse_x, coarse_pos, cache


class BallCrossAttentionUnpooling(nn.Module):
    """
    Up-samples coarse point representations to finer resolution via
    k-NN cross-attention from fine point positions to coarse ball centers,
    incorporating relative position bias and skip connections.
    """

    def __init__(
        self,
        coarse_dim: int,
        fine_dim: int,
        stride: int,
        spatial_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        k_neighbors: int = 4,
        pos_scaler: float = 1000.0,
    ):
        super().__init__()
        assert fine_dim % num_heads == 0, "fine_dim must be divisible by num_heads"
        self.stride = stride
        self.num_heads = num_heads
        self.head_dim = fine_dim // num_heads
        self.k_neighbors = k_neighbors
        self.pos_scaler = pos_scaler
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_pos = nn.Linear(spatial_dim, fine_dim)
        self.k_pos = nn.Linear(spatial_dim, fine_dim)
        self.rel_pos_bias = nn.Linear(spatial_dim, num_heads)
        self.v = nn.Linear(coarse_dim, fine_dim)
        self.proj = nn.Linear(fine_dim, fine_dim)
        self.skip_proj = nn.Linear(fine_dim, fine_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm_coarse = nn.LayerNorm(coarse_dim, eps=1e-6)
        self.norm_out = nn.LayerNorm(fine_dim, eps=1e-6)

    def forward(self, coarse_x: torch.Tensor, cache: dict) -> torch.Tensor:
        """
        Unpool coarse features back to original finer points via k-NN cross-attention.
        """
        B, N_coarse, C = coarse_x.shape
        D = cache["centers"].shape[-1]

        fine_pos = cache["group_pos"].view(B, -1, D)
        N_fine = fine_pos.shape[1]
        coarse_pos = cache["centers"].view(B, N_coarse, D)

        knn_idx = cache.get("knn_idx", None)
        if knn_idx is None:
            with torch.no_grad():
                knn_idx = compute_knn(coarse_pos, fine_pos, self.k_neighbors)

        k = knn_idx.shape[-1]
        batch_offsets = (torch.arange(B, device=coarse_x.device) * N_coarse).view(B, 1, 1)
        knn_idx_flat = (knn_idx + batch_offsets).reshape(-1)

        coarse_normed = self.norm_coarse(coarse_x)
        neighbor_x = coarse_normed.reshape(B * N_coarse, C)[knn_idx_flat].view(B, N_fine, k, C)
        neighbor_pos = coarse_pos.reshape(B * N_coarse, D)[knn_idx_flat].view(B, N_fine, k, D)

        scale = cache.get("pos_scaler", getattr(self, "pos_scaler", 1000.0))
        fine_pos_unscaled = fine_pos / scale
        neighbor_pos_unscaled = neighbor_pos / scale
        rel_pos = fine_pos_unscaled.unsqueeze(2) - neighbor_pos_unscaled  # (B, N_fine, k, D) in physical units

        q = self.q_pos(fine_pos_unscaled).view(B, N_fine, 1, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        k_vec = self.k_pos(neighbor_pos_unscaled).view(B, N_fine, k, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v = self.v(neighbor_x).view(B, N_fine, k, self.num_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        scores = torch.matmul(q, k_vec.transpose(-1, -2)) * self.scale
        pos_bias = self.rel_pos_bias(rel_pos).permute(0, 1, 3, 2).unsqueeze(-2)
        scores = scores + pos_bias

        attn_weights = F.softmax(scores, dim=-1)
        if self.dropout.p > 0.0 and self.training:
            attn_weights = self.dropout(attn_weights)

        out = torch.matmul(attn_weights, v).squeeze(-2)
        out = out.permute(0, 1, 3, 2).reshape(B, N_fine, self.num_heads * self.head_dim)
        out = self.dropout(self.proj(out))

        skip = self.skip_proj(cache["skip_group_x"].view(B, N_fine, -1))
        group_x = self.norm_out(skip + out)
        return group_x


# =============================================================================
# Local Self-Attention within Balls (FlashAttention + RoPE)
# =============================================================================

class BallFlashAttention(nn.Module):
    """
    Local multi-head self-attention within partitioned balls using FlashAttention
    and Rotary Positional Embeddings (RoPE).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ball_size: int,
        spatial_dim: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.ball_size = ball_size

        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.rope = RotaryPositionalEmbedding(self.head_dim, spatial_dim)

    def _apply_rope(self, qkv: torch.Tensor, pos: torch.Tensor, ball_size: int) -> torch.Tensor:
        pos_balls = rearrange(pos, "b (n s) d -> (b n) s d", s=ball_size)
        q = rearrange(qkv[:, :, 0], "b n h d -> b h n d")
        k = rearrange(qkv[:, :, 1], "b n h d -> b h n d")
        v = qkv[:, :, 2]

        q = rearrange(self.rope(q, pos_balls), "b h n d -> b n h d")
        k = rearrange(self.rope(k, pos_balls), "b h n d -> b n h d")
        return torch.stack([q, k, v], dim=2)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, ball_size: int | None = None) -> torch.Tensor:
        if flash_attn_qkvpacked_func is None:
            raise ImportError("flash_attn is required for BallFlashAttention.")
        if not x.is_cuda:
            raise ValueError("BallFlashAttention requires CUDA tensors.")

        ball_size = self.ball_size if ball_size is None else ball_size
        B, N, D = pos.shape

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            qkv = rearrange(
                self.qkv(self.norm(x)),
                "b (n s) (three h d) -> (b n) s three h d",
                s=ball_size,
                three=3,
                h=self.num_heads,
                d=self.head_dim,
            )
            qkv = self._apply_rope(qkv, pos, ball_size)
            attn = flash_attn_qkvpacked_func(
                qkv.to(torch.bfloat16),
                dropout_p=self.dropout.p if self.training else 0.0,
            )
            attn = rearrange(attn, "(b n) s h d -> b (n s) (h d)", b=B)
            attn = self.dropout(self.proj(attn))

        return attn.to(x.dtype)


class BallTransformerBlock(nn.Module):
    """
    Transformer block processing ball-partitioned point cloud tokens.
    Supports alternating coordinate rotation permutations on odd layers.
    """

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        num_heads: int,
        ball_size: int,
        spatial_dim: int,
        dropout: float = 0.0,
        activation: str = "gelu",
        mlp_ratio: float = 2.0,
        rotate: bool = True,
    ):
        super().__init__()
        self.ball_size = ball_size
        self.rotate = rotate
        self.attention = BallFlashAttention(
            dim=dim,
            num_heads=num_heads,
            ball_size=ball_size,
            spatial_dim=spatial_dim,
            dropout=dropout,
        )

        hidden_dim = max(1, int(dim * mlp_ratio))
        if cond_dim > 0:
            self.mlp = SimulationParamModulatedMLP(
                dim=dim,
                hidden_dim=hidden_dim,
                out_dim=dim,
                cond_dim=cond_dim,
                dropout=dropout,
                use_residual=True,
                activation=activation,
            )
        else:
            self.mlp = PlainMLP(
                dim=dim,
                hidden_dim=hidden_dim,
                out_dim=dim,
                dropout=dropout,
                activation=activation,
            )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        params: torch.Tensor,
        tree_idx_rot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ball_size = min(self.ball_size, pos.shape[1])

        if tree_idx_rot is not None:
            B, N, C = x.shape
            D = pos.shape[-1]
            x_flat = x.view(-1, C)
            pos_flat = pos.view(-1, D)

            x_rot = x_flat[tree_idx_rot].view(B, N, C)
            pos_rot = pos_flat[tree_idx_rot].view(B, N, D)

            x_rot = x_rot + self.attention(x_rot, pos_rot, ball_size=ball_size)
            x_rot = x_rot + self.mlp(x_rot, params)

            idx_inv = torch.argsort(tree_idx_rot)
            return x_rot.view(-1, C)[idx_inv].view(B, N, C)

        x = x + self.attention(x, pos, ball_size=ball_size)
        x = x + self.mlp(x, params)
        return x


# =============================================================================
# Cross-Attention from Queries to Support Point Cloud
# =============================================================================

def random_support_subset(x: torch.Tensor, pos: torch.Tensor, percentage: float):
    """Optionally sub-sample support point cloud for query cross-attention during training."""
    B, N, _ = pos.shape
    percentage = float(percentage)
    if percentage >= 1.0:
        return x, pos

    M = max(1, min(N, int(N * percentage)))
    subset_idx = torch.rand(B, N, device=pos.device).argsort(dim=1)[:, :M]
    pos = pos.gather(1, subset_idx.unsqueeze(-1).expand(-1, -1, pos.shape[-1]))
    x = x.gather(1, subset_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    return x, pos


class PointCloudCrossAttention(nn.Module):
    """
    Cross-attention module querying geometry support features from arbitrary query coordinates
    using RoPE and FlashAttention.
    """

    def __init__(
        self,
        dim_q: int,
        dim_kv: int,
        out_dim: int,
        num_heads: int,
        spatial_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert out_dim % num_heads == 0, "out_dim must be divisible by num_heads"
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads

        self.norm_q = nn.LayerNorm(dim_q, eps=1e-6)
        self.norm_kv = nn.LayerNorm(dim_kv, eps=1e-6)
        self.q_proj = nn.Linear(dim_q, out_dim)
        self.kv_proj = nn.Linear(dim_kv, 2 * out_dim)
        self.out_proj = nn.Linear(out_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.rope = RotaryPositionalEmbedding(self.head_dim, spatial_dim)

    def _prepare_qkv(
        self,
        query_x: torch.Tensor,
        support_x: torch.Tensor,
        query_pos: torch.Tensor,
        support_pos: torch.Tensor,
    ):
        q = self.q_proj(self.norm_q(query_x))
        kv = self.kv_proj(self.norm_kv(support_x))
        k, v = torch.tensor_split(kv, 2, dim=-1)

        q = rearrange(q, "b n (h d) -> b h n d", h=self.num_heads, d=self.head_dim)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.num_heads, d=self.head_dim)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.num_heads, d=self.head_dim)

        q = self.rope(q, query_pos)
        k = self.rope(k, support_pos)
        return q, k, v

    def forward(
        self,
        query_x: torch.Tensor,
        support_x: torch.Tensor,
        query_pos: torch.Tensor,
        support_pos: torch.Tensor,
    ) -> torch.Tensor:
        if flash_attn_func is None:
            raise ImportError("flash_attn is required for PointCloudCrossAttention.")
        if not query_x.is_cuda:
            raise ValueError("PointCloudCrossAttention requires CUDA tensors.")

        q, k, v = self._prepare_qkv(query_x, support_x, query_pos, support_pos)

        q = rearrange(q, "b h n d -> b n h d").contiguous()
        k = rearrange(k, "b h n d -> b n h d").contiguous()
        v = rearrange(v, "b h n d -> b n h d").contiguous()

        orig_dtype = q.dtype
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = flash_attn_func(
                q.to(torch.bfloat16),
                k.to(torch.bfloat16),
                v.to(torch.bfloat16),
                dropout_p=self.dropout.p if self.training else 0.0,
                causal=False,
            )
        out = out.to(orig_dtype)
        out = rearrange(out, "b n h d -> b n (h d)")
        return self.dropout(self.out_proj(out))


class PointCloudQueryBlock(nn.Module):
    """Cross-attention query block updating query representations from geometry support points."""

    def __init__(
        self,
        dim_q: int,
        dim_kv: int,
        cond_dim: int,
        num_heads: int,
        spatial_dim: int,
        dropout: float = 0.0,
        activation: str = "gelu",
        query_percentage: float = 1.0,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        self.query_percentage = query_percentage
        self.attention = PointCloudCrossAttention(
            dim_q=dim_q,
            dim_kv=dim_kv,
            out_dim=dim_q,
            num_heads=num_heads,
            spatial_dim=spatial_dim,
            dropout=dropout,
        )

        hidden_dim = max(1, int(dim_q * mlp_ratio))
        if cond_dim > 0:
            self.mlp = SimulationParamModulatedMLP(
                dim=dim_q,
                hidden_dim=hidden_dim,
                out_dim=dim_q,
                cond_dim=cond_dim,
                dropout=dropout,
                use_residual=True,
                activation=activation,
            )
        else:
            self.mlp = PlainMLP(
                dim=dim_q,
                hidden_dim=hidden_dim,
                out_dim=dim_q,
                dropout=dropout,
                activation=activation,
            )

    def forward(
        self,
        query_x: torch.Tensor,
        support_x: torch.Tensor,
        query_pos: torch.Tensor,
        support_pos: torch.Tensor,
        params: torch.Tensor,
    ) -> torch.Tensor:
        support_x, support_pos = random_support_subset(support_x, support_pos, self.query_percentage)
        query_x = query_x + self.attention(query_x, support_x, query_pos, support_pos)
        query_x = query_x + self.mlp(query_x, params)
        return query_x


# =============================================================================
# Full Hierarchical UPDET-KNN Point Cloud Model
# =============================================================================

class PointCloudModel(nn.Module):
    """
    UPDET-KNN: Universal PDE Transformer with k-NN Unpooling for 3D Geometry and Field Simulation.

    This clean release implements the validated optimal architecture:
    - Multi-scale hierarchical U-Net architecture.
    - Ball tree partitioning with Rotary Positional Embedding (RoPE) and FlashAttention.
    - Ball Cross-Attention down-pooling to ball centroids.
    - Coarse-to-fine k-NN cross-attention unpooling with relative position bias.
    - Zero-initialized residual affine parameter modulation on all transformer blocks.
    - Modulated positional embeddings for query coordinate initialization.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dim: int | list[int],
        cond_dim: int = 0,
        num_layers: int | list[int] = 2,
        num_heads: int | list[int] = 4,
        spatial_dim: int = 3,
        dropout: float = 0.0,
        activation: str = "gelu",
        mlp_ratio: float = 2.0,
        ball_size: int | list[int] = 512,
        strides: list[int] | None = None,
        rotate: bool = True,
        use_checkpointing: bool = False,
        precision: str = "fp32",
        surface_channels: int = 0,
        volume_channels: int = 0,
        query_percentage: float | list[float] = 1.0,
        unpool_knn_k: int = 4,
        **kwargs,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.surface_channels = surface_channels
        self.volume_channels = volume_channels
        self.use_queries = (surface_channels + volume_channels) > 0
        self.cond_dim = cond_dim
        self.spatial_dim = spatial_dim
        self.dropout = dropout
        self.activation = activation
        self.mlp_ratio = mlp_ratio
        self.rotate = rotate
        self.use_checkpointing = use_checkpointing
        self.precision = precision
        self.unpool_knn_k = int(unpool_knn_k)
        self.pos_scaler = 1000.0  # Scale factor for Rotary Positional Embeddings

        # Hierarchy configuration
        self.dim_levels = to_level_list(dim, "dim")
        self.num_levels = len(self.dim_levels)
        self.num_layers_levels = expand_level_list(num_layers, "num_layers", self.num_levels)
        self.num_heads_levels = expand_level_list(num_heads, "num_heads", self.num_levels)
        self.ball_size_levels = expand_level_list(ball_size, "ball_size", self.num_levels)

        query_percentage = 1.0 if query_percentage is None else query_percentage
        self.query_percentage_levels = expand_level_list(query_percentage, "query_percentage", self.num_levels)
        self.strides = (
            expand_transition_list(strides, "strides", self.num_levels - 1)
            if strides is not None
            else list(self.ball_size_levels[:-1])
        )
        self.dim = self.dim_levels[0]
        self.query_num_heads = self.num_heads_levels[0]

        # Precision mode
        if precision == "bf16":
            self.autocast_dtype = torch.bfloat16
        elif precision == "fp16":
            self.autocast_dtype = torch.float16
        else:
            self.autocast_dtype = torch.float32

        # Support point input projection
        input_channels = spatial_dim if in_channels == 0 else in_channels
        output_channels = spatial_dim if out_channels == 0 else out_channels

        self.input_proj = nn.Sequential(
            nn.Linear(input_channels, self.dim_levels[0]),
            get_activation(activation),
            nn.Linear(self.dim_levels[0], self.dim_levels[0]),
        )

        # Modulated query positional encoder
        if self.use_queries:
            self.query_pos_encoder = ModulatedPositionalEmbedding(self.dim_levels[0], spatial_dim=spatial_dim)
        else:
            self.query_pos_encoder = None

        # Encoder blocks at each hierarchy level
        self.encoder_blocks = nn.ModuleList(
            [
                self._make_blocks(
                    dim_l=self.dim_levels[l],
                    num_layers_l=self.num_layers_levels[l],
                    num_heads_l=self.num_heads_levels[l],
                    ball_size_l=self.ball_size_levels[l],
                )
                for l in range(self.num_levels)
            ]
        )

        # Query encoder blocks
        if self.use_queries:
            self.query_encoder_blocks = nn.ModuleList(
                [
                    self._make_query_blocks(
                        support_dim_l=self.dim_levels[l],
                        num_layers_l=self.num_layers_levels[l],
                        query_percentage_l=self.query_percentage_levels[l],
                    )
                    for l in range(self.num_levels)
                ]
            )
        else:
            self.query_encoder_blocks = None

        # Hierarchy down/up transitions and decoder blocks
        self.down_transitions = nn.ModuleList()
        self.up_transitions = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.query_decoder_blocks = nn.ModuleList() if self.use_queries else None
        self.skip_merges = nn.ModuleList()

        for l in range(self.num_levels - 1):
            in_dim = self.dim_levels[l]
            out_dim = self.dim_levels[l + 1]
            stride = self.strides[l]

            # Cross-attention down-pooling and k-NN up-unpooling
            self.down_transitions.append(
                BallCrossAttentionPooling(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    stride=stride,
                    spatial_dim=spatial_dim,
                    num_heads=self.num_heads_levels[l + 1],
                    dropout=dropout,
                    k_neighbors=self.unpool_knn_k,
                    pos_scaler=self.pos_scaler,
                )
            )
            self.up_transitions.append(
                BallCrossAttentionUnpooling(
                    coarse_dim=out_dim,
                    fine_dim=in_dim,
                    stride=stride,
                    spatial_dim=spatial_dim,
                    num_heads=self.num_heads_levels[l],
                    dropout=dropout,
                    k_neighbors=self.unpool_knn_k,
                    pos_scaler=self.pos_scaler,
                )
            )

            # Decoder transformer blocks
            self.decoder_blocks.append(
                self._make_blocks(
                    dim_l=in_dim,
                    num_layers_l=self.num_layers_levels[l],
                    num_heads_l=self.num_heads_levels[l],
                    ball_size_l=self.ball_size_levels[l],
                )
            )

            # Query decoder blocks
            if self.use_queries:
                self.query_decoder_blocks.append(
                    self._make_query_blocks(
                        support_dim_l=in_dim,
                        num_layers_l=self.num_layers_levels[l],
                        query_percentage_l=self.query_percentage_levels[l],
                    )
                )

            # Skip connection fusion
            self.skip_merges.append(nn.Sequential(nn.Linear(2 * in_dim, in_dim), nn.LayerNorm(in_dim, eps=1e-6)))

        # Final projection heads
        self.output_proj = nn.Sequential(
            nn.LayerNorm(self.dim_levels[0], eps=1e-6),
            nn.Linear(self.dim_levels[0], self.dim_levels[0]),
            get_activation(activation),
            nn.Linear(self.dim, output_channels),
        )

        if self.use_queries:
            self.query_output_proj = nn.Sequential(
                nn.LayerNorm(self.dim_levels[0], eps=1e-6),
                nn.Linear(self.dim_levels[0], self.dim_levels[0]),
                get_activation(activation),
                nn.Linear(self.dim_levels[0], surface_channels + volume_channels),
            )
        else:
            self.query_output_proj = None

    def _make_blocks(self, dim_l: int, num_layers_l: int, num_heads_l: int, ball_size_l: int) -> nn.ModuleList:
        return nn.ModuleList(
            [
                BallTransformerBlock(
                    dim=dim_l,
                    cond_dim=self.cond_dim,
                    num_heads=num_heads_l,
                    ball_size=ball_size_l,
                    spatial_dim=self.spatial_dim,
                    dropout=self.dropout,
                    activation=self.activation,
                    mlp_ratio=self.mlp_ratio,
                    rotate=self.rotate,
                )
                for _ in range(num_layers_l)
            ]
        )

    def _make_query_blocks(self, support_dim_l: int, num_layers_l: int, query_percentage_l: float) -> nn.ModuleList:
        return nn.ModuleList(
            [
                PointCloudQueryBlock(
                    dim_q=self.dim_levels[0],
                    dim_kv=support_dim_l,
                    cond_dim=self.cond_dim,
                    num_heads=self.query_num_heads,
                    spatial_dim=self.spatial_dim,
                    dropout=self.dropout,
                    activation=self.activation,
                    query_percentage=query_percentage_l,
                    mlp_ratio=self.mlp_ratio,
                )
                for _ in range(num_layers_l)
            ]
        )

    def _run_level_blocks(
        self,
        blocks: nn.ModuleList,
        query_blocks: nn.ModuleList | None,
        x: torch.Tensor,
        pos: torch.Tensor,
        params: torch.Tensor,
        query_x: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
        tree_idx_rot: torch.Tensor | None = None,
    ):
        """Execute transformer blocks at a given hierarchy level for support and query tokens."""
        for i, block in enumerate(blocks):
            curr_tree_idx_rot = tree_idx_rot if (self.rotate and i % 2 == 1) else None

            if self.use_checkpointing and self.training:
                x = checkpoint(block, x, pos, params, curr_tree_idx_rot, use_reentrant=False)
            else:
                x = block(x, pos, params, curr_tree_idx_rot)

            if query_x is not None and query_blocks is not None:
                query_block = query_blocks[i]
                if self.use_checkpointing and self.training:
                    query_x = checkpoint(query_block, query_x, x, query_pos, pos, params, use_reentrant=False)
                else:
                    query_x = query_block(query_x, x, query_pos, pos, params)

        return x, query_x

    def _project_queries(
        self,
        out: torch.Tensor,
        query_x: torch.Tensor,
        surf_query_pos: torch.Tensor | None,
        vol_query_pos: torch.Tensor | None,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        """Map query latent representations to designated surface and volume target fields."""
        pred_query = self.query_output_proj(query_x)

        if surf_query_pos is not None and vol_query_pos is not None:
            num_surface_queries = surf_query_pos.shape[1]
            pred_surf = pred_query[:, :num_surface_queries, : self.surface_channels]
            pred_vol = pred_query[:, num_surface_queries:, self.surface_channels :]
        elif surf_query_pos is not None:
            pred_surf = pred_query[:, :, : self.surface_channels]
            pred_vol = torch.zeros(batch_size, 0, 0, device=device, dtype=dtype)
        else:
            pred_surf = torch.zeros(batch_size, 0, 0, device=device, dtype=dtype)
            pred_vol = pred_query[:, :, self.surface_channels :]

        return out, pred_surf, pred_vol

    def _inner_forward(
        self,
        pos: torch.Tensor,
        values: torch.Tensor | None = None,
        params: torch.Tensor | None = None,
        surf_query_pos: torch.Tensor | None = None,
        vol_query_pos: torch.Tensor | None = None,
    ):
        B, N, D = pos.shape

        if values is not None and values.shape[-1] > 0:
            if values.shape[-1] + D == self.input_proj[0].in_features:
                x = self.input_proj(torch.cat([pos, values], dim=-1))
            else:
                x = self.input_proj(values)
        else:
            x = self.input_proj(pos)

        # Scale coordinates for Rotary Positional Embeddings and frequency-based encodings
        pos = pos * self.pos_scaler

        # Organize query coordinates
        if not self.use_queries:
            query_pos = None
        elif surf_query_pos is not None and vol_query_pos is not None:
            query_pos = torch.cat([surf_query_pos, vol_query_pos], dim=1)
        elif surf_query_pos is not None:
            query_pos = surf_query_pos
        elif vol_query_pos is not None:
            query_pos = vol_query_pos
        else:
            query_pos = None

        # Modulated query initialization
        query_x = None
        if query_pos is not None:
            query_pos = query_pos * self.pos_scaler
            query_x = self.query_pos_encoder(query_pos)

        # -------------------------------------------------------------
        # 1) Build hierarchical ball tree partitioning
        # -------------------------------------------------------------
        flat_pos = pos.view(-1, D)
        batch_idx = torch.arange(B, device=pos.device).repeat_interleave(N)

        tree_idx, tree_mask, tree_idx_rot, tree_bwd_idx = prepare_tree(
            flat_pos, batch_idx, self.strides, self.ball_size_levels, self.rotate
        )

        # Permute points into local ball groupings
        x_flat = x.view(-1, x.shape[-1])[tree_idx]
        pos_flat = pos.view(-1, D)[tree_idx]

        current_x = x_flat.view(B, -1, x.shape[-1])
        current_pos = pos_flat.view(B, -1, D)

        # Single level case (flat transformer)
        if self.num_levels == 1:
            curr_rot = tree_idx_rot.pop(0) if tree_idx_rot else None
            current_x, query_x = self._run_level_blocks(
                self.encoder_blocks[0],
                self.query_encoder_blocks[0] if self.query_encoder_blocks is not None else None,
                current_x,
                current_pos,
                params,
                query_x,
                query_pos,
                tree_idx_rot=curr_rot,
            )

            current_x_flat = current_x.view(-1, current_x.shape[-1])
            valid_x = current_x_flat[tree_mask][tree_bwd_idx]
            current_x = valid_x.view(B, N, -1)

            out = self.output_proj(current_x)
            if query_x is not None:
                return self._project_queries(out, query_x, surf_query_pos, vol_query_pos, B, current_x.dtype, current_x.device)
            return out

        saved_x = []
        saved_pos = []
        transition_caches = []
        tree_rot_levels = []

        # -------------------------------------------------------------
        # 2) U-Net Encoder pass down the hierarchy
        # -------------------------------------------------------------
        for l in range(self.num_levels - 1):
            curr_rot = tree_idx_rot.pop(0) if tree_idx_rot else None
            tree_rot_levels.append(curr_rot)

            current_x, query_x = self._run_level_blocks(
                self.encoder_blocks[l],
                self.query_encoder_blocks[l] if self.query_encoder_blocks is not None else None,
                current_x,
                current_pos,
                params,
                query_x,
                query_pos,
                tree_idx_rot=curr_rot,
            )
            saved_x.append(current_x)
            saved_pos.append(current_pos)

            # Ball Cross-Attention pooling
            current_x, current_pos, cache = self.down_transitions[l](current_x, current_pos)
            transition_caches.append(cache)

        # Bottleneck level
        curr_rot = tree_idx_rot.pop(0) if tree_idx_rot else None
        tree_rot_levels.append(curr_rot)
        current_x, query_x = self._run_level_blocks(
            self.encoder_blocks[-1],
            self.query_encoder_blocks[-1] if self.query_encoder_blocks is not None else None,
            current_x,
            current_pos,
            params,
            query_x,
            query_pos,
            tree_idx_rot=curr_rot,
        )

        # -------------------------------------------------------------
        # 3) U-Net Decoder pass up the hierarchy
        # -------------------------------------------------------------
        for rev_i, l in enumerate(range(self.num_levels - 2, -1, -1)):
            current_x = self.up_transitions[l](current_x, transition_caches[l])
            current_pos = saved_pos[l]
            current_x = self.skip_merges[l](torch.cat([current_x, saved_x[l]], dim=-1))

            decoder_blocks = self.decoder_blocks[l]
            curr_rot = tree_rot_levels[l]

            current_x, query_x = self._run_level_blocks(
                decoder_blocks,
                self.query_decoder_blocks[l] if self.query_decoder_blocks is not None else None,
                current_x,
                current_pos,
                params,
                query_x,
                query_pos,
                tree_idx_rot=curr_rot,
            )

        # Restore original point cloud ordering
        current_x_flat = current_x.view(-1, current_x.shape[-1])
        valid_x = current_x_flat[tree_mask][tree_bwd_idx]
        current_x = valid_x.view(B, N, -1)

        out = self.output_proj(current_x)
        if query_x is not None:
            return self._project_queries(out, query_x, surf_query_pos, vol_query_pos, B, current_x.dtype, current_x.device)
        return out

    def forward(
        self,
        pos: torch.Tensor,
        values: torch.Tensor | None = None,
        params: torch.Tensor | None = None,
        surf_query_pos: torch.Tensor | None = None,
        vol_query_pos: torch.Tensor | None = None,
    ):
        """
        Forward pass with optional mixed-precision autocasting.

        Args:
            pos: (B, N, spatial_dim) point coordinates.
            values: (B, N, in_channels) point feature values.
            params: (B, cond_dim) global physical parameter context.
            surf_query_pos: (B, N_surf, spatial_dim) surface query coordinates.
            vol_query_pos: (B, N_vol, spatial_dim) volume query coordinates.
        Returns:
            out (or (out, pred_surf, pred_vol) if queries are used).
        """
        device_type = str(pos.device).split(":")[0]
        enabled = self.precision in ["fp16", "bf16"] and device_type != "cpu"

        with torch.autocast(device_type=device_type, dtype=self.autocast_dtype, enabled=enabled):
            return self._inner_forward(pos, values, params, surf_query_pos, vol_query_pos)