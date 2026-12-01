"""SDPA-compatible attention subclasses for uPDEt-KNN on pre-Ampere GPUs and CPU.

Provides drop-in subclasses of ``BallFlashAttention`` and
``PointCloudCrossAttention`` from ``external/updet/updet.py`` that replace
FlashAttention + forced bfloat16 with
``torch.nn.functional.scaled_dot_product_attention`` in the active tensor dtype
while preserving exact ``state_dict`` compatibility.
"""

from typing import Optional

from einops import rearrange
import torch
import torch.nn.functional as F

from updet import BallFlashAttention, PointCloudCrossAttention


class BallSDPAAttention(BallFlashAttention):
    """Drop-in subclass of BallFlashAttention using PyTorch SDPA.

    Inherits all child layers (``norm``, ``qkv``, ``proj``, ``dropout``,
    ``rope``), initialization, and ``_apply_rope`` from ``BallFlashAttention``
    without modification, overriding only ``forward`` so local ball
    self-attention executes on pre-Ampere GPUs (e.g., Pascal SM 6.1) and CPU.
    """

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        ball_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute local ball self-attention with RoPE via PyTorch SDPA.

        Parameters
        ----------
        x : torch.Tensor
            Input point features of shape ``(B, N, dim)``.
        pos : torch.Tensor
            Point coordinates of shape ``(B, N, spatial_dim)``.
        ball_size : Optional[int], default=None
            Optional override for local ball partition size.

        Returns
        -------
        torch.Tensor
            Output features of shape ``(B, N, dim)`` matching ``x.dtype``.
        """
        resolved_ball_size = self.ball_size if ball_size is None else ball_size
        batch_size = pos.shape[0]

        qkv = rearrange(
            self.qkv(self.norm(x)),
            "b (n s) (three h d) -> (b n) s three h d",
            s=resolved_ball_size,
            three=3,
            h=self.num_heads,
            d=self.head_dim,
        )
        qkv = self._apply_rope(qkv, pos, resolved_ball_size)

        q = rearrange(qkv[:, :, 0], "g s h d -> g h s d")
        k = rearrange(qkv[:, :, 1], "g s h d -> g h s d")
        v = rearrange(qkv[:, :, 2], "g s h d -> g h s d")

        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )
        attn = rearrange(attn, "(b n) h s d -> b (n s) (h d)", b=batch_size)
        attn = self.dropout(self.proj(attn))
        return attn.to(x.dtype)


class PointCloudCrossSDPAAttention(PointCloudCrossAttention):
    """Drop-in subclass of PointCloudCrossAttention using PyTorch SDPA.

    Inherits all child layers (``norm_q``, ``norm_kv``, ``q_proj``,
    ``kv_proj``, ``out_proj``, ``dropout``, ``rope``), initialization, and
    ``_prepare_qkv`` from ``PointCloudCrossAttention`` without modification,
    overriding only ``forward`` so query-to-support cross-attention executes on
    pre-Ampere GPUs (e.g., Pascal SM 6.1) and CPU.
    """

    def forward(
        self,
        query_x: torch.Tensor,
        support_x: torch.Tensor,
        query_pos: torch.Tensor,
        support_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Compute query-to-support cross-attention with RoPE via PyTorch SDPA.

        Parameters
        ----------
        query_x : torch.Tensor
            Query token features of shape ``(B, N_q, dim_q)``.
        support_x : torch.Tensor
            Support point cloud features of shape ``(B, N_s, dim_kv)``.
        query_pos : torch.Tensor
            Query coordinates of shape ``(B, N_q, spatial_dim)``.
        support_pos : torch.Tensor
            Support coordinates of shape ``(B, N_s, spatial_dim)``.

        Returns
        -------
        torch.Tensor
            Updated query features of shape ``(B, N_q, out_dim)``.
        """
        q, k, v = self._prepare_qkv(query_x, support_x, query_pos, support_pos)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.dropout(self.out_proj(out))
