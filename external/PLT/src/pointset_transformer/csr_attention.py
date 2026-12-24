"""Exact CSR local-attention kernels with an optional Triton implementation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .geometry import BatchedRaggedNeighborhood

try:  # Triton is supplied by CUDA-enabled PyTorch distributions.
    import triton
    import triton.language as tl
except (ImportError, ModuleNotFoundError):  # pragma: no cover - platform dependent
    triton = None
    tl = None


@dataclass
class CSRFlopCount:
    """Matmul-equivalent work executed by fused kernels, including replay."""

    forward: int = 0
    backward: int = 0

    @property
    def total(self) -> int:
        return self.forward + self.backward


# Process-wide so checkpoint replay and backward on autograd worker threads
# contribute to the same isolated profiling run.
_flop_count: CSRFlopCount | None = None


@contextmanager
def count_csr_flops():
    """Count executed QK/AV FLOPs that dispatcher profilers cannot observe.

    This excludes softmax/scalar work and counts a multiply-add as two FLOPs.
    Checkpoint recomputation is counted when it launches a forward kernel.
    The counter is process-wide and intended for isolated profiling without
    unrelated concurrent work.
    """

    global _flop_count
    count = CSRFlopCount()
    previous = _flop_count
    _flop_count = count
    try:
        yield count
    finally:
        _flop_count = previous


def triton_csr_attention_available() -> bool:
    """Return whether the optional fused CUDA implementation can be selected."""

    return triton is not None and torch.cuda.is_available()


def _reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    geometry: BatchedRaggedNeighborhood,
    bias: torch.Tensor,
    *,
    scale: float,
    normalization: str,
    dropout_p: float,
    training: bool,
) -> torch.Tensor:
    """Portable edge-only reference used for verification and fallback."""

    edge_queries = geometry.edge_queries.to(torch.long)
    edge_sources = geometry.source_indices.to(torch.long)
    lengths = (geometry.row_ptr[1:] - geometry.row_ptr[:-1]).to(torch.long)
    edge_bias = (
        bias
        if geometry.relative_indices is None
        else bias[geometry.relative_indices.to(torch.long)]
    )
    score = (
        query[edge_queries] * key[edge_sources]
    ).sum(dim=-1) * float(scale) + edge_bias
    if normalization == "softmax":
        weighted_score = score + geometry.log_weights[:, None]
        maxima = torch.segment_reduce(
            weighted_score.detach(), "max", lengths=lengths, axis=0
        )
        safe_maxima = torch.where(
            torch.isfinite(maxima), maxima, torch.zeros_like(maxima)
        )
        exponential = (weighted_score - safe_maxima[edge_queries]).exp()
        exponential = torch.where(
            torch.isfinite(weighted_score), exponential, torch.zeros_like(exponential)
        )
        denominator = torch.segment_reduce(
            exponential, "sum", lengths=lengths, axis=0
        )
        coefficient = exponential / denominator[edge_queries].clamp_min(
            torch.finfo(score.dtype).tiny
        )
    elif normalization == "integral":
        coefficient = torch.tanh(score) * geometry.log_weights[:, None].exp()
    else:  # defensive: callers validate this at module construction
        raise ValueError("normalization must be 'softmax' or 'integral'")
    coefficient = F.dropout(coefficient, p=dropout_p, training=training)
    messages = coefficient[..., None] * value[edge_sources]
    output = value.new_zeros(
        (query.shape[0], query.shape[1], value.shape[-1])
    )
    return output.index_add(0, edge_queries, messages)


if triton is not None:  # pragma: no branch - definitions depend on optional import

    @triton.jit
    def _csr_attention_forward_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        row_ptr,
        source_ptr,
        bias_ptr,
        bias_index_ptr,
        log_weight_ptr,
        output_ptr,
        lse_ptr,
        n_heads: tl.constexpr,
        qk_head_channels: tl.constexpr,
        value_head_channels: tl.constexpr,
        key_stride_row: tl.constexpr,
        key_stride_head: tl.constexpr,
        key_stride_channel: tl.constexpr,
        value_stride_row: tl.constexpr,
        value_stride_head: tl.constexpr,
        value_stride_channel: tl.constexpr,
        scale: tl.constexpr,
        BLOCK_EDGES: tl.constexpr,
        BLOCK_QK_CHANNELS: tl.constexpr,
        BLOCK_VALUE_CHANNELS: tl.constexpr,
        BIAS_IS_TABLE: tl.constexpr,
    ):
        # CSR indices fit in int32, but feature/bias/gradient address offsets
        # need int64 once index * stride exceeds 2**31. Widen BEFORE arithmetic.
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        edge_offsets = tl.arange(0, BLOCK_EDGES).to(tl.int64)
        qk_channel_offsets = tl.arange(0, BLOCK_QK_CHANNELS).to(tl.int64)
        value_channel_offsets = tl.arange(0, BLOCK_VALUE_CHANNELS).to(tl.int64)
        start = tl.load(row_ptr + row).to(tl.int64)
        stop = tl.load(row_ptr + row + 1).to(tl.int64)
        edges = start + edge_offsets
        edge_mask = edges < stop
        qk_channel_mask = qk_channel_offsets < qk_head_channels
        value_channel_mask = value_channel_offsets < value_head_channels
        sources = tl.load(source_ptr + edges, mask=edge_mask, other=0).to(tl.int64)

        query_offsets = (
            row * n_heads * qk_head_channels
            + head * qk_head_channels
            + qk_channel_offsets
        )
        query = tl.load(
            query_ptr + query_offsets, mask=qk_channel_mask, other=0.0
        ).to(tl.float32)
        key_offsets = (
            sources[:, None] * key_stride_row
            + head * key_stride_head
            + qk_channel_offsets[None, :] * key_stride_channel
        )
        qk_matrix_mask = edge_mask[:, None] & qk_channel_mask[None, :]
        key = tl.load(
            key_ptr + key_offsets, mask=qk_matrix_mask, other=0.0
        ).to(tl.float32)
        score = tl.sum(key * query[None, :], axis=1) * scale
        if BIAS_IS_TABLE:
            bias_rows = tl.load(
                bias_index_ptr + edges, mask=edge_mask, other=0
            ).to(tl.int64)
        else:
            bias_rows = edges
        score += tl.load(
            bias_ptr + bias_rows * n_heads + head,
            mask=edge_mask,
            other=0.0,
        ).to(tl.float32)
        score += tl.load(
            log_weight_ptr + edges, mask=edge_mask, other=0.0
        ).to(tl.float32)
        score = tl.where(edge_mask, score, -float("inf"))
        maximum = tl.max(score, axis=0)
        numerator = tl.exp(score - maximum)
        numerator = tl.where(edge_mask, numerator, 0.0)
        denominator = tl.sum(numerator, axis=0)
        probability = tl.where(
            denominator > 0.0, numerator / denominator, 0.0
        )

        value_offsets = (
            sources[:, None] * value_stride_row
            + head * value_stride_head
            + value_channel_offsets[None, :] * value_stride_channel
        )
        value_matrix_mask = (
            edge_mask[:, None] & value_channel_mask[None, :]
        )
        values = tl.load(
            value_ptr + value_offsets, mask=value_matrix_mask, other=0.0
        ).to(tl.float32)
        output = tl.sum(probability[:, None] * values, axis=0)
        has_edges = denominator > 0.0
        output = tl.where(has_edges, output, 0.0)
        output_offsets = (
            row * n_heads * value_head_channels
            + head * value_head_channels
            + value_channel_offsets
        )
        tl.store(
            output_ptr + output_offsets,
            output,
            mask=value_channel_mask,
        )
        log_normalizer = maximum + tl.log(denominator)
        tl.store(
            lse_ptr + row * n_heads + head,
            tl.where(has_edges, log_normalizer, 0.0),
        )


    @triton.jit
    def _csr_attention_large_forward_kernel(
        query_ptr, key_ptr, value_ptr, row_ptr, source_ptr,
        bias_ptr, bias_index_ptr, log_weight_ptr, output_ptr, lse_ptr,
        n_heads: tl.constexpr,
        qk_head_channels: tl.constexpr,
        value_head_channels: tl.constexpr,
        key_stride_row: tl.constexpr,
        key_stride_head: tl.constexpr,
        key_stride_channel: tl.constexpr,
        value_stride_row: tl.constexpr,
        value_stride_head: tl.constexpr,
        value_stride_channel: tl.constexpr,
        scale: tl.constexpr,
        BLOCK_EDGES: tl.constexpr,
        BLOCK_QK_CHANNELS: tl.constexpr,
        BLOCK_VALUE_CHANNELS: tl.constexpr,
        BIAS_IS_TABLE: tl.constexpr,
    ):
        # Online softmax across fixed-size edge tiles. No degree-by-channel
        # tensor grows with the neighborhood cap, and no edge is dropped.
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        dq = tl.arange(0, BLOCK_QK_CHANNELS).to(tl.int64)
        dv = tl.arange(0, BLOCK_VALUE_CHANNELS).to(tl.int64)
        offsets = tl.arange(0, BLOCK_EDGES).to(tl.int64)
        query = tl.load(
            query_ptr + row * n_heads * qk_head_channels + head * qk_head_channels + dq,
            mask=dq < qk_head_channels, other=0.0,
        ).to(tl.float32)
        start = tl.load(row_ptr + row).to(tl.int64)
        stop = tl.load(row_ptr + row + 1).to(tl.int64)
        maximum = tl.full((), -float("inf"), tl.float32)
        denominator = tl.full((), 0.0, tl.float32)
        numerator = tl.full((BLOCK_VALUE_CHANNELS,), 0.0, tl.float32)
        for tile in range(start, stop, BLOCK_EDGES):
            edges = tile + offsets
            edge_mask = edges < stop
            sources = tl.load(source_ptr + edges, mask=edge_mask, other=0).to(tl.int64)
            keys = tl.load(
                key_ptr + sources[:, None] * key_stride_row + head * key_stride_head
                + dq[None, :] * key_stride_channel,
                mask=edge_mask[:, None] & (dq[None, :] < qk_head_channels), other=0.0,
            ).to(tl.float32)
            score = tl.sum(keys * query[None, :], axis=1) * scale
            if BIAS_IS_TABLE:
                bias_rows = tl.load(bias_index_ptr + edges, mask=edge_mask, other=0).to(tl.int64)
            else:
                bias_rows = edges
            score += tl.load(bias_ptr + bias_rows * n_heads + head,
                             mask=edge_mask, other=0.0).to(tl.float32)
            score += tl.load(log_weight_ptr + edges, mask=edge_mask, other=0.0).to(tl.float32)
            score = tl.where(edge_mask, score, -float("inf"))
            next_maximum = tl.maximum(maximum, tl.max(score, axis=0))
            # All-masked/zero-measure tiles leave the running state unchanged.
            safe_maximum = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
            correction = tl.exp(maximum - safe_maximum)
            exponential = tl.exp(score - safe_maximum)
            values = tl.load(
                value_ptr + sources[:, None] * value_stride_row + head * value_stride_head
                + dv[None, :] * value_stride_channel,
                mask=edge_mask[:, None] & (dv[None, :] < value_head_channels), other=0.0,
            ).to(tl.float32)
            numerator = numerator * correction + tl.sum(exponential[:, None] * values, axis=0)
            denominator = denominator * correction + tl.sum(exponential, axis=0)
            maximum = next_maximum
        output = tl.where(denominator > 0.0, numerator / denominator, 0.0)
        tl.store(
            output_ptr + row * n_heads * value_head_channels + head * value_head_channels + dv,
            output, mask=dv < value_head_channels,
        )
        tl.store(lse_ptr + row * n_heads + head,
                 tl.where(denominator > 0.0, maximum + tl.log(denominator), 0.0))


    @triton.jit
    def _csr_attention_backward_kernel(
        query_ptr,
        key_ptr,
        value_ptr,
        row_ptr,
        source_ptr,
        bias_ptr,
        bias_index_ptr,
        log_weight_ptr,
        output_ptr,
        lse_ptr,
        grad_output_ptr,
        grad_query_ptr,
        grad_key_ptr,
        grad_value_ptr,
        grad_bias_ptr,
        grad_log_weight_ptr,
        n_heads: tl.constexpr,
        qk_head_channels: tl.constexpr,
        value_head_channels: tl.constexpr,
        key_stride_row: tl.constexpr,
        key_stride_head: tl.constexpr,
        key_stride_channel: tl.constexpr,
        value_stride_row: tl.constexpr,
        value_stride_head: tl.constexpr,
        value_stride_channel: tl.constexpr,
        scale: tl.constexpr,
        BLOCK_EDGES: tl.constexpr,
        BLOCK_QK_CHANNELS: tl.constexpr,
        BLOCK_VALUE_CHANNELS: tl.constexpr,
        WRITE_LOG_WEIGHT_GRAD: tl.constexpr,
        BIAS_IS_TABLE: tl.constexpr,
        EDGE_TILES: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        edge_offsets = tl.arange(0, BLOCK_EDGES).to(tl.int64)
        qk_channel_offsets = tl.arange(0, BLOCK_QK_CHANNELS).to(tl.int64)
        value_channel_offsets = tl.arange(0, BLOCK_VALUE_CHANNELS).to(tl.int64)
        start = tl.load(row_ptr + row).to(tl.int64)
        stop = tl.load(row_ptr + row + 1).to(tl.int64)
        edges = start + tl.program_id(2).to(tl.int64) * BLOCK_EDGES + edge_offsets
        edge_mask = edges < stop
        qk_channel_mask = qk_channel_offsets < qk_head_channels
        value_channel_mask = value_channel_offsets < value_head_channels
        sources = tl.load(source_ptr + edges, mask=edge_mask, other=0).to(tl.int64)

        query_offsets = (
            row * n_heads * qk_head_channels
            + head * qk_head_channels
            + qk_channel_offsets
        )
        query = tl.load(
            query_ptr + query_offsets, mask=qk_channel_mask, other=0.0
        ).to(tl.float32)
        output_offsets = (
            row * n_heads * value_head_channels
            + head * value_head_channels
            + value_channel_offsets
        )
        output = tl.load(
            output_ptr + output_offsets,
            mask=value_channel_mask,
            other=0.0,
        ).to(tl.float32)
        grad_output = tl.load(
            grad_output_ptr + output_offsets,
            mask=value_channel_mask,
            other=0.0,
        ).to(tl.float32)
        key_offsets = (
            sources[:, None] * key_stride_row
            + head * key_stride_head
            + qk_channel_offsets[None, :] * key_stride_channel
        )
        qk_matrix_mask = edge_mask[:, None] & qk_channel_mask[None, :]
        key = tl.load(
            key_ptr + key_offsets, mask=qk_matrix_mask, other=0.0
        ).to(tl.float32)
        value_offsets = (
            sources[:, None] * value_stride_row
            + head * value_stride_head
            + value_channel_offsets[None, :] * value_stride_channel
        )
        value_matrix_mask = (
            edge_mask[:, None] & value_channel_mask[None, :]
        )
        value = tl.load(
            value_ptr + value_offsets,
            mask=value_matrix_mask,
            other=0.0,
        ).to(tl.float32)

        score = tl.sum(key * query[None, :], axis=1) * scale
        if BIAS_IS_TABLE:
            bias_rows = tl.load(
                bias_index_ptr + edges, mask=edge_mask, other=0
            ).to(tl.int64)
        else:
            bias_rows = edges
        score += tl.load(
            bias_ptr + bias_rows * n_heads + head,
            mask=edge_mask,
            other=0.0,
        ).to(tl.float32)
        score += tl.load(
            log_weight_ptr + edges, mask=edge_mask, other=0.0
        ).to(tl.float32)
        log_normalizer = tl.load(lse_ptr + row * n_heads + head)
        probability = tl.exp(score - log_normalizer)
        probability = tl.where(edge_mask, probability, 0.0)
        grad_probability = tl.sum(
            value * grad_output[None, :], axis=1
        )
        softmax_dot = tl.sum(grad_output * output, axis=0)
        grad_score = probability * (grad_probability - softmax_dot)

        grad_query = tl.sum(grad_score[:, None] * key, axis=0) * scale
        if EDGE_TILES > 1:
            tl.atomic_add(grad_query_ptr + query_offsets, grad_query, mask=qk_channel_mask)
        else:
            tl.store(grad_query_ptr + query_offsets, grad_query, mask=qk_channel_mask)
        if BIAS_IS_TABLE:
            tl.atomic_add(
                grad_bias_ptr + bias_rows * n_heads + head,
                grad_score,
                mask=edge_mask,
            )
        else:
            tl.store(
                grad_bias_ptr + edges * n_heads + head,
                grad_score,
                mask=edge_mask,
            )
        if WRITE_LOG_WEIGHT_GRAD:
            tl.atomic_add(
                grad_log_weight_ptr + edges,
                grad_score,
                mask=edge_mask,
            )
        tl.atomic_add(
            grad_key_ptr + sources[:, None] * n_heads * qk_head_channels
            + head * qk_head_channels + qk_channel_offsets[None, :],
            grad_score[:, None] * query[None, :] * scale,
            mask=qk_matrix_mask,
        )
        tl.atomic_add(
            grad_value_ptr + sources[:, None] * n_heads * value_head_channels
            + head * value_head_channels + value_channel_offsets[None, :],
            probability[:, None] * grad_output[None, :],
            mask=value_matrix_mask,
        )


class _TritonCSRAttention(torch.autograd.Function):
    """Autograd bridge for exact float32 CSR softmax attention."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        row_ptr: torch.Tensor,
        source_indices: torch.Tensor,
        bias: torch.Tensor,
        bias_indices: torch.Tensor,
        log_weights: torch.Tensor,
        scale: float,
        max_neighbors: int,
        bias_is_table: bool,
    ) -> torch.Tensor:
        if triton is None:  # pragma: no cover - guarded by dispatcher
            raise RuntimeError("Triton is not installed")
        n_rows, n_heads, qk_head_channels = query.shape
        value_head_channels = value.shape[-1]
        block_edges = triton.next_power_of_2(max(1, min(64, int(max_neighbors))))
        block_qk_channels = triton.next_power_of_2(qk_head_channels)
        block_value_channels = triton.next_power_of_2(value_head_channels)
        output = value.new_empty(
            (n_rows, n_heads, value_head_channels)
        )
        lse = torch.empty(
            (n_rows, n_heads), device=query.device, dtype=torch.float32
        )
        grid = (n_rows, n_heads)
        forward_kernel = (
            _csr_attention_forward_kernel if int(max_neighbors) <= 64
            else _csr_attention_large_forward_kernel
        )
        forward_kernel[grid](
            query,
            key,
            value,
            row_ptr,
            source_indices,
            bias,
            bias_indices,
            log_weights,
            output,
            lse,
            n_heads=n_heads,
            qk_head_channels=qk_head_channels,
            value_head_channels=value_head_channels,
            key_stride_row=key.stride(0),
            key_stride_head=key.stride(1),
            key_stride_channel=key.stride(2),
            value_stride_row=value.stride(0),
            value_stride_head=value.stride(1),
            value_stride_channel=value.stride(2),
            scale=float(scale),
            BLOCK_EDGES=block_edges,
            BLOCK_QK_CHANNELS=block_qk_channels,
            BLOCK_VALUE_CHANNELS=block_value_channels,
            BIAS_IS_TABLE=bool(bias_is_table),
            num_warps=4,
        )
        counter = _flop_count
        if counter is not None:
            counter.forward += 2 * source_indices.numel() * n_heads * (
                qk_head_channels + value_head_channels
            )
        ctx.save_for_backward(
            query,
            key,
            value,
            row_ptr,
            source_indices,
            bias,
            bias_indices,
            log_weights,
            output,
            lse,
        )
        ctx.scale = float(scale)
        ctx.max_neighbors = int(max_neighbors)
        ctx.bias_is_table = bool(bias_is_table)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if triton is None:  # pragma: no cover - guarded by dispatcher
            raise RuntimeError("Triton is not installed")
        (
            query,
            key,
            value,
            row_ptr,
            source_indices,
            bias,
            bias_indices,
            log_weights,
            output,
            lse,
        ) = ctx.saved_tensors
        n_rows, n_heads, qk_head_channels = query.shape
        value_head_channels = value.shape[-1]
        block_edges = triton.next_power_of_2(max(1, min(64, ctx.max_neighbors)))
        edge_tiles = max(1, triton.cdiv(ctx.max_neighbors, block_edges))
        block_qk_channels = triton.next_power_of_2(qk_head_channels)
        block_value_channels = triton.next_power_of_2(value_head_channels)
        grad_query = torch.zeros_like(query) if edge_tiles > 1 else torch.empty_like(query)
        # Inputs may be strided views of a combined KV projection. Return dense
        # gradients; autograd maps them back into that projection's layout.
        grad_key = torch.zeros_like(key, memory_format=torch.contiguous_format)
        grad_value = torch.zeros_like(value, memory_format=torch.contiguous_format)
        grad_bias = (
            torch.zeros_like(bias) if ctx.bias_is_table else torch.empty_like(bias)
        )
        need_log_weight_grad = ctx.needs_input_grad[7]
        grad_log_weights = (
            torch.zeros_like(log_weights) if need_log_weight_grad else log_weights
        )
        grid = (n_rows, n_heads, edge_tiles)
        _csr_attention_backward_kernel[grid](
            query,
            key,
            value,
            row_ptr,
            source_indices,
            bias,
            bias_indices,
            log_weights,
            output,
            lse,
            grad_output.contiguous(),
            grad_query,
            grad_key,
            grad_value,
            grad_bias,
            grad_log_weights,
            n_heads=n_heads,
            qk_head_channels=qk_head_channels,
            value_head_channels=value_head_channels,
            key_stride_row=key.stride(0),
            key_stride_head=key.stride(1),
            key_stride_channel=key.stride(2),
            value_stride_row=value.stride(0),
            value_stride_head=value.stride(1),
            value_stride_channel=value.stride(2),
            scale=ctx.scale,
            BLOCK_EDGES=block_edges,
            BLOCK_QK_CHANNELS=block_qk_channels,
            BLOCK_VALUE_CHANNELS=block_value_channels,
            WRITE_LOG_WEIGHT_GRAD=need_log_weight_grad,
            BIAS_IS_TABLE=ctx.bias_is_table,
            EDGE_TILES=edge_tiles,
            num_warps=4,
        )
        counter = _flop_count
        if counter is not None:
            counter.backward += 4 * source_indices.numel() * n_heads * (
                qk_head_channels + value_head_channels
            )
        return (
            grad_query,
            grad_key,
            grad_value,
            None,
            None,
            grad_bias,
            None,
            grad_log_weights if need_log_weight_grad else None,
            None,
            None,
            None,
        )


def _can_use_triton(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    geometry: BatchedRaggedNeighborhood,
    bias: torch.Tensor,
    *,
    normalization: str,
    dropout_p: float,
) -> bool:
    return bool(
        triton is not None
        and query.is_cuda
        and key.is_cuda
        and value.is_cuda
        and query.dtype == torch.float32
        and key.dtype == torch.float32
        and value.dtype == torch.float32
        and bias.dtype == torch.float32
        and geometry.log_weights.dtype == torch.float32
        and normalization == "softmax"
        and dropout_p == 0.0
        and query.shape[-1] <= 128
        and value.shape[-1] <= 128
    )


def csr_weighted_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    geometry: BatchedRaggedNeighborhood,
    bias: torch.Tensor,
    *,
    scale: float,
    normalization: str,
    dropout_p: float,
    training: bool,
    prefer_fused: bool,
) -> tuple[torch.Tensor, str]:
    """Evaluate exact CSR attention and report the selected implementation."""

    expected_nodes = geometry.n_flat_queries
    if query.ndim != 3 or query.shape[0] != expected_nodes:
        raise ValueError("query must have shape [flattened queries, heads, channels]")
    if key.ndim != 3 or value.ndim != 3:
        raise ValueError("key and value must have rank-three shapes")
    if (
        key.shape[0] != geometry.n_flat_sources
        or value.shape[0] != geometry.n_flat_sources
    ):
        raise ValueError("key/value source count is inconsistent with CSR geometry")
    if query.shape[1:] != key.shape[1:]:
        raise ValueError("query and key head shapes must match")
    if value.shape[1] != query.shape[1]:
        raise ValueError("query, key, and value must use the same head count")
    bias_is_table = geometry.relative_indices is not None
    if bias.ndim != 2 or bias.shape[1] != query.shape[1]:
        raise ValueError("bias must contain one value per row and head")
    if not bias_is_table and bias.shape[0] != geometry.n_edges:
        raise ValueError("edge bias must contain one row per edge")
    if bias_is_table:
        assert geometry.relative_indices is not None
        if geometry.relative_indices.shape != (geometry.n_edges,):
            raise ValueError("relative_indices must contain one index per edge")
        bias_indices = geometry.relative_indices.to(torch.int32).contiguous()
    else:
        # The pointer is unused in the edge-bias Triton specialization.
        bias_indices = geometry.source_indices.to(torch.int32).contiguous()

    if prefer_fused and _can_use_triton(
        query,
        key,
        value,
        geometry,
        bias,
        normalization=normalization,
        dropout_p=dropout_p,
    ):
        output = _TritonCSRAttention.apply(
            query.contiguous(),
            key,
            value,
            geometry.row_ptr.to(torch.int32).contiguous(),
            geometry.source_indices.to(torch.int32).contiguous(),
            bias.contiguous(),
            bias_indices,
            geometry.log_weights.contiguous(),
            float(scale),
            int(geometry.max_neighbors),
            bias_is_table,
        )
        return output, "csr_fused"

    return (
        _reference_attention(
            query,
            key,
            value,
            geometry,
            bias,
            scale=scale,
            normalization=normalization,
            dropout_p=dropout_p,
            training=training,
        ),
        "csr_reference",
    )


__all__ = ["csr_weighted_attention", "triton_csr_attention_available", "count_csr_flops"]
