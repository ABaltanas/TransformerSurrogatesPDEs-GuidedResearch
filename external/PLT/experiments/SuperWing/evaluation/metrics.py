"""Full-field metrics following the released AeroJEPA SuperWing evaluator.

Reference: NVIDIA/physicsnemo, examples/cfd/external_aerodynamics/aerojepa/
src/postprocessing/superwing_metrics.py. Ratios are not percentages. GT Max
is max(abs(target)), independently per case/channel. Statistics use ddof=0.
Inputs use the [batch, points, channels] layout.
"""

from __future__ import annotations

import torch


FIELD_METRICS = (
    "rel_l2", "rel_l1", "rmse_over_gtmax", "mae_over_gtmax", "rmse", "mae",
)


def field_metrics(prediction, target, *, scale_factors=None, eps=1e-12):
    """Return CPU float64 [cases, channels] metrics in declared target units."""
    if prediction.shape != target.shape or target.ndim != 3 or not target.shape[1]:
        raise ValueError("Expected matching nonempty [cases, points, channels] fields")
    prediction = prediction.detach().to(device="cpu", dtype=torch.float64)
    target = target.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise FloatingPointError("Cannot score non-finite fields")
    if scale_factors is not None:
        scales = torch.as_tensor(scale_factors, dtype=torch.float64)
        if scales.shape != (target.shape[-1],) or not torch.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Expected one positive finite scale per channel")
        prediction, target = prediction / scales, target / scales
    difference = prediction - target
    squared = difference.square().sum(dim=1)
    absolute = difference.abs().sum(dim=1)
    rmse = (squared / target.shape[1]).sqrt()
    mae = absolute / target.shape[1]
    gtmax = target.abs().amax(dim=1).clamp_min(eps)
    return {
        "rel_l2": squared.sqrt() / target.square().sum(dim=1).sqrt().clamp_min(eps),
        "rel_l1": absolute / target.abs().sum(dim=1).clamp_min(eps),
        "rmse_over_gtmax": rmse / gtmax,
        "mae_over_gtmax": mae / gtmax,
        "rmse": rmse,
        "mae": mae,
        "mae_over_range": mae / (target.amax(dim=1) - target.amin(dim=1)).clamp_min(eps),
    }


def statistics(values):
    values = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    if not values.numel() or not torch.isfinite(values).all():
        raise ValueError("Statistics require finite, nonempty values")
    return {"mean": values.mean().item(), "median": values.quantile(0.5).item(),
            "std": values.std(correction=0).item(), "min": values.min().item(),
            "max": values.max().item()}


def summarize(metrics, channel_names):
    return {channel: {key: statistics(value[:, i]) for key, value in metrics.items()}
            for i, channel in enumerate(channel_names)}


def prediction_agreement(reference, actual, *, atol, rtol):
    """Pointwise tolerance check plus differences, independently per channel."""
    if reference.shape != actual.shape or reference.ndim != 3:
        raise ValueError("Prediction shapes differ")
    reference = reference.detach().to(device="cpu", dtype=torch.float64)
    actual = actual.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(reference).all() or not torch.isfinite(actual).all():
        raise FloatingPointError("Non-finite predictions in agreement check")
    delta = actual - reference
    failed = delta.abs() > atol + rtol * reference.abs()
    return {
        "max_absolute_difference": delta.abs().amax(dim=1),
        "relative_l2_difference": delta.square().sum(dim=1).sqrt()
        / reference.square().sum(dim=1).sqrt().clamp_min(1e-12),
        "failed_values": failed.sum(dim=1),
    }
