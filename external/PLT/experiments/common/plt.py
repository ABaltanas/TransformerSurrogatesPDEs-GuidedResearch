"""PLT model construction from benchmark configurations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from pointset_transformer import BoxDomain, PLT


def build_plt(
    model_config: Mapping[str, Any],
    *,
    domain: BoxDomain | None = None,
    condition_encoder: nn.Module | None = None,
) -> PLT:
    """Build PLT while leaving geometry and benchmark semantics to adapters."""

    if str(model_config["name"]).upper() not in {"PLT", "PLT_LIT"}:
        raise ValueError("The canonical factory only builds PLT")
    if (model_config.get("source_processing") != "center_compress"
            or model_config.get("decoder_source_mode") != "centers"):
        raise ValueError(
            "PLT experiment configurations must explicitly set "
            "source_processing='center_compress' and decoder_source_mode='centers'"
        )
    spatial_dim = int(model_config["spatial_dim"])
    source_execution = str(model_config.get("source_execution", "full")).lower()
    if source_execution not in {"full", "active_compact"}:
        raise ValueError(
            "model.source_execution must be 'full' or 'active_compact'"
        )
    execution_options = {}
    if source_execution == "active_compact":
        execution_options = {
            key: model_config[key]
            for key in (
                "checkpoint_source_blocks", "checkpoint_decoder",
                "decoder_chunk_size", "compact_decoder_sources", "decoder_order",
            )
            if key in model_config
        }
    return PLT(
        source_execution=source_execution,
        source_channels=int(model_config["source_channels"]),
        out_channels=int(model_config["out_channels"]),
        spatial_dim=spatial_dim,
        hidden_channels=int(model_config["hidden_channels"]),
        layers=int(model_config["layers"]),
        source_layers=int(model_config.get("source_layers", 0)),
        source_processing=str(model_config.get("source_processing", "center_compress")),
        decoder_source_mode=str(model_config.get("decoder_source_mode", "centers")),
        heads=int(model_config["heads"]),
        qk_channels=int(model_config["qk_channels"]),
        radius=float(model_config["radius"]),
        max_neighbors=model_config["max_neighbors"],
        global_tokens=int(model_config["global_tokens"]),
        global_every=int(model_config["global_every"]),
        global_weighting=str(model_config["global_weighting"]),
        mlp_ratio=float(model_config["mlp_ratio"]),
        relative_hidden_channels=int(model_config["relative_hidden_channels"]),
        dropout=float(model_config["dropout"]),
        attention_normalization=str(model_config["attention_normalization"]),
        attention_backend=str(model_config["attention_backend"]),
        domain=(BoxDomain.unit(spatial_dim, periodic=False) if domain is None else domain),
        volume_estimator=str(model_config["volume_estimator"]),
        cutoff_power=model_config["cutoff_power"],
        position_encoding=str(model_config.get("position_encoding", "none")),
        position_encoding_scale=float(
            model_config.get("position_encoding_scale", 200.0)
        ),
        position_encoding_max_wavelength=float(
            model_config.get("position_encoding_max_wavelength", 10_000.0)
        ),
        conditioning=str(model_config.get("conditioning", "none")),
        condition_embedding_dim=model_config.get("condition_embedding_dim"),
        condition_encoder=condition_encoder,
        **execution_options,
    )


__all__ = ["build_plt"]
