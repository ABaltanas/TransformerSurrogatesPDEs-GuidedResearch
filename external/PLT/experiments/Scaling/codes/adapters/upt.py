"""UPT scaling adapter built from pinned upstream components.

The adapter composes ``CfdPool``, conditioning, and kappamodules attention
blocks without importing the upstream training framework.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

import torch
from kappamodules.functional.pos_embed import get_sincos_1d_from_seqlen
from kappamodules.init import init_xavier_uniform_zero_bias
from kappamodules.layers import ContinuousSincosEmbed, LinearProjection
from kappamodules.transformer import (
    DitBlock,
    DitPerceiverBlock,
    DitPerceiverPoolingBlock,
    PerceiverBlock,
    PerceiverPoolingBlock,
    PrenormBlock,
)
from kappamodules.vit import VitBlock
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..config import REPOSITORY_ROOT
from .base import ProfileAdapter, ProfileBatch
from .geometry import upt_edges


class _Conditioner(nn.Module):
    """Published UPT timestep-plus-velocity conditioner for the scale profile."""

    def __init__(self, settings: dict[str, Any]) -> None:
        super().__init__()
        embedding_dim = int(settings["condition_embedding_channels"])
        condition_dim = int(settings["condition_channels"])
        self.register_buffer(
            "timestep_embedding",
            get_sincos_1d_from_seqlen(seqlen=1, dim=embedding_dim),
        )
        self.velocity_embedding = ContinuousSincosEmbed(dim=embedding_dim, ndim=1)
        self.timestep_mlp = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, condition_dim),
            nn.GELU(),
        )
        self.velocity_mlp = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, condition_dim),
            nn.GELU(),
        )
        self.apply(init_xavier_uniform_zero_bias)

    def forward(
        self, batch_size: int, *, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        timestep = self.timestep_embedding[0].to(device=device, dtype=dtype)
        timestep = timestep[None].expand(batch_size, -1)
        velocity = torch.zeros((batch_size, 1), device=device, dtype=dtype)
        velocity = self.velocity_embedding(velocity)
        return self.timestep_mlp(timestep) + self.velocity_mlp(velocity)


class _Encoder(nn.Module):
    def __init__(self, input_channels: int, settings: dict[str, Any]) -> None:
        super().__init__()
        root = REPOSITORY_ROOT / "third_party/UPT/src"
        if not root.is_dir():
            raise FileNotFoundError(root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        cfd_pool = importlib.import_module("modules.gno.cfd_pool").CfdPool
        gnn_dim = int(settings.get("gnn_channels", settings["encoder_channels"]))
        encoder_dim = int(settings["encoder_channels"])
        latent_dim = int(settings["latent_channels"])
        condition_dim = settings.get("condition_channels")
        self.mesh_embed = cfd_pool(input_dim=input_channels, hidden_dim=gnn_dim)
        self.encoder_projection = LinearProjection(gnn_dim, encoder_dim)
        block_type = PrenormBlock if condition_dim is None else DitBlock
        block_kwargs = (
            {} if condition_dim is None else {"cond_dim": int(condition_dim)}
        )
        self.blocks = nn.ModuleList(
            block_type(
                dim=encoder_dim,
                num_heads=int(settings["encoder_heads"]),
                drop_path=0.0,
                init_weights="xavier_uniform",
                **block_kwargs,
            )
            for _ in range(int(settings["encoder_layers"]))
        )
        self.perceiver_projection = LinearProjection(encoder_dim, latent_dim)
        if condition_dim is None:
            self.perceiver = PerceiverPoolingBlock(
                dim=latent_dim,
                num_heads=int(settings["latent_heads"]),
                num_query_tokens=int(settings["latent_tokens"]),
                perceiver_kwargs={"init_weights": "xavier_uniform"},
            )
        else:
            self.perceiver = DitPerceiverPoolingBlock(
                dim=latent_dim,
                num_heads=int(settings["latent_heads"]),
                num_query_tokens=int(settings["latent_tokens"]),
                perceiver_kwargs={
                    "cond_dim": int(condition_dim),
                    "init_weights": "xavier_uniform",
                },
            )

    def forward(
        self,
        values: torch.Tensor,
        coordinates: torch.Tensor,
        edges: torch.Tensor,
        batch_indices: torch.Tensor,
        condition: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden = self.mesh_embed(
            values,
            mesh_pos=coordinates,
            mesh_edges=edges,
            batch_idx=batch_indices,
        )
        hidden = self.encoder_projection(hidden)
        for block in self.blocks:
            hidden = (
                block(hidden) if condition is None else block(hidden, cond=condition)
            )
        hidden = self.perceiver_projection(hidden)
        if condition is None:
            return self.perceiver(kv=hidden)
        return self.perceiver(kv=hidden, cond=condition)


class _Latent(nn.Module):
    def __init__(self, settings: dict[str, Any]) -> None:
        super().__init__()
        channels = int(settings["latent_channels"])
        condition_dim = settings.get("condition_channels")
        self.input_projection = LinearProjection(channels, channels)
        block_type = PrenormBlock if condition_dim is None else DitBlock
        block_kwargs = (
            {} if condition_dim is None else {"cond_dim": int(condition_dim)}
        )
        self.blocks = nn.ModuleList(
            block_type(
                dim=channels,
                num_heads=int(settings["latent_heads"]),
                drop_path=0.0,
                init_weights="xavier_uniform",
                **block_kwargs,
            )
            for _ in range(int(settings["latent_layers"]))
        )

    def forward(
        self, hidden: torch.Tensor, condition: torch.Tensor | None
    ) -> torch.Tensor:
        hidden = self.input_projection(hidden)
        for block in self.blocks:
            hidden = (
                block(hidden) if condition is None else block(hidden, cond=condition)
            )
        return hidden


class _Decoder(nn.Module):
    def __init__(self, output_channels: int, settings: dict[str, Any]) -> None:
        super().__init__()
        latent_dim = int(settings["latent_channels"])
        decoder_dim = int(settings["decoder_channels"])
        condition_dim = settings.get("condition_channels")
        self.input_projection = LinearProjection(latent_dim, latent_dim)
        block_type = VitBlock if condition_dim is None else DitBlock
        block_kwargs = (
            {} if condition_dim is None else {"cond_dim": int(condition_dim)}
        )
        self.blocks = nn.ModuleList(
            block_type(
                dim=latent_dim,
                num_heads=int(settings["latent_heads"]),
                drop_path=0.0,
                init_weights="xavier_uniform",
                **block_kwargs,
            )
            for _ in range(int(settings["decoder_layers"]))
        )
        self.position_embedding = ContinuousSincosEmbed(dim=decoder_dim, ndim=2)
        self.query_mlp = nn.Sequential(
            LinearProjection(decoder_dim, 4 * decoder_dim),
            nn.GELU(),
            LinearProjection(4 * decoder_dim, 4 * decoder_dim),
            nn.GELU(),
            LinearProjection(4 * decoder_dim, decoder_dim),
        )
        self.perceiver_projection = LinearProjection(latent_dim, decoder_dim)
        if condition_dim is None:
            self.perceiver = PerceiverBlock(
                dim=decoder_dim,
                num_heads=int(settings["decoder_heads"]),
                init_weights="xavier_uniform",
            )
        else:
            self.perceiver = DitPerceiverBlock(
                dim=decoder_dim,
                num_heads=int(settings["decoder_heads"]),
                cond_dim=int(condition_dim),
                init_weights="xavier_uniform",
            )
        self.norm = nn.LayerNorm(decoder_dim, eps=1.0e-6)
        self.prediction = LinearProjection(decoder_dim, output_channels)

    def forward(
        self,
        hidden: torch.Tensor,
        query_coordinates: torch.Tensor,
        condition: torch.Tensor | None,
    ) -> torch.Tensor:
        hidden = self.input_projection(hidden)
        for block in self.blocks:
            hidden = (
                block(hidden) if condition is None else block(hidden, cond=condition)
            )
        query = self.query_mlp(self.position_embedding(query_coordinates))
        hidden = self.perceiver_projection(hidden)
        if condition is None:
            decoded = self.perceiver(q=query, kv=hidden)
        else:
            decoded = self.perceiver(q=query, kv=hidden, cond=condition)
        return self.prediction(self.norm(decoded))


class UPTAdapter(ProfileAdapter):
    implementation = "UPT architecture; upstream ml-jku/UPT@f148ef18 blocks"

    def __init__(self, profile: dict[str, Any], settings: dict[str, Any]) -> None:
        super().__init__()
        self.supernodes = int(settings["supernodes"])
        self.latent_tokens = int(settings["latent_tokens"])
        self.latent_channels = int(settings["latent_channels"])
        self.activation_checkpointing = settings.get("activation_checkpointing", False)
        if not isinstance(self.activation_checkpointing, bool):
            raise ValueError("UPT activation_checkpointing must be a boolean")
        self.conditioner = (
            _Conditioner(settings)
            if settings.get("condition_channels") is not None
            else None
        )
        self.encoder = _Encoder(int(profile["input_channels"]), settings)
        self.latent = _Latent(settings)
        self.decoder = _Decoder(int(profile["output_channels"]), settings)

    def forward(self, batch: ProfileBatch) -> torch.Tensor:
        device = batch.source_coordinates.device
        edges = upt_edges(batch, self.supernodes)
        batch_indices = torch.zeros(batch.points, dtype=torch.long, device=device)
        condition = (
            None
            if self.conditioner is None
            else self.conditioner(
                batch.source_values.shape[0],
                device=device,
                dtype=batch.source_values.dtype,
            )
        )
        run = (
            self._checkpoint_stage if self.activation_checkpointing
            and self.training and torch.is_grad_enabled() else lambda module, *args: module(*args)
        )
        hidden = run(
            self.encoder,
            batch.source_values[0],
            batch.source_coordinates[0],
            edges,
            batch_indices,
            condition,
        )
        hidden = run(self.latent, hidden, condition)
        query_coordinates = batch.source_coordinates[:, batch.query_indices[0]]
        return run(self.decoder, hidden, query_coordinates, condition)

    @staticmethod
    def _checkpoint_stage(module, *args):
        return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=True)

    def profile_metadata(self, batch: ProfileBatch) -> dict[str, Any]:
        return {
            **super().profile_metadata(batch),
            "supernodes": self.supernodes,
            "latent_tokens": self.latent_tokens,
            "conditioned": self.conditioner is not None,
            "activation_checkpointing": self.activation_checkpointing,
            "checkpoint_policy": "encoder_latent_decoder_stages" if self.activation_checkpointing else "disabled",
            "learned_latent_query_parameters": self.latent_tokens * self.latent_channels,
            "encoder_edges": self.supernodes
            * int(batch.upt_neighbors.shape[-1]),
            "queries": batch.queries,
        }


__all__ = ["UPTAdapter"]
