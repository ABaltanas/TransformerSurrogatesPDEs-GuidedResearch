"""PLT scaling adapter with fine-source and retained-center graphs."""
from __future__ import annotations

import torch

from pointset_transformer import BoxDomain, Neighborhood, PLT
from pointset_transformer.geometry import neighborhood_to_batched_csr
from .base import ProfileAdapter


def _geometry(queries, sources, neighbors, weights, radius):
    relative = (sources[:, neighbors[0]] - queries[:, :, None]) / float(radius)
    distance = relative.norm(dim=-1)
    valid = distance <= 1.
    features = torch.cat((relative, distance[..., None]), dim=-1)
    features = torch.where(valid[..., None], features, torch.zeros_like(features))
    log_weights = weights[:, neighbors[0]].clamp_min(torch.finfo(weights.dtype).tiny).log()
    graph = Neighborhood(
        source_indices=neighbors, relative_features=features,
        valid_mask=valid, log_weights=torch.where(valid, log_weights, torch.zeros_like(log_weights)),
        query_mask=torch.ones(queries.shape[:2], dtype=torch.bool, device=queries.device),
    )
    return neighborhood_to_batched_csr(graph, batch_size=1, n_sources=sources.shape[1], compact=False)


class CenterCompressAdapter(ProfileAdapter):
    implementation = "pointset_transformer.PLT/center_compress/csr_fused"

    def __init__(self, profile, settings):
        if (settings.get("source_processing") != "center_compress"
            or settings.get("decoder_source_mode") != "centers"):
            raise ValueError("Center-compress scaling requires center-only decoding")
        super().__init__()
        self.radius = float(settings["radius"])
        execution_options = {
            key: settings[key]
            for key in (
                "checkpoint_source_blocks", "checkpoint_decoder",
                "decoder_chunk_size", "compact_decoder_sources", "decoder_order",
            )
            if key in settings
        }
        self.model = PLT(
            source_channels=int(profile["input_channels"]),
            out_channels=int(profile["output_channels"]),
            spatial_dim=2,
            hidden_channels=int(settings["hidden_channels"]),
            source_layers=int(settings["source_layers"]),
            source_processing=str(settings["source_processing"]),
            decoder_source_mode=str(settings["decoder_source_mode"]),
            layers=int(settings["query_layers"]),
            heads=int(settings["heads"]),
            qk_channels=int(settings["qk_channels"]),
            radius=self.radius,
            max_neighbors=int(settings.get("max_neighbors", profile["max_neighbors"])),
            global_tokens=int(settings["global_tokens"]),
            global_every=int(settings.get("global_every", 1)),
            global_weighting="quadrature",
            mlp_ratio=float(settings["mlp_ratio"]),
            relative_hidden_channels=int(settings["relative_hidden_channels"]),
            dropout=0.0,
            attention_normalization="softmax",
            attention_backend="csr_fused",
            domain=BoxDomain.unit(2, periodic=False),
            volume_estimator="auto",
            cutoff_power=None,
            position_encoding="sine_cosine",
            position_encoding_scale=200.0,
            **execution_options,
        )
        self.source_layers = int(settings["source_layers"])
        self.query_layers = int(settings["query_layers"])
        self.heads = int(settings["heads"])
        self.hidden_channels = int(settings["hidden_channels"])
        self.qk_channels = int(settings["qk_channels"])
        self.center_radius = float(settings["decoder_radius"])
        self.center_cap = int(settings["center_max_neighbors"])
        self.query_cap = int(settings["decoder_max_neighbors"])

    def forward(self, batch):
        coordinates = batch.source_coordinates
        centers = coordinates[:, batch.source_center_indices[0]]
        weights = batch.source_weights[:, batch.source_center_indices[0]]
        queries = coordinates[:, batch.query_indices[0]]
        # Connectivity is prepared offline. Relative geometry and conversion
        # to the model's CSR layout are included in the measured forward.
        fine = _geometry(centers, coordinates, batch.source_neighbors,
                         batch.source_weights, self.radius)
        coarse = _geometry(centers, centers, batch.center_neighbors, weights, self.center_radius)
        cross = _geometry(queries, centers, batch.query_neighbors, weights, self.center_radius)
        return self.model(
            batch.source_values, coordinates, queries,
            source_weights=batch.source_weights, source_neighborhood=fine,
            center_neighborhood=coarse, neighborhood=cross,
            source_center_indices=batch.source_center_indices,
            global_source_indices=batch.global_source_indices,
            center_global_source_indices=batch.center_global_source_indices,
        )

    def profile_metadata(self, batch):
        counts = self.model.last_source_counts
        statistics = batch.graph_statistics.detach().cpu().tolist()
        keys = ("edges", "mean_degree", "empty_fraction", "truncated_fraction", "source_coverage")
        return {
            **ProfileAdapter.profile_metadata(self, batch),
            "source_processing": "center_compress", "decoder_source_mode": "centers",
            "full_source_points": batch.points,
            "active_source_points": None if counts is None else counts[1],
            "source_centers": batch.source_center_indices.numel(),
            "queries": batch.queries,
            "input_radius": self.radius, "center_radius": self.center_radius,
            "decoder_radius": self.center_radius,
            "input_max_neighbors": self.model.max_neighbors,
            "center_max_neighbors": self.center_cap, "decoder_max_neighbors": self.query_cap,
            "global_source_points": batch.global_source_indices.numel(),
            "center_global_source_points": batch.center_global_source_indices.numel(),
            "graphs": {name: dict(zip(keys, row)) for name, row in
                       zip(("input_to_center", "center_to_center", "center_to_query"), statistics)},
            "resolved_attention_backends": list(self.model.resolved_attention_backends),
            "checkpoint_source_blocks": self.model.checkpoint_source_blocks,
            "checkpoint_decoder": self.model.checkpoint_decoder,
            "decoder_chunk_size": self.model.decoder_chunk_size,
            "compact_decoder_sources": self.model.compact_decoder_sources,
            "decoder_order": self.model.decoder_order,
            "decoder_source_points_per_chunk": list(self.model.last_decoder_source_counts),
            "global_blocks": [i for i, block in enumerate((*self.model.source_blocks, *self.model.blocks))
                              if block.global_mixer is not None],
        }
