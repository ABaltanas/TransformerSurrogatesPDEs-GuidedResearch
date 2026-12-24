"""Pinned AeroJEPA components with offline geometry and coupled training.

The learned modules are the upstream PointTransformer, predictor, decoder,
and SIGReg definitions. The batch-one execution below threads cached uniform/kNN
indices through their existing projections and attention blocks, and adds
non-reentrant checkpointing without changing the learned computation.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..aerojepa_upstream import COMMIT, source_hashes, upstream
from .base import ProfileAdapter, trainable_parameters


class AeroJEPAAdapter(ProfileAdapter):
    implementation = 'NVIDIA/physicsnemo/AeroJEPA/pinned-components/coupled'

    def __init__(self, profile, settings):
        super().__init__()
        if profile.get('cloud_format') != 'center_compress_v1':
            raise ValueError('AeroJEPA requires the center-compress point-cloud protocol')
        if settings.get('condition_channels') is not None:
            raise ValueError('This generic field profile is unconditioned')
        self.center_policy = settings.get('center_policy', 'uniform_without_replacement')
        if self.center_policy != 'uniform_without_replacement':
            raise ValueError('AeroJEPA scaling center_policy must be uniform_without_replacement')
        self.settings = dict(settings)
        self.activation_checkpointing = bool(settings.get('activation_checkpointing', False))
        self.chunk_size = int(settings['decoder_chunk_size'])
        if self.chunk_size < 1:
            raise ValueError('decoder_chunk_size must be positive')
        native = upstream()
        width, heads = int(settings['token_dim']), int(settings['heads'])
        encoder_kwargs = dict(
            token_dim=width, max_point_tokens=int(settings['tokens']),
            tokenizer_strategy='random_cluster', tokenizer_deterministic_eval=True,
            tokenizer_cluster_size=int(settings['cluster_size']),
            tokenizer_voxel_size=None, tokenizer_prototype_coords=None,
            tokenizer_prototype_knn_k=None, tokenizer_knn_chunk_size=128,
            point_pos_pe_bands=int(settings['point_pe_bands']), num_heads=heads,
            num_layers=int(settings['encoder_layers']),
            neighbor_k=int(settings['encoder_neighbors']), dilation_schedule=None,
            mlp_ratio=int(settings['mlp_ratio']), dropout=0.,
            tokenizer_cluster_pooling='mean', tokenizer_graph_pool_hidden_dim=None,
            tokenizer_graph_pool_layers=2, use_gen_conditioning=False,
            gen_conditioning_dim=None, use_te=False,
        )
        # xyz = (x, y, 0) plus the same input fields supplied to other models.
        self.context_encoder = native.PointTransformer(
            point_input_dim=3 + int(profile['input_channels']), **encoder_kwargs)
        self.target_encoder = native.PointTransformer(
            point_input_dim=3 + int(profile['output_channels']), **encoder_kwargs)
        self.predictor = native.PrototypeTokenJEPAHead(
            token_dim=width, cond_dim=0, hidden_dim=width,
            depth=int(settings['predictor_layers']), num_heads=heads,
            neighbor_k=int(settings['predictor_neighbors']),
            query_pe_bands=int(settings['point_pe_bands']),
            mlp_ratio=int(settings['mlp_ratio']), dropout=0., use_te=False)
        self.decoder = native.QueryTokenDecoder(
            token_dim=width, hidden_dim=width, num_layers=int(settings['decoder_layers']),
            out_dim=int(profile['output_channels']), use_sdf=False, cond_dim=0,
            pe_num_bands=int(settings['decoder_pe_bands']), cross_attention_heads=heads,
            cross_attention_layers=int(settings['decoder_attention_layers']),
            cross_attention_k=int(settings['decoder_neighbors']),
            attention_mlp_ratio=int(settings['mlp_ratio']), dropout=0.,
            query_chunk_size=self.chunk_size, use_te=False)
        self.sigreg = native.TokenLatentSIGReg(
            knots=int(settings['sigreg_knots']), num_proj=int(settings['sigreg_projections']))
        self._auxiliary_loss = None

    def _run(self, fn, *args):
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=True)
        return fn(*args)

    @staticmethod
    def _encode(encoder, positions, features, centers, clusters, neighbors):
        token_coords = positions[centers]
        # Upstream cluster/mean tokenization at the cached uniform centers. No learned projection
        # or averaging is moved into offline preprocessing.
        token_features = features[clusters].mean(dim=1)
        x, _ = encoder._embed_tokens(
            token_coords=token_coords, token_features=token_features, gen_params=None)
        for block in encoder.blocks:
            x = block(x, token_coords, precomputed_idx=neighbors)
        return encoder.out_norm(x)

    def _predict(self, context, context_pos, target_pos, self_idx, cross_idx):
        p = self.predictor
        query = p.query_in(p.query_pos_enc(target_pos))
        context = p.context_in(context)
        for self_block, cross_block in zip(p.self_blocks, p.cross_blocks, strict=True):
            query = self_block(query, target_pos, precomputed_idx=self_idx)
            query = cross_block(query, target_pos, context, context_pos,
                                precomputed_idx=cross_idx)
        return p.out_proj(p.out_norm(query))

    def _decode(self, query_pos, tokens, token_pos, neighbors):
        d = self.decoder
        x = d.query_in(d._build_query_inputs(query_pos=query_pos, query_sdf=None, cond=None))
        for block in d.cross_blocks:
            x = block(x, query_pos, tokens, token_pos, precomputed_idx=neighbors)
        return d._apply_head(d.trunk(x))

    def _latent_loss(self, context, predicted, target):
        s = self.settings
        latent = upstream().compute_latent_loss(
            predicted, target, mse_weight=float(s['latent_mse_weight']),
            cosine_weight=float(s['latent_cosine_weight']))
        # Match the released recipe: both regularizers are computed, even when
        # the context regularizer has zero weight. Neither branch is detached.
        target_reg, context_reg = self.sigreg(target), self.sigreg(context)
        return (float(s['latent_weight']) * latent
                + float(s['sigreg_weight']) * target_reg
                + float(s['sigreg_context_weight']) * context_reg)

    def forward(self, batch):
        if batch.source_coordinates.shape[0] != 1 or batch.source_coordinates.shape[-1] != 2:
            raise ValueError('The scaling protocol requires one 2D point cloud')
        self._auxiliary_loss = None
        xyz = F.pad(batch.source_coordinates[0], (0, 1))
        queries = xyz[batch.query_indices[0]]
        context_pos, target_pos = xyz[batch.context_centers], queries[batch.target_centers]
        context = self._run(
            lambda positions, values: self._encode(
                self.context_encoder, positions, torch.cat((positions, values), -1),
                batch.context_centers, batch.context_clusters, batch.context_knn),
            xyz, batch.source_values[0])
        predicted = self._run(self._predict, context, context_pos, target_pos,
                              batch.target_knn, batch.predictor_knn)
        if self.training:
            target = self._run(
                lambda positions, values: self._encode(
                    self.target_encoder, positions, torch.cat((positions, values), -1),
                    batch.target_centers, batch.target_clusters, batch.target_knn),
                queries, batch.target[0])
            self._auxiliary_loss = self._run(self._latent_loss, context, predicted, target)
        chunks = []
        for start in range(0, batch.queries, self.chunk_size):
            chunks.append(self._run(self._decode, queries[start:start + self.chunk_size],
                                    predicted, target_pos,
                                    batch.decoder_knn[start:start + self.chunk_size]))
        return torch.cat(chunks, dim=0)[None]

    def training_loss(self, prediction, batch):
        if self._auxiliary_loss is None:
            raise RuntimeError('Coupled AeroJEPA loss requires a training-mode forward')
        auxiliary, self._auxiliary_loss = self._auxiliary_loss, None
        return F.mse_loss(prediction, batch.target) + auxiliary

    def profile_metadata(self, batch):
        context_covered, target_covered = batch.coverage_counts.detach().cpu().tolist()
        target_parameters = trainable_parameters(self.target_encoder)
        return {
            **super().profile_metadata(batch),
            'upstream_repository': 'https://github.com/NVIDIA/physicsnemo',
            'upstream_commit': COMMIT, 'upstream_source_sha256': source_hashes(),
            'training_objective': 'query MSE + joint latent MSE/cosine + target/context SIGReg',
            'training_parameters': trainable_parameters(self),
            'target_encoder_parameters': target_parameters,
            'inference_parameters': trainable_parameters(self) - target_parameters,
            'input_points_before_tokenization': batch.points,
            'input_subsampling': 'none before uniform-center cluster tokenization',
            'context_tokens': batch.context_centers.numel(),
            'target_tokens': batch.target_centers.numel(),
            'requested_tokens': int(self.settings['tokens']),
            'latent_scaling': ('scaled' if 'tokens' in self.settings.get('scale_with_profile', [])
                               else 'fixed'),
            'target_token_policy': 'min(requested_tokens, supervised_queries); native identity at cap',
            'center_policy': self.center_policy,
            'tokenizer': 'uniform without replacement + kNN mean pooling',
            'context_cluster_size': batch.context_clusters.shape[-1],
            'context_feature_contributors': context_covered,
            'context_feature_coverage_fraction': context_covered / batch.points,
            'target_encoder_points': batch.queries,
            'target_feature_contributors': target_covered,
            'supervised_unique_points': batch.queries,
            'target_sampling': 'same supervised query set; separately seeded uniform centers',
            'computed_output_points': batch.queries,
            'coordinate_embedding': '(x, y, 0)', 'conditioned': False,
            'activation_checkpointing': self.activation_checkpointing,
            'checkpoint_policy': ('context/target encoder, predictor, latent losses, decoder chunks'
                                  if self.activation_checkpointing else 'disabled'),
            'decoder_chunk_size': self.chunk_size,
            'geometry_scope': 'offline uniform center sampling and kNN; online gathering, pooling, positional features',
        }
