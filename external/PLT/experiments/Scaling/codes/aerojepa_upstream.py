"""Load pinned upstream AeroJEPA definitions without its training framework.

Only named class/function definitions are compiled, unchanged, from the
vendored Apache-2.0 sources. Dependencies are explicitly wired below instead
of importing PhysicsNeMo's Warp/Transformer-Engine/distributed package tree.
The private namespace never replaces an installed ``physicsnemo`` module.
This adapter supports only the standard PyTorch, unconditioned path.
"""
from __future__ import annotations

import ast
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import itertools
import json
import math
import sys
from types import ModuleType
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

from .config import REPOSITORY_ROOT


ROOT = REPOSITORY_ROOT / 'third_party/AeroJEPA_PhysicsNeMo'
COMMIT = '26eaf48a7219ee9cb481ce338676758b41bfa6ce'


class _Module(nn.Module):
    """PhysicsNeMo's serialization metadata is irrelevant to this profile."""
    def __init__(self, meta=None):
        super().__init__()
        self.meta = meta
        self._args = {'__args__': {}}


def _cpu_knn(*, points, queries, k):
    """Reference-only geometry. Measured forwards must pass prepared indices."""
    if points.device.type != 'cpu' or queries.device.type != 'cpu':
        raise RuntimeError('AeroJEPA profiling requires precomputed neighborhoods on GPU')
    distances, indices = cKDTree(points.detach().numpy()).query(
        queries.detach().numpy(), k=int(k))
    return (torch.as_tensor(np.asarray(indices).reshape(len(queries), int(k))).long(),
            torch.as_tensor(np.asarray(distances).reshape(len(queries), int(k))).float())


def _cpu_fps(points, count, random_start=False):
    if points.device.type != 'cpu':
        raise RuntimeError('FPS belongs to offline preparation, not the measured forward')
    index = int(torch.randint(len(points), ()).item()) if random_start else 0
    minimum = torch.full((len(points),), float('inf'))
    selected = []
    for _ in range(int(count)):
        selected.append(index)
        minimum = torch.minimum(minimum, (points - points[index]).square().sum(-1))
        minimum[index] = -float('inf')
        index = int(minimum.argmax())
    return torch.tensor(selected, dtype=torch.long)


def source_hashes():
    # Stored upstream identity is descriptive metadata, not a runtime source guard.
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    return manifest['sha256']


@lru_cache(maxsize=1)
def upstream():
    source_hashes()
    module = ModuleType('_plt_scaling_aerojepa_upstream')
    sys.modules[module.__name__] = module
    ns = module.__dict__
    ns.update(torch=torch, nn=nn, F=F, np=np, math=math, itertools=itertools,
              Sequence=Sequence, Iterable=Iterable, Any=Any, dataclass=dataclass,
              field=field, Module=_Module, LayerNorm=nn.LayerNorm,
              AeroJEPAMetaData=lambda: None, knn=_cpu_knn,
              farthest_point_sampling=_cpu_fps)
    definitions = [
        ('physicsnemo/nn/module/mlp_layers.py', {'Mlp'}),
        ('physicsnemo/nn/module/embedding_layers.py', {'FourierPositionalEmbedding'}),
        ('physicsnemo/nn/module/point_transformer_attention.py', None),
        ('physicsnemo/experimental/nn/point_utils.py', None),
        ('physicsnemo/experimental/nn/point_tokenizer.py', None),
        ('physicsnemo/experimental/models/aerojepa/layers/types.py', None),
        ('physicsnemo/experimental/models/aerojepa/layers/token_utils.py', None),
        ('physicsnemo/experimental/models/aerojepa/encoders/point.py', None),
        ('physicsnemo/experimental/models/aerojepa/predictor.py', None),
        ('physicsnemo/experimental/models/aerojepa/decoder.py', {'QueryTokenDecoder'}),
        ('examples/cfd/external_aerodynamics/aerojepa/src/losses/sigreg.py', None),
        ('examples/cfd/external_aerodynamics/aerojepa/src/losses/builders.py',
         {'compute_latent_loss'}),
    ]
    for relative, names in definitions:
        path = ROOT / relative
        tree = ast.parse(path.read_text(), filename=str(path))
        nodes = [node for node in tree.body
                 if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and (names is None or node.name in names)]
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        selected = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
        exec(compile(selected, str(path), 'exec'), ns)
    return module
