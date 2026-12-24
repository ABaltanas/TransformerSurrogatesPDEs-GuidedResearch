"""Adapters that execute the pinned upstream Transolver implementations."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import torch

from ..config import REPOSITORY_ROOT
from .base import ProfileAdapter, ProfileBatch


def _load_module(name: str, path: Path, python_root: Path) -> ModuleType:
    if not path.is_file():
        raise FileNotFoundError(path)
    root = str(python_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class TransolverAdapter(ProfileAdapter):
    implementation = "upstream thuml/Transolver@75e0f676"

    def __init__(self, profile: dict[str, Any], settings: dict[str, Any]) -> None:
        super().__init__()
        root = REPOSITORY_ROOT / "third_party/Transolver/PDE-Solving-StandardBenchmark"
        module = _load_module(
            "plt_scaling_transolver",
            root / "model/Transolver_Irregular_Mesh.py",
            root,
        )
        self.model = module.Model(
            space_dim=2,
            n_layers=int(settings["layers"]),
            n_hidden=int(settings["hidden_channels"]),
            dropout=0.0,
            n_head=int(settings["heads"]),
            Time_Input=False,
            mlp_ratio=int(settings["mlp_ratio"]),
            fun_dim=int(profile["input_channels"]),
            out_dim=int(profile["output_channels"]),
            slice_num=int(settings["slice_tokens"]),
            unified_pos=False,
        )

    def forward(self, batch: ProfileBatch) -> torch.Tensor:
        full = self.model(batch.source_coordinates, batch.source_values, None)
        return full[:, batch.query_indices[0]]

    def profile_metadata(self, batch: ProfileBatch) -> dict[str, Any]:
        return {
            **super().profile_metadata(batch),
            "activation_checkpointing": False,
            "point_state_points": batch.points,
            "computed_output_points": batch.points,
            "supervised_query_points": batch.queries,
        }


class TransolverPlusAdapter(ProfileAdapter):
    implementation = "upstream thuml/Transolver_plus@d5a23bc7"

    def __init__(self, profile: dict[str, Any], settings: dict[str, Any]) -> None:
        super().__init__()
        root = REPOSITORY_ROOT / "third_party/Transolver_plus"
        module = _load_module(
            "plt_scaling_transolver_plus",
            root / "models/Transolver_plus.py",
            root,
        )
        self.activation_checkpointing = settings.get("activation_checkpointing", False)
        if not isinstance(self.activation_checkpointing, bool):
            raise ValueError("Transolver++ activation_checkpointing must be a boolean")
        # Use upstream reentrant checkpointing when enabled, otherwise execute
        # attention and MLP functions directly.
        if not self.activation_checkpointing:
            module.checkpoint = lambda function, *args, **kwargs: function(*args)
        policy = "native attention/MLP checkpointing" if self.activation_checkpointing else "checkpointing disabled"
        self.implementation = f"{type(self).implementation}; {policy}"
        # Single-GPU reduction is an identity. Use a module-local facade so
        # importing this adapter cannot mutate torch.distributed globally.
        module.dist_nn = SimpleNamespace(
            all_reduce=lambda tensor, op=None: tensor,
            ReduceOp=module.dist_nn.ReduceOp,
        )
        self.model = module.Model(
            space_dim=2,
            n_layers=int(settings["layers"]),
            n_hidden=int(settings["hidden_channels"]),
            dropout=0.0,
            n_head=int(settings["heads"]),
            mlp_ratio=int(settings["mlp_ratio"]),
            fun_dim=int(profile["input_channels"]),
            out_dim=int(profile["output_channels"]),
            slice_num=int(settings["slice_tokens"]),
            unified_pos=False,
        )

    def forward(self, batch: ProfileBatch) -> torch.Tensor:
        inputs = torch.cat((batch.source_coordinates, batch.source_values), dim=-1)
        full = self.model((inputs, batch.source_coordinates, None))
        return full[:, batch.query_indices[0]]

    def profile_metadata(self, batch: ProfileBatch) -> dict[str, Any]:
        return {
            **super().profile_metadata(batch),
            "activation_checkpointing": self.activation_checkpointing,
            "checkpoint_policy": (
                "upstream_attention_and_mlp_reentrant"
                if self.activation_checkpointing else "disabled"
            ),
            "checkpoint_preserve_rng_state": self.activation_checkpointing,
            "point_state_points": batch.points,
            "computed_output_points": batch.points,
            "supervised_query_points": batch.queries,
        }


__all__ = ["TransolverAdapter", "TransolverPlusAdapter"]
