"""3D DrivAerML full-mesh aerodynamic evaluation and benchmarking module.

Performs chunked full-mesh inference (``query_chunk_size=8192``) on all locked
test cases from the raw full-resolution HDF5 files (``boundary_<id>.h5`` and
``volume_<id>_filtered.h5``) across PLT, uPDEt-KNN, and SMART checkpoints, and
computes unified physical metrics:
- Global and per-channel Rel-L2 for surface ``(p_s, tau_x, tau_y, tau_z)``
- Global and per-channel Rel-L2 for volume ``(u_x, u_y, u_z, p_v)``
- Integrated aerodynamic force coefficients ``C_d`` and ``C_l`` (MAE, mean
  relative error, and ``R^2(C_d)`` / ``R^2(C_l)``) using exact OpenFOAM
  kinematic surface integration
- Per-car inference latency, peak CUDA VRAM, and training telemetry / rollback audit
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.data.drivaer import (
    DRIVAER_CONST_REF_AREA,
    DRIVAER_Q_KIN,
    SURFACE_CHANNEL_NAMES,
    VOLUME_CHANNEL_NAMES,
    integrate_aerodynamic_coefficients,
    load_drivaer_boundary_h5,
    load_drivaer_volume_h5,
    normalize_coords_isotropic,
    save_json,
)
from src.evaluation.training_history import TrainingTelemetryAnalyzer
from src.training.contracts import PointSetBatch, SurfVolBatch
from src.training.interfaces import ModelWrapper


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute coefficient of determination R^2."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-15:
        return 0.0
    return 1.0 - (ss_res / ss_tot)


def _channel_rel_l2(pred: np.ndarray, true: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Compute per-channel relative L2 errors over spatial points."""
    diff = np.linalg.norm(pred.astype(np.float64) - true.astype(np.float64), axis=0)
    denom = np.linalg.norm(true.astype(np.float64), axis=0) + eps
    return diff / denom


def _global_rel_l2(pred: np.ndarray, true: np.ndarray, eps: float = 1e-8) -> float:
    """Compute global Frobenius relative L2 error across all points and channels."""
    diff = float(np.linalg.norm(pred.astype(np.float64) - true.astype(np.float64)))
    denom = float(np.linalg.norm(true.astype(np.float64))) + eps
    return diff / denom


def _predict_surf_vol_chunked(
    model_wrapper: ModelWrapper,
    geo_norm: np.ndarray,
    surf_coords_norm: np.ndarray,
    vol_coords_norm: Optional[np.ndarray],
    params_norm: Optional[np.ndarray],
    device: torch.device,
    query_chunk_size: int = 8192,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Run chunked full-mesh inference for ``SurfVolBatch`` wrappers (SMART / uPDEt)."""
    geo_t = torch.from_numpy(geo_norm[None]).to(device=device, dtype=torch.float32)
    params_t = (
        torch.from_numpy(params_norm[None]).to(device=device, dtype=torch.float32)
        if params_norm is not None
        else None
    )

    n_surf = len(surf_coords_norm)
    n_vol = len(vol_coords_norm) if vol_coords_norm is not None else 0
    surf_out = np.empty((n_surf, 4), dtype=np.float32)
    vol_out = np.empty((n_vol, 4), dtype=np.float32) if n_vol > 0 else None

    max_len = max(n_surf, n_vol)
    with torch.no_grad():
        for start in range(0, max_len, query_chunk_size):
            s_end = min(start + query_chunk_size, n_surf)
            v_end = min(start + query_chunk_size, n_vol)

            if start < n_surf:
                sq_np = surf_coords_norm[start:s_end]
            else:
                sq_np = surf_coords_norm[:1]

            if n_vol > 0:
                if start < n_vol:
                    vq_np = vol_coords_norm[start:v_end]
                else:
                    vq_np = vol_coords_norm[:1]
            else:
                vq_np = np.zeros((0, 3), dtype=np.float32)

            batch = SurfVolBatch(
                geo=geo_t,
                surf_query_pos=torch.from_numpy(sq_np[None]).to(
                    device=device, dtype=torch.float32
                ),
                vol_query_pos=torch.from_numpy(vq_np[None]).to(
                    device=device, dtype=torch.float32
                ),
                params=params_t,
            )
            preds = model_wrapper.forward(batch)
            if start < n_surf:
                surf_out[start:s_end] = preds["surf_pred"][0].detach().cpu().numpy()
            if vol_out is not None and start < n_vol:
                vol_out[start:v_end] = preds["vol_pred"][0].detach().cpu().numpy()

    return surf_out, vol_out


def _predict_plt_chunked(
    model_wrapper: ModelWrapper,
    plt_cache: Dict[str, np.ndarray],
    nbr_key: str,
    surf_coords_norm: np.ndarray,
    vol_coords_norm: Optional[np.ndarray],
    params_norm: Optional[np.ndarray],
    device: torch.device,
    query_chunk_size: int = 8192,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Run chunked full-mesh inference for ``PointSetBatch`` wrappers (PLT)."""
    src_coords_t = torch.from_numpy(plt_cache["source_coords"][None]).to(
        device=device, dtype=torch.float32
    )
    src_vals_t = torch.from_numpy(plt_cache["source_values"][None]).to(
        device=device, dtype=torch.float32
    )
    src_weights_t = torch.from_numpy(plt_cache["source_weights"][None]).to(
        device=device, dtype=torch.float32
    )
    n_centers = int(plt_cache["n_centers"])
    center_idx_t = torch.arange(n_centers, device=device, dtype=torch.long)[None]
    nbr_t = (
        torch.from_numpy(plt_cache[nbr_key][None]).to(device=device, dtype=torch.long)
        if nbr_key in plt_cache
        else None
    )
    cond_t = (
        torch.from_numpy(params_norm[None]).to(device=device, dtype=torch.float32)
        if params_norm is not None
        else None
    )

    n_surf = len(surf_coords_norm)
    n_vol = len(vol_coords_norm) if vol_coords_norm is not None else 0
    surf_out = np.empty((n_surf, 4), dtype=np.float32)
    vol_out = np.empty((n_vol, 4), dtype=np.float32) if n_vol > 0 else None

    with torch.no_grad():
        for start in range(0, n_surf, query_chunk_size):
            end = min(start + query_chunk_size, n_surf)
            q_t = torch.from_numpy(surf_coords_norm[start:end][None]).to(
                device=device, dtype=torch.float32
            )
            batch = PointSetBatch(
                source_coords=src_coords_t,
                query_coords=q_t,
                source_values=src_vals_t,
                source_weights=src_weights_t,
                condition=cond_t,
                source_center_indices=center_idx_t,
                source_neighbor_indices=nbr_t,
            )
            fp = model_wrapper.forward(batch)["field_pred"][0].detach().cpu().numpy()
            surf_out[start:end] = fp[:, :4]

        if vol_out is not None:
            for start in range(0, n_vol, query_chunk_size):
                end = min(start + query_chunk_size, n_vol)
                q_t = torch.from_numpy(vol_coords_norm[start:end][None]).to(
                    device=device, dtype=torch.float32
                )
                batch = PointSetBatch(
                    source_coords=src_coords_t,
                    query_coords=q_t,
                    source_values=src_vals_t,
                    source_weights=src_weights_t,
                    condition=cond_t,
                    source_center_indices=center_idx_t,
                    source_neighbor_indices=nbr_t,
                )
                fp = model_wrapper.forward(batch)["field_pred"][0].detach().cpu().numpy()
                vol_out[start:end] = fp[:, 4:8]

    return surf_out, vol_out


class DrivAerEvaluator:
    """Unified full-mesh physical evaluator for 3D DrivAerML surrogate checkpoints.

    Parameters
    ----------
    data_dir : Path
        Preprocessed directory containing ``statistical_data.json``,
        ``split_manifest.json``, ``pools/``, and ``plt_cache/``.
    raw_dir : Optional[Path], default=None
        Raw DrivAerML HDF5 root. Defaults to ``raw_dir`` recorded inside
        ``statistical_data.json``.
    query_chunk_size : int, default=8192
        Number of surface/volume query points evaluated per forward pass chunk.
    geo_points_per_field : int, default=32768
        Number of surface points supplied as ``geo`` to SMART / uPDEt-KNN.
    eval_volume : bool, default=True
        If True, also evaluate full-mesh volume predictions ``(u_x, u_y, u_z, p_v)``.
    eval_seed : int, default=42
        Deterministic seed used to sample ``geo`` points per test car.
    """

    def __init__(
        self,
        data_dir: Path,
        raw_dir: Optional[Path] = None,
        query_chunk_size: int = 8192,
        geo_points_per_field: int = 32768,
        eval_volume: bool = True,
        eval_seed: int = 42,
    ) -> None:
        self.data_dir: Path = Path(data_dir)
        with open(self.data_dir / "statistical_data.json", "r", encoding="utf-8") as f:
            self.stats: Dict[str, Any] = json.load(f)
        with open(self.data_dir / "split_manifest.json", "r", encoding="utf-8") as f:
            self.manifest: Dict[str, Any] = json.load(f)

        self.raw_dir: Path = (
            Path(raw_dir) if raw_dir is not None else Path(self.stats["raw_dir"])
        )
        self.query_chunk_size: int = int(query_chunk_size)
        self.geo_points_per_field: int = int(geo_points_per_field)
        self.eval_volume: bool = bool(eval_volume)
        self.eval_seed: int = int(eval_seed)

        self._coord_origin = np.asarray(self.stats["coord_origin"], dtype=np.float32)
        self._coord_scale = float(self.stats["coord_scale"])
        self._surf_mean = np.asarray(self.stats["surface_mean"], dtype=np.float32)
        self._surf_std = np.asarray(self.stats["surface_std"], dtype=np.float32)
        self._vol_mean = np.asarray(self.stats["volume_mean"], dtype=np.float32)
        self._vol_std = np.asarray(self.stats["volume_std"], dtype=np.float32)
        self._param_mean = np.asarray(self.stats["param_mean"], dtype=np.float32)
        self._param_std = np.maximum(
            np.asarray(self.stats["param_std"], dtype=np.float32), 1e-8
        )

    def evaluate(
        self,
        model_wrapper: ModelWrapper,
        checkpoint_path: Optional[Path],
        output_dir: Path,
        device: torch.device,
        split: str = "test",
        cond_dim: int = 16,
        plt_nbr_key: Optional[str] = None,
        max_cases: Optional[int] = None,
        max_eval_points: Optional[int] = None,
        training_metrics_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Run full-mesh physical evaluation across all cases in ``split``.

        Parameters
        ----------
        model_wrapper : ModelWrapper
            Instantiated ``PLTModelWrapper``, ``UPDEtModelWrapper``, or
            ``SMARTModelWrapper``.
        checkpoint_path : Optional[Path]
            Optional checkpoint ``.pt`` file whose ``model_state_dict`` is loaded.
        output_dir : Path
            Directory for ``drivaer_eval_summary.json`` and markdown report.
        device : torch.device
            Execution device.
        split : str, default='test'
            Split name from ``split_manifest.json`` (default locked ``'test'``).
        cond_dim : int, default=16
            Conditioning parameter channels (16 or 0).
        plt_nbr_key : Optional[str], default=None
            Cache key in ``plt_cache/run_<id>.npz`` for PLT neighbor lookup.
        max_cases : Optional[int], default=None
            Optional cap on evaluated cars (for quick smoke tests).
        max_eval_points : Optional[int], default=None
            Optional cap on surface/volume points per car (None = full raw mesh).
        training_metrics_path : Optional[Path], default=None
            Optional ``training_metrics.jsonl`` path for telemetry + rollback audit.

        Returns
        -------
        Dict[str, Any]
            Aggregated physical, aerodynamic, hardware, and telemetry metrics.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        torch_module = model_wrapper.get_torch_module()
        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            torch_module.load_state_dict(ckpt["model_state_dict"])
        torch_module.to(device)
        torch_module.eval()

        is_plt = issubclass(model_wrapper.EXPECTED_BATCH_TYPE, PointSetBatch)
        run_ids: List[int] = [int(r) for r in self.manifest["splits"][split]]
        if max_cases is not None:
            run_ids = run_ids[: int(max_cases)]

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        per_case_records: List[Dict[str, Any]] = []
        cd_true_list: List[float] = []
        cd_pred_list: List[float] = []
        cl_true_list: List[float] = []
        cl_pred_list: List[float] = []
        surf_global_l2: List[float] = []
        surf_ch_l2: List[np.ndarray] = []
        vol_global_l2: List[float] = []
        vol_ch_l2: List[np.ndarray] = []
        latencies_s: List[float] = []

        for rid in run_ids:
            with np.load(self.data_dir / "pools" / f"run_{rid}.npz") as pool:
                params_raw = np.array(pool["params"], dtype=np.float32)

            params_norm: Optional[np.ndarray] = None
            if cond_dim > 0:
                params_norm = (
                    (params_raw[:cond_dim] - self._param_mean[:cond_dim])
                    / self._param_std[:cond_dim]
                ).astype(np.float32, copy=False)

            b_data = load_drivaer_boundary_h5(
                self.raw_dir / f"run_{rid}" / f"boundary_{rid}.h5"
            )
            v_data = (
                load_drivaer_volume_h5(
                    self.raw_dir / f"run_{rid}" / f"volume_{rid}_filtered.h5"
                )
                if self.eval_volume
                else None
            )

            s_coords = b_data["coords"]
            s_fields_true = b_data["fields"]
            s_areas = b_data["areas"]
            s_normals = b_data["normals"]

            rng = np.random.default_rng(self.eval_seed + rid * 9973)
            if max_eval_points is not None and len(s_coords) > max_eval_points:
                s_sel = rng.choice(len(s_coords), size=max_eval_points, replace=False)
                s_coords = s_coords[s_sel]
                s_fields_true = s_fields_true[s_sel]
                s_areas = s_areas[s_sel]
                s_normals = s_normals[s_sel]

            s_coords_norm = normalize_coords_isotropic(
                s_coords, self._coord_origin, self._coord_scale
            )

            v_coords_norm: Optional[np.ndarray] = None
            v_fields_true: Optional[np.ndarray] = None
            if v_data is not None:
                v_coords = v_data["coords"]
                v_fields_true = v_data["fields"]
                if max_eval_points is not None and len(v_coords) > max_eval_points:
                    v_sel = rng.choice(
                        len(v_coords), size=max_eval_points, replace=False
                    )
                    v_coords = v_coords[v_sel]
                    v_fields_true = v_fields_true[v_sel]
                v_coords_norm = normalize_coords_isotropic(
                    v_coords, self._coord_origin, self._coord_scale
                )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            if is_plt:
                with np.load(self.data_dir / "plt_cache" / f"run_{rid}.npz") as cdata:
                    plt_cache = {k: np.array(cdata[k]) for k in cdata.files}
                surf_pred_norm, vol_pred_norm = _predict_plt_chunked(
                    model_wrapper=model_wrapper,
                    plt_cache=plt_cache,
                    nbr_key=plt_nbr_key or "",
                    surf_coords_norm=s_coords_norm,
                    vol_coords_norm=v_coords_norm,
                    params_norm=params_norm,
                    device=device,
                    query_chunk_size=self.query_chunk_size,
                )
            else:
                geo_idx = rng.choice(
                    len(s_coords_norm),
                    size=min(self.geo_points_per_field, len(s_coords_norm)),
                    replace=False,
                )
                geo_norm = s_coords_norm[geo_idx]
                surf_pred_norm, vol_pred_norm = _predict_surf_vol_chunked(
                    model_wrapper=model_wrapper,
                    geo_norm=geo_norm,
                    surf_coords_norm=s_coords_norm,
                    vol_coords_norm=v_coords_norm,
                    params_norm=params_norm,
                    device=device,
                    query_chunk_size=self.query_chunk_size,
                )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_s = time.perf_counter() - t0
            latencies_s.append(elapsed_s)

            # Denormalize into physical OpenFOAM units
            surf_pred_phys = surf_pred_norm * self._surf_std + self._surf_mean
            s_glob = _global_rel_l2(surf_pred_phys, s_fields_true)
            s_ch = _channel_rel_l2(surf_pred_phys, s_fields_true)
            surf_global_l2.append(s_glob)
            surf_ch_l2.append(s_ch)

            cd_true, cl_true = integrate_aerodynamic_coefficients(
                s_fields_true,
                s_areas,
                s_normals,
                q_kin=DRIVAER_Q_KIN,
                ref_area=DRIVAER_CONST_REF_AREA,
            )
            cd_pred, cl_pred = integrate_aerodynamic_coefficients(
                surf_pred_phys,
                s_areas,
                s_normals,
                q_kin=DRIVAER_Q_KIN,
                ref_area=DRIVAER_CONST_REF_AREA,
            )
            cd_true_list.append(cd_true)
            cd_pred_list.append(cd_pred)
            cl_true_list.append(cl_true)
            cl_pred_list.append(cl_pred)

            case_rec: Dict[str, Any] = {
                "run_id": rid,
                "inference_time_s": elapsed_s,
                "surface_rel_l2_global": s_glob,
                "surface_rel_l2_channels": {
                    name: float(val)
                    for name, val in zip(SURFACE_CHANNEL_NAMES, s_ch)
                },
                "cd_true": cd_true,
                "cd_pred": cd_pred,
                "cl_true": cl_true,
                "cl_pred": cl_pred,
            }

            if vol_pred_norm is not None and v_fields_true is not None:
                vol_pred_phys = vol_pred_norm * self._vol_std + self._vol_mean
                v_glob = _global_rel_l2(vol_pred_phys, v_fields_true)
                v_ch = _channel_rel_l2(vol_pred_phys, v_fields_true)
                vol_global_l2.append(v_glob)
                vol_ch_l2.append(v_ch)
                case_rec["volume_rel_l2_global"] = v_glob
                case_rec["volume_rel_l2_channels"] = {
                    name: float(val)
                    for name, val in zip(VOLUME_CHANNEL_NAMES, v_ch)
                }

            per_case_records.append(case_rec)

        cd_t = np.asarray(cd_true_list, dtype=np.float64)
        cd_p = np.asarray(cd_pred_list, dtype=np.float64)
        cl_t = np.asarray(cl_true_list, dtype=np.float64)
        cl_p = np.asarray(cl_pred_list, dtype=np.float64)

        surf_ch_mean = np.mean(np.stack(surf_ch_l2, axis=0), axis=0)
        physical_metrics: Dict[str, Any] = {
            "num_cases": len(run_ids),
            "surface_rel_l2_global_mean": float(np.mean(surf_global_l2)),
            "surface_rel_l2_channels_mean": {
                name: float(val)
                for name, val in zip(SURFACE_CHANNEL_NAMES, surf_ch_mean)
            },
            "cd_mae": float(np.mean(np.abs(cd_p - cd_t))),
            "cd_rel_error_mean": float(
                np.mean(np.abs(cd_p - cd_t) / np.maximum(np.abs(cd_t), 1e-8))
            ),
            "cd_r2": _r2_score(cd_t, cd_p),
            "cl_mae": float(np.mean(np.abs(cl_p - cl_t))),
            "cl_r2": _r2_score(cl_t, cl_p),
        }
        if vol_global_l2:
            vol_ch_mean = np.mean(np.stack(vol_ch_l2, axis=0), axis=0)
            physical_metrics["volume_rel_l2_global_mean"] = float(
                np.mean(vol_global_l2)
            )
            physical_metrics["volume_rel_l2_channels_mean"] = {
                name: float(val)
                for name, val in zip(VOLUME_CHANNEL_NAMES, vol_ch_mean)
            }

        peak_vram_gib = (
            float(torch.cuda.max_memory_reserved(device) / (1024 ** 3))
            if device.type == "cuda"
            else 0.0
        )
        hardware_metrics: Dict[str, Any] = {
            "device": str(device),
            "mean_inference_time_s": float(np.mean(latencies_s)),
            "peak_vram_reserved_gib": peak_vram_gib,
            "query_chunk_size": self.query_chunk_size,
            "num_parameters": int(
                sum(p.numel() for p in torch_module.parameters())
            ),
        }

        summary: Dict[str, Any] = {
            "checkpoint": str(checkpoint_path) if checkpoint_path else "in_memory",
            "split": split,
            "physical_metrics": physical_metrics,
            "computational_metrics": hardware_metrics,
            "per_case": per_case_records,
        }

        target_metrics_file = training_metrics_path
        if target_metrics_file is None and checkpoint_path is not None:
            cand = Path(checkpoint_path).parent / "training_metrics.jsonl"
            if cand.is_file():
                target_metrics_file = cand
        if target_metrics_file is not None and Path(target_metrics_file).is_file():
            try:
                analyzer = TrainingTelemetryAnalyzer()
                tdata = analyzer.analyze_and_export(
                    metrics_file=Path(target_metrics_file),
                    output_dir=output_dir,
                    checkpoint_dir=Path(target_metrics_file).parent,
                )
                summary["training_kpis"] = tdata.get("training_kpis", {})
            except Exception as exc:
                summary["training_kpis_warning"] = str(exc)

        save_json(output_dir / "drivaer_eval_summary.json", summary)
        self._write_markdown_report(output_dir / "drivaer_eval_report.md", summary)
        return summary

    @staticmethod
    def _write_markdown_report(path: Path, summary: Dict[str, Any]) -> None:
        """Write a concise publication-ready Markdown summary table."""
        pm = summary["physical_metrics"]
        hm = summary["computational_metrics"]
        lines = [
            "# DrivAerML 3D Physical Evaluation Report",
            "",
            f"- **Checkpoint:** `{summary['checkpoint']}`",
            f"- **Split:** `{summary['split']}` ({pm['num_cases']} cases)",
            f"- **Parameters:** `{hm['num_parameters'] / 1e6:.3f}M`",
            f"- **Mean Full-Mesh Inference Time:** `{hm['mean_inference_time_s']:.3f} s/car`",
            f"- **Peak Reserved VRAM:** `{hm['peak_vram_reserved_gib']:.2f} GiB`",
            "",
            "## Surface & Integrated Aerodynamic Metrics",
            "",
            "| Metric | Value |",
            "| :--- | :---: |",
            f"| Surface Global Rel-L2 | `{pm['surface_rel_l2_global_mean']:.5f}` |",
        ]
        for ch_name, ch_val in pm["surface_rel_l2_channels_mean"].items():
            lines.append(f"| Surface `{ch_name}` Rel-L2 | `{ch_val:.5f}` |")
        lines.extend(
            [
                f"| Integrated $C_d$ MAE | `{pm['cd_mae']:.5f}` |",
                f"| Integrated $C_d$ Mean Rel-Error | `{pm['cd_rel_error_mean'] * 100:.2f}%` |",
                f"| Integrated $R^2(C_d)$ | `{pm['cd_r2']:.4f}` |",
                f"| Integrated $C_l$ MAE | `{pm['cl_mae']:.5f}` |",
                f"| Integrated $R^2(C_l)$ | `{pm['cl_r2']:.4f}` |",
            ]
        )

        if "volume_rel_l2_global_mean" in pm:
            lines.extend(
                [
                    "",
                    "## Volume Flow Field Metrics",
                    "",
                    "| Metric | Value |",
                    "| :--- | :---: |",
                    f"| Volume Global Rel-L2 | `{pm['volume_rel_l2_global_mean']:.5f}` |",
                ]
            )
            for ch_name, ch_val in pm["volume_rel_l2_channels_mean"].items():
                lines.append(f"| Volume `{ch_name}` Rel-L2 | `{ch_val:.5f}` |")

        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
