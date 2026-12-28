"""Computational performance, latency, memory, and speedup profiling."""

import time
from typing import Any, Dict
import torch
import torch.nn as nn

from src.evaluation.interfaces import BenchmarkProfiler
from src.training.interfaces import ModelWrapper


class HardwareProfiler(BenchmarkProfiler):
    """Profiles inference latency, GPU memory footprint, and numerical acceleration.

    Parameters
    ----------
    warmup_runs : int, default=5
        Number of warm-up iterations prior to timing.
    timing_runs : int, default=20
        Number of iterations averaged for timing estimation.
    trajectory_steps : int, default=20
        Number of discrete time steps in one full reference FEM trajectory
        (used to compute both single-instant and full-trajectory speedups).
    """

    def __init__(
        self,
        warmup_runs: int = 5,
        timing_runs: int = 20,
        trajectory_steps: int = 20,
    ) -> None:
        self.warmup_runs = int(warmup_runs)
        self.timing_runs = int(timing_runs)
        self.trajectory_steps = max(1, int(trajectory_steps))

    def profile_inference(
        self,
        model: Any,
        sample_batch: Any,
        device: torch.device,
        fem_reference_time_s: float = 120.0,
    ) -> Dict[str, float]:
        """Measure inference runtime, memory usage, and speedup over FEM.

        Parameters
        ----------
        model : Any
            The neural operator module (nn.Module) or ModelWrapper instance.
        sample_batch : Any
            Sample batch contract or tensor dictionary for forward execution.
        device : torch.device
            Target execution device.
        fem_reference_time_s : float, default=120.0
            Reference numerical solver time per sample (default: 120s in ABAQUS).

        Returns
        -------
        Dict[str, float]
            Dictionary of profiled metrics.
        """
        if isinstance(model, ModelWrapper):
            torch_module = model.get_torch_module()
        elif isinstance(model, nn.Module):
            torch_module = model
        else:
            raise TypeError(f"Expected nn.Module or ModelWrapper, got {type(model)}")

        torch_module.to(device)
        torch_module.eval()

        batch = self._transfer_to_device(sample_batch, device)

        # Batch size
        batch_size = 1
        if hasattr(batch, "batch_size"):
            batch_size = int(batch.batch_size)
        elif isinstance(batch, dict):
            for v in batch.values():
                if isinstance(v, torch.Tensor):
                    batch_size = v.shape[0]
                    break

        # 1. Warm-up runs
        with torch.no_grad():
            for _ in range(self.warmup_runs):
                if isinstance(model, ModelWrapper):
                    _ = model.forward(batch)
                elif isinstance(batch, dict) and "inputs" in batch:
                    _ = torch_module(batch["inputs"])
                else:
                    _ = torch_module(batch)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        # 2. Timing benchmark
        total_time_s = 0.0
        with torch.no_grad():
            if device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)

                start_event.record()
                for _ in range(self.timing_runs):
                    if isinstance(model, ModelWrapper):
                        _ = model.forward(batch)
                    elif isinstance(batch, dict) and "inputs" in batch:
                        _ = torch_module(batch["inputs"])
                    else:
                        _ = torch_module(batch)
                end_event.record()
                torch.cuda.synchronize(device)
                total_time_s = (start_event.elapsed_time(end_event) / 1000.0)
            else:
                t0 = time.perf_counter()
                for _ in range(self.timing_runs):
                    if isinstance(model, ModelWrapper):
                        _ = model.forward(batch)
                    elif isinstance(batch, dict) and "inputs" in batch:
                        _ = torch_module(batch["inputs"])
                    else:
                        _ = torch_module(batch)
                t1 = time.perf_counter()
                total_time_s = t1 - t0

        avg_latency_per_sample_s = total_time_s / (self.timing_runs * batch_size)
        avg_latency_ms = avg_latency_per_sample_s * 1000.0
        trajectory_latency_s = avg_latency_per_sample_s * float(self.trajectory_steps)
        trajectory_latency_ms = trajectory_latency_s * 1000.0

        # 3. Peak VRAM (allocated & reserved)
        peak_vram_mb = 0.0
        peak_vram_reserved_mb = 0.0
        if device.type == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            peak_vram_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        # 4. Parameter counts
        total_params = sum(p.numel() for p in torch_module.parameters())
        trainable_params = sum(p.numel() for p in torch_module.parameters() if p.requires_grad)

        # 5. Speedup factors vs ABAQUS FEM (single instant t* and full trajectory)
        speedup_single_instant = fem_reference_time_s / max(1e-6, avg_latency_per_sample_s)
        speedup_full_trajectory = fem_reference_time_s / max(1e-6, trajectory_latency_s)

        return {
            "inference_latency_ms_per_sample": float(avg_latency_ms),
            "inference_latency_ms_per_trajectory": float(trajectory_latency_ms),
            "trajectory_steps": float(self.trajectory_steps),
            "profile_batch_size": float(batch_size),
            "peak_vram_mb": float(peak_vram_mb),
            "peak_vram_reserved_mb": float(peak_vram_reserved_mb),
            "total_parameters": float(total_params),
            "trainable_parameters": float(trainable_params),
            "surrogate_speedup_vs_fem": float(speedup_single_instant),
            "surrogate_speedup_vs_fem_trajectory": float(speedup_full_trajectory),
        }

    def _transfer_to_device(self, batch: Any, device: torch.device) -> Any:
        """Transfer typed batch contracts or nested tensor containers to target device."""
        if hasattr(batch, "to") and callable(batch.to):
            return batch.to(device)
        if isinstance(batch, dict):
            return {k: self._transfer_to_device(v, device) for k, v in batch.items()}
        if isinstance(batch, list):
            return [self._transfer_to_device(v, device) for v in batch]
        return batch
