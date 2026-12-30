"""Training telemetry parsing, convergence KPI computation, and publication visualization."""

import csv
import json
import math
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.evaluation.interfaces import TrainingHistoryAnalyzer


def _to_finite_float(value: Any) -> Optional[float]:
    """Convert ``value`` to a finite float, returning ``None`` for missing/NaN/Inf."""
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _select_flops_unit(max_flops: float) -> Tuple[float, str]:
    """Select an appropriate SI scaling divisor and unit label for FLOPs axes."""
    if max_flops >= 1e18:
        return 1e18, "EFLOPs"
    if max_flops >= 1e15:
        return 1e15, "PFLOPs"
    if max_flops >= 1e12:
        return 1e12, "TFLOPs"
    if max_flops >= 1e9:
        return 1e9, "GFLOPs"
    return 1.0, "FLOPs"


class TrainingTelemetryAnalyzer(TrainingHistoryAnalyzer):
    """Parses training telemetry, computes solid mechanics convergence KPIs, and exports artifacts.

    Generates:
    - Tabular CSV dataset of error, pure GPU training time, and cumulative FLOPs per epoch
      (``training_history.csv``).
    - Preserved copy of raw JSONL telemetry (``training_metrics.jsonl``).
    - Multi-panel publication-grade epoch KPI dashboard (``training_curves.png``).
    - Compute-axis dashboard plotting Loss vs. GPU Hours, Loss vs. FLOPs, and
      Cumulative FLOPs vs. Pure GPU Training Time (``training_compute_curves.png``)
      whenever compute telemetry is present.
    - Rollback audit record (``rollback_audit.json``) extracted from ``latest.pt``
      when rollbacks occurred.
    """

    def analyze_and_export(
        self,
        metrics_file: Path,
        output_dir: Path,
        checkpoint_dir: Optional[Path] = None,
        flops_per_step: Optional[float] = None,
        steps_per_epoch: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Parse training metrics, compute convergence KPIs, export tables and plots.

        Parameters
        ----------
        metrics_file : Path
            Path to ``training_metrics.jsonl`` log file.
        output_dir : Path
            Destination directory under ``results/`` to write training data and KPI plots.
        checkpoint_dir : Optional[Path], default=None
            Directory containing ``latest.pt`` / ``parametros.txt`` for rollback audit.
            Defaults to ``metrics_file.parent`` when omitted.
        flops_per_step : Optional[float], default=None
            Optional post-hoc measured FLOPs per effective optimizer step used to
            reconstruct ``cumulative_flops`` when logged FLOPs are zero.
        steps_per_epoch : Optional[int], default=None
            Optional effective optimizer steps per epoch paired with ``flops_per_step``.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing ``'training_kpis'``, ``'artifacts'``, and
            ``'history_summary'``.
        """
        metrics_path = Path(metrics_file)
        if not metrics_path.exists():
            raise FileNotFoundError(f"Training metrics log file not found at: {metrics_path}")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        records = self.parse_telemetry(metrics_path)
        if not records:
            raise ValueError(f"No valid telemetry records found in: {metrics_path}")

        flops_reconstructed = self._maybe_reconstruct_flops(
            records=records,
            flops_per_step=flops_per_step,
            steps_per_epoch=steps_per_epoch,
        )

        audit_dir = Path(checkpoint_dir) if checkpoint_dir is not None else metrics_path.parent
        rollback_audit = self.extract_rollback_audit(audit_dir)

        kpis = self.compute_kpis(
            records=records,
            rollback_audit=rollback_audit,
            flops_reconstructed=flops_reconstructed,
        )

        # 1. Export CSV table of errors and compute telemetry per epoch
        csv_path = out_dir / "training_history.csv"
        self.export_csv(records, csv_path)

        # 2. Copy raw JSONL training log into results directory
        dest_jsonl = out_dir / "training_metrics.jsonl"
        if metrics_path.resolve() != dest_jsonl.resolve():
            shutil.copy2(metrics_path, dest_jsonl)

        artifacts: Dict[str, Path] = {
            "training_history_csv": csv_path,
            "training_metrics_log": dest_jsonl,
        }

        # 3. Export rollback audit JSON if rollback events were recorded
        if rollback_audit.get("rollback_count", 0) > 0 or rollback_audit.get("rollback_history"):
            audit_path = out_dir / "rollback_audit.json"
            with open(audit_path, "w", encoding="utf-8") as f:
                json.dump(rollback_audit, f, indent=2)
            artifacts["rollback_audit_json"] = audit_path

        # 4. Generate high-resolution 4-panel epoch KPI chart
        plot_path = out_dir / "training_curves.png"
        self.plot_training_kpis(records, kpis, plot_path)
        artifacts["training_curves_plot"] = plot_path

        # 5. Generate compute-axis curves (GPU hours & FLOPs) when telemetry exists
        has_compute_telemetry = any(
            ("elapsed_train_seconds" in r or "cumulative_flops" in r)
            for r in records
        )
        if has_compute_telemetry:
            compute_plot_path = out_dir / "training_compute_curves.png"
            self.plot_compute_curves(records, kpis, compute_plot_path)
            artifacts["training_compute_curves_plot"] = compute_plot_path

        return {
            "training_kpis": kpis,
            "artifacts": artifacts,
            "history_summary": records,
        }

    def _maybe_reconstruct_flops(
        self,
        records: List[Dict[str, Any]],
        flops_per_step: Optional[float],
        steps_per_epoch: Optional[int],
    ) -> bool:
        """Populate ``cumulative_flops`` post-hoc when logs recorded zero FLOPs."""
        if (
            flops_per_step is None
            or steps_per_epoch is None
            or float(flops_per_step) <= 0.0
            or int(steps_per_epoch) <= 0
        ):
            return False

        max_logged = max(
            (_to_finite_float(r.get("cumulative_flops")) or 0.0) for r in records
        )
        if max_logged > 0.0:
            return False

        flops_per_epoch = float(flops_per_step) * float(int(steps_per_epoch))
        for rec in records:
            epoch_idx = int(rec.get("epoch", 0))
            rec["cumulative_flops"] = float(epoch_idx) * flops_per_epoch
        return True

    def extract_rollback_audit(
        self,
        checkpoint_dir: Optional[Path],
    ) -> Dict[str, Any]:
        """Extract safeguard rollback history from ``latest.pt`` or ``parametros.txt``.

        Prefers ``latest.pt`` over ``best_model.pt`` because ``latest.pt`` captures
        every rollback up to the end of training, whereas ``best_model.pt`` may come
        from an earlier epoch.

        Parameters
        ----------
        checkpoint_dir : Optional[Path]
            Directory containing training checkpoints and ``parametros.txt``.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing ``rollback_count``, ``rollback_history``,
            ``source``, ``early_stopped``, and ``stop_reason``.
        """
        audit: Dict[str, Any] = {
            "rollback_count": 0,
            "rollback_history": [],
            "source": "none",
            "early_stopped": False,
            "stop_reason": None,
        }
        if checkpoint_dir is None:
            return audit

        ckpt_dir = Path(checkpoint_dir)
        if not ckpt_dir.exists():
            return audit

        for candidate_name in ("latest.pt", "best_model.pt"):
            candidate = ckpt_dir / candidate_name
            if not candidate.is_file():
                continue
            try:
                payload = torch.load(candidate, map_location="cpu", weights_only=False)
                if not isinstance(payload, dict):
                    continue
                safeguard_state = payload.get("safeguard_state_dict")
                if isinstance(safeguard_state, dict):
                    audit["rollback_count"] = int(safeguard_state.get("rollback_count", 0))
                    raw_history = safeguard_state.get("rollback_history", [])
                    audit["rollback_history"] = (
                        list(raw_history) if isinstance(raw_history, list) else []
                    )
                audit["early_stopped"] = bool(payload.get("early_stopped", False))
                audit["stop_reason"] = payload.get("stop_reason")
                audit["source"] = str(candidate)
                return audit
            except Exception:
                continue

        # Fallback: inspect parametros.txt for rollback_count / stop_reason
        param_file = ckpt_dir / "parametros.txt"
        if param_file.is_file():
            try:
                for line in param_file.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if stripped.startswith("rollback_count:"):
                        audit["rollback_count"] = int(
                            stripped.split("rollback_count:", 1)[1].strip()
                        )
                        audit["source"] = str(param_file)
                    elif stripped.startswith("early_stopped:"):
                        audit["early_stopped"] = (
                            stripped.split("early_stopped:", 1)[1].strip().lower() == "true"
                        )
                    elif stripped.startswith("stop_reason:"):
                        audit["stop_reason"] = stripped.split("stop_reason:", 1)[1].strip()
            except Exception:
                pass

        return audit

    def parse_telemetry(self, metrics_file: Path) -> List[Dict[str, Any]]:
        """Parse line-delimited JSON training records and compute timing deltas.

        Parameters
        ----------
        metrics_file : Path
            Path to JSONL file.

        Returns
        -------
        List[Dict[str, Any]]
            List of validated epoch records sorted by epoch number.
        """
        records: List[Dict[str, Any]] = []
        with open(metrics_file, "r", encoding="utf-8") as f:
            for line in f:
                clean = line.strip()
                if not clean:
                    continue
                try:
                    data = json.loads(clean)
                    if "epoch" in data and ("train" in data or "val" in data):
                        records.append(data)
                except json.JSONDecodeError:
                    continue

        records.sort(key=lambda r: int(r.get("epoch", 0)))

        # Add per-epoch duration calculations if timestamps exist
        for idx in range(len(records)):
            curr_ts = _to_finite_float(records[idx].get("timestamp")) or 0.0
            if idx == 0:
                records[idx]["epoch_duration_s"] = 0.0
            else:
                prev_ts = _to_finite_float(records[idx - 1].get("timestamp")) or 0.0
                records[idx]["epoch_duration_s"] = max(0.0, curr_ts - prev_ts)

        return records

    def compute_kpis(
        self,
        records: List[Dict[str, Any]],
        rollback_audit: Optional[Dict[str, Any]] = None,
        flops_reconstructed: bool = False,
    ) -> Dict[str, Any]:
        """Calculate quantitative optimization, compute, and rollback KPIs across epochs.

        NaN/Inf epoch records (e.g., from mid-epoch divergence rollbacks) are filtered
        out when determining the optimal validation checkpoint and convergence rates.

        Parameters
        ----------
        records : List[Dict[str, Any]]
            Parsed epoch telemetry records.
        rollback_audit : Optional[Dict[str, Any]], default=None
            Optional rollback audit dictionary from ``extract_rollback_audit``.
        flops_reconstructed : bool, default=False
            True when ``cumulative_flops`` was populated post-hoc from ``flops_per_step``.

        Returns
        -------
        Dict[str, Any]
            Calculated key performance indicators dictionary.
        """
        total_epochs = len(records)

        def get_loss_raw(
            record: Dict[str, Any],
            split: str,
            key: str = "loss_total",
        ) -> Optional[float]:
            sub = record.get(split, {})
            if isinstance(sub, dict):
                raw = sub.get(key, sub.get("loss"))
            else:
                raw = sub
            return _to_finite_float(raw)

        def get_loss_or_zero(
            record: Dict[str, Any],
            split: str,
            key: str = "loss_total",
        ) -> float:
            val = get_loss_raw(record, split, key)
            return val if val is not None else 0.0

        finite_val_records = [
            r for r in records if get_loss_raw(r, "val", "loss_total") is not None
        ]
        finite_train_records = [
            r for r in records if get_loss_raw(r, "train", "loss_total") is not None
        ]
        nan_epoch_count = sum(
            1
            for r in records
            if get_loss_raw(r, "val", "loss_total") is None
            or get_loss_raw(r, "train", "loss_total") is None
        )

        first = records[0]
        last = records[-1]
        first_finite_val = finite_val_records[0] if finite_val_records else first
        last_finite_val = finite_val_records[-1] if finite_val_records else last
        first_finite_train = finite_train_records[0] if finite_train_records else first
        last_finite_train = finite_train_records[-1] if finite_train_records else last

        # Identify best epoch strictly among finite validation records
        if finite_val_records:
            best_record = min(
                finite_val_records,
                key=lambda r: float(get_loss_raw(r, "val", "loss_total")),  # type: ignore[arg-type]
            )
        else:
            best_record = first
        best_epoch = int(best_record.get("epoch", 1))

        init_train = get_loss_or_zero(first_finite_train, "train", "loss_total")
        init_val = get_loss_or_zero(first_finite_val, "val", "loss_total")
        final_train = get_loss_or_zero(last_finite_train, "train", "loss_total")
        final_val = get_loss_or_zero(last_finite_val, "val", "loss_total")

        best_val = get_loss_or_zero(best_record, "val", "loss_total")
        best_train = get_loss_or_zero(best_record, "train", "loss_total")

        best_val_surf = get_loss_or_zero(best_record, "val", "loss_surf")
        best_val_vol = get_loss_or_zero(best_record, "val", "loss_vol")
        best_train_surf = get_loss_or_zero(best_record, "train", "loss_surf")
        best_train_vol = get_loss_or_zero(best_record, "train", "loss_vol")

        final_val_surf = get_loss_or_zero(last_finite_val, "val", "loss_surf")
        final_val_vol = get_loss_or_zero(last_finite_val, "val", "loss_vol")

        train_red_pct = max(0.0, (1.0 - (final_train / max(1e-12, init_train))) * 100.0)
        val_red_pct = max(0.0, (1.0 - (best_val / max(1e-12, init_val))) * 100.0)

        best_gap = best_val - best_train
        final_gap = final_val - final_train

        finite_lrs = [
            val for val in (_to_finite_float(r.get("lr")) for r in records) if val is not None
        ]
        init_lr = finite_lrs[0] if finite_lrs else 0.0
        final_lr = finite_lrs[-1] if finite_lrs else 0.0
        min_lr = min(finite_lrs) if finite_lrs else 0.0

        total_train_seconds = max(
            (_to_finite_float(r.get("elapsed_train_seconds")) or 0.0) for r in records
        )
        total_cumulative_flops = max(
            (_to_finite_float(r.get("cumulative_flops")) or 0.0) for r in records
        )
        best_train_seconds = (
            _to_finite_float(best_record.get("elapsed_train_seconds")) or 0.0
        )
        best_cumulative_flops = (
            _to_finite_float(best_record.get("cumulative_flops")) or 0.0
        )

        # Assessment heuristic
        if final_val > 1.25 * best_val and best_epoch < total_epochs * 0.7:
            status = f"Mild Overfitting Detected after Epoch {best_epoch}"
        elif val_red_pct >= 50.0:
            status = f"Strong Convergence ({val_red_pct:.1f}% Error Drop, Peak at Epoch {best_epoch})"
        elif val_red_pct >= 20.0:
            status = f"Moderate Convergence (Peak at Epoch {best_epoch})"
        else:
            status = f"Plateaued / Baseline Improvement (Epoch {best_epoch})"

        audit = rollback_audit or {}
        rollback_count = int(audit.get("rollback_count", 0))
        rollback_history = list(audit.get("rollback_history", []))

        return {
            "total_epochs": total_epochs,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "best_train_loss": best_train,
            "initial_train_loss": init_train,
            "initial_val_loss": init_val,
            "final_train_loss": final_train,
            "final_val_loss": final_val,
            "best_val_loss_surf": best_val_surf,
            "best_val_loss_vol": best_val_vol,
            "best_train_loss_surf": best_train_surf,
            "best_train_loss_vol": best_train_vol,
            "final_val_loss_surf": final_val_surf,
            "final_val_loss_vol": final_val_vol,
            "train_loss_reduction_pct": train_red_pct,
            "val_loss_reduction_pct": val_red_pct,
            "generalization_gap_best": best_gap,
            "generalization_gap_final": final_gap,
            "initial_lr": init_lr,
            "final_lr": final_lr,
            "min_lr": min_lr,
            "nan_epoch_count": nan_epoch_count,
            "total_train_seconds": float(total_train_seconds),
            "total_train_hours": float(total_train_seconds / 3600.0),
            "best_epoch_train_hours": float(best_train_seconds / 3600.0),
            "total_cumulative_flops": float(total_cumulative_flops),
            "best_epoch_cumulative_flops": float(best_cumulative_flops),
            "flops_reconstructed": bool(flops_reconstructed),
            "rollback_count": rollback_count,
            "rollback_history": rollback_history,
            "early_stopped": bool(audit.get("early_stopped", False)),
            "stop_reason": audit.get("stop_reason"),
            "convergence_status": status,
        }

    def export_csv(self, records: List[Dict[str, Any]], output_path: Path) -> Path:
        """Write tabular epoch progression and compute telemetry into a CSV file.

        Parameters
        ----------
        records : List[Dict[str, Any]]
            Parsed epoch records.
        output_path : Path
            Destination CSV file path.

        Returns
        -------
        Path
            Path to created CSV file.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "epoch",
            "train_loss_total",
            "train_loss_surf",
            "train_loss_vol",
            "val_loss_total",
            "val_loss_surf",
            "val_loss_vol",
            "lr",
            "timestamp",
            "epoch_duration_s",
            "elapsed_train_seconds",
            "elapsed_train_hours",
            "cumulative_flops",
        ]

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in records:
                tr = r.get("train", {}) if isinstance(r.get("train"), dict) else {}
                va = r.get("val", {}) if isinstance(r.get("val"), dict) else {}
                elapsed_s = _to_finite_float(r.get("elapsed_train_seconds"))
                elapsed_h = (elapsed_s / 3600.0) if elapsed_s is not None else ""
                cum_flops = _to_finite_float(r.get("cumulative_flops"))
                row = {
                    "epoch": r.get("epoch", 0),
                    "train_loss_total": tr.get("loss_total", tr.get("loss", "")),
                    "train_loss_surf": tr.get("loss_surf", ""),
                    "train_loss_vol": tr.get("loss_vol", ""),
                    "val_loss_total": va.get("loss_total", va.get("loss", "")),
                    "val_loss_surf": va.get("loss_surf", ""),
                    "val_loss_vol": va.get("loss_vol", ""),
                    "lr": r.get("lr", ""),
                    "timestamp": r.get("timestamp", ""),
                    "epoch_duration_s": f"{float(r.get('epoch_duration_s', 0.0)):.2f}",
                    "elapsed_train_seconds": (
                        f"{elapsed_s:.2f}" if elapsed_s is not None else ""
                    ),
                    "elapsed_train_hours": (
                        f"{elapsed_h:.6f}" if isinstance(elapsed_h, float) else ""
                    ),
                    "cumulative_flops": (
                        f"{cum_flops:.6e}" if cum_flops is not None else ""
                    ),
                }
                writer.writerow(row)

        return output_path

    def _extract_loss_array(
        self,
        records: List[Dict[str, Any]],
        split: str,
        key: str = "loss_total",
    ) -> np.ndarray:
        """Extract a float64 array where missing or non-finite values become ``np.nan``."""
        values: List[float] = []
        for rec in records:
            sub = rec.get(split, {})
            raw = sub.get(key, sub.get("loss")) if isinstance(sub, dict) else sub
            finite = _to_finite_float(raw)
            values.append(finite if finite is not None else float("nan"))
        return np.array(values, dtype=np.float64)

    def _safe_positive_log(self, arr: np.ndarray) -> np.ndarray:
        """Clamp finite values to >= 1e-12 while preserving ``np.nan`` gaps."""
        return np.where(np.isfinite(arr), np.maximum(arr, 1e-12), np.nan)

    def plot_training_kpis(
        self,
        records: List[Dict[str, Any]],
        kpis: Dict[str, Any],
        output_path: Path,
    ) -> Path:
        """Render publication-grade 4-panel epoch KPI diagnostic chart.

        Parameters
        ----------
        records : List[Dict[str, Any]]
            Telemetry history records.
        kpis : Dict[str, Any]
            Computed summary KPIs.
        output_path : Path
            Destination PNG image path.

        Returns
        -------
        Path
            Path to saved figure.
        """
        epochs = np.array([int(r["epoch"]) for r in records])
        train_tot = self._extract_loss_array(records, "train", "loss_total")
        val_tot = self._extract_loss_array(records, "val", "loss_total")

        has_components = any(
            isinstance(r.get("train"), dict)
            and "loss_surf" in r["train"]
            and "loss_vol" in r["train"]
            for r in records
        )
        if has_components:
            tr_surf = self._extract_loss_array(records, "train", "loss_surf")
            va_surf = self._extract_loss_array(records, "val", "loss_surf")
            tr_vol = self._extract_loss_array(records, "train", "loss_vol")
            va_vol = self._extract_loss_array(records, "val", "loss_vol")

        lrs = np.array(
            [
                (_to_finite_float(r.get("lr")) if _to_finite_float(r.get("lr")) is not None else np.nan)
                for r in records
            ],
            dtype=np.float64,
        )
        gaps = val_tot - train_tot
        best_epoch = int(kpis["best_epoch"])
        best_val = max(float(kpis["best_val_loss"]), 1e-12)
        rollback_epochs = [
            int(ev["epoch"])
            for ev in kpis.get("rollback_history", [])
            if isinstance(ev, dict) and "epoch" in ev
        ]

        safe_train_tot = self._safe_positive_log(train_tot)
        safe_val_tot = self._safe_positive_log(val_tot)

        fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True)
        if len(epochs) == 1:
            axes[0, 0].set_xlim(0.5, 1.5)

        # Panel 1: Total Loss Progression (Semilog-y)
        ax1 = axes[0, 0]
        ax1.semilogy(epochs, safe_train_tot, color="#1f77b4", linewidth=2.0, label="Train Loss (Rel L2)")
        ax1.semilogy(epochs, safe_val_tot, color="#d62728", linewidth=2.0, label="Val Loss (Rel L2)")
        ax1.axvline(
            best_epoch,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.8,
            alpha=0.85,
            label=f"Best Model (Epoch {best_epoch})",
        )
        for idx_rb, rb_ep in enumerate(rollback_epochs):
            ax1.axvline(
                rb_ep,
                color="#ff7f0e",
                linestyle=":",
                linewidth=1.6,
                alpha=0.9,
                label="Safeguard Rollback" if idx_rb == 0 else None,
            )
        ax1.scatter([best_epoch], [best_val], color="#2ca02c", s=80, zorder=5)
        ax1.annotate(
            f"  Best Val: {best_val:.4e}",
            xy=(best_epoch, best_val),
            xytext=(best_epoch + 1, best_val * 1.05),
            fontweight="bold",
            color="#1b631b",
            fontsize=10,
        )
        ax1.set_title("Total Relative L2 Loss Progression (Log Scale)", fontsize=13, fontweight="bold")
        ax1.set_ylabel("Relative L2 Loss (Log Scale)", fontsize=11)
        ax1.grid(True, which="both", linestyle="--", alpha=0.4)
        ax1.legend(loc="upper right", framealpha=0.9)

        # Panel 2: Component Breakdown (Surface Contact vs Volume Continuum)
        ax2 = axes[0, 1]
        if has_components:
            ax2.semilogy(epochs, self._safe_positive_log(tr_surf), color="#008080", linewidth=1.8, label="Train Surface Loss")
            ax2.semilogy(epochs, self._safe_positive_log(va_surf), color="#008080", linestyle="--", linewidth=1.8, label="Val Surface Loss")
            ax2.semilogy(epochs, self._safe_positive_log(tr_vol), color="#ff7f0e", linewidth=1.8, label="Train Volume Loss")
            ax2.semilogy(epochs, self._safe_positive_log(va_vol), color="#ff7f0e", linestyle="--", linewidth=1.8, label="Val Volume Loss")
            ax2.axvline(best_epoch, color="#2ca02c", linestyle="--", linewidth=1.5, alpha=0.6)
            ax2.set_title("Physical Loss Decomposition (Surface Contact vs Volume)", fontsize=13, fontweight="bold")
            ax2.set_ylabel("Component Rel L2 Loss", fontsize=11)
            ax2.legend(loc="upper right", framealpha=0.9, fontsize=9)
        else:
            ax2.plot(epochs, train_tot, color="#1f77b4", linewidth=2.0, label="Train Loss (Linear)")
            ax2.plot(epochs, val_tot, color="#d62728", linewidth=2.0, label="Val Loss (Linear)")
            ax2.set_title("Total Loss Progression (Linear Scale)", fontsize=13, fontweight="bold")
            ax2.set_ylabel("Relative L2 Loss", fontsize=11)
            ax2.legend(loc="upper right")
        ax2.grid(True, which="both", linestyle="--", alpha=0.4)

        # Panel 3: Generalization Gap (Val - Train)
        ax3 = axes[1, 0]
        ax3.plot(epochs, gaps, color="#8c564b", linewidth=1.8, label=r"Generalization Gap ($\mathcal{L}_{val} - \mathcal{L}_{train}$)")
        ax3.axhline(0.0, color="black", linestyle=":", linewidth=1.2, alpha=0.7)
        ax3.axvline(best_epoch, color="#2ca02c", linestyle="--", linewidth=1.5, alpha=0.7, label=f"Best Model (Epoch {best_epoch})")
        finite_gap_mask = np.isfinite(gaps)
        ax3.fill_between(
            epochs,
            0,
            np.where(finite_gap_mask, gaps, 0.0),
            where=(finite_gap_mask & (gaps >= 0)),
            color="#2ca02c",
            alpha=0.15,
            label="Standard Gap Range",
        )
        ax3.fill_between(
            epochs,
            0,
            np.where(finite_gap_mask, gaps, 0.0),
            where=(finite_gap_mask & (gaps < 0)),
            color="#1f77b4",
            alpha=0.15,
            label="Val < Train",
        )
        ax3.set_title(r"Generalization Dynamics: Gap ($\mathcal{L}_{val} - \mathcal{L}_{train}$)", fontsize=13, fontweight="bold")
        ax3.set_xlabel("Epoch Number", fontsize=11)
        ax3.set_ylabel("Loss Difference", fontsize=11)
        ax3.grid(True, linestyle="--", alpha=0.4)
        ax3.legend(loc="upper right", framealpha=0.9, fontsize=9)

        # Panel 4: Learning Rate Schedule & Training Dynamics
        ax4 = axes[1, 1]
        ax4.plot(epochs, lrs, color="#9467bd", linewidth=2.0, label="Learning Rate Schedule")
        for idx_rb, rb_ep in enumerate(rollback_epochs):
            ax4.axvline(
                rb_ep,
                color="#ff7f0e",
                linestyle=":",
                linewidth=1.6,
                alpha=0.9,
                label="Safeguard Rollback" if idx_rb == 0 else None,
            )
        finite_pos_lrs = lrs[np.isfinite(lrs) & (lrs > 0.0)]
        if finite_pos_lrs.size > 0 and (
            float(np.max(finite_pos_lrs)) / max(1e-12, float(np.min(finite_pos_lrs))) > 10.0
        ):
            ax4.set_yscale("log")
        ax4.set_title("Optimization Dynamics: Learning Rate Annealing", fontsize=13, fontweight="bold")
        ax4.set_xlabel("Epoch Number", fontsize=11)
        ax4.set_ylabel("Learning Rate", fontsize=11)
        ax4.grid(True, which="both", linestyle="--", alpha=0.4)
        ax4.legend(loc="upper right", framealpha=0.9)

        red_pct = kpis.get("val_loss_reduction_pct", 0.0)
        best_gap = kpis.get("generalization_gap_best", 0.0)
        rb_count = int(kpis.get("rollback_count", 0))
        subtitle = (
            f"Optimization Summary: {len(epochs)} Epochs | "
            f"Best Val: {best_val:.4e} (Epoch {best_epoch}) | "
            f"Val Reduction: {red_pct:.1f}% | "
            f"Best Gap: {best_gap:+.4e} | Rollbacks: {rb_count}"
        )

        plt.suptitle(
            "Surrogate Neural Operator Training Telemetry & Optimization KPIs\n" + subtitle,
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )

        fig.tight_layout(rect=[0, 0.02, 1, 0.93])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        return output_path

    def plot_compute_curves(
        self,
        records: List[Dict[str, Any]],
        kpis: Dict[str, Any],
        output_path: Path,
    ) -> Path:
        """Render 3-panel compute-axis dashboard: Loss vs. Time, Loss vs. FLOPs, FLOPs vs. Time.

        Parameters
        ----------
        records : List[Dict[str, Any]]
            Telemetry history records containing ``elapsed_train_seconds`` and/or
            ``cumulative_flops``.
        kpis : Dict[str, Any]
            Computed summary KPIs.
        output_path : Path
            Destination PNG image path.

        Returns
        -------
        Path
            Path to saved compute-curves figure.
        """
        epochs = np.array([int(r["epoch"]) for r in records])
        train_hours = np.array(
            [
                (_to_finite_float(r.get("elapsed_train_seconds")) or 0.0) / 3600.0
                for r in records
            ],
            dtype=np.float64,
        )
        cum_flops = np.array(
            [(_to_finite_float(r.get("cumulative_flops")) or 0.0) for r in records],
            dtype=np.float64,
        )
        safe_train_tot = self._safe_positive_log(
            self._extract_loss_array(records, "train", "loss_total")
        )
        safe_val_tot = self._safe_positive_log(
            self._extract_loss_array(records, "val", "loss_total")
        )

        best_epoch = int(kpis["best_epoch"])
        best_val = max(float(kpis["best_val_loss"]), 1e-12)
        best_hours = float(kpis.get("best_epoch_train_hours", 0.0))
        best_flops = float(kpis.get("best_epoch_cumulative_flops", 0.0))

        epoch_to_hours = {int(ep): float(hr) for ep, hr in zip(epochs, train_hours)}
        epoch_to_flops = {int(ep): float(fl) for ep, fl in zip(epochs, cum_flops)}
        rollback_epochs = [
            int(ev["epoch"])
            for ev in kpis.get("rollback_history", [])
            if isinstance(ev, dict) and "epoch" in ev
        ]

        has_time = bool(np.max(train_hours) > 0.0)
        has_flops = bool(np.max(cum_flops) > 0.0)
        flops_scale, flops_unit = _select_flops_unit(
            float(np.max(cum_flops)) if has_flops else 1.0
        )
        scaled_flops = cum_flops / flops_scale

        fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

        # Panel 1: Loss vs. Pure GPU Training Time (hours)
        ax1 = axes[0]
        if has_time:
            ax1.semilogy(train_hours, safe_train_tot, color="#1f77b4", linewidth=2.0, label="Train Loss")
            ax1.semilogy(train_hours, safe_val_tot, color="#d62728", linewidth=2.0, label="Val Loss")
            ax1.axvline(
                best_hours,
                color="#2ca02c",
                linestyle="--",
                linewidth=1.6,
                label=f"Best ({best_hours:.2f} h, Ep {best_epoch})",
            )
            ax1.scatter([best_hours], [best_val], color="#2ca02c", s=70, zorder=5)
            for idx_rb, rb_ep in enumerate(rollback_epochs):
                if rb_ep in epoch_to_hours:
                    ax1.axvline(
                        epoch_to_hours[rb_ep],
                        color="#ff7f0e",
                        linestyle=":",
                        linewidth=1.5,
                        label="Rollback" if idx_rb == 0 else None,
                    )
            ax1.set_xlabel("Pure GPU Training Time [hours]", fontsize=11)
            ax1.set_ylabel("Native Loss (Log Scale)", fontsize=11)
            ax1.legend(loc="upper right", fontsize=9, framealpha=0.9)
        else:
            ax1.text(
                0.5,
                0.5,
                "elapsed_train_seconds == 0.0\n(No pure GPU timing recorded)",
                ha="center",
                va="center",
                transform=ax1.transAxes,
                fontsize=11,
                color="#555555",
            )
            ax1.set_xlabel("Pure GPU Training Time [hours]", fontsize=11)
        ax1.set_title("Loss vs. Pure GPU Training Time", fontsize=12, fontweight="bold")
        ax1.grid(True, which="both", linestyle="--", alpha=0.4)

        # Panel 2: Loss vs. Cumulative FLOPs
        ax2 = axes[1]
        if has_flops:
            ax2.semilogy(scaled_flops, safe_train_tot, color="#1f77b4", linewidth=2.0, label="Train Loss")
            ax2.semilogy(scaled_flops, safe_val_tot, color="#d62728", linewidth=2.0, label="Val Loss")
            best_flops_scaled = best_flops / flops_scale
            ax2.axvline(
                best_flops_scaled,
                color="#2ca02c",
                linestyle="--",
                linewidth=1.6,
                label=f"Best ({best_flops_scaled:.2f} {flops_unit})",
            )
            ax2.scatter([best_flops_scaled], [best_val], color="#2ca02c", s=70, zorder=5)
            for idx_rb, rb_ep in enumerate(rollback_epochs):
                if rb_ep in epoch_to_flops:
                    ax2.axvline(
                        epoch_to_flops[rb_ep] / flops_scale,
                        color="#ff7f0e",
                        linestyle=":",
                        linewidth=1.5,
                        label="Rollback" if idx_rb == 0 else None,
                    )
            ax2.set_xlabel(f"Cumulative Compute [{flops_unit}]", fontsize=11)
            ax2.set_ylabel("Native Loss (Log Scale)", fontsize=11)
            ax2.legend(loc="upper right", fontsize=9, framealpha=0.9)
        else:
            ax2.text(
                0.5,
                0.5,
                "cumulative_flops == 0.0\nRun scripts/profile_flops.py --backfill_metrics\n"
                "or pass --flops_per_step to scripts/evaluate_model.py",
                ha="center",
                va="center",
                transform=ax2.transAxes,
                fontsize=10,
                color="#555555",
            )
            ax2.set_xlabel("Cumulative Compute [FLOPs]", fontsize=11)
        ax2.set_title("Loss vs. Cumulative FLOPs", fontsize=12, fontweight="bold")
        ax2.grid(True, which="both", linestyle="--", alpha=0.4)

        # Panel 3: Cumulative FLOPs vs. Pure GPU Training Time
        ax3 = axes[2]
        if has_time and has_flops:
            ax3.plot(train_hours, scaled_flops, color="#9467bd", linewidth=2.2, label=f"Cumulative {flops_unit}")
            total_s = max(float(kpis.get("total_train_seconds", 0.0)), 1e-9)
            eff_tflops = float(kpis.get("total_cumulative_flops", 0.0)) / total_s / 1e12
            ax3.annotate(
                f"Avg Throughput:\n{eff_tflops:.2f} TFLOP/s",
                xy=(train_hours[-1], scaled_flops[-1]),
                xytext=(0.08, 0.80),
                textcoords="axes fraction",
                fontsize=10,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f5eef8", "edgecolor": "#9467bd"},
            )
            ax3.set_xlabel("Pure GPU Training Time [hours]", fontsize=11)
            ax3.set_ylabel(f"Cumulative Compute [{flops_unit}]", fontsize=11)
            ax3.legend(loc="lower right", fontsize=9, framealpha=0.9)
        elif has_time:
            ax3.plot(train_hours, epochs, color="#17becf", linewidth=2.0, label="Completed Epochs")
            ax3.set_xlabel("Pure GPU Training Time [hours]", fontsize=11)
            ax3.set_ylabel("Completed Epochs", fontsize=11)
            ax3.legend(loc="lower right", fontsize=9, framealpha=0.9)
            ax3.text(
                0.05,
                0.82,
                "FLOPs not yet profiled\n(showing Epochs vs. Time)",
                transform=ax3.transAxes,
                fontsize=9.5,
                color="#555555",
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f0f9fa", "edgecolor": "#17becf"},
            )
        else:
            ax3.text(
                0.5,
                0.5,
                "Insufficient compute telemetry\n(elapsed_train_seconds & cumulative_flops are 0)",
                ha="center",
                va="center",
                transform=ax3.transAxes,
                fontsize=10,
                color="#555555",
            )
            ax3.set_xlabel("Pure GPU Training Time [hours]", fontsize=11)
        ax3.set_title("Cumulative FLOPs vs. Training Time", fontsize=12, fontweight="bold")
        ax3.grid(True, which="both", linestyle="--", alpha=0.4)

        total_h = float(kpis.get("total_train_hours", 0.0))
        total_fl = float(kpis.get("total_cumulative_flops", 0.0))
        flops_tag = (
            f"{total_fl / flops_scale:.2f} {flops_unit}"
            + (" (reconstructed)" if kpis.get("flops_reconstructed") else "")
            if has_flops
            else "N/A"
        )
        plt.suptitle(
            f"Compute-Axis Training Dynamics | Pure GPU Time: {total_h:.2f} h | "
            f"Total Compute: {flops_tag} | Rollbacks: {int(kpis.get('rollback_count', 0))}",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )

        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        return output_path
