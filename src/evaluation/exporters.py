"""Report and benchmark artifact exporters."""

import json
from pathlib import Path
from typing import Any, Dict

from src.evaluation.interfaces import ReportExporter


class MarkdownReportExporter(ReportExporter):
    """Serializes evaluation results into a publication-ready Markdown report table."""

    def export(self, summary: Dict[str, Any], output_dir: Path) -> Dict[str, Path]:
        """Generate and save evaluation_summary.md.

        Parameters
        ----------
        summary : Dict[str, Any]
            Comprehensive evaluation record.
        output_dir : Path
            Target output directory.

        Returns
        -------
        Dict[str, Path]
            Dictionary pointing to the created markdown report.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "evaluation_summary.md"

        phys = summary.get("physical_metrics", {})
        feas = summary.get("feasibility_metrics", {})
        comp = summary.get("computational_metrics", {})
        ckpt = summary.get("checkpoint", "Unknown")
        eval_cost_metric = str(summary.get("eval_cost_metric", "all"))

        rel_l2 = phys.get("rel_l2_overall", 0.0) * 100.0
        joint_l2 = phys.get("joint_4channel_rel_l2")
        surf_l2 = phys.get("surface_rel_l2", 0.0) * 100.0
        vol_l2 = phys.get("volume_rel_l2", 0.0) * 100.0
        l_inf = phys.get("l_inf_max_mm", 0.0)
        h1 = phys.get("sobolev_h1_semi_norm", 0.0) * 100.0
        plt_l2 = phys.get("plt_per_sample_rel_l2")
        plt_traj_4ch_l2 = phys.get("plt_traj_4channel_rel_l2")
        updet_l2 = phys.get("updet_channel_rel_l2")
        smart_l2 = phys.get("smart_combined_rel_l2")

        max_pen = feas.get("max_die_penetration_mm", 0.0)
        mean_pen = feas.get("mean_die_penetration_mm", 0.0)
        viol_rate = feas.get("penetration_violation_rate_pct", 0.0)
        feas_pass = "PASS" if feas.get("contact_feasibility_pass", 1.0) == 1.0 else "FAIL"

        latency_ms = comp.get("inference_latency_ms_per_sample", 0.0)
        traj_steps = int(comp.get("trajectory_steps", 20))
        traj_latency_ms = comp.get(
            "inference_latency_ms_per_trajectory",
            latency_ms * traj_steps,
        )
        vram = comp.get("peak_vram_mb", 0.0)
        vram_reserved = comp.get("peak_vram_reserved_mb")
        params = int(comp.get("trainable_parameters", 0))
        speedup = comp.get("surrogate_speedup_vs_fem", 0.0)
        speedup_traj = comp.get(
            "surrogate_speedup_vs_fem_trajectory",
            speedup / max(1, traj_steps),
        )

        joint_row = ""
        if joint_l2 is not None:
            joint_pct = joint_l2 * 100.0
            joint_assessment = "Excellent" if joint_pct < 1.0 else ("Adequate" if joint_pct < 5.0 else "Moderate")
            joint_row = f"| **Joint 4-Channel Relative L2 Error (Literature)** | **{joint_pct:.2f}%** | < 1.0% | {joint_assessment} |\n"

        cross_paper_rows = ""
        if any(m is not None for m in (plt_l2, plt_traj_4ch_l2, updet_l2, smart_l2)):
            metric_entries = [
                ("global_rel_l2", "Unified Global Full-Field Rel-L2 (mm)", phys.get("rel_l2_overall"), "Unified benchmark ranking"),
                ("joint_4channel", "Joint 4-Channel Rel-L2 [x, y, ux, uy] (per-snapshot)", joint_l2, "Geo-FNO / Transolver snapshot 4-ch"),
                ("plt", "PLT Native Per-Sample Frobenius Rel-L2 (2-ch disp)", plt_l2, "PLT displacement metric (physical mm)"),
                ("plt_traj_4channel", "PLT Paper Fig. 3 Full-Traj 4-Ch Rel-L2 [X, Y, ux, uy]", plt_traj_4ch_l2, "PLT paper Fig. 3 / Table 2 (full_trajectory_relative_l2)"),
                ("updet", "uPDEt Native Channel-Avg Rel-L2 (Eq. 6)", updet_l2, "uPDEt paper Eq. (6) (1/(Cs+Cv))"),
                ("smart", "SMART Native Combined Rel-L2 (surf + vol)", smart_l2, "SMART native CombinedLoss (dim=-2)"),
            ]
            cross_paper_rows += f"\n#### Cross-Paper Test Cost Function Breakdown (Selected: `{eval_cost_metric}`)\n"
            cross_paper_rows += "| Cost Function | Value | Scope / Paper Reference |\n"
            cross_paper_rows += "| :--- | :--- | :--- |\n"
            for code, label, val, ref in metric_entries:
                if val is None:
                    continue
                if eval_cost_metric != "all" and eval_cost_metric != code:
                    continue
                marker = " *(selected)*" if eval_cost_metric == code else ""
                cross_paper_rows += f"| **{label}**{marker} | **{val * 100.0:.3f}%** (`{val:.5f}`) | {ref} |\n"

        vram_reserved_row = ""
        if vram_reserved is not None:
            vram_reserved_row = f"| **Peak GPU VRAM Reserved** | **{vram_reserved:.1f} MB** |\n"

        content = f"""# Surrogate Benchmark Evaluation Report

**Checkpoint:** `{ckpt}`  
**Evaluation Cost Scope:** `{eval_cost_metric}`

---

### 1. Physical Accuracy Metrics (Real Physical Units: mm)
| Metric | Value | Reference Standard | Assessment |
| :--- | :--- | :--- | :--- |
| **Pure Displacement Relative L2 Error** | **{rel_l2:.2f}%** | < 5.0% | {"Excellent" if rel_l2 < 5.0 else "Adequate"} |
{joint_row}| **Surface Contact L2 Error** | **{surf_l2:.2f}%** | < 6.0% | {"Strong Contact Adherence" if surf_l2 < 6.0 else "Moderate"} |
| **Volume Interior L2 Error** | **{vol_l2:.2f}%** | < 5.0% | {"Accurate Continuum Flow" if vol_l2 < 5.0 else "Moderate"} |
| **Maximum Pointwise Error (L_inf)** | **{l_inf:.3f} mm** | Peak displacement: ~6.5 mm | Peak localized deviation |
| **Sobolev H1 Semi-Norm Error** | **{h1:.2f}%** | < 10.0% | Strain gradient fidelity |
{cross_paper_rows}
---

### 2. Solid Mechanics Feasibility (Die Non-Penetration Constraint)
| Metric | Value | Constraint Threshold | Status |
| :--- | :--- | :--- | :--- |
| **Max Die Penetration Depth** | **{max_pen:.4f} mm** | < 0.05 mm | **{feas_pass}** |
| **Mean Die Penetration** | **{mean_pen:.4f} mm** | < 0.01 mm | **{feas_pass}** |
| **Contact Violation Rate** | **{viol_rate:.1f}%** of boundary nodes | < 5.0% | **{feas_pass}** |

---

### 3. Computational Performance vs. Numerical Solver (ABAQUS FEM)
| Hardware / Execution Metric | Evaluated Value |
| :--- | :--- |
| **Inference Latency per Instant (`t*`)** | **{latency_ms:.2f} ms** |
| **Inference Latency per Full Trajectory ({traj_steps} steps)** | **{traj_latency_ms:.2f} ms** |
| **Peak GPU VRAM Allocated** | **{vram:.1f} MB** |
{vram_reserved_row}| **Trainable Parameters** | **{params:,}** |
| **Abaqus FEM Solver Runtime (Full Trajectory)** | ~120.0 seconds / simulation |
| **Surrogate Speedup (Single Instant `t*` vs. FEM)** | **{speedup:,.0f}x Faster** |
| **Surrogate Speedup (Full {traj_steps}-Step Trajectory vs. FEM)** | **{speedup_traj:,.0f}x Faster** |
"""
        # 4. Training Convergence, Compute & Safeguard Audit (if available)
        train_kpis = summary.get("training_kpis")
        if train_kpis:
            tot_epochs = train_kpis.get("total_epochs", "N/A")
            best_epoch = train_kpis.get("best_epoch", "N/A")
            init_val = train_kpis.get("initial_val_loss", 0.0)
            init_tr = train_kpis.get("initial_train_loss", 0.0)
            best_val = train_kpis.get("best_val_loss", 0.0)
            val_red = train_kpis.get("val_loss_reduction_pct", 0.0)
            fin_tr = train_kpis.get("final_train_loss", 0.0)
            fin_val = train_kpis.get("final_val_loss", 0.0)
            tr_surf = train_kpis.get("best_train_loss_surf", 0.0)
            val_surf = train_kpis.get("best_val_loss_surf", 0.0)
            tr_vol = train_kpis.get("best_train_loss_vol", 0.0)
            val_vol = train_kpis.get("best_val_loss_vol", 0.0)
            best_gap = train_kpis.get("generalization_gap_best", 0.0)
            init_lr = train_kpis.get("initial_lr", 0.0)
            final_lr = train_kpis.get("final_lr", 0.0)
            status = train_kpis.get("convergence_status", "Completed")
            total_hours = float(train_kpis.get("total_train_hours", 0.0))
            total_flops = float(train_kpis.get("total_cumulative_flops", 0.0))
            rb_count = int(train_kpis.get("rollback_count", 0))
            rb_history = train_kpis.get("rollback_history", [])

            compute_rows = ""
            if total_hours > 0.0:
                compute_rows += f"| **Pure GPU Training Time** | **{total_hours:.2f} h** | Best at {float(train_kpis.get('best_epoch_train_hours', 0.0)):.2f} h |\n"
            if total_flops > 0.0:
                recon_tag = " (reconstructed)" if train_kpis.get("flops_reconstructed") else ""
                compute_rows += f"| **Total Cumulative FLOPs** | **{total_flops:.3e}**{recon_tag} | Best at {float(train_kpis.get('best_epoch_cumulative_flops', 0.0)):.3e} |\n"
            compute_rows += f"| **Safeguard Rollbacks** | **{rb_count}** | NaN epochs: {int(train_kpis.get('nan_epoch_count', 0))} |\n"

            content += f"""
---

### 4. Training Convergence & Optimization KPIs
| Training Metric / KPI | Value | Reference / Status |
| :--- | :--- | :--- |
| **Total Completed Epochs** | **{tot_epochs}** | Full training schedule executed |
| **Optimal Checkpoint Epoch** | **Epoch {best_epoch}** | Lowest validation error checkpoint |
| **Initial Total Loss (Epoch 1)** | **{init_val:.4e}** (Train: {init_tr:.4e}) | Optimization starting point |
| **Optimal Validation Loss** | **{best_val:.4e}** | **{val_red:.1f}% Total Reduction** |
| **Final Epoch Total Loss** | Train: **{fin_tr:.4e}** | Val: **{fin_val:.4e}** | Terminal training state |
| **Surface Contact Loss (Best)** | Train: **{tr_surf:.4e}** | Val: **{val_surf:.4e}** | Boundary contact adherence |
| **Volume Interior Loss (Best)** | Train: **{tr_vol:.4e}** | Val: **{val_vol:.4e}** | Continuum deformation fidelity |
| **Generalization Gap (Val - Train)** | **{best_gap:+.4e}** | Generalization error spread |
| **Learning Rate Transition** | **{init_lr:.2e} -> {final_lr:.2e}** | Scheduled annealing |
{compute_rows}| **Convergence Assessment** | **{status}** | Solid mechanics surrogate stability |
"""
            if isinstance(rb_history, list) and rb_history:
                content += "\n#### Safeguard Rollback Audit\n"
                content += "| # | Trigger Epoch | Restored Epoch | LR Transition | Reason |\n"
                content += "| :---: | :---: | :---: | :--- | :--- |\n"
                for ev in rb_history:
                    if not isinstance(ev, dict):
                        continue
                    content += (
                        f"| {ev.get('rollback_index', '-')} "
                        f"| {ev.get('epoch', '-')} "
                        f"| {ev.get('restored_epoch', '-')} ({ev.get('restore_source', 'best')}) "
                        f"| `{float(ev.get('old_lr', 0.0)):.2e} -> {float(ev.get('new_lr', 0.0)):.2e}` "
                        f"| {ev.get('reason', '')} |\n"
                    )

        # 5. Benchmark Visualizations (Contour and KPI Plots)
        artifacts = summary.get("exported_artifacts", {})
        has_training_plot = (output_dir / "training_curves.png").exists() or "training_curves_plot" in artifacts
        has_compute_plot = (output_dir / "training_compute_curves.png").exists() or "training_compute_curves_plot" in artifacts
        has_contour_plot = (output_dir / "evaluation_contours.png").exists() or "contour_plot" in artifacts

        has_trajectory_plot = (output_dir / "evaluation_trajectory_sample00.png").exists() or "trajectory_plot" in artifacts

        if has_training_plot or has_compute_plot or has_contour_plot or has_trajectory_plot:
            content += "\n---\n\n### 5. Benchmark Visualizations\n"
            if has_training_plot:
                content += "\n#### A. Training Convergence Curves & Error per Epoch\n![Training Convergence Curves](training_curves.png)\n"
            if has_compute_plot:
                content += "\n#### A2. Compute-Axis Training Dynamics (GPU Hours & FLOPs)\n![Compute-Axis Training Dynamics](training_compute_curves.png)\n"
            if has_contour_plot:
                content += "\n#### B. Deformed Mesh & Physical Displacement Verification Contours\n![Surrogate Verification Contours](evaluation_contours.png)\n"
            trajectory_panels = sorted(list(output_dir.glob("evaluation_trajectory_*.png")))
            if trajectory_panels:
                content += "\n#### C. Spatiotemporal Trajectory Evolution & Surrogate Accuracy\n"
                for tp in trajectory_panels:
                    content += f"![{tp.stem}]({tp.name})\n\n"

            # Check for gallery plots
            gallery_plots = sorted(list(output_dir.glob("evaluation_contours_sample*.png")))
            if gallery_plots:
                content += "\n#### D. Verification Gallery Across Time Steps and Test Samples\n"
                for gp in gallery_plots:
                    content += f"- [{gp.name}]({gp.name})\n"

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(content)

        return {"markdown_report": report_path}


class JsonReportExporter(ReportExporter):
    """Serializes evaluation results into machine-readable JSON for cross-study aggregation."""

    def export(self, summary: Dict[str, Any], output_dir: Path) -> Dict[str, Path]:
        """Save evaluation_metrics.json.

        Parameters
        ----------
        summary : Dict[str, Any]
            Comprehensive evaluation record.
        output_dir : Path
            Target output directory.

        Returns
        -------
        Dict[str, Path]
            Dictionary pointing to the created JSON record.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "evaluation_metrics.json"

        # Convert any Path objects to str for JSON serialization
        clean_summary = dict(summary)
        if "exported_artifacts" in clean_summary:
            clean_summary["exported_artifacts"] = {
                k: str(v) for k, v in clean_summary["exported_artifacts"].items()
            }
        if "training_artifacts" in clean_summary:
            clean_summary["training_artifacts"] = {
                k: str(v) for k, v in clean_summary["training_artifacts"].items()
            }


        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(clean_summary, f, indent=2)

        return {"json_report": json_path}


class CompositeReportExporter(ReportExporter):
    """Combines Markdown and JSON exporters."""

    def __init__(self) -> None:
        self.md_exporter = MarkdownReportExporter()
        self.json_exporter = JsonReportExporter()

    def export(self, summary: Dict[str, Any], output_dir: Path) -> Dict[str, Path]:
        """Execute both report exporters."""
        out = {}
        out.update(self.md_exporter.export(summary, output_dir))
        out.update(self.json_exporter.export(summary, output_dir))
        return out
