#!/usr/bin/env python3
"""Replicate Figure 3 (Right) from PLT paper and position the SMART surrogate model result.

Plasticity Benchmark (Li et al., Luo et al. Transolver++, PLT 2026/2027)
Full-trajectory 4-channel joint relative L2 error comparison:
  1. U-FNO (2022):       3.90 x 10^-3  (0.0039)
  2. U-NO (2023):        3.40 x 10^-3  (0.0034)
  3. LNO* (2024):        2.90 x 10^-3  (0.0029)
  4. LSM (2023):         2.50 x 10^-3  (0.0025)
  5. OFormer (2023a):    1.70 x 10^-3  (0.0017)
  6. Transolver (2024a): 1.30 x 10^-3  (0.0013)
  7. Transolver++ (2025):1.10 x 10^-3  (0.0011)
  8. PLT (ours in paper):0.644 x 10^-3 (0.000644)
  9. SMART (ours):       0.624 x 10^-3 (0.0006244677775335573)
"""

import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Publication-grade typography matching LaTeX / Computer Modern in ICLR papers
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"]
plt.rcParams["mathtext.fontset"] = "cm"


def render_benchmark_chart(
    models_data: list,
    output_png: Path,
    output_pdf: Path,
    show_value_labels: bool = False,
    y_max: float = 4.368,
) -> None:
    """Render the exact replication of the benchmark bar chart."""
    fig = plt.figure(figsize=(6.2, 3.6), dpi=300)

    # Box position: [left, bottom, width, height]
    # Box aspect ratio width:height matches original Figure 3 Right (~0.95 : 1)
    ax = fig.add_axes([0.16, 0.12, 0.42, 0.76])

    xs = np.arange(len(models_data))
    vals = [m[1] for m in models_data]
    colors = [m[2] for m in models_data]

    # Faint horizontal grid lines at tick positions (1.5, 3.0)
    ax.yaxis.grid(True, linestyle="-", color="#f2f2f2", linewidth=1.2, zorder=0)

    # Bars: width 0.72, solid fill with black outline
    bar_width = 0.72
    bars = ax.bar(
        xs,
        vals,
        width=bar_width,
        color=colors,
        edgecolor="black",
        linewidth=1.8,
        zorder=3,
    )

    # Optional numerical values annotated on top of bars
    if show_value_labels:
        for bar, val in zip(bars, vals):
            height = bar.get_height()
            label_text = f"{val:.3f}" if val < 1.0 else f"{val:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.08,
                label_text,
                ha="center",
                va="bottom",
                fontsize=8.5,
                rotation=45,
                color="black",
                zorder=5,
            )

    # Spines: solid black frame around plot box
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.8)

    # Limits
    ax.set_xlim(-0.62, len(models_data) - 0.38)
    ax.set_ylim(0.0, y_max)

    # Ticks
    ax.set_yticks([0.0, 1.5, 3.0])
    ax.set_yticklabels(["0.0", "1.5", "3.0"], fontsize=13)
    ax.tick_params(
        axis="y",
        which="both",
        direction="out",
        length=4.5,
        width=1.8,
        colors="black",
        pad=5,
    )
    ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    # Y-axis label
    ax.set_ylabel(r"Relative $L_2$ error", fontsize=14, labelpad=8)

    # Multiplier \times 10^{-3} directly above the y-axis
    ax.text(
        0.0,
        1.025,
        r"$\times 10^{-3}$",
        transform=ax.transAxes,
        fontsize=13.5,
        va="bottom",
        ha="left",
    )

    # Legend on the right in reverse order (best model at top)
    legend_order = list(reversed(models_data))
    handles = [
        mpatches.Patch(
            facecolor=m[2],
            edgecolor="black",
            linewidth=1.1,
            label=m[0],
        )
        for m in legend_order
    ]
    labels = [m[0] for m in legend_order]

    ax.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(1.05, 0.48),
        frameon=False,
        fontsize=12.5,
        handlelength=1.5,
        handleheight=0.88,
        handletextpad=0.6,
        labelspacing=0.38,
    )

    # Save outputs
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_pdf)
    plt.close(fig)
    print(f"[OK] Exported {output_png.name} and {output_pdf.name}")


def generate_for_run(
    target_dir: Path,
    smart_val_raw: float,
    extra_dirs: list[Path] | None = None,
) -> None:
    """Generate all Figure 3 benchmark chart variants for a specific SMART run."""
    smart_val_scaled = smart_val_raw * 1000.0  # in 10^-3 units
    smart_color = "#1f78b4"

    # Variant 1: SMART (ours) vs PLT (primary paper style)
    models_data_v1 = [
        ("U-FNO", 3.90, "#1b9e77"),
        ("U-NO", 3.40, "#d95f02"),
        (r"LNO$^*$", 2.90, "#7570b3"),
        ("LSM", 2.50, "#e7298a"),
        ("OFormer", 1.70, "#66a61e"),
        ("Transolver", 1.30, "#666666"),
        ("Transolver++", 1.10, "#a6761d"),
        ("PLT", 0.644, "#e6ab02"),
        ("SMART (ours)", smart_val_scaled, smart_color),
    ]

    # Variant 2: Keeping PLT (ours) as in original image + SMART
    models_data_v2 = [
        ("U-FNO", 3.90, "#1b9e77"),
        ("U-NO", 3.40, "#d95f02"),
        (r"LNO$^*$", 2.90, "#7570b3"),
        ("LSM", 2.50, "#e7298a"),
        ("OFormer", 1.70, "#66a61e"),
        ("Transolver", 1.30, "#666666"),
        ("Transolver++", 1.10, "#a6761d"),
        ("PLT (ours)", 0.644, "#e6ab02"),
        ("SMART", smart_val_scaled, smart_color),
    ]

    p1_png = target_dir / "figure3_right_plasticity_benchmark_with_smart.png"
    p1_pdf = target_dir / "figure3_right_plasticity_benchmark_with_smart.pdf"
    render_benchmark_chart(models_data_v1, p1_png, p1_pdf, show_value_labels=False)

    p2_png = target_dir / "figure3_right_plasticity_benchmark_with_smart_annotated.png"
    p2_pdf = target_dir / "figure3_right_plasticity_benchmark_with_smart_annotated.pdf"
    render_benchmark_chart(models_data_v1, p2_png, p2_pdf, show_value_labels=True, y_max=4.65)

    p3_png = target_dir / "figure3_right_plasticity_benchmark_smart_and_plt_ours.png"
    p3_pdf = target_dir / "figure3_right_plasticity_benchmark_smart_and_plt_ours.pdf"
    render_benchmark_chart(models_data_v2, p3_png, p3_pdf, show_value_labels=False)

    if extra_dirs:
        for d in extra_dirs:
            d.mkdir(parents=True, exist_ok=True)
            for f in [p1_png, p1_pdf, p2_png, p2_pdf, p3_png, p3_pdf]:
                shutil.copy2(f, d / f.name)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    lion_base = (
        project_root
        / "results"
        / "TrainingAnalysis"
        / "ds_plasticity_temporal"
        / "SMART"
        / "LION"
    )

    print("\n" + "=" * 70)
    print("Generating Figure 3 Benchmark Replications with SMART (150 ep & 200 ep)...")
    print("=" * 70)

    # 1. 150-epoch baseline (0.624 x 10^-3)
    ep150_parent = lion_base / "epochs_150_batch_16_lr_1e-4"
    ep150_target = ep150_parent / "batch_size_16_epochs_150"
    ep150_swap = ep150_parent / "batch_size_16_fp32_swap_test"
    generate_for_run(
        target_dir=ep150_target,
        smart_val_raw=0.0006244677775335573,
        extra_dirs=[ep150_parent, ep150_swap],
    )

    # 2. 200-epoch FP32 fine-tuning (0.566 x 10^-3)
    ep200_parent = lion_base / "epochs_200_batch_16_lr_1e-5"
    ep200_target = ep200_parent / "batch_size_16_fp32_ep200_finetune"
    generate_for_run(
        target_dir=ep200_target,
        smart_val_raw=0.0005664354218720276,
        extra_dirs=[ep200_parent],
    )

    print("\n[COMPLETE] All files successfully saved to:")
    print(f"  - {ep150_swap}")
    print(f"  - {ep200_target}")


if __name__ == "__main__":
    main()
