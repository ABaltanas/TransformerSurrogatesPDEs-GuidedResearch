"""Minimal, didactic temporal training script for uPDEt-KNN.

Mirrors scripts/examples/train_smart_temporal_minimal.py to illustrate how
DieDatasetSurfVolBatchLoader, UPDEtModelWrapper, and TrainingEngine connect
via typed SurfVolBatch contracts and bidirectional output reconstruction.
"""

import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import torch

# Ensure the repository root is on sys.path so src.training can be imported
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training import (
    CliProgressMonitor,
    DieDatasetSurfVolBatchLoader,
    OptimizerFactory,
    RelativeL2LossEngine,
    TorchCheckpointHandler,
    TrainingEngine,
    UPDEtModelWrapper,
)


def load_sample_list(npz_path: Path) -> List[Dict[str, np.ndarray]]:
    """Read an .npz archive and return a plain list of NumPy sample dictionaries.

    Parameters
    ----------
    npz_path : Path
        Path to a preprocessed partition archive (train.npz or val.npz).

    Returns
    -------
    List[Dict[str, np.ndarray]]
        List of raw sample dictionaries.
    """
    d = np.load(npz_path)
    n = len(d["die_boundary"])
    has_time = "time_params" in d

    samples: List[Dict[str, np.ndarray]] = []
    for i in range(n):
        sample: Dict[str, np.ndarray] = {
            "die_boundary": d["die_boundary"][i],
            "coords_initial": d["coords_initial"][i],
            "displacements": d["displacements"][i],
        }
        if has_time:
            sample["time_params"] = d["time_params"][i]
        samples.append(sample)
    return samples


def main() -> None:
    """Run minimal end-to-end uPDEt-KNN temporal training with SurfVolBatch."""
    data_dir = PROJECT_ROOT / "data" / "processed" / "ds_plasticity_temporal"
    models_dir = PROJECT_ROOT / "models" / "updet_temporal_minimal"
    batch_size = 64
    epochs = 30

    if not torch.cuda.is_available():
        raise RuntimeError(
            "uPDEt-KNN requires a CUDA device with FlashAttention and bf16 support."
        )
    device = torch.device("cuda")

    # 1. Load training statistics and raw train/val sample lists
    stats = json.loads((data_dir / "statistical_data.json").read_text(encoding="utf-8"))
    train_samples = load_sample_list(data_dir / "train.npz")
    val_samples = load_sample_list(data_dir / "val.npz")

    # 2. Build bidirectional DataModule-style BatchLoader
    batch_loader = DieDatasetSurfVolBatchLoader(
        train_samples=train_samples,
        val_samples=val_samples,
        batch_size=batch_size,
        stats=stats,
    )

    # 3. Instantiate the dataset-agnostic uPDEt-KNN wrapper
    model_wrapper = UPDEtModelWrapper(
        config={
            "cond_dim": 1,
            "dim": [64, 128],
            "num_layers": [2, 2],
            "num_heads": [4, 8],
            "ball_size": [32, 32],
            "strides": [4],
            "precision": "fp32",
        }
    )
    torch_module = model_wrapper.get_torch_module()

    # 4. Instantiate loss, optimizer, checkpointer, and logger
    loss_engine = RelativeL2LossEngine()
    optimizer = OptimizerFactory.create(
        optimizer_type="adamw",
        model_parameters=torch_module.parameters(),
        lr=1e-4,
        scheduler_type="cosine",
        epochs=epochs,
    )
    checkpointer = TorchCheckpointHandler(checkpoint_dir=models_dir)
    logger = CliProgressMonitor(batch_size=batch_size)

    # 5. Assemble TrainingEngine (use_amp=False; PointCloudModel controls precision)
    engine = TrainingEngine(
        model_wrapper=model_wrapper,
        batch_loader=batch_loader,
        loss_engine=loss_engine,
        optimizer=optimizer,
        checkpointer=checkpointer,
        logger=logger,
        use_amp=False,
    )

    summary = engine.train(
        epochs=epochs,
        device=device,
    )
    print(
        f"\nDone. Best val loss: {summary['best_val_loss']:.4e} "
        f"| {summary['best_checkpoint']}"
    )


if __name__ == "__main__":
    main()
