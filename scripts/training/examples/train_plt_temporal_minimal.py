"""Minimal, didactic temporal training script for PLT (Point-Set Local Transformer).

Mirrors scripts/training/examples/train_updet_temporal_minimal.py to illustrate
how DieDatasetPointSetBatchLoader, PLTModelWrapper, and TrainingEngine connect
via typed PointSetBatch contracts and full-mesh output reconstruction.
"""

import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import torch

# Ensure the repository root is on sys.path so src.training can be imported
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training import (
    CliProgressMonitor,
    DieDatasetPointSetBatchLoader,
    OptimizerFactory,
    PLTModelWrapper,
    PLTPerSampleRelL2LossEngine,
    TorchCheckpointHandler,
    TrainingEngine,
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
    with np.load(npz_path) as data:
        n = len(data["die_boundary"])
        has_time = "time_params" in data
        die_boundary = data["die_boundary"]
        coords_initial = data["coords_initial"]
        displacements = data["displacements"]
        time_params = data["time_params"] if has_time else None

    samples: List[Dict[str, np.ndarray]] = []
    for i in range(n):
        sample: Dict[str, np.ndarray] = {
            "die_boundary": die_boundary[i],
            "coords_initial": coords_initial[i],
            "displacements": displacements[i],
        }
        if time_params is not None:
            sample["time_params"] = time_params[i]
        samples.append(sample)
    return samples


def main() -> None:
    """Run minimal end-to-end PLT temporal training with PointSetBatch."""
    data_dir = PROJECT_ROOT / "data" / "processed" / "ds_plasticity_temporal"
    models_dir = PROJECT_ROOT / "models" / "plt_temporal_minimal"
    batch_size = 16
    epochs = 30

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load training statistics and raw train/val sample lists
    stats = json.loads((data_dir / "statistical_data.json").read_text(encoding="utf-8"))
    train_samples = load_sample_list(data_dir / "train.npz")
    val_samples = load_sample_list(data_dir / "val.npz")

    # 2. Build PointSet BatchLoader (caches unit-grid coords, quad weights & cKDTree)
    batch_loader = DieDatasetPointSetBatchLoader(
        train_samples=train_samples,
        val_samples=val_samples,
        batch_size=batch_size,
        stats=stats,
        radius=0.075,
        max_neighbors=48,
        train_query_points=512,
    )

    # 3. Instantiate the dataset-agnostic PLT wrapper
    model_wrapper = PLTModelWrapper(
        config={
            "spatial_dim": 2,
            "source_channels": 1,
            "out_channels": 2,
            "cond_dim": 1,
            "hidden_channels": 128,
            "source_layers": 4,
            "layers": 4,
            "heads": 8,
            "qk_channels": 64,
            "radius": 0.075,
            "max_neighbors": 48,
            "global_tokens": 16,
            "global_every": 1,
            "attention_backend": "auto",
            "device": device,
        }
    )
    torch_module = model_wrapper.get_torch_module()

    # 4. Instantiate loss, optimizer, checkpointer, and logger
    loss_engine = PLTPerSampleRelL2LossEngine()
    optimizer = OptimizerFactory.create(
        optimizer_type="adamw",
        model_parameters=torch_module.parameters(),
        lr=1e-3,
        weight_decay=1e-5,
        scheduler_type="cosine",
        epochs=epochs,
    )
    checkpointer = TorchCheckpointHandler(checkpoint_dir=models_dir)
    logger = CliProgressMonitor(batch_size=batch_size)

    # 5. Assemble TrainingEngine (keep use_amp=False for float32 CSR kernels)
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
