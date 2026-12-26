"""Minimal, didactic version of scripts/training/runners/smart/train_smart_temporal.py.

Goal: clearly show what comes from PyTorch, what comes from src/training/,
and how DieDatasetSurfVolBatchLoader, SMARTModelWrapper, and TrainingEngine
connect via typed SurfVolBatch contracts, without extra boilerplate.
"""

import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np

# ─── [PYTORCH] Everything imported from PyTorch ──────────────────────────────
import torch

# Ensure the repository root is on sys.path so src.training can be imported
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ─── [THIS REPO] Custom training components from src/training/ ───────────────
from src.training import (
    CliProgressMonitor,            # Terminal progress bar and epoch metrics
    DieDatasetSurfVolBatchLoader,  # Owns DataLoaders and builds SurfVolBatch contracts
    OptimizerFactory,              # Builds AdamW/Lion + LR scheduler + kill switch
    SMARTCombinedRelL2LossEngine,  # SMART's native channel-wise surf+vol relative L2 loss
    SMARTModelWrapper,             # Wraps SMART, runs forward pass, and reconstructs 101x31 mesh
    TorchCheckpointHandler,        # Saves best_model.pt and latest.pt to disk
    TrainingEngine,                # Orchestrates the epoch and batch training loop
)


def load_sample_list(npz_path: Path) -> List[Dict[str, np.ndarray]]:
    """Read an .npz archive and return a plain list of NumPy dicts (1 dict = 1 sample).

    No custom Dataset subclass is needed: PyTorch DataLoader inside BatchLoader
    accepts any list directly because it already supports len() and indexing [i].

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
            "die_boundary": d["die_boundary"][i],      # (101, 2) in mm
            "coords_initial": d["coords_initial"][i],  # (101, 31, 2) in mm
            "displacements": d["displacements"][i],    # (101, 31, 2) in mm
        }
        if has_time:
            sample["time_params"] = d["time_params"][i]  # (1,) normalized time t in [0, 1]
        samples.append(sample)
    return samples


def main() -> None:
    """Run minimal end-to-end SMART training with typed SurfVolBatch contracts."""
    # Basic configuration
    data_dir = PROJECT_ROOT / "data" / "processed" / "ds_plasticity_temporal"
    models_dir = PROJECT_ROOT / "models" / "smart_temporal_minimal"
    batch_size = 64
    epochs = 30
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # [PYTORCH]

    # 1. Load training statistics and raw train/val sample lists
    stats = json.loads((data_dir / "statistical_data.json").read_text(encoding="utf-8"))
    train_samples = load_sample_list(data_dir / "train.npz")  # list of N_train dicts
    val_samples = load_sample_list(data_dir / "val.npz")      # list of N_val dicts

    # 2. [THIS REPO]: Build DataModule-style BatchLoader owning train/val DataLoaders
    batch_loader = DieDatasetSurfVolBatchLoader(
        train_samples=train_samples,
        val_samples=val_samples,
        batch_size=batch_size,
        stats=stats,
    )

    # 3. [THIS REPO]: Instantiate the SMART network inside its wrapper
    model_wrapper = SMARTModelWrapper(config={"parameter_channels": 1})
    torch_module = model_wrapper.get_torch_module()  # Pure [PYTORCH] nn.Module

    # 4. [THIS REPO]: Instantiate loss, optimizer, checkpointer, and logger
    loss_engine = SMARTCombinedRelL2LossEngine()
    optimizer = OptimizerFactory.create(
        optimizer_type="adamw",
        model_parameters=torch_module.parameters(),  # [PYTORCH] parameters
        lr=1e-4,
        scheduler_type="cosine",
        epochs=epochs,
    )
    checkpointer = TorchCheckpointHandler(checkpoint_dir=models_dir)
    logger = CliProgressMonitor(batch_size=batch_size)

    # 5. [THIS REPO]: Assemble TrainingEngine (validates BATCH_TYPE vs EXPECTED_BATCH_TYPE)
    engine = TrainingEngine(
        model_wrapper=model_wrapper,
        batch_loader=batch_loader,
        loss_engine=loss_engine,
        optimizer=optimizer,
        checkpointer=checkpointer,
        logger=logger,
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
