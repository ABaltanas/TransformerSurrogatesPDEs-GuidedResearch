# End-to-End Framework Overview Diagram

Back to [System Architecture](./README.md) | [Main README](../../README.md)

This high-level workflow diagram shows how the three decoupled engines (`DatasetEngine`, `TrainingEngine`, and `EvaluationEngine`) interact through versioned disk artifacts while keeping the held-out test split completely isolated from training.

```mermaid
flowchart TD
    RAW[("Raw Simulation Data<br>(e.g., plas_N987_T20.mat)")]

    subgraph DATA["1. Data Engine — DatasetEngine"]
        D_IMP["Import & Clean<br>(MatlabImporter → PlasticitySetup)"]
        D_MOD["Model & Split<br>(Temporal / Final → Train / Val / Test)"]
        D_NORM["Normalize & Export<br>(Train-only Stats → NpzExporter)"]
        D_IMP --> D_MOD --> D_NORM
    end

    PROCESSED[("Processed Dataset on Disk<br>train.npz · val.npz · test.npz · statistical_data.json")]

    subgraph TRAIN["2. Training Engine — TrainingEngine (Epoch Loop)"]
        T_LOAD["BatchLoader<br>(SurfVolBatch / Standard)"]
        T_MODEL["ModelWrapper<br>(SMART | uPDEt-KNN)"]
        T_LOSS["LossEngine<br>(Relative L2 / Physics)"]
        T_OPT["Optimizer & KillSwitch<br>(Lion | AdamW + LR Schedule)"]
        T_CKPT["CheckpointHandler<br>(Saves best_model.pt)"]
        T_LOG["TelemetryLogger<br>(CLI Progress + JSONL)"]

        T_LOAD -->|"Collate & normalize"| T_MODEL
        T_MODEL -->|"Forward pass"| T_LOSS
        T_LOSS -->|"Backprop & val metrics"| T_OPT
        T_OPT -->|"Next epoch (until max epochs or KillSwitch)"| T_LOAD
        T_OPT -->|"Best val loss"| T_CKPT
        T_OPT -->|"Epoch KPIs"| T_LOG
    end

    ARTIFACTS[("Trained Artifacts on Disk<br>best_model.pt · training_metrics.jsonl")]

    subgraph EVAL["3. Evaluation Engine — EvaluationEngine"]
        E_INF["InferenceRunner & Denormalizer<br>(Test split → physical mm)"]
        E_MET["Metrics & Physics Validator<br>(Rel-L2, H1, Contact Tolerance)"]
        E_PROF["HardwareProfiler & TelemetryAnalyzer<br>(Latency, GPU RAM, Speedup, Curves)"]
        E_EXP["ReportExporter<br>(Markdown & JSON)"]

        E_INF --> E_MET --> E_EXP
        E_INF --> E_PROF --> E_EXP
    end

    RESULTS[("Benchmark Outputs<br>Reports (.md / .json) · Contours · KPI Dashboards")]

    RAW --> D_IMP
    D_NORM --> PROCESSED
    PROCESSED -->|"train / val splits"| T_LOAD
    T_CKPT --> ARTIFACTS
    T_LOG --> ARTIFACTS
    ARTIFACTS -->|"best_model.pt"| E_INF
    ARTIFACTS -.->|"training_metrics.jsonl"| E_PROF
    PROCESSED -.->|"test.npz & stats (held-out)"| E_INF
    E_EXP --> RESULTS
```

## Detailed UML Diagrams per Engine

- **Data Engine:** [Pipeline & UML Class Diagram](./data_engine/UMLdiagrams/class_diagram.md)
- **Training Engine:** [UML Class Diagram](./training_engine/UMLdiagrams/class_diagram.md) · [UML State Diagram](./training_engine/UMLdiagrams/state_diagram.md) · [UML Sequence Diagram](./training_engine/UMLdiagrams/sequence_diagram.md)
- **Evaluation Engine:** [UML Class Diagram](./evaluation_engine/UMLdiagrams/class_diagram.md)
