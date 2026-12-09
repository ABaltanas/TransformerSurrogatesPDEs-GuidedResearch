# `DatasetEngine` — Pipeline & UML Class Diagram

Back to [architecture.md](../architecture.md) | See [components.md](../components.md) for constructor signatures.

## Pipeline Flow

```mermaid
flowchart LR
    RAW["Raw Simulation File<br>(e.g. .mat)"]
    --> |"1. FormatImporter"| M1["In-Memory Dict<br>(raw arrays)"]
    --> |"2. PhysicalSetup"| M2["Physical Fields Dict<br>(5D, 4D, 3D, 1D tensors)"]
    --> |"3. DatasetModeler"| M3["Task-Modeled Fields<br>(temporal unroll / final step)"]
    --> |"4. DatasetSplitter"| M4["Dataset Partitions<br>(train, val, test)"]
    --> |"5. DatasetNormalizer"| M5["Statistical Data<br>(mean, std from train)"]
    --> |"6. FormatExporter"| OUT["Processed Disk Files<br>(train.npz, val.npz, statistical_data.json)"]
```

## UML Class Diagram

```mermaid
classDiagram
    direction TB

    DatasetEngine *-- FormatImporter
    DatasetEngine *-- PhysicalSetup
    DatasetEngine *-- "0..1" DatasetModeler
    DatasetEngine *-- DatasetSplitter
    DatasetEngine *-- DatasetNormalizer
    DatasetEngine *-- FormatExporter

    FormatImporter <|-- MatlabImporter
    PhysicalSetup <|-- PlasticitySetup
    FormatExporter <|-- NpzExporter
    DatasetModeler <|-- TemporalTrajectoryModeler
    DatasetModeler <|-- ConsiderOnlyFinalStepModeler
    DatasetModeler <|-- CompositeModeler
    CompositeModeler o-- "1..*" DatasetModeler

    class DatasetEngine {
        +FormatImporter importer
        +PhysicalSetup cleaner
        +Optional~DatasetModeler~ modeler
        +DatasetSplitter splitter
        +DatasetNormalizer normalizer
        +FormatExporter exporter
        +process(raw_path: Path, output_dir: Path, split_ratios: tuple~int, int, int~) Dict~str, Path~
    }

    class FormatImporter {
        <<Interface>>
        +load(path: Path) Dict~str, ndarray~
    }

    class MatlabImporter {
        +load(path: Path) Dict~str, ndarray~
    }

    class PhysicalSetup {
        <<Interface>>
        +setup(raw_dict: Dict~str, ndarray~) Dict~str, ndarray~
    }

    class PlasticitySetup {
        +setup(raw_dict: Dict~str, ndarray~) Dict~str, ndarray~
    }

    class DatasetModeler {
        <<Interface>>
        +modify(fields: Dict~str, ndarray~) Dict~str, ndarray~
    }

    class TemporalTrajectoryModeler {
        +modify(fields: Dict~str, ndarray~) Dict~str, ndarray~
    }

    class ConsiderOnlyFinalStepModeler {
        +modify(fields: Dict~str, ndarray~) Dict~str, ndarray~
    }

    class CompositeModeler {
        -List~DatasetModeler~ modelers
        +modify(fields: Dict~str, ndarray~) Dict~str, ndarray~
    }

    class DatasetSplitter {
        +split(arrays: Dict~str, ndarray~, train_n: int, val_n: int, test_n: int) Dict~str, Dict~
    }

    class DatasetNormalizer {
        +compute_statistical_data(train_arrays: Dict~str, ndarray~) Dict~str, Dict~
    }

    class FormatExporter {
        <<Interface>>
        +save(splits: Dict~str, Dict~, statisticalData: Dict~str, Dict~, output_dir: Path) List~Path~
    }

    class NpzExporter {
        +save(splits: Dict~str, Dict~, statisticalData: Dict~str, Dict~, output_dir: Path) List~Path~
    }
```
