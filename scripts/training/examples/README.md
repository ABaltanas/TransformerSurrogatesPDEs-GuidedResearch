# Script: `train_smart_temporal_minimal.py`

## Input–Output Overview

## Explanation

### `train_samples`

This variable reads the processed dataset stored inside `.npz`, which contains the following arrays:

| Array in `.npz` | Shape in `train.npz` ($N = 18\,000$) | Shape in `val.npz` ($N = 140$) |
| :--- | :--- | :--- |
| `die_boundary` | `(18000, 101, 2)` | `(140, 101, 2)` |
| `coords_initial` | `(18000, 101, 31, 2)` | `(140, 101, 31, 2)` |
| `displacements` | `(18000, 101, 31, 2)` | `(140, 101, 31, 2)` |
| `time_params` | `(18000, 1)` | `(140, 1)` |

When executing this line:

```python
train_samples = load_sample_list(data_dir / "train.npz")  # list of N_train dicts
```

`train_samples` is transformed into a list of dictionaries where each element is a single-sample dictionary:

```python
train_samples = [
    {   # Sample 0 (train_samples[0])
        "die_boundary":   ndarray of shape (101, 2),      # Sample Input
        "coords_initial": ndarray of shape (101, 31, 2),  # Sample Input
        "displacements":  ndarray of shape (101, 31, 2),  # Sample Output
        "time_params":    ndarray of shape (1,),          # Sample Input
    },
    {   # Sample 1 (train_samples[1])
        "die_boundary":   ndarray of shape (101, 2),
        "coords_initial": ndarray of shape (101, 31, 2),
        "displacements":  ndarray of shape (101, 31, 2),
        "time_params":    ndarray of shape (1,),
    },
    ...
    # Through Sample 17999 (len(train_samples) == 18000)
]
```
