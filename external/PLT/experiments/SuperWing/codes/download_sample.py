"""Download a few official SuperWing rows using HTTP byte ranges.

The official structured arrays are ordinary C-order NPY files, so one field
or one geometry can be retrieved without downloading the complete 23--27 GB
objects.  The resulting NPZ is only a smoke-test fixture; it does not replace
the official shape-disjoint benchmark split.
"""

from __future__ import annotations

import argparse
import io
import urllib.request
from pathlib import Path

import numpy as np

from .paths import resolve_experiment_path


BASE_URL = "https://huggingface.co/datasets/yunplus/SuperWing/resolve/main"


def _fetch(url: str, start: int | None = None, stop: int | None = None) -> bytes:
    headers = {}
    if start is not None:
        headers["Range"] = f"bytes={start}-{stop}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    if start is not None and len(payload) != int(stop) - int(start) + 1:
        raise RuntimeError(
            f"Server did not honor the requested byte range for {url}: "
            f"received {len(payload)} bytes"
        )
    return payload


def _npy_layout(url: str) -> tuple[np.dtype, tuple[int, ...], int]:
    prefix = _fetch(url, 0, 511)
    stream = io.BytesIO(prefix)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version in {(2, 0), (3, 0)}:
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unsupported NPY format version: {version}")
    if fortran_order:
        raise ValueError("Range extraction requires C-order NPY arrays")
    return np.dtype(dtype), tuple(int(value) for value in shape), stream.tell()


def _npy_rows(url: str, rows: list[int]) -> np.ndarray:
    dtype, shape, offset = _npy_layout(url)
    row_shape = shape[1:]
    row_bytes = int(np.prod(row_shape, dtype=np.int64)) * dtype.itemsize
    output = []
    for row in rows:
        if not 0 <= row < shape[0]:
            raise IndexError(f"Row {row} is outside {shape}")
        start = offset + row * row_bytes
        raw = _fetch(url, start, start + row_bytes - 1)
        output.append(np.frombuffer(raw, dtype=dtype).reshape(row_shape).copy())
        print(f"Downloaded {Path(url).name} row {row}", flush=True)
    return np.stack(output)


def _whole_npy(relative: str) -> np.ndarray:
    return np.load(io.BytesIO(_fetch(f"{BASE_URL}/{relative}")))


def _training_indices() -> np.ndarray:
    payload = _fetch(f"{BASE_URL}/training_samples_index.txt").decode("utf-8")
    return np.loadtxt(io.StringIO(payload), dtype=np.int64)


def _choose_rows(
    index: np.ndarray,
    training: np.ndarray,
    *,
    train_count: int,
    test_count: int,
) -> tuple[list[int], np.ndarray]:
    train_set = set(int(value) for value in training.tolist())
    test = [row for row in range(index.shape[0]) if row not in train_set]

    def distinct(rows, count):
        selected: list[int] = []
        geometries: set[int] = set()
        for row in rows:
            geometry = int(index[row, 0])
            if geometry in geometries:
                continue
            selected.append(int(row))
            geometries.add(geometry)
            if len(selected) == count:
                break
        if len(selected) != count:
            raise RuntimeError("Could not select enough distinct geometries")
        return selected

    train_rows = distinct(training.tolist(), train_count)
    test_rows = distinct(test, test_count)
    rows = train_rows + test_rows
    is_train = np.asarray([True] * train_count + [False] * test_count)
    return rows, is_train


def download_sample(
    destination: Path,
    *,
    train_count: int = 3,
    test_count: int = 1,
    overwrite: bool = False,
) -> Path:
    if destination.exists() and not overwrite:
        print(f"Using existing sample fixture: {destination}")
        return destination
    index = _whole_npy("index.npy")
    training = _training_indices()
    rows, is_train = _choose_rows(
        index, training, train_count=train_count, test_count=test_count
    )
    geometry_ids = index[rows, 0].astype(np.int64)
    coordinates = _npy_rows(
        f"{BASE_URL}/geom0.npy", geometry_ids.tolist()
    )
    vertices = _npy_rows(
        f"{BASE_URL}/origingeom.npy", geometry_ids.tolist()
    )
    targets = _npy_rows(f"{BASE_URL}/data.npy", rows)
    coordinates = np.moveaxis(coordinates, 1, -1).reshape(len(rows), -1, 3)
    vertices = np.moveaxis(vertices, 1, -1)
    targets = np.moveaxis(targets, 1, -1).reshape(len(rows), -1, 3)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            schema_version=np.asarray(1, dtype=np.int64),
            sample_indices=np.asarray(rows, dtype=np.int64),
            geometry_indices=geometry_ids,
            coordinates=coordinates.astype(np.float32),
            vertices=vertices.astype(np.float32),
            targets=targets.astype(np.float32),
            conditions=index[rows, 2:4].astype(np.float32),
            index_rows=index[rows],
            is_train=is_train,
        )
    temporary.replace(destination)
    print(f"Wrote {destination} ({destination.stat().st_size / 2**20:.2f} MiB)")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default="experiments/SuperWing/data/sample/superwing_smoke.npz",
    )
    parser.add_argument("--train-count", type=int, default=3)
    parser.add_argument("--test-count", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    download_sample(
        resolve_experiment_path(args.output),
        train_count=args.train_count,
        test_count=args.test_count,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
