"""Bounded-buffer, native-row-aligned sample export, without mesh duplication in RAM."""
import hashlib
import json
import os
import uuid
from pathlib import Path

import numpy as np


def atomic_json(filename, value):
    filename = Path(filename)
    temporary = filename.with_name(f'.{filename.name}.{uuid.uuid4().hex}.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        os.replace(temporary, filename)
    finally:
        temporary.unlink(missing_ok=True)


class SampleWriter:
    """Write five float32 arrays sequentially, including zero-area native rows."""
    def __init__(self, directory, count, fields=('Cp',)):
        self.directory = Path(directory)
        self.count = count
        if tuple(fields) != ('Cp',):
            raise ValueError('Sample export expects Cp')
        self.truth_name = 'cp_true'
        self.prediction_name = 'cp_pred'
        self.next_row = 0
        self.arrays = {}
        self.records = {}
        self.hashes = {}
        try:
            for name in ('coordinates', self.truth_name, self.prediction_name, 'absolute_error', 'area'):
                shape = (count, 3) if name == 'coordinates' else (count,)
                array = np.lib.format.open_memmap(self.directory / f'{name}.npy', mode='w+',
                                                dtype='<f4', shape=shape)
                self.arrays[name] = array
                self.records[name] = {'file': f'{name}.npy', 'shape': list(shape), 'dtype': '<f4'}
                self.hashes[name] = hashlib.sha256()
        except BaseException:
            self.close()
            raise

    def write(self, start, coordinates, truth, prediction, area):
        if start != self.next_row:
            raise ValueError('Sample rows must be written once in native order')
        n = len(truth)
        if start + n > self.count:
            raise ValueError('Sample exceeds native row count')
        values = {'coordinates': coordinates, self.truth_name: truth, self.prediction_name: prediction,
                  'absolute_error': np.abs(prediction - truth), 'area': area}
        for name, values_in in values.items():
            values_in = np.ascontiguousarray(values_in, dtype='<f4')
            if values_in.shape != self.arrays[name][start:start+n].shape or not np.isfinite(values_in).all():
                raise ValueError(f'Invalid exported values for {name}')
            self.arrays[name][start:start+n] = values_in
            self.hashes[name].update(memoryview(values_in).cast('B'))
        self.next_row += n

    def finish(self, native_metadata, config):
        if self.next_row != self.count:
            raise ValueError('Cannot publish an incomplete full-field sample')
        self.close()
        for name, record in self.records.items():
            record['file_bytes'] = (self.directory / record['file']).stat().st_size
            record['data_sha256'] = self.hashes[name].hexdigest()
        result = {
            'native_points': self.count, 'native_row_order_preserved': True,
            'native_id': 'Array row i is original native VTU point i. No filtering or reordering.',
            'coordinate_space': 'per_geometry_isotropic_bbox',
            'physical_coordinates': 'coordinates * coordinate_scale_inches + coordinate_origin_inches',
            'target': 'Cp', 'pressure_reconstruction': 'p = reference_pressure + q_ref * Cp',
            'reference_pressure': config['data']['reference_pressure'],
            'area_units': 'inches_squared',
            'native_metadata': native_metadata,
            'files': self.records,
            'topology': 'No connectivity copied. Native row IDs align with the original boundary VTU.',
            'checksum_scope': 'SHA-256 of contiguous little-endian float32 data, excluding NPY header.',
        }
        return result

    def close(self):
        for array in self.arrays.values():
            array.flush()
            array._mmap.close()
        self.arrays.clear()


def check_export(directory, record):
    """Check exported files before resuming, without rereading complete arrays."""
    for item in record['files'].values():
        filename = Path(directory) / item['file']
        if not filename.is_file() or filename.stat().st_size != item['file_bytes']:
            raise ValueError(f'Incomplete sample export: {filename}')
        array = np.load(filename, mmap_mode='r', allow_pickle=False)
        valid = list(array.shape) == item['shape'] and array.dtype == np.dtype(item['dtype'])
        array._mmap.close()
        if not valid:
            raise ValueError(f'Invalid sample shape/dtype: {filename}')
