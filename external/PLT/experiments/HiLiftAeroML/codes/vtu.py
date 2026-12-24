"""Read selected native arrays from the released raw-appended VTU archives.

This deliberately never builds a VTK mesh or loads connectivity/normals/unused
flow fields. Only forward reads through gzip are needed. Unsupported encodings
fail explicitly rather than silently interpreting compressed/base64 payloads.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np


def read_header(stream):
    header = bytearray()
    while len(header) < 1024 * 1024:
        value = stream.read(1)
        if not value:
            raise ValueError('Truncated VTU header')
        header.extend(value)
        if value == b'_' and b'<AppendedData' in header:
            break
    else:
        raise ValueError('VTU header exceeds 1 MiB or is not raw-appended')
    prefix, appended = bytes(header).split(b'<AppendedData', 1)
    if not re.search(rb'encoding=["\']raw["\']', appended):
        raise ValueError('Only raw-appended VTU data is supported')
    root = ET.fromstring(prefix + b'</VTKFile>')
    if root.get('compressor') is not None or root.get('type') != 'UnstructuredGrid':
        raise ValueError('Expected an uncompressed UnstructuredGrid VTU payload inside gzip')
    pieces = root.findall('./UnstructuredGrid/Piece')
    if len(pieces) != 1:
        raise ValueError('Expected one VTU Piece')
    endian = {'LittleEndian': '<', 'BigEndian': '>'}[root.get('byte_order', 'LittleEndian')]
    header_type = {'UInt32': 'u4', 'UInt64': 'u8'}[root.get('header_type', 'UInt32')]
    return pieces[0], np.dtype(endian + header_type), len(header), endian


def extract_arrays(stream, output, pressure_name, *, reference_pressure, q_ref, chunk_points=262144):
    """Stream normalized coordinates and surface Cp into disk arrays."""
    if not np.isfinite(q_ref) or q_ref <= 0 or not np.isfinite(reference_pressure):
        raise ValueError('Finite reference pressure and positive qRef are required')
    piece, header_dtype, start, endian = read_header(stream)
    count = int(piece.attrib['NumberOfPoints'])
    points = piece.find('./Points/DataArray')
    pressure = next((a for a in piece.findall('./PointData/DataArray')
                     if a.get('Name') == pressure_name), None)
    if points is None or pressure is None:
        raise ValueError(f'Missing coordinates or point field {pressure_name!r}')
    requested = [(points, 'coordinates', 3), (pressure, 'cp', 1)]
    requested.sort(key=lambda x: int(x[0].attrib['offset']))
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    position = start
    length_conventions = {}
    for array, name, components in requested:
        if array.get('format') != 'appended' or int(array.get('NumberOfComponents', '1')) != components:
            raise ValueError(f'Unexpected shape/format for {name}')
        if array.get('type') not in {'Float32', 'Float64'}:
            raise ValueError(f'Unsupported scalar type for {name}')
        dtype = np.dtype(endian + {'Float32': 'f4', 'Float64': 'f8'}[array.get('type')])
        target = start + int(array.attrib['offset'])
        if target < position:
            raise ValueError('Overlapping or backward VTU payload offsets')
        # tarfile's streaming members need not implement seek, even forward.
        # Discard topology and unused fields in bounded buffers instead.
        while position < target:
            skipped = stream.read(min(8 * 1024 * 1024, target - position))
            if not skipped:
                raise ValueError(f'Truncated VTU before {name}')
            position += len(skipped)
        length_bytes = stream.read(header_dtype.itemsize)
        if len(length_bytes) != header_dtype.itemsize:
            raise ValueError(f'Truncated {name} length header')
        recorded_length = int(np.frombuffer(length_bytes, dtype=header_dtype)[0])
        length = count * components * dtype.itemsize
        # Released HiLift VTUs count the UInt64 header in each block length.
        # Standard VTUs count payload bytes only. Both must still agree with
        # the independently declared point count and following block offset.
        if recorded_length not in (length, length + header_dtype.itemsize):
            raise ValueError(f'Wrong payload byte count for {name}')
        inclusive = recorded_length != length
        next_offsets = [int(a.attrib['offset']) for a in piece.iter('DataArray')
                        if 'offset' in a.attrib and int(a.attrib['offset']) > int(array.attrib['offset'])]
        if next_offsets and min(next_offsets) - int(array.attrib['offset']) != length + header_dtype.itemsize:
            raise ValueError(f'Next block offset does not match {name} shape')
        length_conventions[name] = 'header_inclusive' if inclusive else 'payload_only'
        shape = (count, components) if components > 1 else (count,)
        result = np.lib.format.open_memmap(output / f'{name}.npy', mode='w+', dtype=np.float32, shape=shape)
        for begin in range(0, count, chunk_points):
            end = min(begin + chunk_points, count)
            nbytes = (end - begin) * components * dtype.itemsize
            raw = stream.read(nbytes)
            if len(raw) != nbytes:
                raise ValueError(f'Truncated {name} payload')
            values = np.frombuffer(raw, dtype=dtype).reshape((end - begin, components))
            if not np.isfinite(values).all():
                raise ValueError(f'Non-finite {name} values in native rows {begin}:{end}')
            if name == 'coordinates':
                low = np.minimum(low, values.min(axis=0))
                high = np.maximum(high, values.max(axis=0))
                result[begin:end] = values
            else:
                result[begin:end] = ((values[:, 0].astype(np.float64) - reference_pressure) / q_ref).astype(np.float32)
        result.flush()
        del result
        position = target + header_dtype.itemsize + length
    scale = float((high - low).max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Degenerate coordinate bounds')
    result = np.load(output / 'coordinates.npy', mmap_mode='r+')
    for begin in range(0, count, chunk_points):
        end = min(begin + chunk_points, count)
        result[begin:end] = (result[begin:end].astype(np.float64) - low) / scale
    result.flush()
    return {'native_points': count, 'coordinate_origin_inches': low.tolist(),
            'coordinate_scale_inches': scale, 'coordinate_bounds_inches': [low.tolist(), high.tolist()],
            'vtu_length_conventions': length_conventions}
