"""Access columns of native SH3 vertex arrays."""

import numpy as np
from plyfile import PlyData, PlyElement
from ..schema_and_io import resolve_read_path, resolve_write_path


def read(path):
    return PlyData.read(resolve_read_path(path))["vertex"].data


def write(path, rows):
    PlyData([PlyElement.describe(rows, "vertex")]).write(resolve_write_path(path))


def cols(rows, name, n):
    return np.column_stack([rows[f"{name}_{i}"] for i in range(n)])


def xyz(rows):
    return np.column_stack([rows[k] for k in "xyz"])
