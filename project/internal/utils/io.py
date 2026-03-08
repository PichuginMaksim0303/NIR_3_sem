"""I/O helper functions.

This module centralises common file input operations such as loading
point clouds from PLY files.  Wrapping these operations makes the rest
of the code agnostic of the particular file format and facilitates
testing.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from plyfile import PlyData


def load_ply_vertices(path: str) -> NDArray[np.float64]:
    """Load a PLY file containing ``x``, ``y`` and ``z`` vertex properties.

    Parameters
    ----------
    path:
        Path to the input PLY file.

    Returns
    -------
    coords:
        Array of shape (N, 3) containing the vertex coordinates.
    """
    ply = PlyData.read(path)
    vert = ply["vertex"]
    try:
        x = vert["x"]
        y = vert["y"]
        z = vert["z"]
    except KeyError:
        raise ValueError("PLY file must contain vertex properties 'x', 'y', 'z'")
    coords = np.column_stack([x, y, z]).astype(np.float64)
    return coords