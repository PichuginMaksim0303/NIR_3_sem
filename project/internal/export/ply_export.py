"""PLY export utilities.

This module provides helpers for writing point cloud and triangle mesh
representations of surfaces in the PLY format using the ``plyfile``
library.  The functions accept numpy arrays representing vertices and
faces and produce ASCII PLY files.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from plyfile import PlyData, PlyElement


def save_point_cloud_ply(path: str, X: NDArray[np.float64], Y: NDArray[np.float64], Z: NDArray[np.float64]) -> None:
    """Save a regular grid of points as a PLY point cloud.

    Parameters
    ----------
    path:
        Output filename.
    X, Y, Z:
        Arrays of shape (m, n) representing coordinates on a regular grid.
    """
    verts = np.empty(X.size, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    verts["x"] = X.reshape(-1)
    verts["y"] = Y.reshape(-1)
    verts["z"] = Z.reshape(-1)
    el = PlyElement.describe(verts, "vertex")
    PlyData([el], text=True).write(path)


def save_mesh_ply(
    path: str,
    vertices: NDArray[np.float32],
    faces: NDArray[np.int32],
    normals: NDArray[np.float32] | None = None,
) -> None:
    """Save a triangle mesh to a PLY file.

    Parameters
    ----------
    path:
        Output filename.
    vertices:
        Array of shape (N, 3) containing vertex coordinates.
    faces:
        Array of shape (M, 3) containing indices into ``vertices`` for each triangle.
    normals:
        Optional array of shape (N, 3) containing per‑vertex normals.
    """
    if normals is None:
        verts_dtype = [("x", "f4"), ("y", "f4"), ("z", "f4")]
        verts_data = np.empty(len(vertices), dtype=verts_dtype)
        verts_data["x"] = vertices[:, 0]
        verts_data["y"] = vertices[:, 1]
        verts_data["z"] = vertices[:, 2]
    else:
        verts_dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4")]
        verts_data = np.empty(len(vertices), dtype=verts_dtype)
        verts_data["x"] = vertices[:, 0]
        verts_data["y"] = vertices[:, 1]
        verts_data["z"] = vertices[:, 2]
        verts_data["nx"] = normals[:, 0]
        verts_data["ny"] = normals[:, 1]
        verts_data["nz"] = normals[:, 2]
    faces_dtype = [("vertex_indices", "i4", (3,))]
    faces_data = np.empty(len(faces), dtype=faces_dtype)
    faces_data["vertex_indices"] = faces
    el_verts = PlyElement.describe(verts_data, "vertex")
    el_faces = PlyElement.describe(faces_data, "face")
    PlyData([el_verts, el_faces], text=True).write(path)