"""Mesh generation and normal computation.

This module contains helper functions to convert a regular grid of
surface samples into a triangle mesh and to compute per‑vertex normals
via finite differences.  The resulting mesh can be exported via the
``save_mesh_ply`` function in :mod:`enhanced_project.export.ply_export`.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def grid_to_mesh(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    Z: NDArray[np.float64],
) -> Tuple[NDArray[np.float32], NDArray[np.int32]]:
    """Convert a regular grid to vertices and triangular faces.

    Parameters
    ----------
    X, Y, Z:
        Arrays of shape (m, n) representing coordinates on a regular grid.

    Returns
    -------
    vertices:
        Array of shape (m*n, 3) of vertex positions.
    faces:
        Array of shape (2*(m-1)*(n-1), 3) of vertex indices forming triangles.
    """
    m, n = X.shape
    vertices = np.column_stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)]).astype(np.float32)
    faces = []
    for i in range(m - 1):
        for j in range(n - 1):
            # flatten index
            v0 = i * n + j
            v1 = v0 + 1
            v2 = v0 + n
            v3 = v2 + 1
            # two triangles: (v0,v1,v2) and (v1,v3,v2)
            faces.append([v0, v1, v2])
            faces.append([v1, v3, v2])
    return vertices, np.array(faces, dtype=np.int32)


def compute_normals_from_grid(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    Z: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Compute per‑vertex normals for a regular grid using central differences.

    The normal at each point is estimated by finite differences in the x
    and y directions.  Boundary points use forward/backward differences.

    Returns an array of shape (m*n, 3) with unit normals.
    """
    m, n = Z.shape
    normals = np.zeros((m, n, 3), dtype=np.float64)
    # Compute gradients
    dz_dx = np.zeros_like(Z)
    dz_dy = np.zeros_like(Z)
    # interior
    dz_dx[:, 1:-1] = (Z[:, 2:] - Z[:, :-2]) / (X[:, 2:] - X[:, :-2])
    dz_dy[1:-1, :] = (Z[2:, :] - Z[:-2, :]) / (Y[2:, :] - Y[:-2, :])
    # boundaries: forward/backward differences
    dz_dx[:, 0] = (Z[:, 1] - Z[:, 0]) / (X[:, 1] - X[:, 0])
    dz_dx[:, -1] = (Z[:, -1] - Z[:, -2]) / (X[:, -1] - X[:, -2])
    dz_dy[0, :] = (Z[1, :] - Z[0, :]) / (Y[1, :] - Y[0, :])
    dz_dy[-1, :] = (Z[-1, :] - Z[-2, :]) / (Y[-1, :] - Y[-2, :])
    # normal vector is cross product of tangent vectors along x and y
    # tangent along x: (1, 0, dz/dx), along y: (0, 1, dz/dy)
    nx = -dz_dx
    ny = -dz_dy
    nz = np.ones_like(Z)
    # stack and normalise
    N = np.stack([nx, ny, nz], axis=-1)
    norms = np.linalg.norm(N, axis=2, keepdims=True)
    N_normalised = N / np.clip(norms, 1e-12, None)
    return N_normalised.reshape(-1, 3).astype(np.float32)