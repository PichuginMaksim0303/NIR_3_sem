"""B‑spline surface model.

This module provides a class for fitting an explicit surface ``z = S(x, y)``
using a tensor product B‑spline basis.  The implementation mirrors the
original research code but is encapsulated in a reusable class with a
consistent API.  It supports optional Tikhonov and Laplacian regularisation,
robust IRLS fitting with Huber loss, and density compensation based on
local point density.  The class can export predictions on arbitrary
coordinates as well as sample a regular grid suitable for meshing.

Example
-------

>>> import numpy as np
>>> from enhanced_project.methods.bspline import BSplineSurfaceModel
>>> model = BSplineSurfaceModel(nx=30, ny=30)
>>> rng = np.random.default_rng(0)
>>> x = rng.random(1000)
>>> y = rng.random(1000)
>>> z = np.sin(6 * np.pi * x) * np.cos(4 * np.pi * y)
>>> model.fit(np.column_stack([x, y]), z)
>>> z_pred = model.predict(np.column_stack([x[:10], y[:10]]))

The model uses sparse matrices throughout and can handle tens of thousands
of input points on a standard workstation.  Degrees (kx, ky) may be set
between 2 and 4.  The knots can be uniformly spaced or derived from
quantiles of the normalised input parameters.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse import csr_matrix, diags, identity
from scipy.sparse.linalg import cg, spsolve, LinearOperator
from sklearn.neighbors import NearestNeighbors


def normalize_to_unit_interval(a: NDArray[np.float64]) -> Tuple[NDArray[np.float64], float, float]:
    """Normalise an array to the interval ``[0, 1]``.

    Parameters
    ----------
    a:
        One‑dimensional array of values to normalise.

    Returns
    -------
    an: ndarray
        The normalised array.
    a_min: float
        Minimum of the original data.
    a_max: float
        Maximum of the original data.

    Notes
    -----
    Values are clipped to ``[0, 1 - 1e-15]`` to avoid evaluation at the
    rightmost knot.  A ``ValueError`` is raised if the input range is
    degenerate.
    """
    a_min = float(np.min(a))
    a_max = float(np.max(a))
    if a_max - a_min < 1e-12:
        raise ValueError("Degenerate axis range (max - min < eps).")
    an = (a - a_min) / (a_max - a_min)
    return np.clip(an, 0.0, 1.0 - 1e-15), a_min, a_max


def open_uniform_knots(n_ctrl: int, degree: int) -> NDArray[np.float64]:
    """Construct a clamped uniform knot vector."""
    if n_ctrl <= degree:
        raise ValueError("n_ctrl must be > degree.")
    m = n_ctrl + degree + 1
    U = np.zeros(m, dtype=np.float64)
    U[-(degree + 1) :] = 1.0
    num_interior = m - 2 * (degree + 1)
    if num_interior > 0:
        U[degree + 1 : degree + 1 + num_interior] = np.linspace(
            1 / (num_interior + 1), num_interior / (num_interior + 1), num_interior
        )
    return U


def quantile_knots(n_ctrl: int, degree: int, params: NDArray[np.float64]) -> NDArray[np.float64]:
    """Construct a clamped knot vector by sampling quantiles of the parameters."""
    if n_ctrl <= degree:
        raise ValueError("n_ctrl must be > degree.")
    m = n_ctrl + degree + 1
    U = np.zeros(m, dtype=np.float64)
    U[-(degree + 1) :] = 1.0
    num_interior = m - 2 * (degree + 1)
    if num_interior > 0:
        qs = np.linspace(1 / (num_interior + 1), num_interior / (num_interior + 1), num_interior)
        U[degree + 1 : degree + 1 + num_interior] = np.quantile(params, qs)
    return U


def find_span(n_ctrl: int, degree: int, knots: NDArray[np.float64], t: float) -> int:
    """Determine the knot span index for parameter t."""
    if t >= knots[n_ctrl]:
        return n_ctrl - 1
    if t <= knots[degree]:
        return degree
    low, high = degree, n_ctrl
    mid = (low + high) // 2
    while t < knots[mid] or t >= knots[mid + 1]:
        if t < knots[mid]:
            high = mid
        else:
            low = mid
        mid = (low + high) // 2
    return mid


def basis_functions(degree: int, knots: NDArray[np.float64], span: int, t: float) -> NDArray[np.float64]:
    """Evaluate non‑zero basis functions at parameter t."""
    N = np.zeros(degree + 1, dtype=np.float64)
    N[0] = 1.0
    left = np.zeros(degree + 1, dtype=np.float64)
    right = np.zeros(degree + 1, dtype=np.float64)
    for j in range(1, degree + 1):
        left[j] = t - knots[span + 1 - j]
        right[j] = knots[span + j] - t
        saved = 0.0
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = 0.0 if denom == 0.0 else N[r] / denom
            N[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        N[j] = saved
    return N


def assemble_design_matrix(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    nx: int,
    ny: int,
    kx: int,
    ky: int,
    U: NDArray[np.float64],
    V: NDArray[np.float64],
) -> csr_matrix:
    """Assemble the sparse design matrix Φ for B‑spline basis values.

    Each row corresponds to a data point and each column corresponds to a
    control point (tensor index).  Because B‑spline basis functions have
    compact support, each point influences at most ``(kx+1)*(ky+1)`` control
    points, and the resulting matrix is extremely sparse.
    """
    N = u.shape[0]
    supp_x = kx + 1
    supp_y = ky + 1
    block = supp_x * supp_y
    data = np.empty(N * block, dtype=np.float64)
    rows = np.empty(N * block, dtype=np.int64)
    cols = np.empty(N * block, dtype=np.int64)
    ptr = 0
    for i in range(N):
        ui = float(u[i])
        vi = float(v[i])
        span_u = find_span(nx, kx, U, ui)
        span_v = find_span(ny, ky, V, vi)
        Nu = basis_functions(kx, U, span_u, ui)
        Nv = basis_functions(ky, V, span_v, vi)
        p0 = span_u - kx
        q0 = span_v - ky
        for a in range(supp_y):
            q = q0 + a
            for b in range(supp_x):
                p = p0 + b
                data[ptr] = Nu[b] * Nv[a]
                rows[ptr] = i
                cols[ptr] = p + q * nx
                ptr += 1
    return csr_matrix((data, (rows, cols)), shape=(N, nx * ny))


def build_regularizer(kind: str, nx: int, ny: int, alpha: float = 1.0) -> csr_matrix:
    """Construct regularisation matrix R.

    Two kinds are supported:

    * ``identity`` – ridge regularisation on the coefficients
    * ``laplacian`` – discrete 2D Laplacian promoting smoothness in control points
    """
    n = nx * ny
    if kind == "identity":
        return identity(n, format="csr") * alpha
    if kind == "laplacian":
        diags_data: list[NDArray[np.float64]] = []
        diags_offsets: list[int] = []
        diags_data.append(np.full(n, -4.0))
        diags_offsets.append(0)
        off_p1 = np.ones(n - 1)
        off_m1 = np.ones(n - 1)
        # zero out wrap connections along x
        for q in range(ny):
            row_start = q * nx
            row_end = (q + 1) * nx - 1
            off_p1[row_end - q] = 0.0
            off_m1[row_start - q] = 0.0
        diags_data += [off_p1, off_m1]
        diags_offsets += [1, -1]
        off_py = np.ones(n - nx)
        diags_data += [off_py, off_py]
        diags_offsets += [nx, -nx]
        L = diags(diags_data, diags_offsets, shape=(n, n), format="csr")
        return (L * (-1.0)) * alpha
    raise ValueError(f"Unknown regularizer kind: {kind}")


def density_weights(x: NDArray[np.float64], y: NDArray[np.float64], k: int = 8) -> NDArray[np.float64]:
    """Compute kNN density weights for irregular sampling.

    The weight for each point is proportional to its average distance to the
    k nearest neighbours.  Larger weights correspond to sparser regions and
    smaller weights to denser regions.  We clip the weights to a reasonable
    range to avoid extreme scaling.
    """
    XY = np.column_stack([x, y])
    n_neighbors = max(min(k, XY.shape[0]), 2)
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(XY)
    dist, _ = nbrs.kneighbors(XY)
    if dist.shape[1] >= 2:
        d = dist[:, 1:].mean(axis=1)
    else:
        d = dist[:, 0]
    w = d / (np.median(d) + 1e-12)
    return np.clip(w, 0.25, 4.0).astype(np.float64)


def solve_lsq(Phi: csr_matrix, z: NDArray[np.float64], lam: float, R: csr_matrix) -> NDArray[np.float64]:
    """Solve the weighted least squares problem with Tikhonov regularisation."""
    AtA = (Phi.T @ Phi).tocsr()
    A = AtA + (R * lam)
    b = Phi.T @ z
    try:
        c = spsolve(A, b)
        if np.any(~np.isfinite(c)):
            raise Exception("Non‑finite solution from spsolve.")
        return c
    except Exception:
        # fall back to CG
        def mv(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return A @ x

        linop = LinearOperator(A.shape, matvec=mv)
        c, info = cg(linop, b, maxiter=2000, tol=1e-8)
        if info != 0:
            raise RuntimeError(f"CG did not converge, info={info}")
        return c


def solve_lsq_weighted(
    Phi: csr_matrix,
    z: NDArray[np.float64],
    lam: float,
    R: csr_matrix,
    w: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Solve weighted least squares with fixed weights."""
    W = sparse.diags(w, 0, shape=(Phi.shape[0], Phi.shape[0]))
    AtA = (Phi.T @ W @ Phi).tocsr()
    b = Phi.T @ (w * z)
    A = AtA + (R * lam)
    return spsolve(A, b)


def solve_lsq_irls(
    Phi: csr_matrix,
    z: NDArray[np.float64],
    lam: float,
    R: csr_matrix,
    iters: int = 6,
    delta: float = 1.345,
    base_weights: Optional[NDArray[np.float64]] = None,
) -> NDArray[np.float64]:
    """Robust IRLS solver with Huber loss.

    Parameters
    ----------
    Phi:
        Design matrix.
    z:
        Target values.
    lam:
        Regularisation strength.
    R:
        Regulariser matrix.
    iters:
        Number of IRLS iterations.
    delta:
        Huber loss threshold.
    base_weights:
        Optional base weights (e.g. density weights).
    """
    if base_weights is None:
        base_weights = np.ones_like(z)
    w = base_weights.copy()
    c = np.zeros(Phi.shape[1], dtype=np.float64)
    for _ in range(iters):
        W = sparse.diags(w, 0, shape=(Phi.shape[0], Phi.shape[0]))
        AtA = (Phi.T @ W @ Phi).tocsr()
        b = Phi.T @ (w * z)
        A = AtA + (R * lam)
        c = spsolve(A, b)
        r = Phi @ c - z
        abs_r = np.abs(r)
        w_huber = np.where(abs_r <= delta, 1.0, delta / (abs_r + 1e-12))
        w = base_weights * w_huber
    return c


def sample_surface(
    nx: int,
    ny: int,
    kx: int,
    ky: int,
    U: NDArray[np.float64],
    V: NDArray[np.float64],
    ctrl: NDArray[np.float64],
    grid: int,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Sample the fitted B‑spline surface on a regular grid in original coordinates."""
    ctrl_grid = ctrl.reshape(ny, nx)
    us = np.linspace(0.0, 1.0 - 1e-15, grid)
    vs = np.linspace(0.0, 1.0 - 1e-15, grid)
    Xg = np.empty((grid, grid), dtype=np.float64)
    Yg = np.empty((grid, grid), dtype=np.float64)
    Zg = np.empty((grid, grid), dtype=np.float64)
    # Precompute basis in v for efficiency
    Nv_list = []
    spans_v = []
    for vv in vs:
        span_v = find_span(ny, ky, V, float(vv))
        spans_v.append(span_v)
        Nv_list.append(basis_functions(ky, V, span_v, float(vv)))
    for i, uu in enumerate(us):
        span_u = find_span(nx, kx, U, float(uu))
        Nu = basis_functions(kx, U, span_u, float(uu))
        p0 = span_u - kx
        for j, (span_v, Nv) in enumerate(zip(spans_v, Nv_list)):
            q0 = span_v - ky
            s = 0.0
            for a in range(ky + 1):
                q = q0 + a
                row = ctrl_grid[q]
                for b in range(kx + 1):
                    p = p0 + b
                    s += Nv[a] * Nu[b] * row[p]
            Zg[j, i] = s
    # Map to original coordinates
    Xg[...] = x_min + us * (x_max - x_min)
    Yg[...] = y_min + vs[:, None] * (y_max - y_min)
    return Xg, Yg, Zg


@dataclass
class BSplineSurfaceModel:
    """Tensor B‑spline surface model.

    Parameters
    ----------
    nx, ny : int
        Number of control points along x and y.  Must be greater than kx and ky.
    kx, ky : int, default=3
        Spline degree in x and y directions (2, 3 or 4).
    lam : float, default=1e-3
        Regularisation parameter.
    reg : {"identity", "laplacian"}, default="identity"
        Type of regularisation.
    knots : {"uniform", "quantile"}, default="uniform"
        Knot placement strategy.
    robust : bool, default=False
        Whether to use IRLS with Huber loss for robustness.
    density : bool, default=False
        Whether to apply density weights based on kNN distances.
    """

    nx: int
    ny: int
    kx: int = 3
    ky: int = 3
    lam: float = 1e-3
    reg: str = "identity"
    knots: str = "uniform"
    robust: bool = False
    density: bool = False
    # internal state after fitting
    _c: Optional[NDArray[np.float64]] = field(init=False, default=None)
    _U: Optional[NDArray[np.float64]] = field(init=False, default=None)
    _V: Optional[NDArray[np.float64]] = field(init=False, default=None)
    _x_min: Optional[float] = field(init=False, default=None)
    _x_max: Optional[float] = field(init=False, default=None)
    _y_min: Optional[float] = field(init=False, default=None)
    _y_max: Optional[float] = field(init=False, default=None)
    _metrics: Dict[str, float] | None = field(init=False, default=None)

    def fit(self, XY: NDArray[np.float64], z: NDArray[np.float64]) -> "BSplineSurfaceModel":
        """Fit the B‑spline surface to data.

        Parameters
        ----------
        XY:
            Array of shape (N, 2) containing x and y coordinates.
        z:
            Array of shape (N,) containing target height values.

        Returns
        -------
        self
            The fitted model instance.
        """
        x, y = XY[:, 0], XY[:, 1]
        # Normalise to [0,1]
        u, self._x_min, self._x_max = normalize_to_unit_interval(x)
        v, self._y_min, self._y_max = normalize_to_unit_interval(y)
        # Build knots
        if self.knots == "uniform":
            U = open_uniform_knots(self.nx, self.kx)
            V = open_uniform_knots(self.ny, self.ky)
        elif self.knots == "quantile":
            U = quantile_knots(self.nx, self.kx, u)
            V = quantile_knots(self.ny, self.ky, v)
        else:
            raise ValueError(f"Unknown knot strategy: {self.knots}")
        self._U, self._V = U, V
        # Assemble design matrix
        Phi = assemble_design_matrix(u, v, self.nx, self.ny, self.kx, self.ky, U, V)
        # Regulariser
        R = build_regularizer(self.reg, self.nx, self.ny, alpha=1.0)
        # Density weights (only depend on original coords)
        base_w: Optional[NDArray[np.float64]] = None
        if self.density:
            base_w = density_weights(x, y, k=8)
        # Solve
        if self.robust:
            self._c = solve_lsq_irls(Phi, z, self.lam, R, base_weights=base_w)
        elif self.density:
            assert base_w is not None
            self._c = solve_lsq_weighted(Phi, z, self.lam, R, base_w)
        else:
            self._c = solve_lsq(Phi, z, self.lam, R)
        # Compute metrics on training data
        z_hat = Phi @ self._c
        self._metrics = compute_metrics(z, z_hat)
        return self

    @property
    def metrics(self) -> Dict[str, float]:
        """Return fit metrics (RMSE, MAE, R2, MaxAbs)."""
        if self._metrics is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._metrics

    def predict(self, XY: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict z values at given (x, y) coordinates.

        The input coordinates are mapped to the normalised parameter domain
        using the stored minimum and maximum values from the training data.
        """
        if self._c is None or self._U is None or self._V is None:
            raise RuntimeError("Model has not been fitted yet.")
        x, y = XY[:, 0], XY[:, 1]
        # Map to unit interval using training min/max
        u = (x - self._x_min) / (self._x_max - self._x_min)
        v = (y - self._y_min) / (self._y_max - self._y_min)
        u = np.clip(u, 0.0, 1.0 - 1e-15)
        v = np.clip(v, 0.0, 1.0 - 1e-15)
        Phi = assemble_design_matrix(u, v, self.nx, self.ny, self.kx, self.ky, self._U, self._V)
        return Phi @ self._c

    def sample_grid(self, grid: int = 200) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Sample the fitted surface on a regular grid.

        Returns X, Y, Z arrays of shape (grid, grid) in original coordinates.
        """
        if self._c is None or self._U is None or self._V is None:
            raise RuntimeError("Model has not been fitted yet.")
        return sample_surface(
            self.nx,
            self.ny,
            self.kx,
            self.ky,
            self._U,
            self._V,
            self._c,
            grid,
            self._x_min,
            self._x_max,
            self._y_min,
            self._y_max,
        )

    def get_name(self) -> str:
        """Return a human‑readable name for this method."""
        return "BSpline"


def compute_metrics(z: NDArray[np.float64], z_hat: NDArray[np.float64]) -> Dict[str, float]:
    """Compute regression metrics between ground truth and predictions."""
    resid = z_hat - z
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    var = np.var(z)
    r2 = float(1.0 - np.mean(resid ** 2) / var) if var > 0 else float("nan")
    maxabs = float(np.max(np.abs(resid)))
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MaxAbs": maxabs}