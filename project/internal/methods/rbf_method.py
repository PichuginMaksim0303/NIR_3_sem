"""Radial basis function (RBF) surface model.

This module provides a class that wraps SciPy's ``RBFInterpolator`` for
interpolating irregularly sampled surface data.  Although RBFs produce
smooth interpolants exactly matching the input points (unless smoothing
is applied), they can be computationally expensive for large data sets
because the underlying matrix is dense.  Use with care on more than a
few thousand points or consider subsampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RBFInterpolator

from .bspline import compute_metrics  # reuse metrics function


@dataclass
class RBFSurfaceModel:
    """Interpolate z = f(x, y) using radial basis functions.

    Parameters
    ----------
    smoothing : float, default=0.0
        Smoothing parameter.  If zero (default), the interpolant passes
        exactly through the input points.  Positive values introduce a
        penalty term and produce a smoother surface.
    kernel : str, default="thin_plate_spline"
        Kernel type passed to SciPy's :class:`~scipy.interpolate.RBFInterpolator`.
    epsilon : Optional[float], default=None
        Shape parameter for certain kernels.  If ``None`` the library chooses
        an appropriate default.
    """

    smoothing: float = 0.0
    kernel: str = "thin_plate_spline"
    epsilon: Optional[float] = None
    _interpolator: Optional[RBFInterpolator] = field(init=False, default=None)
    _metrics: Dict[str, float] | None = field(init=False, default=None)

    def fit(self, XY: NDArray[np.float64], z: NDArray[np.float64]) -> "RBFSurfaceModel":
        """Fit the RBF interpolator."""
        # SciPy expects 2D input array for coordinates
        self._interpolator = RBFInterpolator(
            XY,
            z,
            smoothing=self.smoothing,
            kernel=self.kernel,
            epsilon=self.epsilon,
        )
        # Compute training metrics (leave‑one‑out is expensive; we evaluate on training data)
        z_hat = self._interpolator(XY)
        self._metrics = compute_metrics(z, z_hat)
        return self

    @property
    def metrics(self) -> Dict[str, float]:
        if self._metrics is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._metrics

    def predict(self, XY: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._interpolator is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._interpolator(XY)

    def get_name(self) -> str:
        return "RBF"

    def sample_grid(self, grid: int = 200, bounds: Optional[Tuple[float, float, float, float]] = None) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Sample the interpolated surface on a regular grid.

        Parameters
        ----------
        grid:
            Number of points along each dimension.
        bounds:
            Tuple ``(x_min, x_max, y_min, y_max)`` defining the region to sample.
            If ``None`` the bounds are inferred from the training data used by
            the interpolator.

        Returns
        -------
        Xg, Yg, Zg:
            Arrays of shape (grid, grid) representing the sampled coordinates
            and interpolated values.
        """
        if self._interpolator is None:
            raise RuntimeError("Model has not been fitted yet.")
        # Determine bounds from input points
        if bounds is None:
            # _interpolator.nodes is (N, 2)
            x_min, x_max = float(np.min(self._interpolator.nodes[:, 0])), float(np.max(self._interpolator.nodes[:, 0]))
            y_min, y_max = float(np.min(self._interpolator.nodes[:, 1])), float(np.max(self._interpolator.nodes[:, 1]))
        else:
            x_min, x_max, y_min, y_max = bounds
        xs = np.linspace(x_min, x_max, grid)
        ys = np.linspace(y_min, y_max, grid)
        Xg, Yg = np.meshgrid(xs, ys)
        coords = np.column_stack([Xg.reshape(-1), Yg.reshape(-1)])
        Z = self._interpolator(coords).reshape(grid, grid)
        return Xg, Yg, Z