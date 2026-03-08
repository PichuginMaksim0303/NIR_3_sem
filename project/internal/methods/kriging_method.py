"""Gaussian process (kriging-like) surface model.

This module implements a simple surrogate for kriging via
scikit‑learn's :class:`~sklearn.gaussian_process.GaussianProcessRegressor`.
While full geostatistical kriging offers more flexibility in variogram
selection and anisotropy modelling, a Gaussian process with an RBF kernel
captures many of the same features and is much easier to configure.

Because the complexity is cubic in the number of training points, this
model is practical for a few thousand points.  For larger data sets
consider using sparse Gaussian process approximations or subsampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from .bspline import compute_metrics


@dataclass
class KrigingSurfaceModel:
    """Approximate a surface via a Gaussian process regressor.

    Parameters
    ----------
    length_scale : float, default=1.0
        Initial length scale for the RBF kernel.  Optimised during fitting.
    noise_level : float, default=0.0
        White noise level to add to the kernel (acts as nugget in kriging).
    alpha : float, default=1e-10
        Added to the diagonal of the kernel matrix during fitting for numerical stability.
    """

    length_scale: float = 1.0
    noise_level: float = 0.0
    alpha: float = 1e-10
    _gp: Optional[GaussianProcessRegressor] = field(init=False, default=None)
    _metrics: Dict[str, float] | None = field(init=False, default=None)

    def fit(self, XY: NDArray[np.float64], z: NDArray[np.float64]) -> "KrigingSurfaceModel":
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=self.length_scale, length_scale_bounds=(1e-3, 1e3))
        if self.noise_level > 0.0:
            kernel += WhiteKernel(noise_level=self.noise_level)
        self._gp = GaussianProcessRegressor(kernel=kernel, alpha=self.alpha, normalize_y=True, n_restarts_optimizer=2)
        self._gp.fit(XY, z)
        z_hat = self._gp.predict(XY)
        self._metrics = compute_metrics(z, z_hat)
        return self

    @property
    def metrics(self) -> Dict[str, float]:
        if self._metrics is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._metrics

    def predict(self, XY: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._gp is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._gp.predict(XY)

    def get_name(self) -> str:
        return "GaussianProcess"

    def sample_grid(self, grid: int = 200, bounds: Optional[Tuple[float, float, float, float]] = None) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        if self._gp is None:
            raise RuntimeError("Model has not been fitted yet.")
        if bounds is None:
            x_min, x_max = float(np.min(self._gp.X_train_[:, 0])), float(np.max(self._gp.X_train_[:, 0]))
            y_min, y_max = float(np.min(self._gp.X_train_[:, 1])), float(np.max(self._gp.X_train_[:, 1]))
        else:
            x_min, x_max, y_min, y_max = bounds
        xs = np.linspace(x_min, x_max, grid)
        ys = np.linspace(y_min, y_max, grid)
        Xg, Yg = np.meshgrid(xs, ys)
        coords = np.column_stack([Xg.reshape(-1), Yg.reshape(-1)])
        Z = self._gp.predict(coords).reshape(grid, grid)
        return Xg, Yg, Z