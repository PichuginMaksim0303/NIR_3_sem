"""Polynomial regression surface model.

This module implements a simple polynomial regression model for estimating
an explicit surface ``z = f(x, y)``.  It wraps scikit‑learn's
``PolynomialFeatures`` and ``LinearRegression`` classes to learn a global
polynomial of specified total degree.  The model is easy to fit and
interpret but may underfit highly nonlinear surfaces or extrapolate poorly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

from .bspline import compute_metrics


@dataclass
class PolynomialSurfaceModel:
    """Fit a global polynomial surface using least squares.

    Parameters
    ----------
    degree : int, default=2
        Total degree of the polynomial.  Degree 1 corresponds to a plane,
        degree 2 to a quadratic, and so on.
    include_bias : bool, default=True
        Whether to include the bias (intercept) term.
    """

    degree: int = 2
    include_bias: bool = True
    _poly: Optional[PolynomialFeatures] = field(init=False, default=None)
    _reg: Optional[LinearRegression] = field(init=False, default=None)
    _metrics: Dict[str, float] | None = field(init=False, default=None)

    def fit(self, XY: NDArray[np.float64], z: NDArray[np.float64]) -> "PolynomialSurfaceModel":
        self._poly = PolynomialFeatures(degree=self.degree, include_bias=self.include_bias)
        X_poly = self._poly.fit_transform(XY)
        self._reg = LinearRegression()
        self._reg.fit(X_poly, z)
        z_hat = self._reg.predict(X_poly)
        self._metrics = compute_metrics(z, z_hat)
        return self

    @property
    def metrics(self) -> Dict[str, float]:
        if self._metrics is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._metrics

    def predict(self, XY: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._poly is None or self._reg is None:
            raise RuntimeError("Model has not been fitted yet.")
        X_poly = self._poly.transform(XY)
        return self._reg.predict(X_poly)

    def get_name(self) -> str:
        return f"PolyDeg{self.degree}"

    def sample_grid(self, grid: int = 200, bounds: Optional[Tuple[float, float, float, float]] = None) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        if self._poly is None or self._reg is None:
            raise RuntimeError("Model has not been fitted yet.")
        if bounds is None:
            raise ValueError("bounds must be provided for polynomial sampling")
        x_min, x_max, y_min, y_max = bounds
        xs = np.linspace(x_min, x_max, grid)
        ys = np.linspace(y_min, y_max, grid)
        Xg, Yg = np.meshgrid(xs, ys)
        coords = np.column_stack([Xg.reshape(-1), Yg.reshape(-1)])
        Z = self._reg.predict(self._poly.transform(coords)).reshape(grid, grid)
        return Xg, Yg, Z