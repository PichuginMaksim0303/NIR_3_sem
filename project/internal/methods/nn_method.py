"""Neural network surface model using a multilayer perceptron.

This module wraps scikit‑learn's :class:`~sklearn.neural_network.MLPRegressor`
to fit a feed‑forward neural network for approximating ``z = f(x, y)``.
Neural networks can model complex nonlinear relationships but require
careful tuning of hyperparameters such as layer sizes, activation
functions, and regularisation.  For small to medium data sets this
implementation is usually adequate; for very large or high‑resolution
surfaces a specialised deep learning library (e.g. PyTorch) may be more
appropriate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from sklearn.neural_network import MLPRegressor

from .bspline import compute_metrics


@dataclass
class MLPSurfaceModel:
    """Approximate a surface using a multilayer perceptron.

    Parameters
    ----------
    hidden_layer_sizes : Iterable[int], default=(100,)
        Shape of the hidden layers.
    activation : str, default="relu"
        Activation function ("identity", "logistic", "tanh", "relu").
    alpha : float, default=1e-4
        L2 regularisation strength.
    max_iter : int, default=300
        Maximum number of training iterations.
    random_state : int | None, default=None
        Random seed for reproducibility.
    """

    hidden_layer_sizes: Iterable[int] = (100,)
    activation: str = "relu"
    alpha: float = 1e-4
    max_iter: int = 300
    random_state: Optional[int] = None
    _model: Optional[MLPRegressor] = field(init=False, default=None)
    _metrics: Dict[str, float] | None = field(init=False, default=None)

    def fit(self, XY: NDArray[np.float64], z: NDArray[np.float64]) -> "MLPSurfaceModel":
        self._model = MLPRegressor(
            hidden_layer_sizes=tuple(self.hidden_layer_sizes),
            activation=self.activation,
            alpha=self.alpha,
            max_iter=self.max_iter,
            random_state=self.random_state,
            solver="adam",
        )
        self._model.fit(XY, z)
        z_hat = self._model.predict(XY)
        self._metrics = compute_metrics(z, z_hat)
        return self

    @property
    def metrics(self) -> Dict[str, float]:
        if self._metrics is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._metrics

    def predict(self, XY: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._model is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._model.predict(XY)

    def get_name(self) -> str:
        return "MLPRegressor"

    def sample_grid(self, grid: int = 200, bounds: Optional[Tuple[float, float, float, float]] = None) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        if self._model is None:
            raise RuntimeError("Model has not been fitted yet.")
        if bounds is None:
            raise ValueError("bounds must be provided for MLP sampling")
        x_min, x_max, y_min, y_max = bounds
        xs = np.linspace(x_min, x_max, grid)
        ys = np.linspace(y_min, y_max, grid)
        Xg, Yg = np.meshgrid(xs, ys)
        coords = np.column_stack([Xg.reshape(-1), Yg.reshape(-1)])
        Z = self._model.predict(coords).reshape(grid, grid)
        return Xg, Yg, Z