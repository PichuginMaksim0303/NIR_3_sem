"""Noise robustness study for surface models.

This module defines utilities to quantitatively assess the sensitivity of
surface fitting algorithms to noise in the data.  It allows injecting
Gaussian noise into either the ``z`` values alone or all coordinate
dimensions and repeatedly fitting models at multiple noise levels.  The
results are collected in a pandas DataFrame suitable for further
analysis or plotting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple, Type, Any, Optional

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from .metrics import compute_metrics, timed_fit_and_predict


def add_noise(
    XY: NDArray[np.float64],
    z: NDArray[np.float64],
    level: float,
    noise_mode: str = "z",
    rng: Optional[np.random.Generator] = None,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return a copy of the data with added Gaussian noise.

    Parameters
    ----------
    XY, z:
        Original coordinates and heights.
    level:
        Relative noise magnitude expressed as a fraction of the data range.
    noise_mode:
        Either ``"z"`` to perturb only the target values or ``"xyz"`` to
        perturb all three dimensions.  In the latter case the x and y
        coordinates are perturbed independently using the ranges of each.
    rng:
        Optional random generator for reproducibility.
    """
    if rng is None:
        rng = np.random.default_rng()
    XYn = XY.copy()
    zn = z.copy()
    if noise_mode == "z":
        scale_z = level * (np.max(z) - np.min(z))
        zn = z + rng.normal(0.0, scale_z, size=z.shape)
    elif noise_mode == "xyz":
        # perturb x, y separately based on their ranges
        for dim in range(2):
            col = XY[:, dim]
            scale = level * (np.max(col) - np.min(col))
            XYn[:, dim] = col + rng.normal(0.0, scale, size=col.shape)
        scale_z = level * (np.max(z) - np.min(z))
        zn = z + rng.normal(0.0, scale_z, size=z.shape)
    else:
        raise ValueError("noise_mode must be 'z' or 'xyz'")
    return XYn, zn


def run_noise_study(
    model_cls: Type[Any],
    XY: NDArray[np.float64],
    z: NDArray[np.float64],
    config: Dict[str, Any],
    noise_levels: Iterable[float] = (0.0, 0.01, 0.02, 0.05, 0.1),
    repeats: int = 3,
    noise_mode: str = "z",
    random_state: int = 42,
) -> pd.DataFrame:
    """Perform a noise robustness study for a particular model configuration.

    For each specified noise level the dataset is perturbed and the model
    fitted ``repeats`` times.  Metrics and timing information are
    recorded along with noise level and repeat index.
    """
    rng_global = np.random.default_rng(random_state)
    rows: List[Dict[str, Any]] = []
    for level in noise_levels:
        for r in range(repeats):
            # Use a separate RNG for each repeat to avoid correlation
            rng = np.random.default_rng(rng_global.integers(0, 2**32 - 1))
            XYn, zn = add_noise(XY, z, level, noise_mode=noise_mode, rng=rng)
            # Split into train/test (e.g. 80/20) to assess generalisation
            from sklearn.model_selection import train_test_split

            XY_train, XY_test, z_train, z_test = train_test_split(
                XYn, zn, test_size=0.2, random_state=rng.integers(0, 2**32 - 1)
            )
            model = model_cls(**config)
            metrics, fit_time, pred_time = timed_fit_and_predict(model, XY_train, z_train, XY_test, z_test)
            row = {
                "noise_level": level,
                "repeat": r,
                "method": model.get_name(),
                **{f"param_{k}": v for k, v in config.items()},
                **metrics,
                "fit_time": fit_time,
                "pred_time": pred_time,
            }
            rows.append(row)
    return pd.DataFrame(rows)