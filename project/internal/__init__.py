"""Enhanced B-spline surface reconstruction package.

This package provides modules for fitting explicit surfaces of the form
``z = S(x, y)`` using tensor product B‑splines as well as a suite of
alternative interpolation/regression methods.  It also includes
functionality for validating models, performing noise experiments,
exporting surfaces as point clouds and triangle meshes, and a simple
Streamlit application for interactive exploration.

The code has been refactored from an existing research project to
facilitate extensibility and maintainability.  All new modules are
documented and use type hints to encourage clarity.  Reproducibility
is supported via configurable random seeds.

Top‑level modules:

* ``methods`` – Implementations of surface fitting algorithms
* ``evaluation`` – Metrics, validation and benchmarking utilities
* ``export`` – Helpers for exporting point clouds and meshes
* ``utils`` – Utility functions (I/O, profiling, config)
* ``app`` – A minimal Streamlit app for interactive use
"""

from importlib import metadata as _metadata  # type: ignore

__all__ = [
    "methods",
    "evaluation",
    "export",
    "utils",
    "app",
]

__version__ = "0.1.0"