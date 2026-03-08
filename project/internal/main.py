"""Command‑line interface for surface reconstruction.

This script serves as the entry point for fitting explicit surfaces to
point clouds.  It wraps the B‑spline model from :mod:`enhanced_project.methods.bspline`
and exposes additional methods (RBF, polynomial, MLP, Gaussian process)
via a common interface.  Results including metrics, model parameters and
sampled grids are saved to an output directory.  When run without
arguments a usage message is printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, Type

import numpy as np
from numpy.typing import NDArray

from .utils.io import load_ply_vertices
from .methods.bspline import BSplineSurfaceModel
from .methods.rbf_method import RBFSurfaceModel
from .methods.poly_method import PolynomialSurfaceModel
from .methods.nn_method import MLPSurfaceModel
from .methods.kriging_method import KrigingSurfaceModel
from .export.ply_export import save_point_cloud_ply, save_mesh_ply
from .export.mesh_export import grid_to_mesh, compute_normals_from_grid


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Surface reconstruction using B-splines and alternative methods",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--in", dest="inp", type=str, help="Input .ply (vertices x,y,z)")
    p.add_argument("--method", type=str, default="bspline", choices=["bspline", "rbf", "poly", "mlp", "gp"], help="Reconstruction method")
    # B-spline specific
    p.add_argument("--nx", type=int, default=30, help="Control points along x (must be > kx)")
    p.add_argument("--ny", type=int, default=30, help="Control points along y (must be > ky)")
    p.add_argument("--kx", type=int, default=3, choices=[2, 3, 4], help="Spline degree (x)")
    p.add_argument("--ky", type=int, default=3, choices=[2, 3, 4], help="Spline degree (y)")
    p.add_argument("--lambda", dest="lam", type=float, default=1e-3, help="Tikhonov regularisation")
    p.add_argument("--reg", type=str, default="identity", choices=["identity", "laplacian"], help="Regulariser type")
    p.add_argument("--knots", type=str, default="uniform", choices=["uniform", "quantile"], help="Knot placement strategy")
    p.add_argument("--robust", action="store_true", help="IRLS with Huber loss (B-spline only)")
    p.add_argument("--density", action="store_true", help="Compensate non-uniform density by kNN distances (B-spline only)")
    # RBF
    p.add_argument("--smoothing", type=float, default=0.0, help="RBF smoothing parameter")
    p.add_argument("--rbf_kernel", type=str, default="thin_plate_spline", help="RBF kernel")
    p.add_argument("--epsilon", type=float, default=0.0, help="RBF shape parameter (0=auto)")
    # Polynomial
    p.add_argument("--degree", type=int, default=2, help="Polynomial total degree")
    # MLP
    p.add_argument("--hidden", type=str, default="100", help="Comma separated hidden layer sizes for MLP")
    p.add_argument("--activation", type=str, default="relu", help="Activation function for MLP")
    p.add_argument("--alpha", type=float, default=1e-4, help="L2 regularisation for MLP")
    p.add_argument("--max_iter", type=int, default=300, help="Maximum iterations for MLP")
    # Gaussian process
    p.add_argument("--length_scale", type=float, default=1.0, help="Initial length scale for GP")
    p.add_argument("--noise_level", type=float, default=0.0, help="Noise level (nugget) for GP")
    # Common
    p.add_argument("--grid", type=int, default=200, help="Grid size for output surface sampling")
    p.add_argument("--out_dir", type=str, default="out", help="Output directory")
    p.add_argument("--seed", type=int, default=42, help="Random seed (only affects MLP)")
    p.add_argument("--mesh", action="store_true", help="Also export triangular mesh with normals")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.inp is None:
        print("Usage: python -m enhanced_project.main --in path/to/file.ply [--method bspline|rbf|poly|mlp|gp] [options]")
        sys.exit(2)
    if not os.path.exists(args.inp):
        raise FileNotFoundError(f"Input file not found: {args.inp}")
    os.makedirs(args.out_dir, exist_ok=True)
    # Load data
    print(f"[info] Loading {args.inp}...", file=sys.stderr)
    pts = load_ply_vertices(args.inp)
    XY = pts[:, :2]
    z = pts[:, 2]
    # Instantiate the chosen method
    method_map: Dict[str, Type] = {
        "bspline": BSplineSurfaceModel,
        "rbf": RBFSurfaceModel,
        "poly": PolynomialSurfaceModel,
        "mlp": MLPSurfaceModel,
        "gp": KrigingSurfaceModel,
    }
    method_key = args.method.lower()
    if method_key not in method_map:
        raise ValueError(f"Unknown method: {args.method}")
    ModelCls = method_map[method_key]
    # Build configuration dictionary depending on method
    config: Dict[str, any] = {}
    if ModelCls is BSplineSurfaceModel:
        if args.nx <= args.kx or args.ny <= args.ky:
            raise ValueError("nx > kx and ny > ky are required for B-splines.")
        config = dict(
            nx=args.nx,
            ny=args.ny,
            kx=args.kx,
            ky=args.ky,
            lam=args.lam,
            reg=args.reg,
            knots=args.knots,
            robust=args.robust,
            density=args.density,
        )
    elif ModelCls is RBFSurfaceModel:
        config = dict(
            smoothing=args.smoothing,
            kernel=args.rbf_kernel,
            epsilon=None if args.epsilon == 0.0 else args.epsilon,
        )
    elif ModelCls is PolynomialSurfaceModel:
        config = dict(degree=args.degree)
    elif ModelCls is MLPSurfaceModel:
        hidden = tuple(int(s.strip()) for s in args.hidden.split(",") if s.strip())
        config = dict(hidden_layer_sizes=hidden, activation=args.activation, alpha=args.alpha, max_iter=args.max_iter, random_state=args.seed)
    elif ModelCls is KrigingSurfaceModel:
        config = dict(length_scale=args.length_scale, noise_level=args.noise_level)
    # Fit model
    print(f"[info] Fitting {method_key}...", file=sys.stderr)
    t0 = time.perf_counter()
    model = ModelCls(**config)
    model.fit(XY, z)
    fit_time = time.perf_counter() - t0
    # Compute metrics on training data (call property if available)
    metrics = model.metrics if hasattr(model, "metrics") else {}
    # Sample regular grid
    grid_size = max(int(args.grid), 50)
    try:
        Xg, Yg, Zg = model.sample_grid(grid=grid_size, bounds=(float(np.min(XY[:,0])), float(np.max(XY[:,0])), float(np.min(XY[:,1])), float(np.max(XY[:,1]))))  # type: ignore[arg-type]
    except Exception:
        Xg, Yg, Zg = model.sample_grid(grid=grid_size)  # type: ignore[call-arg]
    # Save point cloud grid
    grid_ply_path = os.path.join(args.out_dir, "surface_grid.ply")
    save_point_cloud_ply(grid_ply_path, Xg, Yg, Zg)
    # Save metrics and model config
    metrics_dict = {
        "method": model.get_name(),
        **{f"param_{k}": v for k, v in config.items()},
        **metrics,
        "fit_time": fit_time,
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)
    # Optionally export mesh
    if args.mesh:
        vertices, faces = grid_to_mesh(Xg, Yg, Zg)
        normals = compute_normals_from_grid(Xg, Yg, Zg)
        mesh_path = os.path.join(args.out_dir, "surface_mesh.ply")
        save_mesh_ply(mesh_path, vertices, faces, normals)
    # Print summary
    print("------- Fit summary -------")
    for k, v in metrics_dict.items():
        print(f"{k}: {v}")
    print(f"[info] Outputs saved in {args.out_dir}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[info] Interrupted by user.")