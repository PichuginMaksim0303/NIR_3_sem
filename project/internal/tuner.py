"""Hyperparameter tuning script for B‑spline surface fitting.

This script performs an exhaustive grid search over specified ranges of
hyperparameters, optionally including the spline degrees (kx, ky).  It
supports hold‑out and k‑fold cross validation, logs errors without
aborting the sweep, and writes a summary CSV.  The top configurations
are printed to the console by RMSE and R2.
"""

from __future__ import annotations

import os
import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple, Any

import numpy as np
import pandas as pd

from .methods.bspline import BSplineSurfaceModel
from .utils.io import load_ply_vertices
from .evaluation.validation import run_holdout_validation, run_kfold_validation


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Hyperparameter tuning for B-spline surface fitting")
    p.add_argument("in_path", type=str, help="Path to input .ply file")
    p.add_argument("--out_dir", type=str, default="out_tuning", help="Directory to store results")
    p.add_argument("--nx", type=str, default="24,30,36", help="Comma-separated values for nx")
    p.add_argument("--ny", type=str, default="24,30,36", help="Comma-separated values for ny")
    p.add_argument("--kx", type=str, default="3", help="Comma-separated degrees kx (e.g. 2,3,4)")
    p.add_argument("--ky", type=str, default="3", help="Comma-separated degrees ky")
    p.add_argument("--lam", type=str, default="1e-4,3e-4,1e-3,3e-3,1e-2", help="Comma-separated regularisation lambdas")
    p.add_argument("--reg", type=str, default="identity,laplacian", help="Comma-separated regulariser types")
    p.add_argument("--knots", type=str, default="uniform,quantile", help="Comma-separated knot strategies")
    p.add_argument("--robust", type=str, default="True,False", help="Comma-separated robust flags")
    p.add_argument("--density", type=str, default="True,False", help="Comma-separated density flags")
    p.add_argument("--cv", type=str, default="holdout", choices=["holdout", "kfold"], help="Validation strategy")
    p.add_argument("--folds", type=int, default=5, help="Number of folds for k-fold CV")
    p.add_argument("--test_size", type=float, default=0.2, help="Test fraction for hold-out")
    p.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    args = p.parse_args()

    in_path = args.in_path
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if not Path(in_path).exists():
        print(f"[error] Input file not found: {in_path}")
        sys.exit(1)
    # Load data once
    pts = load_ply_vertices(in_path)
    XY = pts[:, :2]
    z = pts[:, 2]
    # Parse parameter grids
    def parse_list(val: str, cast):
        return [cast(x.strip()) for x in val.split(",") if x.strip()]

    grid = {
        "nx": parse_list(args.nx, int),
        "ny": parse_list(args.ny, int),
        "kx": parse_list(args.kx, int),
        "ky": parse_list(args.ky, int),
        "lam": parse_list(args.lam, float),
        "reg": [s.strip() for s in args.reg.split(",") if s.strip()],
        "knots": [s.strip() for s in args.knots.split(",") if s.strip()],
        "robust": [s.strip().lower() == "true" for s in args.robust.split(",") if s.strip()],
        "density": [s.strip().lower() == "true" for s in args.density.split(",") if s.strip()],
    }
    combos = list(itertools.product(*grid.values()))
    print(f"[info] Total configurations: {len(combos)}")
    results: list[Dict[str, Any]] = []
    for i, combo in enumerate(combos, 1):
        params = dict(zip(grid.keys(), combo))
        cfg_name = "_".join(f"{k}{v}" for k, v in params.items())
        print(f"[{i}/{len(combos)}] {cfg_name}")
        try:
            # Ensure valid degrees vs control points
            if params["nx"] <= params["kx"] or params["ny"] <= params["ky"]:
                raise ValueError("nx > kx and ny > ky are required")
            model_config = dict(
                nx=params["nx"], ny=params["ny"], kx=params["kx"], ky=params["ky"], lam=params["lam"], reg=params["reg"], knots=params["knots"], robust=params["robust"], density=params["density"],
            )
            if args.cv == "holdout":
                df = run_holdout_validation(BSplineSurfaceModel, XY, z, model_config, test_size=args.test_size, random_state=args.seed)
            else:
                df = run_kfold_validation(BSplineSurfaceModel, XY, z, model_config, n_splits=args.folds, random_state=args.seed)
            # take mean of folds if k-fold
            res = df.mean(numeric_only=True).to_dict()
            res.update({k: v for k, v in params.items()})
            res["ok"] = True
        except Exception as e:
            res = {k: v for k, v in params.items()}
            res["ok"] = False
            res["error"] = str(e)
            print(f"[warn] failed: {cfg_name} ({e})")
        results.append(res)
    df_all = pd.DataFrame(results)
    csv_path = out_root / "tuning_results.csv"
    df_all.to_csv(csv_path, index=False)
    print(f"[info] Saved: {csv_path}")
    # Show top configurations by RMSE and R2 if present
    df_ok = df_all[df_all["ok"] == True].copy()
    if not df_ok.empty:
        def show_top(metric: str, ascending: bool) -> None:
            top = df_ok.sort_values(by=[metric, "fit_time"], ascending=[ascending, True]).head(5)
            print("\n" + "=" * 60)
            print(f"TOP-5 by {metric} ({'min' if ascending else 'max'}):")
            cols = ["nx", "ny", "kx", "ky", "lam", "reg", "knots", "robust", "density", metric, "fit_time"]
            print(top[cols].to_string(index=False))
        if "RMSE" in df_ok.columns:
            show_top("RMSE", ascending=True)
        if "R2" in df_ok.columns:
            show_top("R2", ascending=False)


if __name__ == "__main__":
    main()