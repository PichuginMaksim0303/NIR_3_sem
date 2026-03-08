"""Streamlit application for interactive surface fitting.

This script defines a minimal web interface that allows a user to
upload a PLY point cloud, choose a reconstruction method and
hyperparameters, run the fit and visualise the resulting surface and
error metrics.  It depends on Streamlit and Plotly for the UI and
visualisation.  To run the app locally execute::

    streamlit run -m enhanced_project.app.streamlit_app

"""

from __future__ import annotations

import os
from typing import Dict, Type

import numpy as np
import streamlit as st
import plotly.graph_objects as go

from ..utils.io import load_ply_vertices
from ..methods.bspline import BSplineSurfaceModel
from ..methods.rbf_method import RBFSurfaceModel
from ..methods.poly_method import PolynomialSurfaceModel
from ..methods.nn_method import MLPSurfaceModel
from ..methods.kriging_method import KrigingSurfaceModel


def main() -> None:
    st.title("Surface Reconstruction Explorer")
    st.markdown(
        """Upload a point cloud (.ply) and fit an explicit surface using
        different methods.  Configure hyperparameters, run the fit and
        inspect metrics and a 3D visualisation of the result."""
    )
    # Sidebar
    st.sidebar.header("Input Data")
    uploaded_file = st.sidebar.file_uploader("Upload .ply file", type=["ply"])
    if uploaded_file is not None:
        # Read points
        with open("/tmp/uploaded.ply", "wb") as f:
            f.write(uploaded_file.getbuffer())
        data = load_ply_vertices("/tmp/uploaded.ply")
        XY = data[:, :2]
        z = data[:, 2]
        st.sidebar.write(f"Loaded {len(z)} points")
    else:
        st.sidebar.warning("Please upload a .ply file to proceed")
        return
    # Method selection
    st.sidebar.header("Method")
    method_name = st.sidebar.selectbox(
        "Choose a reconstruction method",
        [
            "B-spline",
            "RBF",
            "Polynomial",
            "MLP",
            "Gaussian Process",
        ],
    )
    # Hyperparameters
    params: Dict[str, any] = {}
    if method_name == "B-spline":
        nx = st.sidebar.number_input("nx (control points x)", value=30, min_value=4)
        ny = st.sidebar.number_input("ny (control points y)", value=30, min_value=4)
        kx = st.sidebar.slider("kx (degree x)", min_value=2, max_value=4, value=3)
        ky = st.sidebar.slider("ky (degree y)", min_value=2, max_value=4, value=3)
        lam = st.sidebar.number_input("lambda (regularisation)", value=1e-3, format="%.1e")
        reg = st.sidebar.selectbox("regulariser", ["identity", "laplacian"])
        knots = st.sidebar.selectbox("knots", ["uniform", "quantile"])
        robust = st.sidebar.checkbox("Robust IRLS", value=False)
        density = st.sidebar.checkbox("Density weights", value=False)
        params.update(dict(nx=int(nx), ny=int(ny), kx=int(kx), ky=int(ky), lam=float(lam), reg=reg, knots=knots, robust=robust, density=density))
        model_cls: Type = BSplineSurfaceModel
    elif method_name == "RBF":
        smoothing = st.sidebar.number_input("smoothing", value=0.0)
        kernel = st.sidebar.selectbox("kernel", ["thin_plate_spline", "multiquadric", "inverse_multiquadric", "cubic", "quintic"])
        epsilon = st.sidebar.number_input("epsilon (shape)", value=0.0)
        epsilon_val = None if epsilon == 0.0 else float(epsilon)
        params.update(dict(smoothing=float(smoothing), kernel=kernel, epsilon=epsilon_val))
        model_cls = RBFSurfaceModel
    elif method_name == "Polynomial":
        degree = st.sidebar.slider("degree", min_value=1, max_value=5, value=2)
        params.update(dict(degree=int(degree)))
        model_cls = PolynomialSurfaceModel
    elif method_name == "MLP":
        hidden = st.sidebar.text_input("hidden layers (comma separated)", value="100,50")
        sizes = tuple(int(s.strip()) for s in hidden.split(",") if s.strip())
        activation = st.sidebar.selectbox("activation", ["relu", "tanh", "logistic", "identity"])
        alpha = st.sidebar.number_input("alpha (L2)", value=1e-4, format="%.1e")
        max_iter = st.sidebar.number_input("max_iter", value=300, min_value=50, step=50)
        params.update(dict(hidden_layer_sizes=sizes, activation=activation, alpha=float(alpha), max_iter=int(max_iter), random_state=42))
        model_cls = MLPSurfaceModel
    elif method_name == "Gaussian Process":
        length_scale = st.sidebar.number_input("length_scale", value=1.0)
        noise = st.sidebar.number_input("noise_level", value=0.0)
        params.update(dict(length_scale=float(length_scale), noise_level=float(noise)))
        model_cls = KrigingSurfaceModel
    else:
        st.sidebar.error("Unknown method selected")
        return
    if st.sidebar.button("Run fit"):
        with st.spinner("Fitting..."):
            model = model_cls(**params)
            model.fit(XY, z)
            metrics = model.metrics if hasattr(model, "metrics") else {}
            # Determine bounds for sampling and plotting
            x_min, x_max = float(np.min(XY[:, 0])), float(np.max(XY[:, 0]))
            y_min, y_max = float(np.min(XY[:, 1])), float(np.max(XY[:, 1]))
            try:
                Xg, Yg, Zg = model.sample_grid(grid=100, bounds=(x_min, x_max, y_min, y_max))  # type: ignore[arg-type]
            except Exception:
                # Some models (B-spline) infer bounds internally and ignore bounds argument
                Xg, Yg, Zg = model.sample_grid(grid=100)  # type: ignore[call-arg]
        st.subheader("Metrics")
        st.json({k: round(v, 6) for k, v in metrics.items()})
        # 3D visualisation
        st.subheader("Surface")
        fig = go.Figure()
        fig.add_trace(
            go.Surface(x=Xg, y=Yg, z=Zg, showscale=False, opacity=0.8, name="surface")
        )
        # Sample a subset of input points for display
        idx = np.random.default_rng(0).choice(len(z), size=min(len(z), 5000), replace=False)
        fig.add_trace(
            go.Scatter3d(
                x=XY[idx, 0], y=XY[idx, 1], z=z[idx], mode="markers", marker=dict(size=2, color="black"), name="data"
            )
        )
        fig.update_layout(
            scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()