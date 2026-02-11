"""Streamlit dashboard for interactive ballistic trajectory simulation.

UI features (per requirements):
- sliders for angle, velocity, wind, air resistance
- live trajectory plot
- predicted landing point
- comparison of physics vs ML-corrected output

The ML model is optional: if missing, the dashboard still works in physics-only mode.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from physics.environment import Environment, Projectile, SimConfig
from physics.equations import landing_point, simulate_trajectory
from physics.analysis import trajectory_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "model" / "trajectory_model.pkl"


@st.cache_resource
def _load_model(path: Path) -> Optional[Dict[str, object]]:
    if not path.exists():
        return None
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _predict_residuals(
    *,
    model_payload: Dict[str, object],
    v0_mps: float,
    angle_deg: float,
    wind_mps: float,
    drag_coeff_nominal: float,
    t_s: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    pipe = model_payload.get("pipeline")
    if pipe is None:
        raise ValueError("Model payload missing pipeline")

    X = pd.DataFrame(
        {
            "v0_mps": np.full_like(t_s, v0_mps, dtype=float),
            "angle_deg": np.full_like(t_s, angle_deg, dtype=float),
            "wind_mps": np.full_like(t_s, wind_mps, dtype=float),
            "drag_coeff_nominal": np.full_like(t_s, drag_coeff_nominal, dtype=float),
            "t_s": t_s.astype(float),
        }
    )

    y = pipe.predict(X)
    dx = y[:, 0].astype(float)
    dy = y[:, 1].astype(float)
    return dx, dy


def _make_plot(
    traj_phys: pd.DataFrame,
    traj_ml: Optional[pd.DataFrame],
    *,
    theme: str,
    line_width: int,
    show_markers: bool,
) -> go.Figure:
    fig = go.Figure()

    physics_color = "#E53935"  # red
    ml_color = "#1E88E5"  # blue

    mode = "lines+markers" if show_markers else "lines"
    marker_size = 5 if show_markers else 1

    fig.add_trace(
        go.Scatter(
            x=traj_phys["x_m"],
            y=traj_phys["y_m"],
            mode=mode,
            name="Physics (nominal)",
            line=dict(color=physics_color, width=line_width),
            marker=dict(color=physics_color, size=marker_size),
        )
    )

    if traj_ml is not None:
        fig.add_trace(
            go.Scatter(
                x=traj_ml["x_m"],
                y=traj_ml["y_m"],
                mode=mode,
                name="ML-corrected",
                line=dict(color=ml_color, width=line_width),
                marker=dict(color=ml_color, size=marker_size),
            )
        )

    # Landing markers
    fig.add_trace(
        go.Scatter(
            x=[float(traj_phys["x_m"].iloc[-1])],
            y=[float(traj_phys["y_m"].iloc[-1])],
            mode="markers",
            name="Physics landing",
            marker=dict(color=physics_color, size=10, symbol="x"),
            showlegend=False,
        )
    )
    if traj_ml is not None:
        fig.add_trace(
            go.Scatter(
                x=[float(traj_ml["x_m"].iloc[-1])],
                y=[float(traj_ml["y_m"].iloc[-1])],
                mode="markers",
                name="ML landing",
                marker=dict(color=ml_color, size=10, symbol="circle"),
                showlegend=False,
            )
        )

    fig.update_layout(
        template="plotly_dark" if theme == "Dark" else "plotly_white",
        xaxis_title="Range x (m)",
        yaxis_title="Height y (m)",
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h"),
        hovermode="x",
        font=dict(size=14),
    )

    # Make axes + grid more readable.
    fig.update_xaxes(showgrid=True, zeroline=True, ticks="outside")
    fig.update_yaxes(showgrid=True, zeroline=True, ticks="outside", rangemode="tozero")

    # Ground line (y=0) helps visibility.
    fig.add_hline(y=0.0, line_width=1, line_dash="dot", line_color="#888888")

    return fig


def _style_xy_figure(fig: go.Figure, *, theme: str, x_title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        template="plotly_dark" if theme == "Dark" else "plotly_white",
        xaxis_title=x_title,
        yaxis_title=y_title,
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h"),
        hovermode="x",
        font=dict(size=14),
    )
    fig.update_xaxes(showgrid=True, zeroline=True, ticks="outside")
    fig.update_yaxes(showgrid=True, zeroline=True, ticks="outside")
    return fig


def _speed_from_positions(traj: pd.DataFrame) -> np.ndarray:
    """Estimate speed from x(t), y(t) using numerical differentiation.

    This is used for the ML-corrected trajectory, where vx/vy are not updated by ML.
    """

    t = traj["t_s"].to_numpy(dtype=float)
    x = traj["x_m"].to_numpy(dtype=float)
    y = traj["y_m"].to_numpy(dtype=float)

    # Robust dt for gradient; avoid divide-by-zero.
    dt = np.gradient(t)
    dt = np.where(np.abs(dt) < 1e-9, 1e-9, dt)
    vx = np.gradient(x) / dt
    vy = np.gradient(y) / dt
    return np.hypot(vx, vy)


def run_dashboard() -> None:
    st.set_page_config(page_title="AI Ballistic Trajectory Simulator", layout="wide")

    st.title("AI Ballistic Trajectory Simulator")
    st.caption("Physics-based trajectory + ML residual correction (red vs blue)")

    with st.expander("How to use (quick)", expanded=False):
        st.write(
            """
1) Pick **velocity** and **angle** (that’s your throw).
2) Add **wind** and **air resistance** to see how it changes.
3) Look at **red vs blue**:
   - **Red** = Physics rules
   - **Blue** = Physics + ML learned correction
            """.strip()
        )

    with st.expander("Simple explanation (for everyone)", expanded=False):
        st.write(
            """
**Think of throwing a ball.**

- **Red (Physics)**: the simulator uses basic rules (gravity, wind, air resistance).
- **Blue (ML-corrected)**: a machine-learning model learned a *small correction* from examples,
  so it adjusts the red path to better match “real-life” behavior.

Use the sliders to change the throw and see how the landing point changes.
            """.strip()
        )

    # Light styling to make the app feel more polished.
    st.markdown(
        """
        <style>
                    .block-container { padding-top: 2.75rem; padding-bottom: 1.5rem; }
          [data-testid="stMetricValue"] { font-size: 1.4rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Inputs")

        v0_mps = st.slider("Launch velocity (m/s)", min_value=5.0, max_value=150.0, value=50.0, step=1.0)
        angle_deg = st.slider("Launch angle (deg)", min_value=1.0, max_value=89.0, value=45.0, step=1.0)
        wind_mps = st.slider("Wind (m/s)", min_value=-30.0, max_value=30.0, value=0.0, step=1.0)
        drag_coeff = st.slider("Air resistance (Cd)", min_value=0.01, max_value=0.30, value=0.06, step=0.01)

        st.header("Simulation")
        dt_s = st.selectbox("Time step (s)", options=[0.01, 0.02, 0.05, 0.1], index=2)
        tmax_s = st.selectbox("Max time (s)", options=[6.0, 10.0, 12.0, 20.0], index=2)

        with st.expander("Advanced physics", expanded=False):
            st.caption("Optional: override physical parameters used by the simulator")
            g_mps2 = st.number_input("Gravity g (m/s²)", min_value=0.1, max_value=30.0, value=9.81, step=0.01)
            rho = st.number_input("Air density ρ (kg/m³)", min_value=0.1, max_value=2.0, value=1.225, step=0.001)
            mass_kg = st.number_input("Projectile mass (kg)", min_value=0.01, max_value=100.0, value=0.145, step=0.001)
            area_m2 = st.number_input("Cross-section area (m²)", min_value=1e-5, max_value=1.0, value=0.0042, step=0.0001, format="%.4f")

        st.header("Display")
        theme = st.selectbox("Theme", options=["Light", "Dark"], index=1)

        with st.expander("Plot settings", expanded=False):
            line_width = st.slider("Line thickness", min_value=2, max_value=6, value=3, step=1)
            show_markers = st.checkbox("Show markers", value=False)

        show_table = st.checkbox("Show trajectory table", value=False)
        enable_download = st.checkbox("Enable CSV download", value=True)

        with st.expander("Analysis tools", expanded=False):
            show_speed_plot = st.checkbox("Show speed vs time", value=True)
            show_sweep = st.checkbox("Show angle sweep (range vs angle)", value=False)
            sweep_span_deg = st.slider("Sweep span (±deg)", min_value=5, max_value=30, value=15, step=5)
            sweep_points = st.slider("Sweep points", min_value=7, max_value=31, value=17, step=2)

    env = Environment(g_mps2=float(g_mps2), rho_kg_m3=float(rho), wind_x_mps=float(wind_mps))
    proj = Projectile(mass_kg=float(mass_kg), area_m2=float(area_m2), cd=float(drag_coeff))
    cfg = SimConfig(dt_s=float(dt_s), max_time_s=float(tmax_s))

    traj_phys = simulate_trajectory(v0_mps=float(v0_mps), angle_deg=float(angle_deg), env=env, proj=proj, cfg=cfg)

    model_payload = _load_model(MODEL_PATH)
    traj_ml: Optional[pd.DataFrame] = None

    if model_payload is None:
        st.warning("ML model not found (model/trajectory_model.pkl). Showing physics-only results.")
    else:
        try:
            t = traj_phys["t_s"].to_numpy(dtype=float)
            dx, dy = _predict_residuals(
                model_payload=model_payload,
                v0_mps=float(v0_mps),
                angle_deg=float(angle_deg),
                wind_mps=float(wind_mps),
                drag_coeff_nominal=float(drag_coeff),
                t_s=t,
            )

            traj_ml = traj_phys.copy()
            traj_ml["x_m"] = traj_ml["x_m"] + dx
            traj_ml["y_m"] = np.maximum(traj_ml["y_m"] + dy, 0.0)
        except Exception as e:
            st.warning(f"Failed to run ML correction: {e}. Showing physics-only results.")
            traj_ml = None

    col1, col2 = st.columns([2, 1])

    def _simulate_and_maybe_correct(v0: float, ang: float) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        tr_phys = simulate_trajectory(v0_mps=v0, angle_deg=ang, env=env, proj=proj, cfg=cfg)
        if model_payload is None:
            return tr_phys, None
        try:
            t_local = tr_phys["t_s"].to_numpy(dtype=float)
            dx_local, dy_local = _predict_residuals(
                model_payload=model_payload,
                v0_mps=float(v0),
                angle_deg=float(ang),
                wind_mps=float(wind_mps),
                drag_coeff_nominal=float(drag_coeff),
                t_s=t_local,
            )
            tr_ml = tr_phys.copy()
            tr_ml["x_m"] = tr_ml["x_m"] + dx_local
            tr_ml["y_m"] = np.maximum(tr_ml["y_m"] + dy_local, 0.0)
            return tr_phys, tr_ml
        except Exception:
            return tr_phys, None

    with col1:
        st.header("Plots")
        st.subheader("1) Trajectory (where it goes)")
        st.plotly_chart(
            _make_plot(
                traj_phys,
                traj_ml,
                theme=theme,
                line_width=int(line_width),
                show_markers=bool(show_markers),
            ),
            width="stretch",
        )
        st.caption("Red = Physics (math rules). Blue = ML-corrected (physics + learned fix).")

        if show_speed_plot:
            v_phys = np.hypot(
                traj_phys["vx_mps"].to_numpy(dtype=float),
                traj_phys["vy_mps"].to_numpy(dtype=float),
            )
            fig_v = go.Figure()
            fig_v.add_trace(
                go.Scatter(
                    x=traj_phys["t_s"],
                    y=v_phys,
                    mode="lines",
                    name="Physics speed (red)",
                    line=dict(color="#E53935", width=int(max(2, line_width - 1))),
                )
            )
            if traj_ml is not None:
                v_ml = _speed_from_positions(traj_ml)
                fig_v.add_trace(
                    go.Scatter(
                        x=traj_ml["t_s"],
                        y=v_ml,
                        mode="lines",
                        name="ML speed (blue)",
                        line=dict(color="#1E88E5", width=int(max(2, line_width - 1))),
                    )
                )

            fig_v = _style_xy_figure(fig_v, theme=theme, x_title="Time (s)", y_title="Speed (m/s)")
            st.plotly_chart(fig_v, width="stretch")
            st.caption("Speed graph: how fast the projectile is moving over time.")

        if show_sweep:
            angles = np.linspace(
                max(1.0, float(angle_deg) - float(sweep_span_deg)),
                min(89.0, float(angle_deg) + float(sweep_span_deg)),
                int(sweep_points),
            )

            ranges_phys = []
            ranges_ml = []
            for a in angles:
                trp, trm = _simulate_and_maybe_correct(float(v0_mps), float(a))
                ranges_phys.append(landing_point(trp)["x_land_m"])
                ranges_ml.append(landing_point(trm)["x_land_m"] if trm is not None else np.nan)

            fig_s = go.Figure()
            fig_s.add_trace(
                go.Scatter(
                    x=angles,
                    y=ranges_phys,
                    mode="lines+markers",
                    name="Physics range",
                    line=dict(color="#E53935", width=int(max(2, line_width - 1))),
                    marker=dict(color="#E53935", size=7),
                )
            )
            if not np.all(np.isnan(ranges_ml)):
                fig_s.add_trace(
                    go.Scatter(
                        x=angles,
                        y=ranges_ml,
                        mode="lines+markers",
                        name="ML range",
                        line=dict(color="#1E88E5", width=int(max(2, line_width - 1))),
                        marker=dict(color="#1E88E5", size=7),
                    )
                )

            fig_s = _style_xy_figure(fig_s, theme=theme, x_title="Angle (deg)", y_title="Landing range (m)")
            st.subheader("3) Sensitivity (what angle goes farthest)")
            st.plotly_chart(fig_s, width="stretch")
            st.caption("Angle sweep: which launch angle gives the farthest landing distance.")

        if enable_download:
            out = traj_phys[["t_s", "x_m", "y_m"]].copy()
            out = out.rename(columns={"x_m": "x_phys_m", "y_m": "y_phys_m"})
            if traj_ml is not None:
                out["x_ml_m"] = traj_ml["x_m"].to_numpy(dtype=float)
                out["y_ml_m"] = traj_ml["y_m"].to_numpy(dtype=float)

            st.download_button(
                label="Download trajectory CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="trajectory.csv",
                mime="text/csv",
            )

        if show_table:
            st.dataframe(traj_ml if traj_ml is not None else traj_phys, width="stretch")

    with col2:
        st.subheader("Landing point")
        phys_land = landing_point(traj_phys)
        st.metric("Physics range (m)", value=f"{phys_land['x_land_m']:.2f}")
        st.metric("Physics flight time (s)", value=f"{phys_land['t_land_s']:.2f}")

        st.subheader("Flight metrics")
        m_phys = trajectory_metrics(traj_phys, env=env, proj=proj)
        st.write(
            {
                "Max height (m)": round(m_phys["max_height_m"], 2),
                "Time to apex (s)": round(m_phys["time_to_apex_s"], 2),
                "Impact speed (m/s)": round(m_phys["impact_speed_mps"], 2),
                "Energy lost (J)": round(m_phys.get("energy_lost_j", 0.0), 2),
            }
        )

        if traj_ml is not None:
            ml_land = landing_point(traj_ml)
            st.divider()
            st.metric("ML range (m)", value=f"{ml_land['x_land_m']:.2f}")
            st.metric("ML flight time (s)", value=f"{ml_land['t_land_s']:.2f}")

            m_ml = trajectory_metrics(traj_ml, env=env, proj=proj)
            st.write(
                {
                    "ML max height (m)": round(m_ml["max_height_m"], 2),
                    "ML time to apex (s)": round(m_ml["time_to_apex_s"], 2),
                }
            )

            st.subheader("Difference")
            st.metric("Δ range (m)", value=f"{(ml_land['x_land_m'] - phys_land['x_land_m']):.2f}")
            st.metric("Δ flight time (s)", value=f"{(ml_land['t_land_s'] - phys_land['t_land_s']):.2f}")

        st.subheader("Model diagnostics")
        if model_payload is None:
            st.write({"Model": "Not loaded"})
        else:
            meta = model_payload.get("metadata", {}) if isinstance(model_payload, dict) else {}
            metrics = meta.get("metrics", {}) if isinstance(meta, dict) else {}
            if isinstance(metrics, dict) and metrics:
                st.write(
                    {
                        "MAE dx (m)": round(float(metrics.get("mae_dx_m", float("nan"))), 3),
                        "MAE dy (m)": round(float(metrics.get("mae_dy_m", float("nan"))), 3),
                        "Train rows": int(metrics.get("n_train", 0)),
                        "Test rows": int(metrics.get("n_test", 0)),
                    }
                )
            else:
                st.write({"Model": "Loaded", "Metrics": "Unavailable"})


if __name__ == "__main__":
    run_dashboard()
