"""Physics equations + numerical simulation for ballistic trajectories.

Implements 2D point-mass projectile motion with:
- gravity
- wind (horizontal only)
- quadratic aerodynamic drag

We keep this module deterministic and side-effect free so it can be used for
synthetic data generation and for interactive UI.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from physics.environment import Environment, Projectile, SimConfig


def initial_velocity_components(v0_mps: float, angle_deg: float) -> Tuple[float, float]:
    """Convert speed + launch angle to vx, vy components."""

    theta = np.deg2rad(angle_deg)
    return float(v0_mps * np.cos(theta)), float(v0_mps * np.sin(theta))


def drag_acceleration(
    vx_mps: float,
    vy_mps: float,
    *,
    env: Environment,
    proj: Projectile,
) -> Tuple[float, float]:
    """Compute drag acceleration (ax, ay) in m/s^2.

    Uses quadratic drag proportional to relative airspeed.

    Args:
        vx_mps, vy_mps: Current inertial velocity components.
        env: Environment parameters (air density, wind).
        proj: Projectile parameters (Cd, area, mass).

    Returns:
        (ax_drag, ay_drag)
    """

    # Relative velocity w.r.t. air (wind reduces relative speed).
    vrel_x = vx_mps - env.wind_x_mps
    vrel_y = vy_mps
    vrel = float(np.hypot(vrel_x, vrel_y))

    if vrel <= 1e-12:
        return 0.0, 0.0

    # Drag force magnitude: 0.5 * rho * Cd * A * v^2
    # Direction opposes relative velocity.
    k = 0.5 * env.rho_kg_m3 * proj.cd * proj.area_m2 / proj.mass_kg

    ax = -k * vrel * vrel_x
    ay = -k * vrel * vrel_y
    return float(ax), float(ay)


def simulate_trajectory(
    *,
    v0_mps: float,
    angle_deg: float,
    env: Environment,
    proj: Projectile,
    cfg: SimConfig,
) -> pd.DataFrame:
    """Simulate a full trajectory until ground impact.

    Integration method: semi-implicit (symplectic-ish) Euler:
        v_{t+dt} = v_t + a(x_t, v_t) * dt
        x_{t+dt} = x_t + v_{t+dt} * dt

    This is stable enough for interactive visualization and dataset generation.

    Returns:
        DataFrame with columns: t_s, x_m, y_m, vx_mps, vy_mps
    """

    if v0_mps <= 0:
        raise ValueError("v0_mps must be > 0")
    if not (0.0 < angle_deg < 90.0):
        raise ValueError("angle_deg must be between 0 and 90")
    if cfg.dt_s <= 0:
        raise ValueError("dt_s must be > 0")

    vx, vy = initial_velocity_components(v0_mps, angle_deg)
    x, y = 0.0, 0.0

    t_values = [0.0]
    x_values = [x]
    y_values = [y]
    vx_values = [vx]
    vy_values = [vy]

    t = 0.0
    steps = int(np.ceil(cfg.max_time_s / cfg.dt_s))

    for _ in range(steps):
        ax_drag, ay_drag = drag_acceleration(vx, vy, env=env, proj=proj)
        ax = ax_drag
        ay = ay_drag - env.g_mps2

        # Update velocities
        vx = vx + ax * cfg.dt_s
        vy = vy + ay * cfg.dt_s

        # Update positions
        x = x + vx * cfg.dt_s
        y = y + vy * cfg.dt_s

        t = t + cfg.dt_s

        t_values.append(t)
        x_values.append(x)
        y_values.append(y)
        vx_values.append(vx)
        vy_values.append(vy)

        # Stop when crossing ground after leaving it
        if y < cfg.min_y_m and t > 0.0:
            break

    df = pd.DataFrame(
        {
            "t_s": np.array(t_values, dtype=float),
            "x_m": np.array(x_values, dtype=float),
            "y_m": np.array(y_values, dtype=float),
            "vx_mps": np.array(vx_values, dtype=float),
            "vy_mps": np.array(vy_values, dtype=float),
        }
    )

    # Clamp last y to ground for nicer plotting + landing interpolation.
    if (df["y_m"].iloc[-1] < cfg.min_y_m) and (len(df) >= 2):
        y1 = float(df["y_m"].iloc[-2])
        y2 = float(df["y_m"].iloc[-1])
        x1 = float(df["x_m"].iloc[-2])
        x2 = float(df["x_m"].iloc[-1])
        t1 = float(df["t_s"].iloc[-2])
        t2 = float(df["t_s"].iloc[-1])
        if abs(y2 - y1) > 1e-12:
            alpha = (cfg.min_y_m - y1) / (y2 - y1)
            df.loc[df.index[-1], "y_m"] = cfg.min_y_m
            df.loc[df.index[-1], "x_m"] = x1 + alpha * (x2 - x1)
            df.loc[df.index[-1], "t_s"] = t1 + alpha * (t2 - t1)

    return df


def landing_point(traj: pd.DataFrame) -> Dict[str, float]:
    """Return landing time and range from a trajectory DataFrame."""

    if traj.empty:
        raise ValueError("trajectory is empty")

    return {
        "t_land_s": float(traj["t_s"].iloc[-1]),
        "x_land_m": float(traj["x_m"].iloc[-1]),
        "y_land_m": float(traj["y_m"].iloc[-1]),
    }


def trajectory_metadata(*, env: Environment, proj: Projectile, cfg: SimConfig) -> Dict[str, float]:
    """Flatten simulation config objects for logging / dataset headers."""

    meta: Dict[str, float] = {}
    for prefix, obj in [("env", env), ("proj", proj), ("cfg", cfg)]:
        for k, v in asdict(obj).items():
            meta[f"{prefix}_{k}"] = float(v)
    return meta
