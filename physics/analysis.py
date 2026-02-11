"""Trajectory analysis utilities.

These helpers are intentionally separate from the numerical integrator so the
same trajectory output can be summarized consistently in the UI and in scripts.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from physics.environment import Environment, Projectile


def _speed_mps(traj: pd.DataFrame) -> np.ndarray:
    if "vx_mps" in traj.columns and "vy_mps" in traj.columns:
        vx = traj["vx_mps"].to_numpy(dtype=float)
        vy = traj["vy_mps"].to_numpy(dtype=float)
        return np.hypot(vx, vy)

    # Fallback: finite difference
    t = traj["t_s"].to_numpy(dtype=float)
    x = traj["x_m"].to_numpy(dtype=float)
    y = traj["y_m"].to_numpy(dtype=float)
    dt = np.maximum(np.diff(t), 1e-9)
    vx = np.diff(x) / dt
    vy = np.diff(y) / dt
    v = np.hypot(vx, vy)
    return np.concatenate([[v[0]], v])


def trajectory_metrics(
    traj: pd.DataFrame,
    *,
    env: Optional[Environment] = None,
    proj: Optional[Projectile] = None,
) -> Dict[str, float]:
    """Compute common flight metrics.

    Args:
        traj: Output from physics.equations.simulate_trajectory (or corrected copy).
        env: Optional environment to compute potential energy.
        proj: Optional projectile to compute kinetic energy.

    Returns:
        Dict of scalar metrics.
    """

    if traj.empty:
        raise ValueError("trajectory is empty")

    t = traj["t_s"].to_numpy(dtype=float)
    x = traj["x_m"].to_numpy(dtype=float)
    y = traj["y_m"].to_numpy(dtype=float)

    v = _speed_mps(traj)

    i_max_y = int(np.argmax(y))

    out: Dict[str, float] = {
        "flight_time_s": float(t[-1]),
        "range_m": float(x[-1]),
        "max_height_m": float(y[i_max_y]),
        "time_to_apex_s": float(t[i_max_y]),
        "impact_speed_mps": float(v[-1]),
        "max_speed_mps": float(np.max(v)),
        "mean_speed_mps": float(np.mean(v)),
    }

    # Energetics (optional)
    if env is not None and proj is not None:
        g = float(env.g_mps2)
        m = float(proj.mass_kg)

        ke0 = 0.5 * m * float(v[0] ** 2)
        ke_end = 0.5 * m * float(v[-1] ** 2)
        pe0 = m * g * float(y[0])
        pe_end = m * g * float(y[-1])

        e0 = ke0 + pe0
        e_end = ke_end + pe_end

        out.update(
            {
                "energy_initial_j": float(e0),
                "energy_final_j": float(e_end),
                "energy_lost_j": float(max(0.0, e0 - e_end)),
            }
        )

    return out
