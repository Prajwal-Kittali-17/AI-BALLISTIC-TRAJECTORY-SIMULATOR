"""Synthetic dataset generation for ML correction.

We generate two trajectories for each scenario:
- nominal physics: what the simulator believes (drag_coeff_nominal)
- "true" physics: hidden systematic effects + noise (drag_coeff_true)

Then we build a supervised learning dataset at the *time-step* level:
features: v0, angle, wind, drag_nominal, t
targets: dx = x_true - x_nominal, dy = y_true - y_nominal

This lets a simple regression model learn residual corrections and produce a
corrected trajectory for visualization.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from physics.environment import Environment, Projectile, SimConfig
from physics.equations import simulate_trajectory


DATA_DIR = PROJECT_ROOT / "data"
RAW_PATH = DATA_DIR / "raw_simulated_data.csv"
PROCESSED_PATH = DATA_DIR / "processed_data.csv"


def _resample_to_time_grid(traj: pd.DataFrame, time_grid: np.ndarray) -> pd.DataFrame:
    """Interpolate x,y onto a shared time grid for consistent ML training."""

    t = traj["t_s"].to_numpy(dtype=float)
    x = traj["x_m"].to_numpy(dtype=float)
    y = traj["y_m"].to_numpy(dtype=float)

    # Only interpolate within the simulated time range.
    t_min, t_max = float(t[0]), float(t[-1])
    tg = time_grid[(time_grid >= t_min) & (time_grid <= t_max)]

    xg = np.interp(tg, t, x)
    yg = np.interp(tg, t, y)

    return pd.DataFrame({"t_s": tg, "x_m": xg, "y_m": yg})


def generate_synthetic_data(
    *,
    n_scenarios: int,
    random_seed: int,
    dt_s: float,
    max_time_s: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate raw (paired trajectories) + processed (residual learning) datasets."""

    rng = np.random.default_rng(random_seed)

    cfg = SimConfig(dt_s=dt_s, max_time_s=max_time_s)

    # Scenario distributions (tuned for reasonable UI ranges)
    v0_range = (10.0, 120.0)
    angle_range = (5.0, 85.0)
    wind_range = (-20.0, 20.0)

    # Nominal drag coefficient distribution
    cd_nominal_range = (0.02, 0.15)

    # Hidden systematic "truth" factor: biases nominal drag
    # (This is our synthetic proxy for unmodeled effects.)
    cd_bias_mu = 1.10
    cd_bias_sigma = 0.10

    time_grid = np.arange(0.0, max_time_s + 1e-12, dt_s, dtype=float)

    raw_rows = []
    processed_rows = []

    for _ in range(n_scenarios):
        v0 = float(rng.uniform(*v0_range))
        angle = float(rng.uniform(*angle_range))
        wind = float(rng.uniform(*wind_range))
        cd_nominal = float(rng.uniform(*cd_nominal_range))

        # Construct a "true" Cd that differs systematically.
        cd_true = float(cd_nominal * rng.normal(cd_bias_mu, cd_bias_sigma))
        cd_true = float(np.clip(cd_true, 0.01, 0.40))

        env = Environment(wind_x_mps=wind)

        proj_nominal = Projectile(cd=cd_nominal)
        proj_true = Projectile(cd=cd_true)

        traj_nom = simulate_trajectory(v0_mps=v0, angle_deg=angle, env=env, proj=proj_nominal, cfg=cfg)
        traj_true = simulate_trajectory(v0_mps=v0, angle_deg=angle, env=env, proj=proj_true, cfg=cfg)

        # Resample to shared time grid (so dx,dy are aligned).
        nom_g = _resample_to_time_grid(traj_nom, time_grid)
        true_g = _resample_to_time_grid(traj_true, time_grid)

        # Align to min length.
        m = min(len(nom_g), len(true_g))
        if m < 2:
            continue

        nom_g = nom_g.iloc[:m].reset_index(drop=True)
        true_g = true_g.iloc[:m].reset_index(drop=True)

        # Add measurement noise to "true" positions to mimic sensors.
        pos_noise_sigma_m = 0.5
        true_g["x_m"] = true_g["x_m"] + rng.normal(0.0, pos_noise_sigma_m, size=m)
        true_g["y_m"] = true_g["y_m"] + rng.normal(0.0, pos_noise_sigma_m, size=m)

        for i in range(m):
            t_s = float(nom_g["t_s"].iloc[i])

            x_nom = float(nom_g["x_m"].iloc[i])
            y_nom = float(nom_g["y_m"].iloc[i])
            x_true = float(true_g["x_m"].iloc[i])
            y_true = float(true_g["y_m"].iloc[i])

            raw_rows.append(
                {
                    "v0_mps": v0,
                    "angle_deg": angle,
                    "wind_mps": wind,
                    "drag_coeff_nominal": cd_nominal,
                    "drag_coeff_true": cd_true,
                    "t_s": t_s,
                    "x_nominal_m": x_nom,
                    "y_nominal_m": y_nom,
                    "x_true_m": x_true,
                    "y_true_m": y_true,
                }
            )

            processed_rows.append(
                {
                    "v0_mps": v0,
                    "angle_deg": angle,
                    "wind_mps": wind,
                    "drag_coeff_nominal": cd_nominal,
                    "t_s": t_s,
                    "x_nominal_m": x_nom,
                    "y_nominal_m": y_nom,
                    "dx_m": x_true - x_nom,
                    "dy_m": y_true - y_nom,
                }
            )

    raw_df = pd.DataFrame(raw_rows)
    processed_df = pd.DataFrame(processed_rows)
    return raw_df, processed_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic ballistic trajectory datasets")
    parser.add_argument("--n", type=int, default=500, help="Number of scenarios")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--dt", type=float, default=0.05, help="Time step (s)")
    parser.add_argument("--tmax", type=float, default=12.0, help="Max simulation time (s)")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    raw_df, processed_df = generate_synthetic_data(
        n_scenarios=args.n,
        random_seed=args.seed,
        dt_s=args.dt,
        max_time_s=args.tmax,
    )

    if raw_df.empty or processed_df.empty:
        raise RuntimeError("Generated empty dataset; try increasing --tmax or --n")

    raw_df.to_csv(RAW_PATH, index=False)
    processed_df.to_csv(PROCESSED_PATH, index=False)

    print(f"Wrote raw dataset: {RAW_PATH} ({len(raw_df):,} rows)")
    print(f"Wrote processed dataset: {PROCESSED_PATH} ({len(processed_df):,} rows)")


if __name__ == "__main__":
    main()
