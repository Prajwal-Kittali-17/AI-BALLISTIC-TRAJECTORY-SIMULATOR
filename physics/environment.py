"""Environment and configuration objects for ballistic simulation.

This module centralizes configuration so physics + ML + UI share consistent defaults.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Environment:
    """Physical/environmental parameters.

    Attributes:
        g_mps2: Gravitational acceleration (m/s^2).
        rho_kg_m3: Air density (kg/m^3).
        wind_x_mps: Horizontal wind velocity (m/s). Positive helps projectile.
    """

    g_mps2: float = 9.81
    rho_kg_m3: float = 1.225
    wind_x_mps: float = 0.0


@dataclass(frozen=True)
class Projectile:
    """Projectile parameters used for drag modeling.

    Attributes:
        mass_kg: Mass (kg).
        area_m2: Cross-sectional reference area (m^2).
        cd: Drag coefficient (dimensionless).

    Notes:
        We use a quadratic drag model:
            F_d = 0.5 * rho * Cd * A * |v_rel| * v_rel
        where v_rel is velocity relative to air (subtract wind).
    """

    mass_kg: float = 0.145  # baseball-ish
    area_m2: float = 0.0042
    cd: float = 0.05


@dataclass(frozen=True)
class SimConfig:
    """Numerical integration configuration."""

    dt_s: float = 0.02
    max_time_s: float = 20.0
    min_y_m: float = 0.0


def default_environment(*, wind_x_mps: float = 0.0) -> Environment:
    """Convenience factory for common environment defaults."""

    return Environment(wind_x_mps=wind_x_mps)
