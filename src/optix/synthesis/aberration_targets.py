"""Aberration-aware bending and coma balancing.

Provides formulas for computing optimal shape factors
considering various aberration contributions.
"""

from __future__ import annotations

import math


def coddington_spherical_minimum(n: float, p: float = 0.0) -> float:
    """Shape factor for minimum third-order spherical aberration.

    Args:
        n: Refractive index.
        p: Conjugate factor (0 = infinite conjugate).

    Returns:
        Optimal shape factor q.
    """
    return -2.0 * (n * n - 1.0) * p / (n + 2.0)


def coma_free_shape(n: float, p: float = 0.0) -> float:
    """Shape factor for zero coma (at expense of spherical).

    For an infinitely thin lens at the aperture stop:
        q_coma = (2*n^2 + n - 1) * p / (n + 1)

    Args:
        n: Refractive index.
        p: Conjugate factor.

    Returns:
        Shape factor for zero coma.
    """
    return (2.0 * n * n + n - 1.0) * p / (n + 1.0)


def compromise_shape(n: float, p: float = 0.0, alpha: float = 0.5) -> float:
    """Compromise shape between minimum spherical and zero coma.

    Args:
        n: Refractive index.
        p: Conjugate factor.
        alpha: Weight (0 = pure spherical min, 1 = pure coma-free).

    Returns:
        Compromise shape factor.
    """
    q_sph = coddington_spherical_minimum(n, p)
    q_coma = coma_free_shape(n, p)
    return (1.0 - alpha) * q_sph + alpha * q_coma


def seidel_spherical_coefficient(
    power: float,
    n: float,
    q: float,
    y: float,
) -> float:
    """Estimate Seidel spherical aberration coefficient S_I.

    Third-order spherical for a thin lens:
        S_I = -y^4 * phi^3 * A(n, q)

    where A(n, q) depends on index and shape.

    Args:
        power: Element power.
        n: Refractive index.
        q: Shape factor.
        y: Marginal ray height at the element.

    Returns:
        Seidel S_I coefficient (approximate).
    """
    nm1 = n - 1.0
    if abs(power) < 1e-10:
        return 0.0

    # Simplified third-order spherical coefficient
    A = (n / (4.0 * nm1 * nm1)) * (
        ((n + 2.0) / (n * nm1)) * q * q
        + (3.0 * n + 2.0) / n
    )

    return -y**4 * power**3 * A
