"""Thin-to-thick lens conversion.

Converts thin-lens power distribution to real surface prescriptions
using the lensmaker's equation and optimal bending.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class SurfacePrescription:
    """A single optical surface."""
    radius: float       # Radius of curvature (mm)
    thickness: float    # Thickness to next surface (mm)
    material: str | None  # Glass name (None for air)
    is_stop: bool = False
    conic: float = 0.0


@dataclass
class ThickLensResult:
    """Full thick-lens prescription."""
    surfaces: list[SurfacePrescription]
    efl_computed: float   # Computed EFL from the prescription


def optimal_shape_factor(
    power: float,
    n: float,
    conjugate_factor: float = 0.0,
) -> float:
    """Compute the optimal bending (shape factor) for minimum spherical aberration.

    The Coddington shape factor q = (R2 + R1) / (R2 - R1).

    For minimum 3rd-order spherical aberration:
        q_opt = -2(n^2 - 1) * p / (n + 2)

    where p is the conjugate factor (0 for infinite conjugate).

    Args:
        power: Element power (1/mm).
        n: Refractive index.
        conjugate_factor: Object-image conjugate factor (0 for inf conjugate).

    Returns:
        Optimal shape factor q.
    """
    # Coddington formula for minimum spherical
    q_opt = -2.0 * (n * n - 1.0) * conjugate_factor / (n + 2.0)
    return q_opt


def radii_from_power_and_shape(
    power: float,
    n: float,
    q: float,
    thickness: float,
) -> tuple[float, float]:
    """Compute R1 and R2 from power, shape factor, and thickness.

    Uses the thick lensmaker's equation:
        phi = (n-1)[1/R1 - 1/R2 + (n-1)*t/(n*R1*R2)]

    For thin-lens approximation (t small):
        phi ≈ (n-1)[1/R1 - 1/R2]
        c1 - c2 = phi / (n-1)     where c = 1/R
        c1 + c2 = q * (c1 - c2)

    Solving:
        c1 = (1 + q) * phi / (2*(n-1))
        c2 = (q - 1) * phi / (2*(n-1))

    Args:
        power: Element power (1/mm).
        n: Refractive index.
        q: Coddington shape factor.
        thickness: Element center thickness (mm).

    Returns:
        (R1, R2) tuple. Uses 1e18 for flat surfaces.
    """
    nm1 = n - 1.0

    if abs(power) < 1e-10:
        return (1e18, 1e18)

    c_diff = power / nm1  # c1 - c2
    c1 = (1.0 + q) * c_diff / 2.0
    c2 = (q - 1.0) * c_diff / 2.0

    R1 = 1.0 / c1 if abs(c1) > 1e-10 else 1e18
    R2 = 1.0 / c2 if abs(c2) > 1e-10 else 1e18

    return (R1, R2)


def compute_thickness(
    power: float,
    n: float,
    aperture_diameter: float,
) -> float:
    """Compute a reasonable center thickness for an element.

    Rules of thumb:
    - Positive elements: t = max(edge_min, diameter * 0.08-0.12)
    - Negative elements: t = max(center_min, edge at margin)
    - Minimum center thickness: 2.0 mm
    - Minimum edge thickness: 1.0 mm

    Args:
        power: Element power (1/mm).
        n: Refractive index.
        aperture_diameter: Clear aperture diameter (mm).

    Returns:
        Center thickness in mm.
    """
    min_center = 2.0
    t_ratio = 0.10  # thickness/diameter ratio

    t = max(min_center, aperture_diameter * t_ratio)

    # For negative elements, might need thicker center
    if power < 0:
        t = max(t, 3.0)

    return round(t, 2)


def to_thick_lens(
    powers: list[float],
    glasses: list[str],
    indices: list[float],
    spacings: list[float],
    aperture_diameter: float,
    stop_element: int | None = None,
) -> ThickLensResult:
    """Convert thin-lens solution to real surface prescription.

    For each element:
    1. Compute center thickness from aperture and power
    2. Compute optimal shape factor for minimum spherical aberration
    3. Solve for R1, R2 using lensmaker's equation

    Args:
        powers: Element powers (1/mm).
        glasses: Glass names per element.
        indices: Refractive indices per element.
        spacings: Air gaps between elements (mm).
        aperture_diameter: Clear aperture diameter (mm).
        stop_element: Which element has the stop (0-indexed). Default: middle.

    Returns:
        ThickLensResult with complete surface prescription.
    """
    num_elements = len(powers)

    if stop_element is None:
        stop_element = num_elements // 2

    surfaces: list[SurfacePrescription] = []

    for i in range(num_elements):
        n = indices[i]
        phi = powers[i]

        # 1. Compute thickness
        t = compute_thickness(phi, n, aperture_diameter)

        # 2. Optimal bending
        q = optimal_shape_factor(phi, n, conjugate_factor=0.0)

        # 3. Compute radii
        R1, R2 = radii_from_power_and_shape(phi, n, q, t)

        # 4. Create surfaces
        # Front surface of element
        is_stop = (i == stop_element)
        surfaces.append(SurfacePrescription(
            radius=round(R1, 4),
            thickness=round(t, 2),
            material=glasses[i],
            is_stop=is_stop,
        ))

        # Back surface of element → thickness = air gap to next element
        if i < num_elements - 1:
            air_gap = spacings[i]
        else:
            air_gap = 0.0  # Will be solved for image distance

        surfaces.append(SurfacePrescription(
            radius=round(R2, 4),
            thickness=round(air_gap, 2),
            material=None,  # Air
        ))

    # Estimate EFL including second-order spacing corrections
    phi_total = sum(powers)
    for i in range(num_elements - 1):
        phi_total -= spacings[i] * powers[i] * powers[i + 1]
    efl = 1.0 / phi_total if abs(phi_total) > 1e-10 else 1e6

    return ThickLensResult(
        surfaces=surfaces,
        efl_computed=efl,
    )
