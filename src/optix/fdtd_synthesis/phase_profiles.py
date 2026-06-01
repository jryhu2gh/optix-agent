"""Target phase profile computation for metasurfaces and DOEs.

Computes the ideal phase distribution Φ(x,y) for various optical functions:
metalens, beam deflector, vortex beam generator, axicon, and custom holograms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class PhaseProfileResult:
    """Result of phase profile computation."""
    phase: np.ndarray          # 2D phase array in radians [0, 2π)
    x_coords: np.ndarray       # 1D x coordinates (meters)
    y_coords: np.ndarray       # 1D y coordinates (meters)
    profile_type: str          # Type of phase profile
    wavelength: float          # Design wavelength (meters)
    params: dict               # Parameters used


def metalens_phase(
    aperture: float,
    focal_length: float,
    wavelength: float,
    num_points: int = 256,
) -> PhaseProfileResult:
    """Compute hyperbolic phase profile for a focusing metalens.

    Φ(x,y) = -2π/λ · (√(x² + y² + f²) - f)

    Args:
        aperture: Lens diameter in meters.
        focal_length: Focal length in meters.
        wavelength: Design wavelength in meters.
        num_points: Grid points per side.

    Returns:
        PhaseProfileResult with wrapped phase in [0, 2π).
    """
    half = aperture / 2
    x = np.linspace(-half, half, num_points)
    y = np.linspace(-half, half, num_points)
    X, Y = np.meshgrid(x, y)

    r2 = X**2 + Y**2
    phase = -2 * math.pi / wavelength * (np.sqrt(r2 + focal_length**2) - focal_length)

    # Wrap to [0, 2π)
    phase_wrapped = phase % (2 * math.pi)

    # Apply circular aperture mask
    mask = np.sqrt(r2) <= half
    phase_wrapped = phase_wrapped * mask

    return PhaseProfileResult(
        phase=phase_wrapped,
        x_coords=x,
        y_coords=y,
        profile_type="metalens",
        wavelength=wavelength,
        params={
            "aperture": aperture,
            "focal_length": focal_length,
            "num_points": num_points,
            "na": half / math.sqrt(half**2 + focal_length**2),
        },
    )


def beam_deflector_phase(
    aperture: float,
    deflection_angle: float,
    wavelength: float,
    num_points: int = 256,
) -> PhaseProfileResult:
    """Compute linear phase gradient for beam deflection.

    Φ(x) = 2π·sin(θ)·x / λ

    Args:
        aperture: Aperture size in meters.
        deflection_angle: Deflection angle in degrees.
        wavelength: Design wavelength in meters.
        num_points: Grid points per side.

    Returns:
        PhaseProfileResult with wrapped phase in [0, 2π).
    """
    half = aperture / 2
    x = np.linspace(-half, half, num_points)
    y = np.linspace(-half, half, num_points)
    X, Y = np.meshgrid(x, y)

    theta_rad = math.radians(deflection_angle)
    phase = 2 * math.pi * math.sin(theta_rad) * X / wavelength
    phase_wrapped = phase % (2 * math.pi)

    return PhaseProfileResult(
        phase=phase_wrapped,
        x_coords=x,
        y_coords=y,
        profile_type="beam_deflector",
        wavelength=wavelength,
        params={
            "aperture": aperture,
            "deflection_angle": deflection_angle,
        },
    )


def vortex_phase(
    aperture: float,
    topological_charge: int,
    wavelength: float,
    num_points: int = 256,
) -> PhaseProfileResult:
    """Compute azimuthal phase for vortex beam (OAM) generation.

    Φ(r,θ) = l·θ

    Args:
        aperture: Aperture size in meters.
        topological_charge: OAM topological charge l (integer).
        wavelength: Design wavelength in meters.
        num_points: Grid points per side.

    Returns:
        PhaseProfileResult with wrapped phase in [0, 2π).
    """
    half = aperture / 2
    x = np.linspace(-half, half, num_points)
    y = np.linspace(-half, half, num_points)
    X, Y = np.meshgrid(x, y)

    theta = np.arctan2(Y, X)
    phase = topological_charge * theta
    phase_wrapped = phase % (2 * math.pi)

    # Circular mask
    r = np.sqrt(X**2 + Y**2)
    mask = r <= half
    phase_wrapped = phase_wrapped * mask

    return PhaseProfileResult(
        phase=phase_wrapped,
        x_coords=x,
        y_coords=y,
        profile_type="vortex",
        wavelength=wavelength,
        params={
            "aperture": aperture,
            "topological_charge": topological_charge,
        },
    )


def axicon_phase(
    aperture: float,
    cone_angle: float,
    wavelength: float,
    num_points: int = 256,
) -> PhaseProfileResult:
    """Compute conical phase for axicon (Bessel beam generator).

    Φ(r) = -2π·r·sin(β) / λ

    Args:
        aperture: Aperture diameter in meters.
        cone_angle: Half-cone angle in degrees.
        wavelength: Design wavelength in meters.
        num_points: Grid points per side.

    Returns:
        PhaseProfileResult with wrapped phase in [0, 2π).
    """
    half = aperture / 2
    x = np.linspace(-half, half, num_points)
    y = np.linspace(-half, half, num_points)
    X, Y = np.meshgrid(x, y)

    r = np.sqrt(X**2 + Y**2)
    beta_rad = math.radians(cone_angle)
    phase = -2 * math.pi * r * math.sin(beta_rad) / wavelength
    phase_wrapped = phase % (2 * math.pi)

    mask = r <= half
    phase_wrapped = phase_wrapped * mask

    return PhaseProfileResult(
        phase=phase_wrapped,
        x_coords=x,
        y_coords=y,
        profile_type="axicon",
        wavelength=wavelength,
        params={
            "aperture": aperture,
            "cone_angle": cone_angle,
        },
    )


def compute_phase_profile(
    profile_type: str,
    **kwargs,
) -> PhaseProfileResult:
    """Dispatch to the appropriate phase profile computation.

    Args:
        profile_type: One of 'metalens', 'beam_deflector', 'vortex', 'axicon'.
        **kwargs: Parameters for the chosen profile type.

    Returns:
        PhaseProfileResult.
    """
    dispatch = {
        "metalens": metalens_phase,
        "beam_deflector": beam_deflector_phase,
        "vortex": vortex_phase,
        "axicon": axicon_phase,
    }

    if profile_type not in dispatch:
        raise ValueError(
            f"Unknown profile type '{profile_type}'. "
            f"Available: {list(dispatch.keys())}"
        )

    return dispatch[profile_type](**kwargs)
