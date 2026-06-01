"""Multi-scale simulation bridge: FDTDX near-field → TorchOptics far-field.

The key idea: simulating an entire metasurface with FDTD is prohibitively
expensive. Instead:
1. FDTDX simulates individual unit cells → complex transmission t(x,y)
2. The assembled metasurface layout provides the full aperture field
3. TorchOptics propagates this field to the far-field (focal plane, etc.)

This module handles step 2→3: converting a MetasurfaceLayout to a
TorchOptics Field and propagating it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class MultiscaleResult:
    """Result of a multi-scale simulation."""
    focal_field: Any             # TorchOptics Field at focal plane (or numpy if torch unavailable)
    focal_intensity: np.ndarray  # 2D intensity at focal plane
    peak_intensity: float        # Peak focal intensity
    strehl_estimate: float       # Estimated Strehl ratio
    efficiency: float            # Focusing efficiency (power in spot / total power)
    spot_fwhm: float             # Spot FWHM in meters
    wavelength: float
    focal_length: float


def layout_to_complex_field(
    layout,
    wavelength: float | None = None,
) -> np.ndarray:
    """Convert a MetasurfaceLayout to a complex aperture field.

    E(x,y) = t(x,y) = A(x,y) · exp(j·Φ(x,y))

    Args:
        layout: MetasurfaceLayout from assembly.
        wavelength: Override wavelength (default: use layout's).

    Returns:
        2D complex numpy array representing the aperture field.
    """
    return layout.complex_transmission()


def propagate_to_focal_plane(
    layout,
    focal_length: float,
    output_points: int = 256,
) -> MultiscaleResult:
    """Propagate the metasurface aperture field to the focal plane.

    Uses angular spectrum propagation (ASM) via numpy FFT.
    If TorchOptics is available, uses it for GPU acceleration.

    Args:
        layout: MetasurfaceLayout with assigned unit cells.
        focal_length: Distance to focal plane in meters.
        output_points: Output grid size.

    Returns:
        MultiscaleResult with focal plane analysis.
    """
    wavelength = layout.wavelength
    k = 2 * math.pi / wavelength

    # Get complex aperture field
    E_aperture = layout.complex_transmission()
    ny, nx = E_aperture.shape

    # Spatial sampling
    dx = layout.period  # Each pixel = one unit cell
    if dx <= 0:
        dx = abs(layout.x_coords[1] - layout.x_coords[0]) if len(layout.x_coords) > 1 else 1e-6

    # Try TorchOptics first for GPU acceleration
    focal_field_torch = None
    try:
        import torch
        import torchoptics

        # Create TorchOptics field from complex data
        field_data = torch.from_numpy(E_aperture).cfloat()
        field = torchoptics.Field(
            data=field_data,
            wavelength=wavelength,
            z=0.0,
            spacing=dx,
        )

        # Propagate to focal plane
        focal_field = field.propagate_to_z(focal_length)
        focal_field_torch = focal_field

        focal_intensity = focal_field.intensity.cpu().numpy()
    except (ImportError, Exception):
        # Fallback: numpy angular spectrum method
        focal_intensity = _asm_propagate_numpy(E_aperture, dx, wavelength, focal_length)

    # Analyze focal spot
    peak_intensity = float(focal_intensity.max())
    total_power = float(np.sum(np.abs(E_aperture)**2))

    # Ideal Airy peak for comparison (Strehl estimation)
    aperture_area = total_power  # Sum of |E|^2 is proportional to area * avg_intensity
    if aperture_area > 0:
        strehl_estimate = peak_intensity / (aperture_area**2 / focal_intensity.size)
        strehl_estimate = min(strehl_estimate, 1.0)
    else:
        strehl_estimate = 0.0

    # FWHM estimation
    spot_fwhm = _estimate_fwhm(focal_intensity, dx)

    # Efficiency: fraction of power in central spot (3x FWHM radius)
    cy, cx = np.unravel_index(np.argmax(focal_intensity), focal_intensity.shape)
    fwhm_pixels = max(1, int(spot_fwhm / dx))
    radius = 3 * fwhm_pixels
    yy, xx = np.ogrid[:ny, :nx]
    mask = (yy - cy)**2 + (xx - cx)**2 <= radius**2
    power_in_spot = float(np.sum(focal_intensity[mask]))
    total_focal_power = float(np.sum(focal_intensity))
    efficiency = power_in_spot / total_focal_power if total_focal_power > 0 else 0.0

    return MultiscaleResult(
        focal_field=focal_field_torch,
        focal_intensity=focal_intensity,
        peak_intensity=peak_intensity,
        strehl_estimate=strehl_estimate,
        efficiency=efficiency,
        spot_fwhm=spot_fwhm,
        wavelength=wavelength,
        focal_length=focal_length,
    )


def _asm_propagate_numpy(
    E: np.ndarray,
    dx: float,
    wavelength: float,
    z: float,
) -> np.ndarray:
    """Angular spectrum method propagation (numpy fallback).

    Args:
        E: 2D complex field.
        dx: Spatial sampling (meters).
        wavelength: Wavelength (meters).
        z: Propagation distance (meters).

    Returns:
        2D intensity at distance z.
    """
    ny, nx = E.shape
    k = 2 * math.pi / wavelength

    # Spatial frequencies
    fx = np.fft.fftfreq(nx, d=dx)
    fy = np.fft.fftfreq(ny, d=dx)
    FX, FY = np.meshgrid(fx, fy)

    # Transfer function
    kz2 = (1 / wavelength)**2 - FX**2 - FY**2
    propagating = kz2 > 0
    kz = np.zeros_like(kz2)
    kz[propagating] = np.sqrt(kz2[propagating])

    H = np.zeros_like(kz2, dtype=complex)
    H[propagating] = np.exp(1j * 2 * math.pi * kz[propagating] * z)

    # Propagate
    E_fft = np.fft.fft2(E)
    E_prop = np.fft.ifft2(E_fft * H)

    return np.abs(E_prop)**2


def _estimate_fwhm(intensity: np.ndarray, dx: float) -> float:
    """Estimate FWHM of the intensity peak.

    Args:
        intensity: 2D intensity array.
        dx: Pixel spacing in meters.

    Returns:
        FWHM in meters.
    """
    peak = intensity.max()
    if peak <= 0:
        return 0.0

    half_max = peak / 2
    above = intensity >= half_max
    num_pixels = np.sum(above)

    # Approximate FWHM as diameter of equivalent circle
    radius_pixels = math.sqrt(num_pixels / math.pi)
    return 2 * radius_pixels * dx
