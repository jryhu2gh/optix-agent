"""Metasurface assembly — maps phase profiles to unit cell geometries.

Takes a target phase map Φ(x,y) and a unit cell library, then assigns
the best-matching unit cell geometry at each grid point to produce a
full metasurface layout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from optix.fdtd_synthesis.phase_profiles import PhaseProfileResult
from optix.fdtd_synthesis.unit_cell import UnitCellLibrary


@dataclass
class MetasurfaceLayout:
    """Complete metasurface layout with unit cell assignments."""
    name: str
    width_map: np.ndarray           # 2D array of pillar widths (meters)
    phase_map: np.ndarray           # 2D target phase (radians)
    achieved_phase: np.ndarray      # 2D achieved phase from library lookup
    transmission_map: np.ndarray    # 2D transmission at each point
    x_coords: np.ndarray            # 1D x positions (meters)
    y_coords: np.ndarray            # 1D y positions (meters)
    period: float                   # Unit cell period (meters)
    library_name: str               # Name of the unit cell library used
    wavelength: float               # Design wavelength (meters)

    @property
    def num_cells_x(self) -> int:
        return self.width_map.shape[1]

    @property
    def num_cells_y(self) -> int:
        return self.width_map.shape[0]

    @property
    def total_cells(self) -> int:
        return self.num_cells_x * self.num_cells_y

    @property
    def phase_error_rms(self) -> float:
        """RMS phase error between target and achieved phase (radians)."""
        diff = self.phase_map - self.achieved_phase
        # Circular phase difference
        diff = (diff + math.pi) % (2 * math.pi) - math.pi
        return float(np.sqrt(np.mean(diff**2)))

    @property
    def avg_transmission(self) -> float:
        """Average transmission across the metasurface."""
        return float(self.transmission_map.mean())

    def complex_transmission(self) -> np.ndarray:
        """Get the complex transmission field t(x,y) = A·exp(jΦ)."""
        return self.transmission_map * np.exp(1j * self.achieved_phase)


def assemble_metasurface(
    name: str,
    phase_profile: PhaseProfileResult,
    library: UnitCellLibrary,
) -> MetasurfaceLayout:
    """Map a target phase profile to unit cell geometries.

    At each grid point, finds the unit cell width that best
    matches the target phase from the library.

    Args:
        name: Name for this metasurface layout.
        phase_profile: Target phase profile from compute_phase_profile.
        library: Unit cell library to select from.

    Returns:
        MetasurfaceLayout with all assignments.
    """
    target_phase = phase_profile.phase
    ny, nx = target_phase.shape

    width_map = np.zeros((ny, nx))
    achieved_phase = np.zeros((ny, nx))
    transmission_map = np.zeros((ny, nx))

    # Vectorized lookup for performance
    lib_phases = np.array([e.phase % (2 * math.pi) for e in library.entries])
    lib_widths = np.array([e.width for e in library.entries])
    lib_trans = np.array([e.transmission for e in library.entries])

    flat_target = (target_phase.ravel() % (2 * math.pi))

    # Compute circular distance for all target phases vs all library phases
    # Shape: (num_target, num_library)
    diff = np.abs(flat_target[:, None] - lib_phases[None, :])
    diff = np.minimum(diff, 2 * math.pi - diff)
    best_idx = np.argmin(diff, axis=1)

    width_map = lib_widths[best_idx].reshape(ny, nx)
    achieved_phase = lib_phases[best_idx].reshape(ny, nx)
    transmission_map = lib_trans[best_idx].reshape(ny, nx)

    return MetasurfaceLayout(
        name=name,
        width_map=width_map,
        phase_map=target_phase,
        achieved_phase=achieved_phase,
        transmission_map=transmission_map,
        x_coords=phase_profile.x_coords,
        y_coords=phase_profile.y_coords,
        period=library.period,
        library_name=library.name,
        wavelength=phase_profile.wavelength,
    )
