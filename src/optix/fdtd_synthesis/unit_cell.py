"""Unit cell library management for metasurface design.

Manages pre-computed and on-demand unit cell phase-transmission data.
A unit cell library maps geometric parameters (e.g., pillar width)
to the complex transmission coefficient A·exp(jΦ).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class UnitCellEntry:
    """A single unit cell data point."""
    width: float               # Pillar width (meters)
    phase: float               # Transmitted phase (radians)
    transmission: float        # Transmission amplitude (0-1)
    height: float = 0.0        # Pillar height (meters)
    period: float = 0.0        # Unit cell period (meters)


@dataclass
class UnitCellLibrary:
    """A library of unit cell phase-transmission data."""
    name: str
    material: str              # Pillar material (e.g., 'Si', 'TiO2')
    substrate: str             # Substrate material (e.g., 'SiO2')
    wavelength: float          # Design wavelength (meters)
    height: float              # Pillar height (meters)
    period: float              # Unit cell period (meters)
    entries: list[UnitCellEntry] = field(default_factory=list)

    @property
    def widths(self) -> np.ndarray:
        return np.array([e.width for e in self.entries])

    @property
    def phases(self) -> np.ndarray:
        return np.array([e.phase for e in self.entries])

    @property
    def transmissions(self) -> np.ndarray:
        return np.array([e.transmission for e in self.entries])

    @property
    def phase_coverage(self) -> float:
        """Phase coverage in radians (ideally 2π)."""
        if len(self.entries) < 2:
            return 0.0
        phases = self.phases
        return float(phases.max() - phases.min())

    @property
    def avg_transmission(self) -> float:
        """Average transmission across the library."""
        if not self.entries:
            return 0.0
        return float(self.transmissions.mean())

    def lookup_width(self, target_phase: float) -> UnitCellEntry:
        """Find the unit cell width that best matches a target phase.

        Args:
            target_phase: Target phase in radians [0, 2π).

        Returns:
            Best matching UnitCellEntry.
        """
        target = target_phase % (2 * math.pi)
        phases = self.phases % (2 * math.pi)

        # Circular distance
        diff = np.abs(phases - target)
        diff = np.minimum(diff, 2 * math.pi - diff)

        best_idx = int(np.argmin(diff))
        return self.entries[best_idx]

    def to_dict(self) -> dict:
        """Serialize to dict for JSON storage."""
        return {
            "name": self.name,
            "material": self.material,
            "substrate": self.substrate,
            "wavelength": self.wavelength,
            "height": self.height,
            "period": self.period,
            "entries": [
                {
                    "width": e.width,
                    "phase": e.phase,
                    "transmission": e.transmission,
                }
                for e in self.entries
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> UnitCellLibrary:
        """Deserialize from dict."""
        entries = [
            UnitCellEntry(
                width=e["width"],
                phase=e["phase"],
                transmission=e["transmission"],
                height=data.get("height", 0),
                period=data.get("period", 0),
            )
            for e in data["entries"]
        ]
        return cls(
            name=data["name"],
            material=data["material"],
            substrate=data["substrate"],
            wavelength=data["wavelength"],
            height=data.get("height", 0),
            period=data.get("period", 0),
            entries=entries,
        )


def generate_synthetic_library(
    material: str = "Si",
    substrate: str = "SiO2",
    wavelength: float = 1550e-9,
    height: float = 600e-9,
    period: float = 600e-9,
    num_points: int = 50,
    n_eff: float = 2.5,
) -> UnitCellLibrary:
    """Generate a synthetic unit cell library using an analytical model.

    Uses a simplified waveguide model where phase accumulation
    depends on the effective index, which varies with fill factor.

    This is an approximation — real libraries should be generated
    via FDTD simulation of each unit cell.

    Args:
        material: Pillar material name.
        substrate: Substrate material name.
        wavelength: Design wavelength in meters.
        height: Pillar height in meters.
        period: Unit cell period in meters.
        num_points: Number of width samples.
        n_eff: Maximum effective refractive index.

    Returns:
        UnitCellLibrary with synthetic entries.
    """
    min_width = period * 0.1
    max_width = period * 0.9
    widths = np.linspace(min_width, max_width, num_points)

    entries = []
    for w in widths:
        fill_factor = w / period
        # Simplified effective index model
        n_local = 1.0 + (n_eff - 1.0) * fill_factor
        phase = 2 * math.pi * n_local * height / wavelength
        phase_wrapped = phase % (2 * math.pi)

        # Transmission decreases slightly at extremes
        transmission = 0.95 - 0.1 * abs(fill_factor - 0.5)

        entries.append(UnitCellEntry(
            width=float(w),
            phase=float(phase_wrapped),
            transmission=float(transmission),
            height=height,
            period=period,
        ))

    return UnitCellLibrary(
        name=f"{material}_pillar_{wavelength*1e9:.0f}nm",
        material=material,
        substrate=substrate,
        wavelength=wavelength,
        height=height,
        period=period,
        entries=entries,
    )


def load_library_from_json(filepath: str | Path) -> UnitCellLibrary:
    """Load a unit cell library from a JSON file."""
    with open(filepath) as f:
        data = json.load(f)
    return UnitCellLibrary.from_dict(data)


def save_library_to_json(library: UnitCellLibrary, filepath: str | Path) -> None:
    """Save a unit cell library to a JSON file."""
    with open(filepath, "w") as f:
        json.dump(library.to_dict(), f, indent=2)
