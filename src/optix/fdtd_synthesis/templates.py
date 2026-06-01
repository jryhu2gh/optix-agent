"""FDTD structure template loader and parametric scaling.

Templates define parameterized FDTD simulation setups for common
photonic structures (metasurfaces, DOEs, waveguides). Each template
specifies geometry, sources, detectors, and boundary conditions with
symbolic parameters that get resolved at instantiation time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class FDTDTemplate:
    """A parameterized FDTD simulation template."""
    name: str
    category: str                    # 'metasurface', 'doe', 'waveguide'
    description: str
    parameters: dict[str, Any]       # Default parameter values
    geometry: list[dict[str, Any]]   # Object definitions
    sources: list[dict[str, Any]]    # Source definitions
    detectors: list[dict[str, Any]]  # Detector definitions
    boundary: str = "pml"            # Boundary condition type
    resolution_factor: float = 20.0  # Grid points per wavelength

    def instantiate(self, **overrides) -> dict[str, Any]:
        """Create a concrete simulation config by resolving parameters.

        Args:
            **overrides: Parameter values to override defaults.

        Returns:
            Dict with resolved simulation configuration.
        """
        params = {**self.parameters, **overrides}

        def resolve(value, params):
            if isinstance(value, str) and value.startswith("$"):
                key = value[1:]
                return params.get(key, value)
            elif isinstance(value, dict):
                return {k: resolve(v, params) for k, v in value.items()}
            elif isinstance(value, list):
                return [resolve(v, params) for v in value]
            return value

        return {
            "name": self.name,
            "parameters": params,
            "geometry": resolve(self.geometry, params),
            "sources": resolve(self.sources, params),
            "detectors": resolve(self.detectors, params),
            "boundary": self.boundary,
            "resolution": params.get("wavelength", 1e-6) / self.resolution_factor,
        }


# ---------------------------------------------------------------------------
# Built-in templates
# ---------------------------------------------------------------------------

BUILTIN_TEMPLATES: dict[str, FDTDTemplate] = {}


def _register_builtins():
    """Register built-in FDTD templates."""
    global BUILTIN_TEMPLATES

    BUILTIN_TEMPLATES["metalens"] = FDTDTemplate(
        name="metalens",
        category="metasurface",
        description=(
            "Metalens unit cell simulation. A single nanopillar on a substrate "
            "with periodic boundary conditions and a normally-incident plane wave."
        ),
        parameters={
            "wavelength": 1550e-9,
            "material": "Si",
            "substrate": "SiO2",
            "pillar_width": 300e-9,
            "pillar_height": 600e-9,
            "period": 600e-9,
            "substrate_thickness": 200e-9,
        },
        geometry=[
            {
                "type": "box",
                "name": "substrate",
                "material": "$substrate",
                "center": [0, 0, "-$substrate_thickness/2"],
                "size": ["$period", "$period", "$substrate_thickness"],
            },
            {
                "type": "cylinder",
                "name": "pillar",
                "material": "$material",
                "center": [0, 0, "$pillar_height/2"],
                "radius": "$pillar_width/2",
                "height": "$pillar_height",
            },
        ],
        sources=[
            {
                "type": "plane_wave",
                "name": "source",
                "wavelength": "$wavelength",
                "direction": "+z",
                "polarization": "x",
                "z_position": "-$substrate_thickness - $wavelength",
            },
        ],
        detectors=[
            {
                "type": "field",
                "name": "transmitted",
                "z_position": "$pillar_height + $wavelength/2",
            },
            {
                "type": "phasor",
                "name": "phase_monitor",
                "z_position": "$pillar_height + $wavelength/2",
            },
        ],
        boundary="periodic",
    )

    BUILTIN_TEMPLATES["binary_grating"] = FDTDTemplate(
        name="binary_grating",
        category="doe",
        description=(
            "Binary phase grating simulation. Alternating high/low regions "
            "to create diffraction orders."
        ),
        parameters={
            "wavelength": 633e-9,
            "material": "SiO2",
            "grating_period": 5e-6,
            "etch_depth": 316e-9,
            "duty_cycle": 0.5,
        },
        geometry=[
            {
                "type": "box",
                "name": "grating_ridge",
                "material": "$material",
                "width": "$grating_period * $duty_cycle",
                "height": "$etch_depth",
            },
        ],
        sources=[
            {
                "type": "plane_wave",
                "name": "source",
                "wavelength": "$wavelength",
                "direction": "+z",
            },
        ],
        detectors=[
            {
                "type": "field",
                "name": "diffracted",
                "z_position": "$grating_period * 2",
            },
        ],
        boundary="periodic",
    )

    BUILTIN_TEMPLATES["strip_waveguide"] = FDTDTemplate(
        name="strip_waveguide",
        category="waveguide",
        description=(
            "Silicon strip waveguide simulation for mode analysis "
            "and propagation loss characterization."
        ),
        parameters={
            "wavelength": 1550e-9,
            "core_material": "Si",
            "clad_material": "SiO2",
            "core_width": 500e-9,
            "core_height": 220e-9,
            "propagation_length": 10e-6,
        },
        geometry=[
            {
                "type": "box",
                "name": "core",
                "material": "$core_material",
                "size": ["$propagation_length", "$core_width", "$core_height"],
            },
        ],
        sources=[
            {
                "type": "mode_source",
                "name": "input",
                "wavelength": "$wavelength",
                "x_position": "-$propagation_length/2 + $wavelength",
            },
        ],
        detectors=[
            {
                "type": "field",
                "name": "output",
                "x_position": "$propagation_length/2 - $wavelength",
            },
        ],
        boundary="pml",
    )


_register_builtins()


def list_templates() -> list[dict[str, str]]:
    """List all available templates.

    Returns:
        List of dicts with 'name', 'category', 'description'.
    """
    return [
        {
            "name": t.name,
            "category": t.category,
            "description": t.description,
        }
        for t in BUILTIN_TEMPLATES.values()
    ]


def get_template(name: str) -> FDTDTemplate | None:
    """Get a template by name."""
    return BUILTIN_TEMPLATES.get(name)


def load_template_from_json(filepath: str | Path) -> FDTDTemplate:
    """Load a custom template from a JSON file."""
    with open(filepath) as f:
        data = json.load(f)
    return FDTDTemplate(**data)
