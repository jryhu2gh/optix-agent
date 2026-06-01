"""FDTDX (wave optics FDTD) tool wrappers.

Provides tools for:
- Core FDTD simulation (create, add objects/sources/detectors, run)
- Metasurface synthesis (phase profiles, unit cells, assembly)
- Multi-scale simulation (FDTDX near-field → TorchOptics far-field)
- Template loading and parametric scaling

Core FDTD tools require FDTDX (JAX+CUDA) to be installed.
Synthesis and multi-scale tools work with numpy/torch standalone.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from optix.tools.base import BaseTool, ToolResult
from optix.state.session import SessionState


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _save_2d_plot(session, data, title, name, xlabel="X", ylabel="Y", cmap="viridis"):
    """Save a 2D array as a matplotlib image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(data, cmap=cmap, origin="lower")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax)
    filepath = session.results.save_figure(fig, name)
    return filepath


# ---------------------------------------------------------------------------
# Phase Profile Tools
# ---------------------------------------------------------------------------

class FDTDXComputePhaseProfile(BaseTool):
    """Compute a target phase profile for metasurface design."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_compute_phase_profile"

    def description(self) -> str:
        return (
            "Compute the target phase distribution Φ(x,y) for a metasurface. "
            "Supports: metalens (focusing), beam_deflector (steering), "
            "vortex (OAM generation), axicon (Bessel beam)."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name to store the phase profile"},
                "profile_type": {
                    "type": "string",
                    "enum": ["metalens", "beam_deflector", "vortex", "axicon"],
                },
                "aperture": {"type": "number", "description": "Aperture diameter in meters"},
                "wavelength": {"type": "number", "description": "Design wavelength in meters"},
                "num_points": {"type": "integer", "default": 256},
                "focal_length": {"type": "number", "description": "Focal length in meters (metalens)"},
                "deflection_angle": {"type": "number", "description": "Deflection angle in degrees (beam_deflector)"},
                "topological_charge": {"type": "integer", "description": "OAM charge (vortex)"},
                "cone_angle": {"type": "number", "description": "Half-cone angle in degrees (axicon)"},
            },
            "required": ["name", "profile_type", "aperture", "wavelength"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            from optix.fdtd_synthesis.phase_profiles import compute_phase_profile

            profile_type = kwargs["profile_type"]
            params = {
                "aperture": kwargs["aperture"],
                "wavelength": kwargs["wavelength"],
                "num_points": kwargs.get("num_points", 256),
            }

            if profile_type == "metalens":
                if "focal_length" not in kwargs:
                    return ToolResult.fail("metalens requires 'focal_length'")
                params["focal_length"] = kwargs["focal_length"]
            elif profile_type == "beam_deflector":
                if "deflection_angle" not in kwargs:
                    return ToolResult.fail("beam_deflector requires 'deflection_angle'")
                params["deflection_angle"] = kwargs["deflection_angle"]
            elif profile_type == "vortex":
                if "topological_charge" not in kwargs:
                    return ToolResult.fail("vortex requires 'topological_charge'")
                params["topological_charge"] = kwargs["topological_charge"]
            elif profile_type == "axicon":
                if "cone_angle" not in kwargs:
                    return ToolResult.fail("axicon requires 'cone_angle'")
                params["cone_angle"] = kwargs["cone_angle"]

            result = compute_phase_profile(profile_type, **params)

            self.session.designs.store(kwargs["name"], result, domain="fdtd_phase_profile")

            filepath = _save_2d_plot(
                self.session, result.phase, f"Phase: {kwargs['name']} ({profile_type})",
                f"phase_{kwargs['name']}", cmap="twilight",
            )

            data = {
                "profile_type": profile_type,
                "shape": list(result.phase.shape),
                "wavelength_nm": round(kwargs["wavelength"] * 1e9, 1),
                "phase_range_rad": round(float(result.phase.max() - result.phase.min()), 4),
                **result.params,
            }

            return ToolResult.ok(
                f"Phase profile '{kwargs['name']}' ({profile_type}) computed. "
                f"Shape: {result.phase.shape}, λ={data['wavelength_nm']}nm.",
                data=data,
                files=[filepath],
            )
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Unit Cell Library Tools
# ---------------------------------------------------------------------------

class FDTDXLoadUnitCellLibrary(BaseTool):
    """Load or generate a unit cell phase-transmission library."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_load_unit_cell_library"

    def description(self) -> str:
        return (
            "Load a pre-computed unit cell library or generate a synthetic one. "
            "The library maps pillar widths to (phase, transmission) for a given "
            "material, wavelength, and pillar height."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name for the library"},
                "source": {
                    "type": "string",
                    "enum": ["synthetic", "file"],
                    "default": "synthetic",
                },
                "material": {"type": "string", "default": "Si"},
                "substrate": {"type": "string", "default": "SiO2"},
                "wavelength": {"type": "number", "description": "Wavelength in meters"},
                "pillar_height": {"type": "number", "description": "Pillar height in meters"},
                "period": {"type": "number", "description": "Unit cell period in meters"},
                "num_points": {"type": "integer", "default": 50},
                "filepath": {"type": "string", "description": "Path to JSON library file (if source=file)"},
            },
            "required": ["name", "wavelength"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            source = kwargs.get("source", "synthetic")

            if source == "file":
                from optix.fdtd_synthesis.unit_cell import load_library_from_json
                if "filepath" not in kwargs:
                    return ToolResult.fail("source='file' requires 'filepath'")
                library = load_library_from_json(kwargs["filepath"])
            else:
                from optix.fdtd_synthesis.unit_cell import generate_synthetic_library
                library = generate_synthetic_library(
                    material=kwargs.get("material", "Si"),
                    substrate=kwargs.get("substrate", "SiO2"),
                    wavelength=kwargs["wavelength"],
                    height=kwargs.get("pillar_height", kwargs["wavelength"] * 0.4),
                    period=kwargs.get("period", kwargs["wavelength"] * 0.4),
                    num_points=kwargs.get("num_points", 50),
                )

            self.session.designs.store(kwargs["name"], library, domain="fdtd_unit_cell_library")

            data = {
                "name": library.name,
                "material": library.material,
                "substrate": library.substrate,
                "wavelength_nm": round(library.wavelength * 1e9, 1),
                "height_nm": round(library.height * 1e9, 1),
                "period_nm": round(library.period * 1e9, 1),
                "num_entries": len(library.entries),
                "phase_coverage_rad": round(library.phase_coverage, 4),
                "phase_coverage_pi": round(library.phase_coverage / math.pi, 2),
                "avg_transmission": round(library.avg_transmission, 4),
            }

            return ToolResult.ok(
                f"Unit cell library '{kwargs['name']}' loaded: {len(library.entries)} entries, "
                f"phase coverage={data['phase_coverage_pi']}π, "
                f"avg transmission={data['avg_transmission']:.1%}.",
                data=data,
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class FDTDXSimulateUnitCell(BaseTool):
    """Simulate a single unit cell with FDTD (requires FDTDX)."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_simulate_unit_cell"

    def description(self) -> str:
        return (
            "Run FDTD simulation on a single unit cell with periodic boundary "
            "conditions. Requires FDTDX (JAX+CUDA). Returns phase and transmission."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "material": {"type": "string", "default": "Si"},
                "substrate": {"type": "string", "default": "SiO2"},
                "wavelength": {"type": "number"},
                "pillar_width": {"type": "number"},
                "pillar_height": {"type": "number"},
                "period": {"type": "number"},
            },
            "required": ["wavelength", "pillar_width", "pillar_height", "period"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import fdtdx  # noqa: F401
        except ImportError:
            return ToolResult.fail(
                "FDTDX is not installed. Install with: pip install fdtdx[cuda12]. "
                "Requires JAX with CUDA support. "
                "Use fdtdx_load_unit_cell_library with source='synthetic' as an alternative."
            )

        # Full FDTDX simulation would go here
        return ToolResult.fail("FDTDX unit cell simulation not yet implemented. Use synthetic library.")


# ---------------------------------------------------------------------------
# Assembly Tools
# ---------------------------------------------------------------------------

class FDTDXAssembleMetasurface(BaseTool):
    """Assemble a metasurface from a phase profile and unit cell library."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_assemble_metasurface"

    def description(self) -> str:
        return (
            "Map a target phase profile to unit cell geometries from a library. "
            "Each grid point gets the unit cell width that best matches the target phase."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name for the metasurface layout"},
                "phase_profile": {"type": "string", "description": "Name of stored phase profile"},
                "library": {"type": "string", "description": "Name of stored unit cell library"},
            },
            "required": ["name", "phase_profile", "library"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            from optix.fdtd_synthesis.assembly import assemble_metasurface

            profile = self.session.designs.get_obj(
                kwargs["phase_profile"], expected_domain="fdtd_phase_profile",
            )
            library = self.session.designs.get_obj(
                kwargs["library"], expected_domain="fdtd_unit_cell_library",
            )

            layout = assemble_metasurface(kwargs["name"], profile, library)

            self.session.designs.store(kwargs["name"], layout, domain="fdtd_metasurface")

            # Plot width map
            filepath = _save_2d_plot(
                self.session, layout.width_map * 1e9,
                f"Pillar widths: {kwargs['name']} (nm)",
                f"widths_{kwargs['name']}", cmap="viridis",
            )

            data = {
                "num_cells": layout.total_cells,
                "grid_size": [layout.num_cells_y, layout.num_cells_x],
                "phase_error_rms_rad": round(layout.phase_error_rms, 4),
                "phase_error_rms_deg": round(math.degrees(layout.phase_error_rms), 2),
                "avg_transmission": round(layout.avg_transmission, 4),
                "period_nm": round(layout.period * 1e9, 1),
                "library_used": layout.library_name,
            }

            return ToolResult.ok(
                f"Metasurface '{kwargs['name']}' assembled: {layout.total_cells} unit cells, "
                f"phase error RMS={data['phase_error_rms_deg']}°, "
                f"avg T={data['avg_transmission']:.1%}.",
                data=data,
                files=[filepath],
            )
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Multi-scale Simulation
# ---------------------------------------------------------------------------

class FDTDXMultiscaleSimulate(BaseTool):
    """Run multi-scale simulation: metasurface → far-field propagation."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_multiscale_simulate"

    def description(self) -> str:
        return (
            "Multi-scale simulation: uses the assembled metasurface complex "
            "transmission field and propagates it to the focal plane using "
            "angular spectrum method (or TorchOptics if available). "
            "Returns focal spot analysis: Strehl, efficiency, FWHM."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "metasurface": {"type": "string", "description": "Name of stored metasurface layout"},
                "focal_length": {"type": "number", "description": "Distance to focal plane in meters"},
                "output_name": {"type": "string", "description": "Name to store the focal field"},
            },
            "required": ["metasurface", "focal_length"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            from optix.fdtd_synthesis.multiscale import propagate_to_focal_plane

            layout = self.session.designs.get_obj(
                kwargs["metasurface"], expected_domain="fdtd_metasurface",
            )

            result = propagate_to_focal_plane(layout, kwargs["focal_length"])

            if kwargs.get("output_name"):
                self.session.designs.store(
                    kwargs["output_name"], result, domain="fdtd_multiscale_result",
                )

            filepath = _save_2d_plot(
                self.session, result.focal_intensity,
                f"Focal intensity: {kwargs['metasurface']}",
                f"focal_{kwargs['metasurface']}", cmap="hot",
            )

            data = {
                "peak_intensity": round(float(result.peak_intensity), 6),
                "strehl_estimate": round(result.strehl_estimate, 4),
                "efficiency": round(result.efficiency, 4),
                "spot_fwhm_um": round(result.spot_fwhm * 1e6, 3),
                "focal_length_mm": round(kwargs["focal_length"] * 1e3, 3),
                "wavelength_nm": round(result.wavelength * 1e9, 1),
            }

            return ToolResult.ok(
                f"Multi-scale sim for '{kwargs['metasurface']}': "
                f"Strehl≈{data['strehl_estimate']:.3f}, "
                f"efficiency={data['efficiency']:.1%}, "
                f"FWHM={data['spot_fwhm_um']}μm.",
                data=data,
                files=[filepath],
            )
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Core FDTD Simulation Tools (require FDTDX)
# ---------------------------------------------------------------------------

class FDTDXCreateSimulation(BaseTool):
    """Create a new FDTD simulation."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_create_simulation"

    def description(self) -> str:
        return (
            "Create a new FDTD simulation with specified grid resolution, "
            "time duration, and simulation volume. Requires FDTDX (JAX+CUDA)."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "time_seconds": {"type": "number", "description": "Total simulation time in seconds"},
                "resolution_meters": {"type": "number", "description": "Spatial resolution in meters"},
                "volume_size_meters": {
                    "type": "array", "items": {"type": "number"},
                    "minItems": 3, "maxItems": 3,
                    "description": "[x, y, z] size in meters",
                },
                "boundary_type": {
                    "type": "string", "enum": ["pml", "periodic"],
                    "default": "pml",
                },
            },
            "required": ["name", "time_seconds", "resolution_meters", "volume_size_meters"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import fdtdx  # noqa: F401
        except ImportError:
            return ToolResult.fail(
                "FDTDX is not installed. Install with: pip install fdtdx[cuda12]. "
                "Requires JAX with CUDA support."
            )
        return ToolResult.fail("Full FDTDX simulation setup not yet implemented.")


class FDTDXAddObject(BaseTool):
    """Add a geometry object to an FDTD simulation."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_add_object"

    def description(self) -> str:
        return (
            "Add a geometry object (box, cylinder, sphere) to an FDTD simulation. "
            "Requires FDTDX."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "sim": {"type": "string", "description": "Simulation name"},
                "object_type": {"type": "string", "enum": ["box", "cylinder", "sphere"]},
                "material": {"type": "string"},
                "center": {"type": "array", "items": {"type": "number"}},
                "size": {"type": "array", "items": {"type": "number"}},
                "radius": {"type": "number"},
            },
            "required": ["sim", "object_type", "material"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import fdtdx  # noqa: F401
        except ImportError:
            return ToolResult.fail("FDTDX is not installed.")
        return ToolResult.fail("Full FDTDX object creation not yet implemented.")


class FDTDXAddSource(BaseTool):
    """Add a source to an FDTD simulation."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_add_source"

    def description(self) -> str:
        return "Add an electromagnetic source (plane wave, Gaussian, mode) to an FDTD simulation."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "sim": {"type": "string"},
                "source_type": {"type": "string", "enum": ["plane_wave", "gaussian", "mode"]},
                "wavelength": {"type": "number"},
                "polarization": {"type": "string", "enum": ["x", "y"]},
                "position": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["sim", "source_type", "wavelength"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import fdtdx  # noqa: F401
        except ImportError:
            return ToolResult.fail("FDTDX is not installed.")
        return ToolResult.fail("Full FDTDX source creation not yet implemented.")


class FDTDXAddDetector(BaseTool):
    """Add a detector to an FDTD simulation."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_add_detector"

    def description(self) -> str:
        return "Add a field/energy/flux detector to an FDTD simulation."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "sim": {"type": "string"},
                "detector_type": {"type": "string", "enum": ["field", "energy", "flux", "phasor"]},
                "position": {"type": "array", "items": {"type": "number"}},
                "size": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["sim", "detector_type"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import fdtdx  # noqa: F401
        except ImportError:
            return ToolResult.fail("FDTDX is not installed.")
        return ToolResult.fail("Full FDTDX detector creation not yet implemented.")


class FDTDXRun(BaseTool):
    """Run an FDTD simulation."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_run"

    def description(self) -> str:
        return "Execute an FDTD simulation and collect detector data. Requires FDTDX (JAX+CUDA)."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "sim": {"type": "string", "description": "Simulation name"},
            },
            "required": ["sim"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import fdtdx  # noqa: F401
        except ImportError:
            return ToolResult.fail("FDTDX is not installed.")
        return ToolResult.fail("Full FDTDX simulation execution not yet implemented.")


class FDTDXPlotField(BaseTool):
    """Plot a field slice from an FDTD result or metasurface."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_plot_field"

    def description(self) -> str:
        return "Plot a 2D field slice (intensity, phase, or amplitude) from a stored design."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string", "description": "Name of stored design"},
                "plot_type": {
                    "type": "string",
                    "enum": ["phase", "intensity", "width_map", "transmission"],
                    "default": "phase",
                },
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            design_name = kwargs["design"]
            plot_type = kwargs.get("plot_type", "phase")
            obj = self.session.designs.get_obj(design_name)

            # Handle different domain types
            from optix.fdtd_synthesis.phase_profiles import PhaseProfileResult
            from optix.fdtd_synthesis.assembly import MetasurfaceLayout

            if isinstance(obj, PhaseProfileResult):
                if plot_type == "phase":
                    data = obj.phase
                    title = f"Phase: {design_name}"
                    cmap = "twilight"
                else:
                    return ToolResult.fail(f"Phase profiles only support plot_type='phase'")
            elif isinstance(obj, MetasurfaceLayout):
                if plot_type == "phase":
                    data = obj.achieved_phase
                    title = f"Achieved phase: {design_name}"
                    cmap = "twilight"
                elif plot_type == "width_map":
                    data = obj.width_map * 1e9
                    title = f"Pillar widths (nm): {design_name}"
                    cmap = "viridis"
                elif plot_type == "transmission":
                    data = obj.transmission_map
                    title = f"Transmission: {design_name}"
                    cmap = "viridis"
                else:
                    return ToolResult.fail(f"Unknown plot_type '{plot_type}' for metasurface")
            else:
                return ToolResult.fail(f"Design '{design_name}' is not a plottable FDTD type.")

            filepath = _save_2d_plot(self.session, data, title, f"{plot_type}_{design_name}", cmap=cmap)
            return ToolResult.ok(f"Plot saved.", files=[filepath])
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Template Tools
# ---------------------------------------------------------------------------

class FDTDXLoadTemplate(BaseTool):
    """Load a pre-built FDTD structure template."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_load_template"

    def description(self) -> str:
        return (
            "Load a pre-built FDTD simulation template. Available templates: "
            "metalens (unit cell), binary_grating, strip_waveguide. "
            "Templates can be customized by overriding default parameters."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "template_name": {
                    "type": "string",
                    "enum": ["metalens", "binary_grating", "strip_waveguide"],
                },
                "overrides": {
                    "type": "object",
                    "description": "Parameter overrides (e.g. wavelength, material)",
                },
            },
            "required": ["template_name"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            from optix.fdtd_synthesis.templates import get_template, list_templates

            template = get_template(kwargs["template_name"])
            if template is None:
                available = list_templates()
                names = [t["name"] for t in available]
                return ToolResult.fail(
                    f"Template '{kwargs['template_name']}' not found. Available: {names}"
                )

            overrides = kwargs.get("overrides", {})
            config = template.instantiate(**overrides)

            data = {
                "name": template.name,
                "category": template.category,
                "description": template.description,
                "parameters": config["parameters"],
                "num_objects": len(config["geometry"]),
                "num_sources": len(config["sources"]),
                "num_detectors": len(config["detectors"]),
                "boundary": config["boundary"],
                "resolution": config["resolution"],
            }

            return ToolResult.ok(
                f"Template '{template.name}' loaded ({template.category}). "
                f"{len(config['geometry'])} objects, {len(config['sources'])} sources.",
                data=data,
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class FDTDXListTemplates(BaseTool):
    """List available FDTD simulation templates."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_list_templates"

    def description(self) -> str:
        return "List all available FDTD simulation templates with descriptions."

    def input_schema(self) -> dict:
        return {"type": "object", "properties": {}}

    def execute(self, **kwargs) -> ToolResult:
        try:
            from optix.fdtd_synthesis.templates import list_templates
            templates = list_templates()
            lines = []
            for t in templates:
                lines.append(f"  {t['name']} ({t['category']}): {t['description'][:80]}")
            return ToolResult.ok(
                f"{len(templates)} templates available:\n" + "\n".join(lines),
                data={"templates": templates},
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class FDTDXComputeEfficiency(BaseTool):
    """Compute transmission/reflection efficiency."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "fdtdx_compute_efficiency"

    def description(self) -> str:
        return (
            "Compute focusing efficiency and transmission for a metasurface "
            "from multi-scale simulation results."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "result": {"type": "string", "description": "Name of stored multiscale result"},
            },
            "required": ["result"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            from optix.fdtd_synthesis.multiscale import MultiscaleResult
            result = self.session.designs.get_obj(
                kwargs["result"], expected_domain="fdtd_multiscale_result",
            )

            data = {
                "efficiency": round(result.efficiency, 4),
                "strehl_estimate": round(result.strehl_estimate, 4),
                "spot_fwhm_um": round(result.spot_fwhm * 1e6, 3),
                "peak_intensity": round(float(result.peak_intensity), 6),
            }

            return ToolResult.ok(
                f"Efficiency: {data['efficiency']:.1%}, Strehl≈{data['strehl_estimate']:.3f}, "
                f"FWHM={data['spot_fwhm_um']}μm.",
                data=data,
            )
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def get_fdtdx_tools(session: SessionState) -> list[BaseTool]:
    """Return all FDTDX tools."""
    return [
        # Metasurface synthesis (work without FDTDX)
        FDTDXComputePhaseProfile(session),
        FDTDXLoadUnitCellLibrary(session),
        FDTDXAssembleMetasurface(session),
        FDTDXMultiscaleSimulate(session),
        FDTDXComputeEfficiency(session),
        FDTDXPlotField(session),
        # Templates
        FDTDXListTemplates(session),
        FDTDXLoadTemplate(session),
        # Core FDTD (require FDTDX installation)
        FDTDXCreateSimulation(session),
        FDTDXAddObject(session),
        FDTDXAddSource(session),
        FDTDXAddDetector(session),
        FDTDXRun(session),
        FDTDXSimulateUnitCell(session),
    ]
