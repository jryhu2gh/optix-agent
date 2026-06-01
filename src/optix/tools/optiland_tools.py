"""Optiland (geometric optics) tool wrappers.

Wraps the Optiland v0.6.0 API for lens creation, analysis, and optimization.
"""

from __future__ import annotations

from typing import Any

from optix.tools.base import BaseTool, ToolResult
from optix.state.session import SessionState


# ---------------------------------------------------------------------------
# Helper: get lens object from design store
# ---------------------------------------------------------------------------
def _get_lens(session: SessionState, design: str):
    return session.designs.get_obj(design, expected_domain="optiland")


# ---------------------------------------------------------------------------
# Creation & Loading
# ---------------------------------------------------------------------------

class OptilandCreateLens(BaseTool):
    """Create a new sequential lens system."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_create_lens"

    def description(self) -> str:
        return (
            "Create a new sequential lens system with specified surfaces, "
            "aperture, fields, and wavelengths. Surfaces are added in order "
            "from front to back. Object and image surfaces are handled automatically."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Unique name for this lens design",
                },
                "surfaces": {
                    "type": "array",
                    "description": "Optical surfaces from front to back",
                    "items": {
                        "type": "object",
                        "properties": {
                            "radius": {"type": "number", "description": "Radius of curvature in mm (use Infinity or 1e18 for flat)"},
                            "thickness": {"type": "number", "description": "Thickness to next surface in mm"},
                            "material": {"type": "string", "description": "Glass name (e.g. 'N-BK7') or omit/null for air"},
                            "conic": {"type": "number", "description": "Conic constant (default: 0)"},
                            "is_stop": {"type": "boolean", "description": "True if this is the aperture stop"},
                        },
                        "required": ["radius", "thickness"],
                    },
                },
                "aperture": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["EPD", "imageFNO", "objectNA"]},
                        "value": {"type": "number"},
                    },
                    "required": ["type", "value"],
                },
                "fields": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "y": {"type": "number"},
                            "x": {"type": "number", "default": 0},
                            "type": {"type": "string", "enum": ["angle", "object_height"], "default": "angle"},
                        },
                        "required": ["y"],
                    },
                },
                "wavelengths": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Wavelengths in micrometers",
                },
            },
            "required": ["name", "surfaces", "aperture", "fields", "wavelengths"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            from optiland.optic import Optic

            design_name = kwargs["name"]
            lens = Optic()

            # S0 = object surface (flat, object at infinity)
            lens.add_surface(
                index=0,
                radius=float("inf"),
                thickness=float("inf"),
                material="air",
            )

            stop_surface_idx = None
            num_surf = len(kwargs["surfaces"])
            for i, surf in enumerate(kwargs["surfaces"]):
                radius = surf["radius"]
                if isinstance(radius, str) and radius.lower() == "infinity":
                    radius = float("inf")

                lens.add_surface(
                    index=i + 1,
                    radius=radius,
                    thickness=surf["thickness"],
                    material=surf.get("material") or "air",
                    conic=surf.get("conic", 0.0),
                )

                if surf.get("is_stop", False):
                    stop_surface_idx = i

            # Image surface (flat, zero-thickness)
            lens.add_surface(
                index=num_surf + 1,
                radius=float("inf"),
                thickness=0.0,
                material="air",
            )

            # Set stop surface. User surface i maps to lens.surfaces[i+1].
            if stop_surface_idx is not None:
                lens.surfaces[stop_surface_idx + 1].is_stop = True
            elif num_surf > 0:
                lens.surfaces[1].is_stop = True

            ap = kwargs["aperture"]
            lens.set_aperture(aperture_type=ap["type"], value=ap["value"])

            field_type = kwargs["fields"][0].get("type", "angle")
            lens.set_field_type(field_type)
            for f in kwargs["fields"]:
                lens.add_field(y=f.get("y", 0.0), x=f.get("x", 0.0))

            for i, wl in enumerate(kwargs["wavelengths"]):
                lens.add_wavelength(value=wl, is_primary=(i == len(kwargs["wavelengths"]) // 2))

            self.session.designs.store(design_name, lens, domain="optiland")
            return ToolResult.ok(
                f"Created lens '{design_name}' with {len(kwargs['surfaces'])} surfaces."
            )
        except ImportError:
            return ToolResult.fail("Optiland is not installed. Run: pip install optiland")
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandLoadSample(BaseTool):
    """Load a built-in Optiland sample lens."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_load_sample"

    def description(self) -> str:
        return (
            "Load a built-in sample lens from optiland.samples. "
            "Available: CookeTriplet, DoubleGauss, and others."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "sample_name": {"type": "string", "description": "Sample name (e.g. 'CookeTriplet')"},
                "design_name": {"type": "string", "description": "Name to store this design under"},
            },
            "required": ["sample_name", "design_name"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            from optiland import samples

            sample_name = kwargs["sample_name"]
            design_name = kwargs["design_name"]

            if hasattr(samples, sample_name):
                lens = getattr(samples, sample_name)()
            else:
                available = [
                    attr for attr in dir(samples)
                    if not attr.startswith("_") and callable(getattr(samples, attr))
                ]
                return ToolResult.fail(f"Sample '{sample_name}' not found. Available: {available}")

            self.session.designs.store(design_name, lens, domain="optiland")
            return ToolResult.ok(f"Loaded sample '{sample_name}' as '{design_name}'.")
        except ImportError:
            return ToolResult.fail("Optiland is not installed. Run: pip install optiland")
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# System Info & Modification
# ---------------------------------------------------------------------------

class OptilandSystemInfo(BaseTool):
    """Get full system prescription."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_system_info"

    def description(self) -> str:
        return "Get the full system prescription table for a lens design."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string", "description": "Name of the lens design"},
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import io as sio
            import sys

            lens = _get_lens(self.session, kwargs["design"])

            # lens.info() prints a tabulate table to stdout (returns None),
            # so we capture the output.
            buf = sio.StringIO()
            old_stdout = sys.stdout
            try:
                sys.stdout = buf
                lens.info()
            finally:
                sys.stdout = old_stdout

            info = buf.getvalue().strip()
            if not info:
                info = f"Lens '{kwargs['design']}': {len(lens.surfaces)} surfaces"

            return ToolResult.ok(info)
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandParaxialData(BaseTool):
    """Get paraxial properties (EFL, BFL, FNO, pupils)."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_paraxial_data"

    def description(self) -> str:
        return (
            "Compute paraxial properties: EFL, BFL, FNO, entrance/exit "
            "pupil location and size, magnification."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string", "description": "Name of the lens design"},
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import math

            lens = _get_lens(self.session, kwargs["design"])
            pa = lens.paraxial

            data = {}
            errors = []

            # Compute each paraxial property individually to handle
            # edge cases where some computations fail (e.g., F1 for
            # afocal systems, or when Optiland encounters numerical issues).
            paraxial_props = [
                ("EFL", pa.f2),
                ("BFL", pa.F2),
                ("FFL", pa.F1),
                ("FNO", pa.FNO),
                ("EPD", pa.EPD),
                ("EPL", pa.EPL),
                ("XPD", pa.XPD),
                ("XPL", pa.XPL),
                ("magnification", pa.magnification),
            ]

            for name, func in paraxial_props:
                try:
                    val = float(func())
                    if math.isfinite(val):
                        data[name] = round(val, 6 if name == "magnification" else 4)
                    else:
                        data[name] = "inf"
                except Exception:
                    errors.append(name)

            if not data:
                return ToolResult.fail(
                    f"Could not compute any paraxial properties for '{kwargs['design']}'. "
                    f"Check that the lens has valid surfaces, a stop, and proper aperture settings."
                )

            items = [f"{k}={v}" for k, v in data.items()]
            summary = f"Paraxial data for '{kwargs['design']}': {', '.join(items)}"
            if errors:
                summary += f"\n(Could not compute: {', '.join(errors)})"
            return ToolResult.ok(summary, data=data)
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandModifySurface(BaseTool):
    """Modify a surface parameter."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_modify_surface"

    def description(self) -> str:
        return (
            "Modify a parameter (radius, thickness, conic, material) on a "
            "specific surface of an existing lens design."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "surface_number": {"type": "integer", "description": "Surface index (0-based)"},
                "radius": {"type": "number", "description": "New radius of curvature"},
                "thickness": {"type": "number", "description": "New thickness"},
                "conic": {"type": "number", "description": "New conic constant"},
                "material": {"type": "string", "description": "New material name"},
            },
            "required": ["design", "surface_number"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            sn = kwargs["surface_number"] + 1  # offset: user surface 0 → internal surface 1
            changes = []

            surfs = lens.surfaces.surfaces
            num_user = len(surfs) - 2  # exclude object and image surfaces
            if kwargs["surface_number"] < 0 or kwargs["surface_number"] >= num_user:
                return ToolResult.fail(
                    f"Surface {kwargs['surface_number']} out of range (0-{num_user - 1})")

            s = surfs[sn]

            if "radius" in kwargs:
                s.geometry.radius = kwargs["radius"]
                changes.append(f"radius={kwargs['radius']}")
            if "thickness" in kwargs:
                s.thickness = kwargs["thickness"]
                changes.append(f"thickness={kwargs['thickness']}")
            if "conic" in kwargs:
                s.geometry.conic = kwargs["conic"]
                changes.append(f"conic={kwargs['conic']}")
            if "material" in kwargs:
                from optiland.materials import Material
                s.material_post = Material(kwargs["material"])
                changes.append(f"material={kwargs['material']}")

            if not changes:
                return ToolResult.fail("No parameters specified to modify.")

            self.session.designs.store(kwargs["design"], lens, domain="optiland")
            return ToolResult.ok(
                f"Modified surface {sn} of '{kwargs['design']}': {', '.join(changes)}"
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandAddSurface(BaseTool):
    """Insert a new surface into an existing lens."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_add_surface"

    def description(self) -> str:
        return "Insert a new surface at a specified index in an existing lens design."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "index": {"type": "integer", "description": "Position to insert (0-based)"},
                "radius": {"type": "number"},
                "thickness": {"type": "number"},
                "material": {"type": "string"},
                "conic": {"type": "number", "default": 0},
                "is_stop": {"type": "boolean", "default": False},
            },
            "required": ["design", "index", "radius", "thickness"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            lens.add_surface(
                index=kwargs["index"],
                radius=kwargs["radius"],
                thickness=kwargs["thickness"],
                material=kwargs.get("material", "air"),
                conic=kwargs.get("conic", 0.0),
                is_stop=kwargs.get("is_stop", False),
            )
            self.session.designs.store(kwargs["design"], lens, domain="optiland")
            return ToolResult.ok(
                f"Added surface at index {kwargs['index']} in '{kwargs['design']}'."
            )
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Helper: extract fig from view() — all Optiland view() return (fig, axes)
# ---------------------------------------------------------------------------
def _extract_fig(view_result):
    if isinstance(view_result, tuple):
        return view_result[0]
    return view_result


# ---------------------------------------------------------------------------
# Analysis Tools
# ---------------------------------------------------------------------------

class OptilandSpotDiagram(BaseTool):
    """Generate and save a spot diagram."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_spot_diagram"

    def description(self) -> str:
        return "Generate a spot diagram showing ray intercepts at the image plane."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string", "description": "Name of the lens design"},
                "num_rings": {"type": "integer", "default": 6, "description": "Number of ray rings"},
                "fields": {
                    "type": "string", "default": "all",
                    "description": "Fields to plot: 'all' or list of field indices",
                },
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.analysis import SpotDiagram

            spot = SpotDiagram(lens, num_rings=kwargs.get("num_rings", 6))
            fig = _extract_fig(spot.view())
            filepath = self.session.results.save_figure(fig, f"spot_{kwargs['design']}")
            return ToolResult.ok(
                f"Spot diagram for '{kwargs['design']}' saved.", files=[filepath]
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandRayFan(BaseTool):
    """Generate ray fan (transverse aberration) plots."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_ray_fan"

    def description(self) -> str:
        return "Generate ray fan (transverse ray aberration) plots for a lens design."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "num_points": {"type": "integer", "default": 256},
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.analysis import RayFan

            fan = RayFan(lens, num_points=kwargs.get("num_points", 256))
            fig = _extract_fig(fan.view())
            filepath = self.session.results.save_figure(fig, f"rayfan_{kwargs['design']}")
            return ToolResult.ok(
                f"Ray fan for '{kwargs['design']}' saved.", files=[filepath]
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandPSF(BaseTool):
    """Compute and plot the point spread function."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_psf"

    def description(self) -> str:
        return (
            "Compute and plot the PSF using Huygens diffraction. "
            "Returns Strehl ratio and saves the PSF image."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "field": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Field point as [Hx, Hy] (default [0, 0])",
                },
                "num_rays": {"type": "integer", "default": 64},
                "image_size": {"type": "integer", "default": 64},
                "method": {
                    "type": "string",
                    "enum": ["huygens", "fft"],
                    "default": "huygens",
                },
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            field = tuple(kwargs.get("field", [0, 0]))
            num_rays = kwargs.get("num_rays", 64)
            image_size = kwargs.get("image_size", 64)
            method = kwargs.get("method", "huygens")

            if method == "fft":
                from optiland.psf import ScalarFFTPSF
                psf_obj = ScalarFFTPSF(
                    lens, field=field, wavelength="primary",
                    num_rays=num_rays, image_size=image_size,
                )
            else:
                from optiland.psf import ScalarHuygensPSF
                psf_obj = ScalarHuygensPSF(
                    lens, field=field, wavelength="primary",
                    num_rays=num_rays, image_size=image_size,
                )

            fig = _extract_fig(psf_obj.view())
            filepath = self.session.results.save_figure(fig, f"psf_{kwargs['design']}")

            strehl = float(psf_obj.strehl_ratio())

            return ToolResult.ok(
                f"PSF for '{kwargs['design']}' at field {field}: Strehl={strehl:.4f}.",
                data={"strehl_ratio": round(strehl, 6), "field": list(field), "method": method},
                files=[filepath],
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandMTF(BaseTool):
    """Compute and plot MTF vs field."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_mtf"

    def description(self) -> str:
        return (
            "Compute and plot MTF vs field at specified spatial frequencies. "
            "Shows tangential and sagittal MTF across the field."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "frequencies": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Spatial frequencies in cy/mm (e.g. [10, 20, 40])",
                },
                "num_fields": {"type": "integer", "default": 32},
                "num_rays": {"type": "integer", "default": 128},
            },
            "required": ["design", "frequencies"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.analysis import MTFvsField

            mtf = MTFvsField(
                lens,
                frequencies=kwargs["frequencies"],
                num_fields=kwargs.get("num_fields", 32),
                num_rays=kwargs.get("num_rays", 128),
            )
            fig = _extract_fig(mtf.view())
            filepath = self.session.results.save_figure(fig, f"mtf_{kwargs['design']}")
            return ToolResult.ok(
                f"MTF vs field for '{kwargs['design']}' saved.", files=[filepath]
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandThroughFocusMTF(BaseTool):
    """Compute through-focus MTF."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_through_focus_mtf"

    def description(self) -> str:
        return (
            "Compute through-focus MTF at a given spatial frequency, "
            "showing how MTF varies with defocus."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "spatial_frequency": {"type": "number", "description": "Frequency in cy/mm"},
                "delta_focus": {"type": "number", "default": 0.1, "description": "Focus range in mm"},
                "num_steps": {"type": "integer", "default": 5},
                "num_rays": {"type": "integer", "default": 128},
            },
            "required": ["design", "spatial_frequency"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.analysis import ThroughFocusMTF

            tfmtf = ThroughFocusMTF(
                lens,
                spatial_frequency=kwargs["spatial_frequency"],
                delta_focus=kwargs.get("delta_focus", 0.1),
                num_steps=kwargs.get("num_steps", 5),
                num_rays=kwargs.get("num_rays", 128),
            )
            fig = _extract_fig(tfmtf.view())
            filepath = self.session.results.save_figure(fig, f"tfmtf_{kwargs['design']}")
            return ToolResult.ok(
                f"Through-focus MTF for '{kwargs['design']}' saved.", files=[filepath]
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandWavefront(BaseTool):
    """Compute wavefront error (OPD) map."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_wavefront"

    def description(self) -> str:
        return (
            "Compute wavefront error (OPD) map and RMS WFE for a lens design "
            "at a specified field point."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "field": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Field point as [Hx, Hy] (default [0, 0])",
                },
                "num_rays": {"type": "integer", "default": 64},
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.wavefront import OPD

            field = tuple(kwargs.get("field", [0, 0]))
            opd = OPD(
                lens, field=field, wavelength="primary",
                num_rays=kwargs.get("num_rays", 64),
            )
            fig = _extract_fig(opd.view())
            filepath = self.session.results.save_figure(fig, f"opd_{kwargs['design']}")

            rms_wfe = float(opd.rms())

            return ToolResult.ok(
                f"OPD for '{kwargs['design']}' at field {field}: RMS WFE={rms_wfe:.4f} waves.",
                data={"rms_wfe": round(rms_wfe, 6), "field": list(field)},
                files=[filepath],
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandZernikeOPD(BaseTool):
    """Compute Zernike decomposition of the wavefront."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_zernike_opd"

    def description(self) -> str:
        return (
            "Compute Zernike polynomial decomposition of wavefront error. "
            "Returns Zernike coefficients and RMS WFE."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "field": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Field point as [Hx, Hy] (default [0, 0])",
                },
                "num_rings": {"type": "integer", "default": 15},
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.wavefront import ZernikeOPD

            field = tuple(kwargs.get("field", [0, 0]))
            zopd = ZernikeOPD(
                lens, field=field, wavelength="primary",
                num_rings=kwargs.get("num_rings", 15),
            )

            coeffs = zopd.coeffs.tolist()
            rms = float(zopd.rms())

            fig = _extract_fig(zopd.view())
            filepath = self.session.results.save_figure(fig, f"zernike_{kwargs['design']}")

            top_coeffs = {
                f"Z{i}": round(float(c), 6)
                for i, c in enumerate(coeffs[:16]) if abs(c) > 1e-6
            }

            return ToolResult.ok(
                f"Zernike OPD for '{kwargs['design']}' at field {field}: "
                f"RMS={rms:.4f} waves, {len(coeffs)} coefficients.",
                data={
                    "rms_wfe": round(rms, 6),
                    "field": list(field),
                    "num_coefficients": len(coeffs),
                    "top_coefficients": top_coeffs,
                },
                files=[filepath],
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandSeidelAberrations(BaseTool):
    """Compute Seidel aberration coefficients."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_seidel_aberrations"

    def description(self) -> str:
        return (
            "Compute Seidel (third-order) aberration coefficients per surface: "
            "spherical (SC), coma (CC), astigmatism (AC), Petzval (PC), distortion (DC). "
            "Also returns total Seidel sums."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.aberrations import Aberrations

            ab = Aberrations(lens)
            seidels = ab.seidels()

            data = {
                "spherical_sum": round(float(seidels[0]), 6),
                "coma_sum": round(float(seidels[1]), 6),
                "astigmatism_sum": round(float(seidels[2]), 6),
                "petzval_sum": round(float(seidels[3]), 6),
                "distortion_sum": round(float(seidels[4]), 6),
                "per_surface": {
                    "SC": [round(float(x), 6) for x in ab.SC()],
                    "CC": [round(float(x), 6) for x in ab.CC()],
                    "AC": [round(float(x), 6) for x in ab.AC()],
                    "PC": [round(float(x), 6) for x in ab.PC()],
                    "DC": [round(float(x), 6) for x in ab.DC()],
                },
            }

            dominant = max(
                [("spherical", abs(seidels[0])), ("coma", abs(seidels[1])),
                 ("astigmatism", abs(seidels[2])), ("petzval", abs(seidels[3])),
                 ("distortion", abs(seidels[4]))],
                key=lambda x: x[1],
            )[0]

            items = [
                f"SC={data['spherical_sum']}", f"CC={data['coma_sum']}",
                f"AC={data['astigmatism_sum']}", f"PC={data['petzval_sum']}",
                f"DC={data['distortion_sum']}",
            ]
            return ToolResult.ok(
                f"Seidel for '{kwargs['design']}': {', '.join(items)}. Dominant: {dominant}.",
                data=data,
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandEncircledEnergy(BaseTool):
    """Compute encircled energy plot."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_encircled_energy"

    def description(self) -> str:
        return "Compute encircled energy vs radius for a lens design."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "num_rays": {"type": "integer", "default": 100000},
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.analysis import EncircledEnergy

            ee = EncircledEnergy(lens, num_rays=kwargs.get("num_rays", 100000))
            fig = _extract_fig(ee.view())
            filepath = self.session.results.save_figure(fig, f"ee_{kwargs['design']}")
            return ToolResult.ok(
                f"Encircled energy for '{kwargs['design']}' saved.", files=[filepath]
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandDistortion(BaseTool):
    """Compute distortion plot."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_distortion"

    def description(self) -> str:
        return "Compute distortion vs field height for a lens design."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "distortion_type": {
                    "type": "string", "default": "f-tan",
                    "enum": ["f-tan", "f-theta"],
                },
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.analysis import Distortion

            dist = Distortion(
                lens, distortion_type=kwargs.get("distortion_type", "f-tan"),
            )
            fig = _extract_fig(dist.view())
            filepath = self.session.results.save_figure(fig, f"distortion_{kwargs['design']}")
            return ToolResult.ok(
                f"Distortion for '{kwargs['design']}' saved.", files=[filepath]
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandFieldCurvature(BaseTool):
    """Compute field curvature plot."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_field_curvature"

    def description(self) -> str:
        return "Compute field curvature (tangential and sagittal) vs field height."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.analysis import FieldCurvature

            fc = FieldCurvature(lens)
            fig = _extract_fig(fc.view())
            filepath = self.session.results.save_figure(fig, f"fieldcurv_{kwargs['design']}")
            return ToolResult.ok(
                f"Field curvature for '{kwargs['design']}' saved.", files=[filepath]
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandRmsSpotVsField(BaseTool):
    """Compute RMS spot size vs field."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_rms_spot_vs_field"

    def description(self) -> str:
        return "Compute RMS spot size vs field height across the field of view."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "num_fields": {"type": "integer", "default": 64},
                "num_rings": {"type": "integer", "default": 6},
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.analysis import RmsSpotSizeVsField

            rms = RmsSpotSizeVsField(
                lens,
                num_fields=kwargs.get("num_fields", 64),
                num_rings=kwargs.get("num_rings", 6),
            )
            fig = _extract_fig(rms.view())
            filepath = self.session.results.save_figure(fig, f"rmsspot_{kwargs['design']}")
            return ToolResult.ok(
                f"RMS spot vs field for '{kwargs['design']}' saved.", files=[filepath]
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class OptilandDraw(BaseTool):
    """Draw a 2D lens layout."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_draw"

    def description(self) -> str:
        return "Draw a 2D cross-section layout of the lens system with rays."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
            },
            "required": ["design"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            fig = _extract_fig(lens.draw())
            filepath = self.session.results.save_figure(fig, f"layout_{kwargs['design']}")
            return ToolResult.ok(
                f"Layout for '{kwargs['design']}' saved.", files=[filepath]
            )
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------

class OptilandOptimize(BaseTool):
    """Run optimization on a lens design."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_optimize"

    def description(self) -> str:
        return (
            "Run optimization on a lens design. Variables are surface parameters "
            "to vary; operands are metrics to minimize/target. "
            "Optimizers: LeastSquares, DualAnnealing, DifferentialEvolution, "
            "BasinHopping, OrthogonalDescent, TorchAdam. "
            "Edge thickness constraints are auto-enforced. When LeastSquares is "
            "selected (default), a two-pass strategy is used: LeastSquares runs "
            "first without inequality constraints for fast convergence, then if "
            "edge thickness violations are detected, DualAnnealing re-runs with "
            "full manufacturability constraints."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string", "description": "Lens design name"},
                "variables": {
                    "type": "array",
                    "description": "Design variables to optimize",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["radius", "thickness", "conic"]},
                            "surface_number": {"type": "integer"},
                            "min_val": {"type": "number"},
                            "max_val": {"type": "number"},
                        },
                        "required": ["type", "surface_number"],
                    },
                },
                "operands": {
                    "type": "array",
                    "description": "Optimization targets",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "description": "e.g. 'rms_spot_size', 'f2'"},
                            "target": {"type": "number"},
                            "weight": {"type": "number"},
                            "input_data": {
                                "type": "object",
                                "description": "Additional input data (Hx, Hy, wavelength, surface_number, num_rays)",
                            },
                        },
                        "required": ["type", "target", "weight"],
                    },
                },
                "optimizer": {
                    "type": "string",
                    "enum": ["LeastSquares", "DualAnnealing", "DifferentialEvolution", "BasinHopping", "OrthogonalDescent", "TorchAdam"],
                    "default": "LeastSquares",
                },
                "min_edge_thickness": {
                    "type": "number",
                    "description": "Minimum edge thickness in mm for glass elements (default: 1.0). Auto-enforced.",
                    "default": 1.0,
                },
                "manufacturability_weight": {
                    "type": "number",
                    "description": "Weight for auto-added manufacturability constraints (default: 1.0)",
                    "default": 1.0,
                },
            },
            "required": ["design", "variables", "operands"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.optimization import OptimizationProblem
            from optiland import optimization as optmod

            ns = len(lens.surfaces.surfaces)
            min_edge = kwargs.get("min_edge_thickness", 1.0)
            mfg_weight = kwargs.get("manufacturability_weight", 1.0)
            optimizer_name = kwargs.get("optimizer", "LeastSquares")

            optimizer_classes = {
                "LeastSquares": optmod.LeastSquares,
                "DualAnnealing": optmod.DualAnnealing,
                "DifferentialEvolution": optmod.DifferentialEvolution,
                "BasinHopping": optmod.BasinHopping,
                "OrthogonalDescent": optmod.OrthogonalDescent,
                "TorchAdam": optmod.TorchAdamOptimizer,
            }
            opt_cls = optimizer_classes.get(optimizer_name)
            if opt_cls is None:
                return ToolResult.fail(f"Unknown optimizer: {optimizer_name}")

            prob = self._build_problem(lens, kwargs, ns, include_mfg=False)
            mfg_surfaces = self._get_mfg_surfaces(lens, ns)
            mfg_count = len(mfg_surfaces)

            initial_merit = prob.rss()

            use_two_pass = (optimizer_name == "LeastSquares" and mfg_count > 0)

            if use_two_pass:
                # Pass 1: LeastSquares without inequality constraints (smooth gradient)
                optimizer = opt_cls(prob)
                optimizer.optimize()
                pass1_merit = prob.rss()

                # Check edge thickness violations
                violations = self._check_edge_violations(lens, mfg_surfaces, min_edge)

                if violations:
                    # Pass 2: DualAnnealing with manufacturability constraints
                    prob2 = self._build_problem(lens, kwargs, ns, include_mfg=True,
                                                min_edge=min_edge, mfg_weight=mfg_weight,
                                                mfg_surfaces=mfg_surfaces,
                                                require_bounds=True)
                    optimizer2 = optmod.DualAnnealing(prob2)
                    optimizer2.optimize()
                    final_merit = prob2.rss()
                    actual_optimizer = "LeastSquares → DualAnnealing (edge violations detected)"
                else:
                    final_merit = pass1_merit
                    actual_optimizer = "LeastSquares (no edge violations)"
            else:
                # Non-LeastSquares optimizer: include mfg constraints directly
                needs_bounds = optimizer_name in ("DualAnnealing", "DifferentialEvolution", "BasinHopping")
                if mfg_count > 0 or needs_bounds:
                    prob = self._build_problem(lens, kwargs, ns, include_mfg=(mfg_count > 0),
                                               min_edge=min_edge, mfg_weight=mfg_weight,
                                               mfg_surfaces=mfg_surfaces,
                                               require_bounds=needs_bounds)
                    initial_merit = prob.rss()
                optimizer = opt_cls(prob)
                optimizer.optimize()
                final_merit = prob.rss()
                actual_optimizer = optimizer_name

            # Final edge thickness report
            final_violations = self._check_edge_violations(lens, mfg_surfaces, min_edge)

            self.session.designs.store(kwargs["design"], lens, domain="optiland")

            improvement = (1.0 - final_merit / initial_merit) * 100 if initial_merit > 0 else 0
            data = {
                "initial_merit": round(float(initial_merit), 4),
                "final_merit": round(float(final_merit), 4),
                "improvement_pct": round(improvement, 1),
                "num_variables": len(kwargs["variables"]),
                "num_operands": len(kwargs["operands"]),
                "num_mfg_constraints": mfg_count,
                "optimizer": actual_optimizer if use_two_pass else optimizer_name,
                "edge_violations": final_violations,
            }

            violation_note = ""
            if final_violations:
                violation_note = (
                    f" WARNING: {len(final_violations)} edge thickness violation(s) remain: "
                    + ", ".join(f"S{v['surface']}={v['edge_thickness']:.2f}mm" for v in final_violations)
                    + "."
                )

            return ToolResult.ok(
                f"Optimization of '{kwargs['design']}': merit {initial_merit:.2f} → {final_merit:.2f} "
                f"({improvement:.1f}% improvement). Optimizer: {data['optimizer']}. "
                f"({mfg_count} manufacturability constraints auto-enforced, "
                f"min edge thickness ≥ {min_edge}mm).{violation_note}",
                data=data,
            )
        except Exception as e:
            return ToolResult.fail(str(e))

    def _build_problem(self, lens, kwargs, ns, *, include_mfg: bool,
                       min_edge: float = 1.0, mfg_weight: float = 1.0,
                       mfg_surfaces: list | None = None,
                       require_bounds: bool = False):
        from optiland.optimization import OptimizationProblem
        prob = OptimizationProblem()

        for var in kwargs["variables"]:
            bounds = {}
            if "min_val" in var:
                bounds["min_val"] = var["min_val"]
            if "max_val" in var:
                bounds["max_val"] = var["max_val"]

            if require_bounds and ("min_val" not in bounds or "max_val" not in bounds):
                sn = var["surface_number"] + 1
                surf = lens.surfaces.surfaces[sn]
                vtype = var["type"]
                if vtype == "radius":
                    cur_r = float(surf.geometry.radius)
                    if abs(cur_r) > 1e6:
                        bounds.setdefault("min_val", -1e6)
                        bounds.setdefault("max_val", 1e6)
                    else:
                        bounds.setdefault("min_val", -abs(cur_r) * 10)
                        bounds.setdefault("max_val", abs(cur_r) * 10)
                elif vtype == "conic":
                    bounds.setdefault("min_val", -20.0)
                    bounds.setdefault("max_val", 20.0)
                elif vtype == "thickness":
                    bounds.setdefault("min_val", 0.1)
                    bounds.setdefault("max_val", 100.0)

            prob.add_variable(lens, var["type"], surface_number=var["surface_number"] + 1, **bounds)

        ray_operands = {"rms_spot_size", "OPD_difference", "real_x_intercept",
                        "real_y_intercept", "real_z_intercept",
                        "real_x_intercept_lcs", "real_y_intercept_lcs",
                        "real_z_intercept_lcs", "real_L", "real_M", "real_N"}
        surface_operands = {"rms_spot_size", "real_x_intercept", "real_y_intercept",
                            "real_z_intercept", "real_x_intercept_lcs",
                            "real_y_intercept_lcs", "real_z_intercept_lcs",
                            "real_L", "real_M", "real_N", "edge_thickness", "clearance"}

        for op in kwargs["operands"]:
            input_data = op.get("input_data", {})
            input_data["optic"] = lens
            if op["type"] in ray_operands:
                input_data.setdefault("Hx", 0.0)
                input_data.setdefault("Hy", 0.0)
                input_data.setdefault("wavelength", lens.wavelengths.primary_wavelength.value)
                input_data.setdefault("num_rays", 6)
            if op["type"] in surface_operands:
                if "surface_number" in input_data:
                    sn_op = input_data["surface_number"] + 1
                else:
                    sn_op = ns - 1
                input_data["surface_number"] = min(sn_op, ns - 1)

            prob.add_operand(
                operand_type=op["type"],
                target=op["target"],
                weight=op["weight"],
                input_data=input_data,
            )

        if include_mfg and mfg_surfaces:
            for si, is_glass in mfg_surfaces:
                threshold = min_edge if is_glass else 0.1
                prob.add_operand(
                    operand_type="edge_thickness",
                    min_val=threshold,
                    weight=mfg_weight,
                    input_data={"optic": lens, "surface_number": si},
                )

        return prob

    def _get_mfg_surfaces(self, lens, ns: int) -> list[tuple[int, bool]]:
        """Return list of (internal_surface_index, is_glass) for manufacturability checks."""
        result = []
        for si in range(1, ns - 1):
            surf = lens.surfaces.surfaces[si]
            mat = getattr(surf, "material_post", None)
            mat_name = getattr(mat, "name", str(mat)) if mat else "air"
            is_glass = mat_name.lower() not in ("air", "none", "")
            result.append((si, is_glass))
        return result

    def _check_edge_violations(self, lens, mfg_surfaces: list[tuple[int, bool]],
                               min_edge: float) -> list[dict]:
        """Check edge thickness violations. Returns list of violation dicts."""
        from optiland.optimization.operand.lens import LensOperand
        violations = []
        for si, is_glass in mfg_surfaces:
            threshold = min_edge if is_glass else 0.1
            try:
                et = LensOperand.edge_thickness(lens, si)
                if et < threshold:
                    violations.append({
                        "surface": si - 1,  # back to user indexing
                        "edge_thickness": float(et),
                        "min_required": threshold,
                        "type": "glass" if is_glass else "air",
                    })
            except Exception:
                pass
        return violations


class OptilandGlassExpert(BaseTool):
    """Categorical glass material optimization."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "optiland_glass_expert"

    def description(self) -> str:
        return (
            "Run glass substitution optimization using DifferentialEvolution "
            "to find optimal glass combinations from the catalog."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string"},
                "surface_numbers": {
                    "type": "array", "items": {"type": "integer"},
                    "description": "Surface numbers with glass elements to optimize",
                },
                "operands": {
                    "type": "array",
                    "description": "Optimization targets (same format as optiland_optimize)",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string"},
                            "target": {"type": "number"},
                            "weight": {"type": "number"},
                            "input_data": {"type": "object"},
                        },
                        "required": ["type", "target", "weight"],
                    },
                },
                "generations": {"type": "integer", "default": 100},
            },
            "required": ["design", "surface_numbers", "operands"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = _get_lens(self.session, kwargs["design"])
            from optiland.optimization import OptimizationProblem

            prob = OptimizationProblem()

            for sn in kwargs["surface_numbers"]:
                prob.add_variable(lens, "glass", surface_number=sn)

            ns = len(lens.surfaces.surfaces)
            ray_operands = {"rms_spot_size", "OPD_difference", "real_x_intercept",
                            "real_y_intercept", "real_z_intercept",
                            "real_x_intercept_lcs", "real_y_intercept_lcs",
                            "real_z_intercept_lcs", "real_L", "real_M", "real_N"}
            for op in kwargs["operands"]:
                input_data = op.get("input_data", {})
                input_data["optic"] = lens
                if op["type"] in ray_operands:
                    input_data.setdefault("Hx", 0.0)
                    input_data.setdefault("Hy", 0.0)
                    input_data.setdefault("wavelength", lens.wavelengths.primary_wavelength.value)
                    input_data.setdefault("num_rays", 6)
                surface_operands = {"rms_spot_size", "real_x_intercept", "real_y_intercept",
                                    "real_z_intercept", "real_x_intercept_lcs",
                                    "real_y_intercept_lcs", "real_z_intercept_lcs",
                                    "real_L", "real_M", "real_N", "edge_thickness", "clearance"}
                if op["type"] in surface_operands:
                    if "surface_number" in input_data:
                        sn_op = input_data["surface_number"] + 1
                    else:
                        sn_op = ns - 1
                    input_data["surface_number"] = min(sn_op, ns - 1)

                prob.add_operand(
                    operand_type=op["type"],
                    target=op["target"],
                    weight=op["weight"],
                    input_data=input_data,
                )

            initial_merit = prob.rss()

            from optiland.optimization import GlassExpert
            optimizer = GlassExpert(prob)
            gens = kwargs.get("generations", 100)
            optimizer.optimize(method="differential_evolution", maxiter=gens)

            final_merit = prob.rss()
            self.session.designs.store(kwargs["design"], lens, domain="optiland")

            improvement = (1.0 - final_merit / initial_merit) * 100 if initial_merit > 0 else 0
            return ToolResult.ok(
                f"Glass optimization of '{kwargs['design']}': "
                f"merit {initial_merit:.2f} → {final_merit:.2f} ({improvement:.1f}% improvement).",
                data={
                    "initial_merit": round(float(initial_merit), 4),
                    "final_merit": round(float(final_merit), 4),
                    "improvement_pct": round(improvement, 1),
                },
            )
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def get_optiland_tools(session: SessionState) -> list[BaseTool]:
    """Return all Optiland tools."""
    return [
        OptilandCreateLens(session),
        OptilandLoadSample(session),
        OptilandSystemInfo(session),
        OptilandParaxialData(session),
        OptilandModifySurface(session),
        OptilandAddSurface(session),
        OptilandSpotDiagram(session),
        OptilandRayFan(session),
        OptilandPSF(session),
        OptilandMTF(session),
        OptilandThroughFocusMTF(session),
        OptilandWavefront(session),
        OptilandZernikeOPD(session),
        OptilandSeidelAberrations(session),
        OptilandEncircledEnergy(session),
        OptilandDistortion(session),
        OptilandFieldCurvature(session),
        OptilandRmsSpotVsField(session),
        OptilandDraw(session),
        OptilandOptimize(session),
        OptilandGlassExpert(session),
    ]
