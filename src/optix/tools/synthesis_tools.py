"""Lens synthesis tools — first-principles design generation.

Provides tools for the full synthesis pipeline: requirements analysis,
power distribution, glass selection, thick lens conversion, rescaling,
end-to-end synthesis, and validation against known forms.
"""

from __future__ import annotations

import math
from typing import Any

from optix.tools.base import BaseTool, ToolResult
from optix.state.session import SessionState


class SynthesisAnalyzeRequirements(BaseTool):
    """Parse user specs into derived optical quantities."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "synthesis_analyze_requirements"

    def description(self) -> str:
        return (
            "Analyze lens design requirements and compute derived quantities: "
            "entrance pupil diameter, image height, Lagrange invariant, "
            "complexity class, and suggested topology."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "efl": {"type": "number", "description": "Effective focal length in mm"},
                "fno": {"type": "number", "description": "F-number"},
                "num_elements": {"type": "integer", "description": "Number of lens elements"},
                "half_field_deg": {"type": "number", "description": "Half field of view in degrees"},
                "wavelengths": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Wavelengths in micrometers (default: visible F,d,C)",
                },
            },
            "required": ["efl", "fno", "num_elements", "half_field_deg"],
        }

    def execute(self, **kwargs) -> ToolResult:
        from optix.synthesis.thin_lens import suggest_topology
        from optix.synthesis.forms_library import match_form

        efl = kwargs["efl"]
        fno = kwargs["fno"]
        n_elem = kwargs["num_elements"]
        hfov = kwargs["half_field_deg"]
        wavelengths = kwargs.get("wavelengths", [0.4861, 0.5876, 0.6563])

        epd = efl / fno
        image_height = efl * math.tan(math.radians(hfov))
        lagrange = 0.5 * epd * math.tan(math.radians(hfov))

        if fno <= 2.0 and hfov >= 20:
            complexity = "high"
        elif fno <= 2.8 or hfov >= 25:
            complexity = "moderate"
        else:
            complexity = "low"

        topology = suggest_topology(n_elem, fno, hfov)
        achromatism = len(wavelengths) > 1

        form_matches = match_form(n_elem, fno, hfov)
        best_forms = form_matches[:3]

        data = {
            "aperture_diameter": round(epd, 2),
            "image_height": round(image_height, 2),
            "lagrange_invariant": round(lagrange, 4),
            "complexity_class": complexity,
            "suggested_topology": topology,
            "achromatism_needed": achromatism,
            "wavelengths": wavelengths,
            "matching_forms": [
                {"form": name, "confidence": round(conf, 3)}
                for name, conf in best_forms
            ],
        }

        summary = (
            f"Requirements analysis: EPD={epd:.1f}mm, "
            f"image_height={image_height:.1f}mm, "
            f"complexity={complexity}, topology={topology}. "
            f"Best matching forms: {', '.join(f'{n} ({c:.0%})' for n, c in best_forms)}"
        )

        return ToolResult.ok(summary, data=data)


class SynthesisDistributePower(BaseTool):
    """Compute element powers via constrained optimization."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "synthesis_distribute_power"

    def description(self) -> str:
        return (
            "Compute element powers satisfying focal length, Petzval sum, "
            "and achromatism constraints. Uses constrained optimization."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "efl": {"type": "number", "description": "Target EFL in mm"},
                "num_elements": {"type": "integer", "description": "Number of elements"},
                "topology": {"type": "string", "description": "Power sign string (e.g., '+-+')"},
                "v_numbers": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Abbe V-numbers per element (optional)",
                },
                "n_indices": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Refractive indices per element (optional)",
                },
                "total_track_ratio": {
                    "type": "number", "description": "Total track / EFL ratio (default: 1.2)",
                },
                "back_focal_ratio": {
                    "type": "number", "description": "Back focal / EFL ratio (optional)",
                },
            },
            "required": ["efl", "num_elements", "topology"],
        }

    def execute(self, **kwargs) -> ToolResult:
        from optix.synthesis.thin_lens import distribute_power

        efl = kwargs["efl"]
        total_power = 1.0 / efl
        n_elem = kwargs["num_elements"]
        topology = kwargs["topology"]
        v_numbers = kwargs.get("v_numbers")
        n_indices = kwargs.get("n_indices")
        tt_ratio = kwargs.get("total_track_ratio", 1.2)
        bf_ratio = kwargs.get("back_focal_ratio")

        total_track_target = efl * tt_ratio
        back_focal_target = efl * bf_ratio if bf_ratio else None

        try:
            result = distribute_power(
                total_power=total_power,
                num_elements=n_elem,
                topology=topology,
                v_numbers=v_numbers,
                n_indices=n_indices,
                total_track_target=total_track_target,
                back_focal_target=back_focal_target,
            )
        except Exception as e:
            return ToolResult.fail(f"Power distribution failed: {e}")

        data = {
            "powers": [round(p, 6) for p in result.powers],
            "spacings": [round(s, 2) for s in result.spacings],
            "petzval_sum": round(result.petzval_sum, 6),
            "chromatic_residual": round(result.chromatic_residual, 6),
            "total_track": round(result.total_track, 2),
            "back_focal": round(result.back_focal, 2),
        }

        powers_str = ", ".join(f"{p:+.4f}" for p in result.powers)
        summary = (
            f"Power distribution ({topology}): [{powers_str}] 1/mm. "
            f"Petzval={result.petzval_sum:.5f}, "
            f"chromatic={result.chromatic_residual:.5f}, "
            f"total_track={result.total_track:.1f}mm"
        )

        return ToolResult.ok(summary, data=data)


class SynthesisSelectGlasses(BaseTool):
    """Select glass types for chromatic correction."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "synthesis_select_glasses"

    def description(self) -> str:
        return (
            "Select glass materials from catalog to satisfy chromatic "
            "correction. Picks crown for positive and flint for negative elements."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "powers": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Element powers (1/mm)",
                },
                "topology": {
                    "type": "string",
                    "description": "Power sign topology (optional, inferred from powers)",
                },
                "catalog": {
                    "type": "string", "default": "schott",
                    "description": "Glass catalog",
                },
            },
            "required": ["powers"],
        }

    def execute(self, **kwargs) -> ToolResult:
        from optix.synthesis.glass_selection import select_glasses

        powers = kwargs["powers"]
        topology = kwargs.get("topology")
        catalog = kwargs.get("catalog", "schott")

        try:
            result = select_glasses(powers, topology=topology, catalog=catalog)
        except Exception as e:
            return ToolResult.fail(f"Glass selection failed: {e}")

        data = {
            "glasses": result.glasses,
            "indices": result.indices,
            "v_numbers": result.v_numbers,
            "chromatic_residual": round(result.chromatic_residual, 6),
        }

        glasses_str = " / ".join(result.glasses)
        summary = (
            f"Selected glasses: {glasses_str}. "
            f"Chromatic residual: {result.chromatic_residual:.6f}"
        )

        return ToolResult.ok(summary, data=data)


class SynthesisToThickLens(BaseTool):
    """Convert thin-lens solution to real surface prescription."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "synthesis_to_thick_lens"

    def description(self) -> str:
        return (
            "Convert thin-lens powers to a real surface prescription with "
            "radii, thicknesses, and optimal bending for minimum aberration."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "powers": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Element powers (1/mm)",
                },
                "glasses": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Glass names per element",
                },
                "indices": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Refractive indices per element",
                },
                "spacings": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Air gaps between elements (mm)",
                },
                "aperture_diameter": {
                    "type": "number",
                    "description": "Clear aperture diameter (mm)",
                },
                "stop_element": {
                    "type": "integer",
                    "description": "Element index (0-based) for the aperture stop",
                },
            },
            "required": ["powers", "glasses", "indices", "spacings", "aperture_diameter"],
        }

    def execute(self, **kwargs) -> ToolResult:
        from optix.synthesis.thick_lens import to_thick_lens

        try:
            result = to_thick_lens(
                powers=kwargs["powers"],
                glasses=kwargs["glasses"],
                indices=kwargs["indices"],
                spacings=kwargs["spacings"],
                aperture_diameter=kwargs["aperture_diameter"],
                stop_element=kwargs.get("stop_element"),
            )
        except Exception as e:
            return ToolResult.fail(f"Thick lens conversion failed: {e}")

        surfaces_data = []
        for s in result.surfaces:
            sd = {
                "radius": s.radius,
                "thickness": s.thickness,
                "material": s.material,
                "is_stop": s.is_stop,
            }
            if s.conic != 0.0:
                sd["conic"] = s.conic
            surfaces_data.append(sd)

        data = {
            "surfaces": surfaces_data,
            "efl_computed": round(result.efl_computed, 2),
            "num_surfaces": len(result.surfaces),
        }

        summary = (
            f"Thick lens: {len(result.surfaces)} surfaces, "
            f"EFL={result.efl_computed:.2f}mm"
        )

        return ToolResult.ok(summary, data=data)


class SynthesisRescale(BaseTool):
    """Rescale an existing prescription to new EFL/FNO targets."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "synthesis_rescale"

    def description(self) -> str:
        return (
            "Rescale an existing lens prescription to a new EFL. "
            "All radii, thicknesses, and spacings are scaled proportionally."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "design": {"type": "string", "description": "Name of the design to rescale"},
                "new_efl": {"type": "number", "description": "Target EFL in mm"},
                "new_name": {"type": "string", "description": "Name for the rescaled design"},
            },
            "required": ["design", "new_efl", "new_name"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            lens = self.session.designs.get_obj(kwargs["design"], expected_domain="optiland")
        except Exception as e:
            return ToolResult.fail(str(e))

        try:
            import copy
            new_lens = copy.deepcopy(lens)
            new_name = kwargs["new_name"]

            current_efl = 50.0
            try:
                from optiland.analysis import ParaxialAnalysis
                pa = ParaxialAnalysis(lens)
                current_efl = pa.EFL()
            except Exception:
                pass

            scale = kwargs["new_efl"] / current_efl

            for surf in new_lens.surfaces.surfaces:
                if hasattr(surf, 'geometry') and hasattr(surf.geometry, 'radius'):
                    if abs(surf.geometry.radius) < 1e15:
                        surf.geometry.radius *= scale
                if hasattr(surf, 'geometry') and hasattr(surf.geometry, 'thickness'):
                    surf.geometry.thickness *= scale

            self.session.designs.store(new_name, new_lens, domain="optiland")

            return ToolResult.ok(
                f"Rescaled '{kwargs['design']}' → '{new_name}' "
                f"(EFL {current_efl:.1f} → {kwargs['new_efl']:.1f}mm, "
                f"scale={scale:.3f})",
                data={"scale_factor": scale, "old_efl": current_efl, "new_efl": kwargs["new_efl"]},
            )
        except Exception as e:
            return ToolResult.fail(f"Rescale failed: {e}")


class SynthesisFull(BaseTool):
    """End-to-end lens synthesis from specs."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "synthesis_full"

    def description(self) -> str:
        return (
            "End-to-end lens synthesis: specs → power distribution → glass "
            "selection → thick lens → Optiland lens. Returns a complete "
            "prescription ready for analysis and optimization."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name for the synthesized design"},
                "efl": {"type": "number", "description": "Effective focal length in mm"},
                "fno": {"type": "number", "description": "F-number"},
                "num_elements": {"type": "integer", "description": "Number of lens elements"},
                "half_field_deg": {"type": "number", "description": "Half field of view in degrees"},
                "wavelengths": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Wavelengths in micrometers (default: visible F,d,C)",
                },
                "topology": {
                    "type": "string",
                    "description": "Power sign string (optional, auto-selected if omitted)",
                },
                "glass_catalog": {"type": "string", "default": "schott"},
            },
            "required": ["name", "efl", "fno", "num_elements", "half_field_deg"],
        }

    def execute(self, **kwargs) -> ToolResult:
        from optix.synthesis.thin_lens import suggest_topology, distribute_power
        from optix.synthesis.glass_selection import select_glasses
        from optix.synthesis.thick_lens import to_thick_lens

        design_name = kwargs["name"]
        efl = kwargs["efl"]
        fno = kwargs["fno"]
        n_elem = kwargs["num_elements"]
        hfov = kwargs["half_field_deg"]
        wavelengths = kwargs.get("wavelengths", [0.4861, 0.5876, 0.6563])
        topology = kwargs.get("topology") or suggest_topology(n_elem, fno, hfov)

        epd = efl / fno
        total_power = 1.0 / efl

        # Step 1: Power distribution
        try:
            power_result = distribute_power(
                total_power=total_power,
                num_elements=n_elem,
                topology=topology,
                total_track_target=efl * 1.2,
            )
        except Exception as e:
            return ToolResult.fail(f"Power distribution failed: {e}")

        # Step 2: Glass selection
        try:
            glass_result = select_glasses(
                powers=power_result.powers,
                topology=topology,
            )
        except Exception as e:
            return ToolResult.fail(f"Glass selection failed: {e}")

        # Step 3: Thick lens conversion
        try:
            thick_result = to_thick_lens(
                powers=power_result.powers,
                glasses=glass_result.glasses,
                indices=glass_result.indices,
                spacings=power_result.spacings,
                aperture_diameter=epd,
            )
        except Exception as e:
            return ToolResult.fail(f"Thick lens conversion failed: {e}")

        # Step 4: Create Optiland lens
        try:
            from optiland.optic import Optic

            lens = Optic()

            # S0 = object surface (flat, object at infinity)
            lens.add_surface(
                index=0,
                radius=float("inf"),
                thickness=float("inf"),
                material="air",
            )

            stop_surface_idx = None
            num_surf = len(thick_result.surfaces)
            for i, surf in enumerate(thick_result.surfaces):
                radius = surf.radius if abs(surf.radius) < 1e15 else float("inf")
                material = surf.material if surf.material else "air"
                lens.add_surface(
                    index=i + 1,
                    radius=radius,
                    thickness=surf.thickness,
                    material=material,
                    conic=surf.conic,
                )
                if surf.is_stop:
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

            lens.set_aperture(aperture_type="EPD", value=epd)

            lens.set_field_type("angle")
            lens.add_field(y=0.0)
            if hfov > 5:
                lens.add_field(y=hfov * 0.7)
            lens.add_field(y=hfov)

            for i, wl in enumerate(wavelengths):
                lens.add_wavelength(value=wl, is_primary=(i == len(wavelengths) // 2))

            self.session.designs.store(design_name, lens, domain="optiland")

        except ImportError:
            # No Optiland — store the prescription data instead
            prescription = {
                "surfaces": [
                    {
                        "radius": s.radius,
                        "thickness": s.thickness,
                        "material": s.material,
                        "is_stop": s.is_stop,
                        "conic": s.conic,
                    }
                    for s in thick_result.surfaces
                ],
                "efl": thick_result.efl_computed,
                "fno": fno,
                "topology": topology,
                "glasses": glass_result.glasses,
            }
            self.session.designs.store(design_name, prescription, domain="prescription")

        except Exception as e:
            return ToolResult.fail(f"Optiland lens creation failed: {e}")

        glasses_str = " / ".join(glass_result.glasses)
        powers_str = ", ".join(f"{p:+.4f}" for p in power_result.powers)

        data = {
            "topology": topology,
            "powers": [round(p, 6) for p in power_result.powers],
            "spacings": [round(s, 2) for s in power_result.spacings],
            "glasses": glass_result.glasses,
            "indices": glass_result.indices,
            "v_numbers": glass_result.v_numbers,
            "num_surfaces": len(thick_result.surfaces),
            "efl_computed": round(thick_result.efl_computed, 2),
            "petzval_sum": round(power_result.petzval_sum, 6),
            "chromatic_residual": round(glass_result.chromatic_residual, 6),
        }

        summary = (
            f"Synthesized {n_elem}-element lens '{design_name}':\n"
            f"  Topology: {topology}\n"
            f"  Powers: [{powers_str}] 1/mm\n"
            f"  Glasses: {glasses_str}\n"
            f"  EFL: {thick_result.efl_computed:.2f}mm (target: {efl}mm)\n"
            f"  Petzval sum: {power_result.petzval_sum:.5f}\n"
            f"  Chromatic residual: {glass_result.chromatic_residual:.6f}\n"
            f"  Ready for analysis and optimization."
        )

        return ToolResult.ok(summary, data=data)


class SynthesisValidateVsForm(BaseTool):
    """Compare synthesized design against a known classical form."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "synthesis_validate_vs_form"

    def description(self) -> str:
        return (
            "Compare a synthesized lens against a known design form from "
            "the catalog. Reports EFL error, power correlation, topology "
            "match, glass family similarity, and Petzval sum comparison."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "powers": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Synthesized element powers (1/mm)",
                },
                "glasses": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Synthesized glass names",
                },
                "indices": {
                    "type": "array", "items": {"type": "number"},
                    "description": "Synthesized refractive indices",
                },
                "efl": {"type": "number", "description": "Synthesized EFL in mm"},
                "fno": {"type": "number", "description": "Synthesized FNO"},
                "form_name": {
                    "type": "string",
                    "description": "Known form to compare against (e.g., 'cooke_triplet', 'tessar')",
                },
            },
            "required": ["powers", "glasses", "indices", "efl", "fno", "form_name"],
        }

    def execute(self, **kwargs) -> ToolResult:
        from optix.synthesis.validation import validate_against_form

        try:
            metrics = validate_against_form(
                synth_powers=kwargs["powers"],
                synth_glasses=kwargs["glasses"],
                synth_indices=kwargs["indices"],
                synth_efl=kwargs["efl"],
                synth_fno=kwargs["fno"],
                form_name=kwargs["form_name"],
            )
        except Exception as e:
            return ToolResult.fail(f"Validation failed: {e}")

        data = {
            "form_name": metrics.form_name,
            "efl_error_pct": round(metrics.efl_error_pct, 2),
            "fno_error_pct": round(metrics.fno_error_pct, 2),
            "power_correlation": round(metrics.power_correlation, 3),
            "topology_match": metrics.topology_match,
            "glass_family_matches": metrics.glass_family_matches,
            "glass_family_total": metrics.glass_family_total,
            "petzval_synth": round(metrics.petzval_sum_synth, 6),
            "petzval_ref": round(metrics.petzval_sum_ref, 6),
            "all_pass": metrics.all_pass,
        }

        return ToolResult.ok(metrics.summary(), data=data)


def get_synthesis_tools(session: SessionState) -> list[BaseTool]:
    """Return all synthesis tools."""
    return [
        SynthesisAnalyzeRequirements(session),
        SynthesisDistributePower(session),
        SynthesisSelectGlasses(session),
        SynthesisToThickLens(session),
        SynthesisRescale(session),
        SynthesisFull(session),
        SynthesisValidateVsForm(session),
    ]
