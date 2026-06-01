"""TorchOptics (Fourier/diffractive optics) tool wrappers.

Wraps TorchOptics v1.0.2 for scalar field creation, propagation,
system modeling, and inverse design.
"""

from __future__ import annotations

import math
from typing import Any

from optix.tools.base import BaseTool, ToolResult
from optix.state.session import SessionState


def _get_field(session: SessionState, name: str):
    return session.designs.get_obj(name, expected_domain="torchoptics_field")


def _get_system(session: SessionState, name: str):
    return session.designs.get_obj(name, expected_domain="torchoptics_system")


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

class TorchOpticsSetDefaults(BaseTool):
    """Set default wavelength and spacing for TorchOptics."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "torchoptics_set_defaults"

    def description(self) -> str:
        return (
            "Set default wavelength (meters) and grid spacing (meters) "
            "for all subsequent TorchOptics operations."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "wavelength": {"type": "number", "description": "Default wavelength in meters (e.g. 550e-9)"},
                "spacing": {"type": "number", "description": "Default grid spacing in meters (e.g. 1e-6)"},
            },
            "required": ["wavelength", "spacing"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import torchoptics
            torchoptics.set_default_wavelength(kwargs["wavelength"])
            torchoptics.set_default_spacing(kwargs["spacing"])
            return ToolResult.ok(
                f"Defaults set: wavelength={kwargs['wavelength']*1e9:.1f}nm, "
                f"spacing={kwargs['spacing']*1e6:.2f}um"
            )
        except ImportError:
            return ToolResult.fail("TorchOptics is not installed. Run: pip install torchoptics")
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Field Creation
# ---------------------------------------------------------------------------

class TorchOpticsCreateField(BaseTool):
    """Create an input optical field."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "torchoptics_create_field"

    def description(self) -> str:
        return (
            "Create an input optical field. Supported profiles: gaussian, "
            "plane_wave, laguerre_gaussian, hermite_gaussian. "
            "Uses default wavelength/spacing unless overridden."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name to store the field under"},
                "profile": {
                    "type": "string",
                    "enum": ["gaussian", "plane_wave", "laguerre_gaussian", "hermite_gaussian"],
                    "description": "Field profile type",
                },
                "shape": {
                    "type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2,
                    "description": "Grid size [Ny, Nx] (default: [256, 256])",
                },
                "wavelength": {"type": "number", "description": "Wavelength in meters (optional, uses default)"},
                "spacing": {"type": "number", "description": "Grid spacing in meters (optional, uses default)"},
                "waist_radius": {"type": "number", "description": "Gaussian beam waist radius in meters"},
                "theta": {"type": "number", "description": "Plane wave polar angle in radians"},
                "phi": {"type": "number", "description": "Plane wave azimuthal angle in radians"},
                "p": {"type": "integer", "description": "LG mode radial index"},
                "l": {"type": "integer", "description": "LG mode azimuthal index (topological charge)"},
                "m": {"type": "integer", "description": "HG mode x index"},
                "n": {"type": "integer", "description": "HG mode y index"},
            },
            "required": ["name", "profile"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import torch
            from torchoptics import Field
            from torchoptics import profiles

            field_name = kwargs["name"]
            profile = kwargs["profile"]
            shape = tuple(kwargs.get("shape", [256, 256]))
            wl = kwargs.get("wavelength")
            sp = kwargs.get("spacing")

            profile_kwargs: dict[str, Any] = {"shape": shape}
            if sp is not None:
                profile_kwargs["spacing"] = sp

            if profile == "gaussian":
                waist = kwargs.get("waist_radius", 50e-6)
                profile_kwargs["waist_radius"] = waist
                if wl is not None:
                    profile_kwargs["wavelength"] = wl
                data = profiles.gaussian(**profile_kwargs)

            elif profile == "plane_wave":
                theta = kwargs.get("theta", 0.0)
                phi = kwargs.get("phi", 0.0)
                profile_kwargs["theta"] = theta
                profile_kwargs["phi"] = phi
                if wl is not None:
                    profile_kwargs["wavelength"] = wl
                data = torch.exp(1j * profiles.plane_wave_phase(**profile_kwargs))

            elif profile == "laguerre_gaussian":
                p = kwargs.get("p", 0)
                l_idx = kwargs.get("l", 0)
                waist = kwargs.get("waist_radius", 50e-6)
                profile_kwargs["p"] = p
                profile_kwargs["l"] = l_idx
                profile_kwargs["waist_radius"] = waist
                if wl is not None:
                    profile_kwargs["wavelength"] = wl
                data = profiles.laguerre_gaussian(**profile_kwargs)

            elif profile == "hermite_gaussian":
                m = kwargs.get("m", 0)
                n = kwargs.get("n", 0)
                waist = kwargs.get("waist_radius", 50e-6)
                profile_kwargs["m"] = m
                profile_kwargs["n"] = n
                profile_kwargs["waist_radius"] = waist
                if wl is not None:
                    profile_kwargs["wavelength"] = wl
                data = profiles.hermite_gaussian(**profile_kwargs)
            else:
                return ToolResult.fail(f"Unknown profile: {profile}")

            field_kwargs: dict[str, Any] = {}
            if wl is not None:
                field_kwargs["wavelength"] = wl
            if sp is not None:
                field_kwargs["spacing"] = sp

            field = Field(data, **field_kwargs)
            self.session.designs.store(field_name, field, domain="torchoptics_field")

            power = field.power().item()
            return ToolResult.ok(
                f"Created {profile} field '{field_name}': shape={list(shape)}, power={power:.4f}",
                data={"shape": list(shape), "power": power, "profile": profile},
            )
        except ImportError:
            return ToolResult.fail("TorchOptics is not installed. Run: pip install torchoptics")
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# System Building
# ---------------------------------------------------------------------------

class TorchOpticsCreateSystem(BaseTool):
    """Create an optical system with ordered elements."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "torchoptics_create_system"

    def description(self) -> str:
        return (
            "Create an optical system with one or more elements. "
            "Elements are specified inline with type, position (z), and parameters."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name for the system"},
                "elements": {
                    "type": "array",
                    "description": "List of elements in the system",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {
                                "type": "string",
                                "enum": ["lens", "phase_modulator", "amplitude_modulator", "detector"],
                            },
                            "z": {"type": "number", "description": "Position along optical axis in meters"},
                            "shape": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                            "focal_length": {"type": "number", "description": "Focal length in meters (for lens)"},
                            "phase_data_key": {"type": "string", "description": "Name of stored field to use as phase (for phase_modulator)"},
                        },
                        "required": ["type", "z"],
                    },
                },
            },
            "required": ["name", "elements"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            from torchoptics import System
            from torchoptics.elements import Lens, PhaseModulator, AmplitudeModulator, Detector

            system_name = kwargs["name"]
            elem_list = []

            for elem_spec in kwargs["elements"]:
                etype = elem_spec["type"]
                z = elem_spec["z"]
                shape = tuple(elem_spec.get("shape", [256, 256]))

                if etype == "lens":
                    fl = elem_spec.get("focal_length", 0.01)
                    elem_list.append(Lens(shape=shape, focal_length=fl, z=z))

                elif etype == "phase_modulator":
                    phase_key = elem_spec.get("phase_data_key")
                    if phase_key:
                        phase_field = _get_field(self.session, phase_key)
                        import torch
                        phase_data = torch.angle(phase_field.forward(phase_field.data if hasattr(phase_field, 'data') else phase_field))
                        elem_list.append(PhaseModulator(phase=phase_data, z=z))
                    else:
                        import torch
                        phase = torch.zeros(shape)
                        elem_list.append(PhaseModulator(phase=phase, z=z))

                elif etype == "amplitude_modulator":
                    import torch
                    amp = torch.ones(shape)
                    elem_list.append(AmplitudeModulator(amplitude=amp, z=z))

                elif etype == "detector":
                    elem_list.append(Detector(shape=shape, z=z))

                else:
                    return ToolResult.fail(f"Unknown element type: {etype}")

            system = System(*elem_list)
            self.session.designs.store(system_name, system, domain="torchoptics_system")

            return ToolResult.ok(
                f"Created system '{system_name}' with {len(elem_list)} elements.",
                data={"num_elements": len(elem_list)},
            )
        except ImportError:
            return ToolResult.fail("TorchOptics is not installed. Run: pip install torchoptics")
        except Exception as e:
            return ToolResult.fail(str(e))


class TorchOpticsAddElement(BaseTool):
    """Add an element to an existing system."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "torchoptics_add_element"

    def description(self) -> str:
        return "Add an optical element (lens, phase modulator, etc.) to an existing system."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "system": {"type": "string", "description": "Name of the system"},
                "element_name": {"type": "string", "description": "Unique name for the element within the system"},
                "type": {"type": "string", "enum": ["lens", "phase_modulator", "amplitude_modulator", "detector"]},
                "z": {"type": "number", "description": "Position along optical axis in meters"},
                "shape": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                "focal_length": {"type": "number"},
            },
            "required": ["system", "element_name", "type", "z"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            system = _get_system(self.session, kwargs["system"])
            from torchoptics.elements import Lens, PhaseModulator, AmplitudeModulator, Detector
            import torch

            etype = kwargs["type"]
            z = kwargs["z"]
            shape = tuple(kwargs.get("shape", [256, 256]))
            elem_name = kwargs["element_name"]

            if etype == "lens":
                fl = kwargs.get("focal_length", 0.01)
                elem = Lens(shape=shape, focal_length=fl, z=z)
            elif etype == "phase_modulator":
                phase = torch.zeros(shape)
                elem = PhaseModulator(phase=phase, z=z)
            elif etype == "amplitude_modulator":
                amp = torch.ones(shape)
                elem = AmplitudeModulator(amplitude=amp, z=z)
            elif etype == "detector":
                elem = Detector(shape=shape, z=z)
            else:
                return ToolResult.fail(f"Unknown element type: {etype}")

            system.add_module(elem_name, elem)
            self.session.designs.store(kwargs["system"], system, domain="torchoptics_system")

            return ToolResult.ok(f"Added {etype} '{elem_name}' at z={z}m to system '{kwargs['system']}'.")
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Propagation & Measurement
# ---------------------------------------------------------------------------

class TorchOpticsPropagate(BaseTool):
    """Propagate a field through a system."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "torchoptics_propagate"

    def description(self) -> str:
        return (
            "Propagate an input field through a system to a specified z-plane. "
            "Returns the output field stored under a new name."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "field": {"type": "string", "description": "Input field name"},
                "system": {"type": "string", "description": "System name"},
                "output_z": {"type": "number", "description": "Z position to measure at (meters)"},
                "output_name": {"type": "string", "description": "Name for the output field"},
            },
            "required": ["field", "system", "output_z", "output_name"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            field = _get_field(self.session, kwargs["field"])
            system = _get_system(self.session, kwargs["system"])

            output = system.measure_at_z(field, z=kwargs["output_z"])
            self.session.designs.store(kwargs["output_name"], output, domain="torchoptics_field")

            power = output.power().item()
            centroid = output.centroid()
            cx = centroid[0].item() if hasattr(centroid[0], 'item') else float(centroid[0])
            cy = centroid[1].item() if hasattr(centroid[1], 'item') else float(centroid[1])

            return ToolResult.ok(
                f"Propagated '{kwargs['field']}' through '{kwargs['system']}' to z={kwargs['output_z']}m → "
                f"'{kwargs['output_name']}'. Power={power:.4f}, centroid=({cx:.2e}, {cy:.2e})m",
                data={"power": power, "centroid_x": cx, "centroid_y": cy},
            )
        except Exception as e:
            return ToolResult.fail(str(e))


class TorchOpticsMeasureAtZ(BaseTool):
    """Measure a field at a specific z position (free-space propagation)."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "torchoptics_measure_at_z"

    def description(self) -> str:
        return (
            "Propagate a field to a specific z-plane in free space (no system elements). "
            "Useful for measuring focal spots, far-field patterns, etc."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "field": {"type": "string", "description": "Input field name"},
                "z": {"type": "number", "description": "Z position in meters"},
                "output_name": {"type": "string", "description": "Name for the output field"},
            },
            "required": ["field", "z", "output_name"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            field = _get_field(self.session, kwargs["field"])
            output = field.propagate_to_z(kwargs["z"])
            self.session.designs.store(kwargs["output_name"], output, domain="torchoptics_field")

            power = output.power().item()
            return ToolResult.ok(
                f"Propagated '{kwargs['field']}' to z={kwargs['z']}m → '{kwargs['output_name']}'. Power={power:.4f}",
                data={"power": power},
            )
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

class TorchOpticsPlotField(BaseTool):
    """Plot field intensity and/or phase."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "torchoptics_plot_field"

    def description(self) -> str:
        return "Plot intensity and/or phase of a stored field. Saves to disk."

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "field": {"type": "string", "description": "Field name"},
                "plot_type": {
                    "type": "string",
                    "enum": ["intensity", "phase", "both"],
                    "default": "intensity",
                },
            },
            "required": ["field"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            field = _get_field(self.session, kwargs["field"])
            plot_type = kwargs.get("plot_type", "intensity")

            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import torch

            files = []

            if plot_type in ("intensity", "both"):
                fig, ax = plt.subplots(1, 1, figsize=(6, 5))
                intensity = field.intensity().detach().cpu().numpy()
                im = ax.imshow(intensity, cmap="hot")
                ax.set_title(f"Intensity: {kwargs['field']}")
                fig.colorbar(im, ax=ax)
                fp = self.session.results.save_figure(fig, f"intensity_{kwargs['field']}")
                files.append(fp)

            if plot_type in ("phase", "both"):
                fig, ax = plt.subplots(1, 1, figsize=(6, 5))
                data = field.data if hasattr(field, 'data') else field.forward()
                phase = torch.angle(data).detach().cpu().numpy()
                im = ax.imshow(phase, cmap="twilight", vmin=-3.1416, vmax=3.1416)
                ax.set_title(f"Phase: {kwargs['field']}")
                fig.colorbar(im, ax=ax, label="radians")
                fp = self.session.results.save_figure(fig, f"phase_{kwargs['field']}")
                files.append(fp)

            return ToolResult.ok(
                f"Plotted {plot_type} for '{kwargs['field']}'.", files=files
            )
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# DOE / Trainable Elements
# ---------------------------------------------------------------------------

class TorchOpticsCreateDOE(BaseTool):
    """Create a trainable diffractive optical element."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "torchoptics_create_doe"

    def description(self) -> str:
        return (
            "Create a trainable diffractive optical element (PhaseModulator with "
            "requires_grad=True). Can be optimized via inverse_design."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name for the DOE"},
                "shape": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                "z": {"type": "number", "description": "Position along optical axis in meters"},
                "init": {
                    "type": "string", "enum": ["zeros", "random", "lens"],
                    "default": "zeros", "description": "Phase initialization",
                },
                "focal_length": {"type": "number", "description": "Focal length for lens init (meters)"},
            },
            "required": ["name", "shape", "z"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import torch
            from torchoptics.elements import PhaseModulator

            shape = tuple(kwargs["shape"])
            z = kwargs["z"]
            init = kwargs.get("init", "zeros")

            if init == "zeros":
                phase = torch.zeros(shape, requires_grad=True)
            elif init == "random":
                phase = torch.randn(shape, requires_grad=True) * 0.1
            elif init == "lens":
                from torchoptics.profiles import lens_phase
                fl = kwargs.get("focal_length", 0.01)
                phase_data = lens_phase(shape=shape, focal_length=fl)
                phase = phase_data.clone().detach().requires_grad_(True)
            else:
                return ToolResult.fail(f"Unknown init: {init}")

            doe = PhaseModulator(phase=phase, z=z)
            self.session.designs.store(kwargs["name"], doe, domain="torchoptics_doe")

            return ToolResult.ok(
                f"Created trainable DOE '{kwargs['name']}': shape={list(shape)}, z={z}m, init={init}",
                data={"shape": list(shape), "z": z, "init": init},
            )
        except ImportError:
            return ToolResult.fail("TorchOptics is not installed.")
        except Exception as e:
            return ToolResult.fail(str(e))


class TorchOpticsInverseDesign(BaseTool):
    """Gradient-based inverse design of system elements."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "torchoptics_inverse_design"

    def description(self) -> str:
        return (
            "Run gradient-based inverse design on a system. Optimizes trainable "
            "elements (DOEs, phase modulators with requires_grad) to maximize "
            "a target metric at a measurement plane."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "field": {"type": "string", "description": "Input field name"},
                "system": {"type": "string", "description": "System name"},
                "target_z": {"type": "number", "description": "Target measurement plane z (meters)"},
                "objective": {
                    "type": "string",
                    "enum": ["maximize_peak", "maximize_power_in_spot", "minimize_spot_size"],
                    "default": "maximize_peak",
                },
                "spot_radius": {"type": "number", "description": "Spot radius for power-in-spot objective (meters)"},
                "num_iterations": {"type": "integer", "default": 100},
                "learning_rate": {"type": "number", "default": 0.01},
            },
            "required": ["field", "system", "target_z"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import torch

            field = _get_field(self.session, kwargs["field"])
            system = _get_system(self.session, kwargs["system"])
            target_z = kwargs["target_z"]
            objective = kwargs.get("objective", "maximize_peak")
            n_iter = kwargs.get("num_iterations", 100)
            lr = kwargs.get("learning_rate", 0.01)

            trainable_params = list(system.parameters())
            if not trainable_params:
                return ToolResult.fail("No trainable parameters in the system. Create DOEs with requires_grad=True.")

            optimizer = torch.optim.Adam(trainable_params, lr=lr)
            losses = []

            for i in range(n_iter):
                optimizer.zero_grad()

                output = system.measure_at_z(field, z=target_z)
                intensity = output.intensity()

                if objective == "maximize_peak":
                    loss = -intensity.max()
                elif objective == "maximize_power_in_spot":
                    spot_r = kwargs.get("spot_radius", 5e-6)
                    cx, cy = intensity.shape[-2] // 2, intensity.shape[-1] // 2
                    y_coords = torch.arange(intensity.shape[-2]) - cx
                    x_coords = torch.arange(intensity.shape[-1]) - cy
                    yy, xx = torch.meshgrid(y_coords, x_coords, indexing="ij")
                    from torchoptics import get_default_spacing
                    sp = get_default_spacing()
                    if hasattr(sp, '__len__'):
                        sp = sp[0]
                    r = torch.sqrt((yy * sp) ** 2 + (xx * sp) ** 2)
                    mask = (r < spot_r).float()
                    loss = -(intensity * mask).sum() / intensity.sum()
                elif objective == "minimize_spot_size":
                    loss = output.std().sum()
                else:
                    return ToolResult.fail(f"Unknown objective: {objective}")

                loss.backward()
                optimizer.step()
                losses.append(loss.item())

            initial_loss = losses[0]
            final_loss = losses[-1]
            improvement = (1.0 - final_loss / initial_loss) * 100 if abs(initial_loss) > 1e-15 else 0

            self.session.designs.store(kwargs["system"], system, domain="torchoptics_system")

            return ToolResult.ok(
                f"Inverse design complete: {n_iter} iterations, "
                f"loss {initial_loss:.6f} → {final_loss:.6f} ({improvement:.1f}% improvement).",
                data={
                    "initial_loss": initial_loss,
                    "final_loss": final_loss,
                    "improvement_pct": round(improvement, 1),
                    "num_iterations": n_iter,
                },
            )
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Zernike Analysis
# ---------------------------------------------------------------------------

class TorchOpticsComputeZernike(BaseTool):
    """Compute Zernike polynomial values on a grid."""

    def __init__(self, session: SessionState) -> None:
        self.session = session

    def name(self) -> str:
        return "torchoptics_compute_zernike"

    def description(self) -> str:
        return (
            "Compute a Zernike polynomial Z(n,m) on a grid. "
            "Can be used to create aberrated wavefronts or analyze field phase."
        )

    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name to store the Zernike field under"},
                "n": {"type": "integer", "description": "Zernike radial order"},
                "m": {"type": "integer", "description": "Zernike azimuthal order"},
                "radius": {"type": "number", "description": "Aperture radius in meters"},
                "shape": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                "coefficient": {"type": "number", "default": 1.0, "description": "Scaling coefficient (waves)"},
            },
            "required": ["name", "n", "m", "radius"],
        }

    def execute(self, **kwargs) -> ToolResult:
        try:
            import torch
            from torchoptics import Field
            from torchoptics.profiles import zernike

            shape = tuple(kwargs.get("shape", [256, 256]))
            n = kwargs["n"]
            m = kwargs["m"]
            radius = kwargs["radius"]
            coeff = kwargs.get("coefficient", 1.0)

            z_poly = zernike(shape=shape, n=n, m=m, radius=radius)
            phase = coeff * 2 * math.pi * z_poly
            data = torch.exp(1j * phase)

            field = Field(data)
            self.session.designs.store(kwargs["name"], field, domain="torchoptics_field")

            return ToolResult.ok(
                f"Created Zernike Z({n},{m}) field '{kwargs['name']}': "
                f"shape={list(shape)}, radius={radius}m, coeff={coeff} waves",
                data={"n": n, "m": m, "radius": radius, "coefficient": coeff},
            )
        except Exception as e:
            return ToolResult.fail(str(e))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def get_torchoptics_tools(session: SessionState) -> list[BaseTool]:
    """Return all TorchOptics tools."""
    return [
        TorchOpticsSetDefaults(session),
        TorchOpticsCreateField(session),
        TorchOpticsCreateSystem(session),
        TorchOpticsAddElement(session),
        TorchOpticsPropagate(session),
        TorchOpticsMeasureAtZ(session),
        TorchOpticsPlotField(session),
        TorchOpticsCreateDOE(session),
        TorchOpticsInverseDesign(session),
        TorchOpticsComputeZernike(session),
    ]
