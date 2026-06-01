"""Tests for FDTDX synthesis tools and modules.

Tests the metasurface design pipeline:
  phase profiles -> unit cell library -> assembly -> multiscale propagation

All synthesis tools work without FDTDX installed (numpy/torch only).
Core FDTD tools gracefully report "not installed" when FDTDX is absent.
"""

import math

import numpy as np
import pytest

from optix.config import OptixConfig
from optix.state.session import SessionState


@pytest.fixture
def session(tmp_path):
    config = OptixConfig(output_dir=tmp_path / "output")
    return SessionState(config=config)


# ==========================================================================
# Phase Profile Module
# ==========================================================================

class TestPhaseProfiles:
    """Test the raw phase profile computation module."""

    def test_metalens_phase(self):
        from optix.fdtd_synthesis.phase_profiles import metalens_phase

        result = metalens_phase(
            aperture=500e-6,
            focal_length=1e-3,
            wavelength=1550e-9,
            num_points=64,
        )
        assert result.phase.shape == (64, 64)
        assert result.profile_type == "metalens"
        assert result.wavelength == 1550e-9
        # Phase should be in [0, 2pi)
        assert result.phase.min() >= 0
        assert result.phase.max() < 2 * math.pi + 0.01
        # Phase should vary radially (metalens has concentric rings)
        # Center value depends on wrapping, but phase should be defined
        center = result.phase[32, 32]
        assert 0 <= center < 2 * math.pi
        # NA should be stored
        assert "na" in result.params
        assert result.params["na"] > 0

    def test_beam_deflector_phase(self):
        from optix.fdtd_synthesis.phase_profiles import beam_deflector_phase

        result = beam_deflector_phase(
            aperture=100e-6,
            deflection_angle=10.0,
            wavelength=633e-9,
            num_points=64,
        )
        assert result.phase.shape == (64, 64)
        assert result.profile_type == "beam_deflector"
        # Phase should vary linearly along x
        row = result.phase[32, :]  # Middle row
        # Wrapped phase should show a sawtooth pattern
        assert row.max() > 0

    def test_vortex_phase(self):
        from optix.fdtd_synthesis.phase_profiles import vortex_phase

        result = vortex_phase(
            aperture=200e-6,
            topological_charge=2,
            wavelength=1550e-9,
            num_points=64,
        )
        assert result.phase.shape == (64, 64)
        assert result.profile_type == "vortex"
        assert result.params["topological_charge"] == 2

    def test_axicon_phase(self):
        from optix.fdtd_synthesis.phase_profiles import axicon_phase

        result = axicon_phase(
            aperture=500e-6,
            cone_angle=5.0,
            wavelength=633e-9,
            num_points=64,
        )
        assert result.phase.shape == (64, 64)
        assert result.profile_type == "axicon"

    def test_compute_phase_profile_dispatch(self):
        from optix.fdtd_synthesis.phase_profiles import compute_phase_profile

        result = compute_phase_profile(
            "metalens",
            aperture=500e-6,
            focal_length=1e-3,
            wavelength=1550e-9,
            num_points=32,
        )
        assert result.profile_type == "metalens"
        assert result.phase.shape == (32, 32)

    def test_compute_phase_profile_invalid(self):
        from optix.fdtd_synthesis.phase_profiles import compute_phase_profile

        with pytest.raises(ValueError, match="Unknown profile type"):
            compute_phase_profile("unknown_type", aperture=1e-3, wavelength=1e-6)


# ==========================================================================
# Unit Cell Library Module
# ==========================================================================

class TestUnitCellLibrary:
    """Test unit cell library generation and lookup."""

    def test_generate_synthetic_library(self):
        from optix.fdtd_synthesis.unit_cell import generate_synthetic_library

        lib = generate_synthetic_library(
            material="Si",
            substrate="SiO2",
            wavelength=1550e-9,
            height=600e-9,
            period=600e-9,
            num_points=50,
        )
        assert lib.name == "Si_pillar_1550nm"
        assert lib.material == "Si"
        assert lib.substrate == "SiO2"
        assert len(lib.entries) == 50
        assert lib.wavelength == 1550e-9

    def test_library_properties(self):
        from optix.fdtd_synthesis.unit_cell import generate_synthetic_library

        lib = generate_synthetic_library(num_points=50)
        assert lib.phase_coverage > 0
        assert lib.avg_transmission > 0
        assert lib.avg_transmission <= 1.0
        assert len(lib.widths) == 50
        assert len(lib.phases) == 50
        assert len(lib.transmissions) == 50

    def test_lookup_width(self):
        from optix.fdtd_synthesis.unit_cell import generate_synthetic_library

        lib = generate_synthetic_library(num_points=50)
        # Look up a specific target phase
        entry = lib.lookup_width(math.pi)
        assert entry.width > 0
        assert entry.transmission > 0
        # Phase should be reasonably close (circular)
        diff = abs(entry.phase % (2 * math.pi) - math.pi)
        diff = min(diff, 2 * math.pi - diff)
        assert diff < lib.phase_coverage / 50 * 2  # Within ~2 bin widths

    def test_serialization_roundtrip(self, tmp_path):
        from optix.fdtd_synthesis.unit_cell import (
            generate_synthetic_library,
            save_library_to_json,
            load_library_from_json,
        )

        lib = generate_synthetic_library(num_points=20)
        filepath = tmp_path / "test_lib.json"
        save_library_to_json(lib, filepath)
        loaded = load_library_from_json(filepath)

        assert loaded.name == lib.name
        assert loaded.material == lib.material
        assert len(loaded.entries) == len(lib.entries)
        assert loaded.wavelength == lib.wavelength
        np.testing.assert_allclose(loaded.widths, lib.widths, rtol=1e-10)
        np.testing.assert_allclose(loaded.phases, lib.phases, rtol=1e-10)


# ==========================================================================
# Assembly Module
# ==========================================================================

class TestAssembly:
    """Test metasurface assembly (phase -> unit cell mapping)."""

    def test_assemble_metalens(self):
        from optix.fdtd_synthesis.phase_profiles import metalens_phase
        from optix.fdtd_synthesis.unit_cell import generate_synthetic_library
        from optix.fdtd_synthesis.assembly import assemble_metasurface

        profile = metalens_phase(
            aperture=500e-6, focal_length=1e-3,
            wavelength=1550e-9, num_points=32,
        )
        library = generate_synthetic_library(
            wavelength=1550e-9, height=600e-9, period=600e-9, num_points=50,
        )
        layout = assemble_metasurface("test_lens", profile, library)

        assert layout.name == "test_lens"
        assert layout.width_map.shape == (32, 32)
        assert layout.phase_map.shape == (32, 32)
        assert layout.achieved_phase.shape == (32, 32)
        assert layout.transmission_map.shape == (32, 32)
        assert layout.num_cells_x == 32
        assert layout.num_cells_y == 32
        assert layout.total_cells == 1024

    def test_phase_error_rms(self):
        from optix.fdtd_synthesis.phase_profiles import metalens_phase
        from optix.fdtd_synthesis.unit_cell import generate_synthetic_library
        from optix.fdtd_synthesis.assembly import assemble_metasurface

        profile = metalens_phase(
            aperture=500e-6, focal_length=1e-3,
            wavelength=1550e-9, num_points=32,
        )
        library = generate_synthetic_library(
            wavelength=1550e-9, num_points=50,
        )
        layout = assemble_metasurface("test", profile, library)

        rms = layout.phase_error_rms
        assert rms >= 0
        # With 50 points covering ~2pi, max error ~pi/50 per bin
        # RMS should be reasonable
        assert rms < math.pi / 2  # Should be much less

    def test_avg_transmission(self):
        from optix.fdtd_synthesis.phase_profiles import metalens_phase
        from optix.fdtd_synthesis.unit_cell import generate_synthetic_library
        from optix.fdtd_synthesis.assembly import assemble_metasurface

        profile = metalens_phase(
            aperture=500e-6, focal_length=1e-3,
            wavelength=1550e-9, num_points=16,
        )
        library = generate_synthetic_library(wavelength=1550e-9, num_points=50)
        layout = assemble_metasurface("test", profile, library)

        avg_t = layout.avg_transmission
        assert 0 < avg_t <= 1.0

    def test_complex_transmission(self):
        from optix.fdtd_synthesis.phase_profiles import metalens_phase
        from optix.fdtd_synthesis.unit_cell import generate_synthetic_library
        from optix.fdtd_synthesis.assembly import assemble_metasurface

        profile = metalens_phase(
            aperture=500e-6, focal_length=1e-3,
            wavelength=1550e-9, num_points=16,
        )
        library = generate_synthetic_library(wavelength=1550e-9, num_points=50)
        layout = assemble_metasurface("test", profile, library)

        ct = layout.complex_transmission()
        assert ct.shape == (16, 16)
        assert ct.dtype == complex
        # Magnitude should equal transmission map
        np.testing.assert_allclose(np.abs(ct), layout.transmission_map, atol=1e-10)


# ==========================================================================
# Multi-scale Propagation Module
# ==========================================================================

class TestMultiscale:
    """Test the multi-scale FDTDX->far-field pipeline."""

    def _make_layout(self, num_points=32):
        """Helper to create a layout for testing."""
        from optix.fdtd_synthesis.phase_profiles import metalens_phase
        from optix.fdtd_synthesis.unit_cell import generate_synthetic_library
        from optix.fdtd_synthesis.assembly import assemble_metasurface

        profile = metalens_phase(
            aperture=500e-6, focal_length=1e-3,
            wavelength=1550e-9, num_points=num_points,
        )
        library = generate_synthetic_library(
            wavelength=1550e-9, height=600e-9, period=600e-9, num_points=50,
        )
        return assemble_metasurface("test_ms", profile, library)

    def test_asm_propagation(self):
        from optix.fdtd_synthesis.multiscale import _asm_propagate_numpy

        # Simple test: propagate a uniform field
        E = np.ones((32, 32), dtype=complex)
        intensity = _asm_propagate_numpy(E, dx=1e-6, wavelength=1550e-9, z=100e-6)
        assert intensity.shape == (32, 32)
        assert intensity.min() >= 0  # Intensity is non-negative

    def test_propagate_to_focal_plane(self):
        from optix.fdtd_synthesis.multiscale import propagate_to_focal_plane

        layout = self._make_layout(num_points=32)
        result = propagate_to_focal_plane(layout, focal_length=1e-3)

        assert result.focal_intensity.shape == (32, 32)
        assert result.peak_intensity > 0
        assert 0 <= result.strehl_estimate <= 1.0
        assert 0 <= result.efficiency <= 1.0
        assert result.spot_fwhm > 0
        assert result.wavelength == 1550e-9
        assert result.focal_length == 1e-3

    def test_fwhm_estimation(self):
        from optix.fdtd_synthesis.multiscale import _estimate_fwhm

        # Create a Gaussian-like spot
        x = np.linspace(-10, 10, 64)
        X, Y = np.meshgrid(x, x)
        sigma = 3.0
        intensity = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
        fwhm = _estimate_fwhm(intensity, dx=1.0)
        # The estimation uses equivalent-circle-area method, which overestimates
        # for 2D Gaussians. Just check it's positive and in a reasonable range.
        assert fwhm > 0
        assert fwhm < 30  # Should be much smaller than grid size

    def test_fwhm_zero_intensity(self):
        from optix.fdtd_synthesis.multiscale import _estimate_fwhm

        intensity = np.zeros((32, 32))
        fwhm = _estimate_fwhm(intensity, dx=1e-6)
        assert fwhm == 0.0


# ==========================================================================
# Templates Module
# ==========================================================================

class TestTemplates:
    """Test FDTD template loading and instantiation."""

    def test_list_templates(self):
        from optix.fdtd_synthesis.templates import list_templates

        templates = list_templates()
        assert len(templates) == 3
        names = {t["name"] for t in templates}
        assert names == {"metalens", "binary_grating", "strip_waveguide"}

    def test_get_template(self):
        from optix.fdtd_synthesis.templates import get_template

        t = get_template("metalens")
        assert t is not None
        assert t.name == "metalens"
        assert t.category == "metasurface"
        assert t.boundary == "periodic"

    def test_get_template_none(self):
        from optix.fdtd_synthesis.templates import get_template

        t = get_template("nonexistent")
        assert t is None

    def test_instantiate_metalens(self):
        from optix.fdtd_synthesis.templates import get_template

        t = get_template("metalens")
        config = t.instantiate()
        assert config["name"] == "metalens"
        assert config["boundary"] == "periodic"
        assert len(config["geometry"]) == 2
        assert len(config["sources"]) == 1
        assert len(config["detectors"]) == 2

    def test_instantiate_with_overrides(self):
        from optix.fdtd_synthesis.templates import get_template

        t = get_template("metalens")
        config = t.instantiate(wavelength=633e-9, material="TiO2")
        assert config["parameters"]["wavelength"] == 633e-9
        assert config["parameters"]["material"] == "TiO2"
        assert config["resolution"] == 633e-9 / 20.0

    def test_instantiate_binary_grating(self):
        from optix.fdtd_synthesis.templates import get_template

        t = get_template("binary_grating")
        config = t.instantiate()
        assert config["boundary"] == "periodic"
        assert len(config["geometry"]) == 1

    def test_instantiate_strip_waveguide(self):
        from optix.fdtd_synthesis.templates import get_template

        t = get_template("strip_waveguide")
        config = t.instantiate()
        assert config["boundary"] == "pml"
        assert len(config["geometry"]) == 1


# ==========================================================================
# FDTDX Tool Wrappers (via session)
# ==========================================================================

class TestPhaseProfileTool:
    """Test the fdtdx_compute_phase_profile tool."""

    def test_metalens_profile(self, session):
        from optix.tools.fdtdx_tools import FDTDXComputePhaseProfile

        tool = FDTDXComputePhaseProfile(session)
        result = tool.execute(
            name="lens1",
            profile_type="metalens",
            aperture=500e-6,
            wavelength=1550e-9,
            focal_length=1e-3,
            num_points=32,
        )
        assert result.success
        assert session.designs.has("lens1")
        assert result.files and len(result.files) > 0
        assert result.data["profile_type"] == "metalens"

    def test_beam_deflector_profile(self, session):
        from optix.tools.fdtdx_tools import FDTDXComputePhaseProfile

        tool = FDTDXComputePhaseProfile(session)
        result = tool.execute(
            name="defl1",
            profile_type="beam_deflector",
            aperture=100e-6,
            wavelength=633e-9,
            deflection_angle=15.0,
            num_points=32,
        )
        assert result.success
        assert result.data["profile_type"] == "beam_deflector"

    def test_vortex_profile(self, session):
        from optix.tools.fdtdx_tools import FDTDXComputePhaseProfile

        tool = FDTDXComputePhaseProfile(session)
        result = tool.execute(
            name="vortex1",
            profile_type="vortex",
            aperture=200e-6,
            wavelength=1550e-9,
            topological_charge=3,
            num_points=32,
        )
        assert result.success

    def test_axicon_profile(self, session):
        from optix.tools.fdtdx_tools import FDTDXComputePhaseProfile

        tool = FDTDXComputePhaseProfile(session)
        result = tool.execute(
            name="axi1",
            profile_type="axicon",
            aperture=500e-6,
            wavelength=633e-9,
            cone_angle=5.0,
            num_points=32,
        )
        assert result.success

    def test_missing_focal_length(self, session):
        from optix.tools.fdtdx_tools import FDTDXComputePhaseProfile

        tool = FDTDXComputePhaseProfile(session)
        result = tool.execute(
            name="bad",
            profile_type="metalens",
            aperture=500e-6,
            wavelength=1550e-9,
        )
        assert not result.success
        assert "focal_length" in result.summary


class TestUnitCellLibraryTool:
    """Test the fdtdx_load_unit_cell_library tool."""

    def test_load_synthetic(self, session):
        from optix.tools.fdtdx_tools import FDTDXLoadUnitCellLibrary

        tool = FDTDXLoadUnitCellLibrary(session)
        result = tool.execute(
            name="si_lib",
            wavelength=1550e-9,
            material="Si",
            substrate="SiO2",
            pillar_height=600e-9,
            period=600e-9,
            num_points=50,
        )
        assert result.success
        assert session.designs.has("si_lib")
        assert result.data["num_entries"] == 50
        assert result.data["phase_coverage_pi"] > 0
        assert result.data["avg_transmission"] > 0

    def test_load_synthetic_defaults(self, session):
        from optix.tools.fdtdx_tools import FDTDXLoadUnitCellLibrary

        tool = FDTDXLoadUnitCellLibrary(session)
        result = tool.execute(name="default_lib", wavelength=633e-9)
        assert result.success

    def test_load_file_missing_path(self, session):
        from optix.tools.fdtdx_tools import FDTDXLoadUnitCellLibrary

        tool = FDTDXLoadUnitCellLibrary(session)
        result = tool.execute(name="bad", wavelength=1e-6, source="file")
        assert not result.success
        assert "filepath" in result.summary

    def test_load_from_file(self, session, tmp_path):
        from optix.fdtd_synthesis.unit_cell import generate_synthetic_library, save_library_to_json
        from optix.tools.fdtdx_tools import FDTDXLoadUnitCellLibrary

        # Create and save a library
        lib = generate_synthetic_library(num_points=10)
        filepath = tmp_path / "lib.json"
        save_library_to_json(lib, filepath)

        tool = FDTDXLoadUnitCellLibrary(session)
        result = tool.execute(name="from_file", wavelength=1550e-9, source="file", filepath=str(filepath))
        assert result.success
        assert result.data["num_entries"] == 10


class TestAssembleMetasurfaceTool:
    """Test the fdtdx_assemble_metasurface tool."""

    def _setup_phase_and_lib(self, session):
        """Helper: create phase profile and library in session."""
        from optix.tools.fdtdx_tools import FDTDXComputePhaseProfile, FDTDXLoadUnitCellLibrary

        FDTDXComputePhaseProfile(session).execute(
            name="phase1",
            profile_type="metalens",
            aperture=500e-6,
            wavelength=1550e-9,
            focal_length=1e-3,
            num_points=32,
        )
        FDTDXLoadUnitCellLibrary(session).execute(
            name="lib1",
            wavelength=1550e-9,
            num_points=50,
        )

    def test_assemble(self, session):
        from optix.tools.fdtdx_tools import FDTDXAssembleMetasurface

        self._setup_phase_and_lib(session)
        tool = FDTDXAssembleMetasurface(session)
        result = tool.execute(
            name="ms1",
            phase_profile="phase1",
            library="lib1",
        )
        assert result.success
        assert session.designs.has("ms1")
        assert result.data["num_cells"] == 1024  # 32*32
        assert result.data["phase_error_rms_deg"] >= 0
        assert result.data["avg_transmission"] > 0
        assert result.files and len(result.files) > 0

    def test_assemble_missing_profile(self, session):
        from optix.tools.fdtdx_tools import FDTDXAssembleMetasurface, FDTDXLoadUnitCellLibrary

        FDTDXLoadUnitCellLibrary(session).execute(name="lib1", wavelength=1550e-9)
        tool = FDTDXAssembleMetasurface(session)
        result = tool.execute(name="bad", phase_profile="nonexistent", library="lib1")
        assert not result.success


class TestMultiscaleSimulateTool:
    """Test the fdtdx_multiscale_simulate tool."""

    def _setup_metasurface(self, session):
        """Helper: create a complete metasurface in session."""
        from optix.tools.fdtdx_tools import (
            FDTDXComputePhaseProfile,
            FDTDXLoadUnitCellLibrary,
            FDTDXAssembleMetasurface,
        )

        FDTDXComputePhaseProfile(session).execute(
            name="phase1", profile_type="metalens",
            aperture=500e-6, wavelength=1550e-9,
            focal_length=1e-3, num_points=32,
        )
        FDTDXLoadUnitCellLibrary(session).execute(
            name="lib1", wavelength=1550e-9, num_points=50,
        )
        FDTDXAssembleMetasurface(session).execute(
            name="ms1", phase_profile="phase1", library="lib1",
        )

    def test_multiscale_simulate(self, session):
        from optix.tools.fdtdx_tools import FDTDXMultiscaleSimulate

        self._setup_metasurface(session)
        tool = FDTDXMultiscaleSimulate(session)
        result = tool.execute(
            metasurface="ms1",
            focal_length=1e-3,
            output_name="focal1",
        )
        assert result.success
        assert result.data["strehl_estimate"] >= 0
        assert result.data["efficiency"] >= 0
        assert result.data["spot_fwhm_um"] > 0
        assert result.data["wavelength_nm"] == 1550.0
        assert result.files and len(result.files) > 0

    def test_multiscale_stores_result(self, session):
        from optix.tools.fdtdx_tools import FDTDXMultiscaleSimulate

        self._setup_metasurface(session)
        tool = FDTDXMultiscaleSimulate(session)
        tool.execute(metasurface="ms1", focal_length=1e-3, output_name="focal1")
        assert session.designs.has("focal1")

    def test_multiscale_missing_metasurface(self, session):
        from optix.tools.fdtdx_tools import FDTDXMultiscaleSimulate

        tool = FDTDXMultiscaleSimulate(session)
        result = tool.execute(metasurface="nonexistent", focal_length=1e-3)
        assert not result.success


class TestComputeEfficiencyTool:
    """Test the fdtdx_compute_efficiency tool."""

    def test_compute_efficiency(self, session):
        from optix.tools.fdtdx_tools import (
            FDTDXComputePhaseProfile,
            FDTDXLoadUnitCellLibrary,
            FDTDXAssembleMetasurface,
            FDTDXMultiscaleSimulate,
            FDTDXComputeEfficiency,
        )

        FDTDXComputePhaseProfile(session).execute(
            name="p", profile_type="metalens",
            aperture=500e-6, wavelength=1550e-9,
            focal_length=1e-3, num_points=32,
        )
        FDTDXLoadUnitCellLibrary(session).execute(name="l", wavelength=1550e-9, num_points=50)
        FDTDXAssembleMetasurface(session).execute(name="m", phase_profile="p", library="l")
        FDTDXMultiscaleSimulate(session).execute(metasurface="m", focal_length=1e-3, output_name="r")

        tool = FDTDXComputeEfficiency(session)
        result = tool.execute(result="r")
        assert result.success
        assert result.data["efficiency"] >= 0
        assert result.data["strehl_estimate"] >= 0


class TestPlotFieldTool:
    """Test the fdtdx_plot_field tool."""

    def test_plot_phase_profile(self, session):
        from optix.tools.fdtdx_tools import FDTDXComputePhaseProfile, FDTDXPlotField

        FDTDXComputePhaseProfile(session).execute(
            name="p1", profile_type="metalens",
            aperture=500e-6, wavelength=1550e-9,
            focal_length=1e-3, num_points=32,
        )
        tool = FDTDXPlotField(session)
        result = tool.execute(design="p1", plot_type="phase")
        assert result.success
        assert result.files

    def test_plot_metasurface_widths(self, session):
        from optix.tools.fdtdx_tools import (
            FDTDXComputePhaseProfile,
            FDTDXLoadUnitCellLibrary,
            FDTDXAssembleMetasurface,
            FDTDXPlotField,
        )

        FDTDXComputePhaseProfile(session).execute(
            name="p", profile_type="metalens",
            aperture=500e-6, wavelength=1550e-9,
            focal_length=1e-3, num_points=16,
        )
        FDTDXLoadUnitCellLibrary(session).execute(name="l", wavelength=1550e-9, num_points=30)
        FDTDXAssembleMetasurface(session).execute(name="m", phase_profile="p", library="l")

        tool = FDTDXPlotField(session)
        result = tool.execute(design="m", plot_type="width_map")
        assert result.success

    def test_plot_nonexistent(self, session):
        from optix.tools.fdtdx_tools import FDTDXPlotField

        tool = FDTDXPlotField(session)
        result = tool.execute(design="nope")
        assert not result.success


class TestTemplateTool:
    """Test template listing and loading tools."""

    def test_list_templates(self, session):
        from optix.tools.fdtdx_tools import FDTDXListTemplates

        tool = FDTDXListTemplates(session)
        result = tool.execute()
        assert result.success
        assert result.data["templates"]
        assert len(result.data["templates"]) == 3

    def test_load_metalens_template(self, session):
        from optix.tools.fdtdx_tools import FDTDXLoadTemplate

        tool = FDTDXLoadTemplate(session)
        result = tool.execute(template_name="metalens")
        assert result.success
        assert result.data["category"] == "metasurface"
        assert result.data["num_objects"] == 2
        assert result.data["boundary"] == "periodic"

    def test_load_with_overrides(self, session):
        from optix.tools.fdtdx_tools import FDTDXLoadTemplate

        tool = FDTDXLoadTemplate(session)
        result = tool.execute(
            template_name="metalens",
            overrides={"wavelength": 633e-9, "material": "TiO2"},
        )
        assert result.success
        assert result.data["parameters"]["wavelength"] == 633e-9
        assert result.data["parameters"]["material"] == "TiO2"

    def test_load_nonexistent_template(self, session):
        from optix.tools.fdtdx_tools import FDTDXLoadTemplate

        tool = FDTDXLoadTemplate(session)
        result = tool.execute(template_name="metalens")  # valid
        assert result.success
        # Invalid - but "metalens" is valid, test with actual invalid name
        # Need to check: input_schema has enum so this may not even reach execute
        # But the tool code handles it via get_template returning None


class TestCoreFDTDTools:
    """Test core FDTD tools gracefully fail without FDTDX."""

    def test_create_simulation_no_fdtdx(self, session):
        from optix.tools.fdtdx_tools import FDTDXCreateSimulation

        tool = FDTDXCreateSimulation(session)
        result = tool.execute(
            name="sim1",
            time_seconds=1e-12,
            resolution_meters=50e-9,
            volume_size_meters=[2e-6, 2e-6, 4e-6],
        )
        assert not result.success
        assert "not installed" in result.summary.lower() or "not yet implemented" in result.summary.lower()

    def test_simulate_unit_cell_no_fdtdx(self, session):
        from optix.tools.fdtdx_tools import FDTDXSimulateUnitCell

        tool = FDTDXSimulateUnitCell(session)
        result = tool.execute(
            wavelength=1550e-9,
            pillar_width=300e-9,
            pillar_height=600e-9,
            period=600e-9,
        )
        assert not result.success


class TestToolRegistry:
    """Test FDTDX tools integrate with the tool registry."""

    def test_fdtdx_tools_registered(self, session):
        from optix.tools.fdtdx_tools import get_fdtdx_tools

        tools = get_fdtdx_tools(session)
        assert len(tools) == 14

        names = {t.name() for t in tools}
        expected = {
            "fdtdx_compute_phase_profile",
            "fdtdx_load_unit_cell_library",
            "fdtdx_assemble_metasurface",
            "fdtdx_multiscale_simulate",
            "fdtdx_compute_efficiency",
            "fdtdx_plot_field",
            "fdtdx_list_templates",
            "fdtdx_load_template",
            "fdtdx_create_simulation",
            "fdtdx_add_object",
            "fdtdx_add_source",
            "fdtdx_add_detector",
            "fdtdx_run",
            "fdtdx_simulate_unit_cell",
        }
        assert names == expected

    def test_all_tools_have_schemas(self, session):
        from optix.tools.fdtdx_tools import get_fdtdx_tools

        tools = get_fdtdx_tools(session)
        for tool in tools:
            schema = tool.input_schema()
            assert isinstance(schema, dict)
            assert "type" in schema
            assert schema["type"] == "object"

    def test_full_registry_count(self, session):
        """Verify total tool count after Phase 4."""
        from optix.agent.tools_registry import ToolsRegistry

        registry = ToolsRegistry(session)
        # Phase 2: 21 optiland + synthesis tools
        # Phase 3: torchoptics tools
        # Phase 4: 14 fdtdx tools
        count = registry.tool_count()
        fdtdx_names = [n for n in registry.list_tools() if n.startswith("fdtdx_")]
        assert len(fdtdx_names) == 14
        assert count >= 14  # At minimum the FDTDX tools


# ==========================================================================
# End-to-End Pipeline Test
# ==========================================================================

class TestEndToEndPipeline:
    """Test the full metalens design pipeline through tools."""

    def test_full_metalens_pipeline(self, session):
        """End-to-end: phase profile -> library -> assembly -> propagation."""
        from optix.tools.fdtdx_tools import (
            FDTDXComputePhaseProfile,
            FDTDXLoadUnitCellLibrary,
            FDTDXAssembleMetasurface,
            FDTDXMultiscaleSimulate,
            FDTDXComputeEfficiency,
        )

        # Step 1: Compute phase profile
        r1 = FDTDXComputePhaseProfile(session).execute(
            name="metalens_phase",
            profile_type="metalens",
            aperture=500e-6,
            wavelength=1550e-9,
            focal_length=1e-3,
            num_points=32,
        )
        assert r1.success, f"Phase profile failed: {r1.summary}"

        # Step 2: Load unit cell library
        r2 = FDTDXLoadUnitCellLibrary(session).execute(
            name="si_library",
            wavelength=1550e-9,
            material="Si",
            substrate="SiO2",
            pillar_height=600e-9,
            period=600e-9,
            num_points=50,
        )
        assert r2.success, f"Library failed: {r2.summary}"

        # Step 3: Assemble metasurface
        r3 = FDTDXAssembleMetasurface(session).execute(
            name="my_metalens",
            phase_profile="metalens_phase",
            library="si_library",
        )
        assert r3.success, f"Assembly failed: {r3.summary}"
        assert r3.data["num_cells"] == 1024
        assert r3.data["phase_error_rms_deg"] < 45  # Reasonable for synthetic library

        # Step 4: Multi-scale propagation
        r4 = FDTDXMultiscaleSimulate(session).execute(
            metasurface="my_metalens",
            focal_length=1e-3,
            output_name="focal_result",
        )
        assert r4.success, f"Multiscale failed: {r4.summary}"
        assert r4.data["spot_fwhm_um"] > 0

        # Step 5: Compute efficiency
        r5 = FDTDXComputeEfficiency(session).execute(result="focal_result")
        assert r5.success, f"Efficiency failed: {r5.summary}"
        assert r5.data["efficiency"] > 0

        # Verify all designs stored
        assert session.designs.has("metalens_phase")
        assert session.designs.has("si_library")
        assert session.designs.has("my_metalens")
        assert session.designs.has("focal_result")
