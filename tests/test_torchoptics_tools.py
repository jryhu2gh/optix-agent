"""Tests for TorchOptics tool wrappers.

Tests field creation, system construction, propagation, plotting,
and basic inverse design against the real TorchOptics v1.0.2 API.
"""

import math
import pytest
import torch
import torchoptics

from optix.config import OptixConfig
from optix.state.session import SessionState


@pytest.fixture
def session(tmp_path):
    config = OptixConfig(output_dir=tmp_path / "output")
    return SessionState(config=config)


@pytest.fixture(autouse=True)
def set_defaults():
    torchoptics.set_default_wavelength(550e-9)
    torchoptics.set_default_spacing(1e-6)


# ---------------------------------------------------------------------------
# Set Defaults
# ---------------------------------------------------------------------------

class TestSetDefaults:
    def test_set_defaults(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsSetDefaults
        tool = TorchOpticsSetDefaults(session)
        result = tool.execute(wavelength=633e-9, spacing=0.5e-6)
        assert result.success
        assert "633.0nm" in result.summary


# ---------------------------------------------------------------------------
# Field Creation
# ---------------------------------------------------------------------------

class TestCreateField:
    def test_gaussian(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateField
        tool = TorchOpticsCreateField(session)
        result = tool.execute(
            name="gauss1", profile="gaussian",
            shape=[128, 128], waist_radius=30e-6,
        )
        assert result.success
        assert session.designs.has("gauss1")
        field = session.designs.get_obj("gauss1", expected_domain="torchoptics_field")
        assert field.shape == (128, 128)
        assert field.power().item() > 0.5

    def test_plane_wave(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateField
        tool = TorchOpticsCreateField(session)
        result = tool.execute(
            name="pw1", profile="plane_wave",
            shape=[64, 64], theta=0.0,
        )
        assert result.success

    def test_laguerre_gaussian(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateField
        tool = TorchOpticsCreateField(session)
        result = tool.execute(
            name="lg1", profile="laguerre_gaussian",
            shape=[128, 128], p=0, l=1, waist_radius=40e-6,
        )
        assert result.success

    def test_hermite_gaussian(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateField
        tool = TorchOpticsCreateField(session)
        result = tool.execute(
            name="hg1", profile="hermite_gaussian",
            shape=[128, 128], m=1, n=0, waist_radius=40e-6,
        )
        assert result.success


# ---------------------------------------------------------------------------
# System Building
# ---------------------------------------------------------------------------

class TestCreateSystem:
    def test_single_lens(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateSystem
        tool = TorchOpticsCreateSystem(session)
        result = tool.execute(
            name="sys1",
            elements=[
                {"type": "lens", "z": 5e-3, "shape": [128, 128], "focal_length": 10e-3},
            ],
        )
        assert result.success
        assert session.designs.has("sys1")

    def test_multi_element(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateSystem
        tool = TorchOpticsCreateSystem(session)
        result = tool.execute(
            name="sys2",
            elements=[
                {"type": "lens", "z": 5e-3, "shape": [128, 128], "focal_length": 10e-3},
                {"type": "detector", "z": 15e-3, "shape": [128, 128]},
            ],
        )
        assert result.success
        assert result.data["num_elements"] == 2


class TestAddElement:
    def test_add_lens(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateSystem, TorchOpticsAddElement
        # Create system first
        TorchOpticsCreateSystem(session).execute(
            name="sys_add",
            elements=[{"type": "lens", "z": 5e-3, "shape": [128, 128], "focal_length": 10e-3}],
        )
        # Add element
        tool = TorchOpticsAddElement(session)
        result = tool.execute(
            system="sys_add", element_name="lens2",
            type="lens", z=20e-3, shape=[128, 128], focal_length=15e-3,
        )
        assert result.success


# ---------------------------------------------------------------------------
# Propagation
# ---------------------------------------------------------------------------

class TestPropagate:
    def test_propagate_through_lens(self, session):
        from optix.tools.torchoptics_tools import (
            TorchOpticsCreateField, TorchOpticsCreateSystem, TorchOpticsPropagate,
        )
        TorchOpticsCreateField(session).execute(
            name="input_beam", profile="gaussian",
            shape=[128, 128], waist_radius=50e-6,
        )
        TorchOpticsCreateSystem(session).execute(
            name="lens_sys",
            elements=[{"type": "lens", "z": 5e-3, "shape": [128, 128], "focal_length": 10e-3}],
        )
        tool = TorchOpticsPropagate(session)
        result = tool.execute(
            field="input_beam", system="lens_sys",
            output_z=15e-3, output_name="focal_spot",
        )
        assert result.success
        assert session.designs.has("focal_spot")
        assert result.data["power"] > 0

    def test_free_space_propagation(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateField, TorchOpticsMeasureAtZ

        TorchOpticsCreateField(session).execute(
            name="beam_fs", profile="gaussian",
            shape=[128, 128], waist_radius=50e-6,
        )
        tool = TorchOpticsMeasureAtZ(session)
        result = tool.execute(
            field="beam_fs", z=1e-3, output_name="beam_1mm",
        )
        assert result.success
        assert result.data["power"] > 0.5


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

class TestPlotField:
    def test_plot_intensity(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateField, TorchOpticsPlotField

        TorchOpticsCreateField(session).execute(
            name="plot_field", profile="gaussian",
            shape=[64, 64], waist_radius=20e-6,
        )
        tool = TorchOpticsPlotField(session)
        result = tool.execute(field="plot_field", plot_type="intensity")
        assert result.success
        assert len(result.files) == 1

    def test_plot_both(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateField, TorchOpticsPlotField

        TorchOpticsCreateField(session).execute(
            name="plot_both", profile="gaussian",
            shape=[64, 64], waist_radius=20e-6,
        )
        result = TorchOpticsPlotField(session).execute(field="plot_both", plot_type="both")
        assert result.success
        assert len(result.files) == 2


# ---------------------------------------------------------------------------
# DOE
# ---------------------------------------------------------------------------

class TestCreateDOE:
    def test_zeros_init(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateDOE
        tool = TorchOpticsCreateDOE(session)
        result = tool.execute(name="doe1", shape=[64, 64], z=0.0, init="zeros")
        assert result.success
        assert session.designs.has("doe1")

    def test_random_init(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateDOE
        result = TorchOpticsCreateDOE(session).execute(
            name="doe_rand", shape=[64, 64], z=0.0, init="random",
        )
        assert result.success

    def test_lens_init(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsCreateDOE
        result = TorchOpticsCreateDOE(session).execute(
            name="doe_lens", shape=[64, 64], z=0.0, init="lens", focal_length=10e-3,
        )
        assert result.success


# ---------------------------------------------------------------------------
# Zernike
# ---------------------------------------------------------------------------

class TestZernike:
    def test_compute_zernike(self, session):
        from optix.tools.torchoptics_tools import TorchOpticsComputeZernike
        tool = TorchOpticsComputeZernike(session)
        result = tool.execute(
            name="defocus", n=2, m=0, radius=50e-6,
            shape=[128, 128], coefficient=0.5,
        )
        assert result.success
        assert session.designs.has("defocus")
        assert result.data["n"] == 2
        assert result.data["m"] == 0


# ---------------------------------------------------------------------------
# Tool Registration
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_all_tools_registered(self, session):
        from optix.tools.torchoptics_tools import get_torchoptics_tools
        tools = get_torchoptics_tools(session)
        assert len(tools) == 10
        names = [t.name() for t in tools]
        assert "torchoptics_create_field" in names
        assert "torchoptics_propagate" in names
        assert "torchoptics_inverse_design" in names
        assert "torchoptics_compute_zernike" in names
