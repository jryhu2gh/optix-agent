"""Tests for Optiland tool wrappers.

Tests analysis tools against the actual Optiland v0.6.0 API
using built-in sample lenses.
"""

import pytest

from optix.config import OptixConfig
from optix.state.session import SessionState


@pytest.fixture
def session(tmp_path):
    config = OptixConfig(output_dir=tmp_path / "output")
    return SessionState(config=config)


@pytest.fixture
def cooke_session(session):
    """Session with a pre-loaded CookeTriplet."""
    from optiland.samples import CookeTriplet
    lens = CookeTriplet()
    session.designs.store("cooke", lens, domain="optiland")
    return session


# ---------------------------------------------------------------------------
# Creation & Loading
# ---------------------------------------------------------------------------

class TestLoadSample:
    def test_load_cooke_triplet(self, session):
        from optix.tools.optiland_tools import OptilandLoadSample
        tool = OptilandLoadSample(session)
        result = tool.execute(sample_name="CookeTriplet", design_name="ct")
        assert result.success
        assert session.designs.has("ct")

    def test_load_invalid_sample(self, session):
        from optix.tools.optiland_tools import OptilandLoadSample
        tool = OptilandLoadSample(session)
        result = tool.execute(sample_name="NonExistent", design_name="nope")
        assert not result.success


class TestSystemInfo:
    def test_system_info(self, cooke_session):
        from optix.tools.optiland_tools import OptilandSystemInfo
        tool = OptilandSystemInfo(cooke_session)
        result = tool.execute(design="cooke")
        assert result.success


class TestParaxialData:
    def test_paraxial(self, cooke_session):
        from optix.tools.optiland_tools import OptilandParaxialData
        tool = OptilandParaxialData(cooke_session)
        result = tool.execute(design="cooke")
        assert result.success
        assert result.data["EFL"] is not None
        assert result.data["FNO"] is not None


# ---------------------------------------------------------------------------
# Analysis Tools
# ---------------------------------------------------------------------------

class TestSpotDiagram:
    def test_spot(self, cooke_session):
        from optix.tools.optiland_tools import OptilandSpotDiagram
        tool = OptilandSpotDiagram(cooke_session)
        result = tool.execute(design="cooke")
        assert result.success
        assert len(result.files) == 1


class TestRayFan:
    def test_rayfan(self, cooke_session):
        from optix.tools.optiland_tools import OptilandRayFan
        tool = OptilandRayFan(cooke_session)
        result = tool.execute(design="cooke")
        assert result.success
        assert len(result.files) == 1


class TestPSF:
    def test_psf_huygens(self, cooke_session):
        from optix.tools.optiland_tools import OptilandPSF
        tool = OptilandPSF(cooke_session)
        result = tool.execute(design="cooke", num_rays=32, image_size=32)
        assert result.success
        assert "strehl_ratio" in result.data
        assert 0 < result.data["strehl_ratio"] <= 1.0
        assert len(result.files) == 1

    def test_psf_fft(self, cooke_session):
        from optix.tools.optiland_tools import OptilandPSF
        tool = OptilandPSF(cooke_session)
        result = tool.execute(design="cooke", method="fft", num_rays=32, image_size=32)
        assert result.success
        assert "strehl_ratio" in result.data

    def test_psf_off_axis(self, cooke_session):
        from optix.tools.optiland_tools import OptilandPSF
        tool = OptilandPSF(cooke_session)
        result = tool.execute(design="cooke", field=[0, 0.5], num_rays=32, image_size=32)
        assert result.success
        assert result.data["field"] == [0, 0.5]


class TestMTF:
    def test_mtf_vs_field(self, cooke_session):
        from optix.tools.optiland_tools import OptilandMTF
        tool = OptilandMTF(cooke_session)
        result = tool.execute(design="cooke", frequencies=[10, 20, 40])
        assert result.success
        assert len(result.files) == 1


class TestThroughFocusMTF:
    def test_through_focus(self, cooke_session):
        from optix.tools.optiland_tools import OptilandThroughFocusMTF
        tool = OptilandThroughFocusMTF(cooke_session)
        result = tool.execute(
            design="cooke", spatial_frequency=20, delta_focus=0.1, num_steps=3,
        )
        assert result.success
        assert len(result.files) == 1


class TestWavefront:
    def test_opd(self, cooke_session):
        from optix.tools.optiland_tools import OptilandWavefront
        tool = OptilandWavefront(cooke_session)
        result = tool.execute(design="cooke")
        assert result.success
        assert "rms_wfe" in result.data
        assert result.data["rms_wfe"] > 0
        assert len(result.files) == 1


class TestZernikeOPD:
    def test_zernike(self, cooke_session):
        from optix.tools.optiland_tools import OptilandZernikeOPD
        tool = OptilandZernikeOPD(cooke_session)
        result = tool.execute(design="cooke")
        assert result.success
        assert "rms_wfe" in result.data
        assert "top_coefficients" in result.data
        assert result.data["num_coefficients"] > 0
        assert len(result.files) == 1


class TestSeidelAberrations:
    def test_seidel(self, cooke_session):
        from optix.tools.optiland_tools import OptilandSeidelAberrations
        tool = OptilandSeidelAberrations(cooke_session)
        result = tool.execute(design="cooke")
        assert result.success
        assert "spherical_sum" in result.data
        assert "coma_sum" in result.data
        assert "per_surface" in result.data
        assert len(result.data["per_surface"]["SC"]) > 0


class TestEncircledEnergy:
    def test_ee(self, cooke_session):
        from optix.tools.optiland_tools import OptilandEncircledEnergy
        tool = OptilandEncircledEnergy(cooke_session)
        result = tool.execute(design="cooke", num_rays=10000)
        assert result.success
        assert len(result.files) == 1


class TestDistortion:
    def test_distortion(self, cooke_session):
        from optix.tools.optiland_tools import OptilandDistortion
        tool = OptilandDistortion(cooke_session)
        result = tool.execute(design="cooke")
        assert result.success
        assert len(result.files) == 1


class TestFieldCurvature:
    def test_field_curvature(self, cooke_session):
        from optix.tools.optiland_tools import OptilandFieldCurvature
        tool = OptilandFieldCurvature(cooke_session)
        result = tool.execute(design="cooke")
        assert result.success
        assert len(result.files) == 1


class TestRmsSpotVsField:
    def test_rms_spot(self, cooke_session):
        from optix.tools.optiland_tools import OptilandRmsSpotVsField
        tool = OptilandRmsSpotVsField(cooke_session)
        result = tool.execute(design="cooke")
        assert result.success
        assert len(result.files) == 1


class TestDraw:
    def test_draw(self, cooke_session):
        from optix.tools.optiland_tools import OptilandDraw
        tool = OptilandDraw(cooke_session)
        result = tool.execute(design="cooke")
        assert result.success
        assert len(result.files) == 1


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_all_tools_registered(self, session):
        from optix.tools.optiland_tools import get_optiland_tools
        tools = get_optiland_tools(session)
        assert len(tools) == 21
        names = [t.name() for t in tools]
        assert "optiland_psf" in names
        assert "optiland_mtf" in names
        assert "optiland_wavefront" in names
        assert "optiland_zernike_opd" in names
        assert "optiland_seidel_aberrations" in names
        assert "optiland_encircled_energy" in names
        assert "optiland_distortion" in names
        assert "optiland_field_curvature" in names
        assert "optiland_rms_spot_vs_field" in names
        assert "optiland_through_focus_mtf" in names
        assert "optiland_draw" in names
        assert "optiland_optimize" in names
