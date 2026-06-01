"""Tests for the lens synthesis engine.

Validates that first-principles synthesis produces physically
reasonable designs, and can approximately reproduce known forms.
"""

import math
import pytest


# ---------------------------------------------------------------------------
# Thin-lens power distribution
# ---------------------------------------------------------------------------

class TestThinLens:
    def test_distribute_power_triplet(self):
        from optix.synthesis.thin_lens import distribute_power

        result = distribute_power(
            total_power=1.0 / 50.0,
            num_elements=3,
            topology="+-+",
        )
        assert len(result.powers) == 3
        assert len(result.spacings) == 2
        assert result.powers[0] > 0
        assert result.powers[1] < 0
        assert result.powers[2] > 0

        # Check system power including spacing corrections (second order)
        p = result.powers
        s = result.spacings
        phi_sys = sum(p)
        for i in range(len(s)):
            phi_sys -= s[i] * p[i] * p[i + 1]
        assert abs(phi_sys - 1.0 / 50.0) < 0.005, f"System power off: {phi_sys}"

    def test_distribute_power_tessar(self):
        from optix.synthesis.thin_lens import distribute_power

        result = distribute_power(
            total_power=1.0 / 50.0,
            num_elements=4,
            topology="+-+-",
        )
        assert len(result.powers) == 4
        signs = [1 if p >= 0 else -1 for p in result.powers]
        assert signs == [1, -1, 1, -1]

    def test_distribute_power_double_gauss(self):
        from optix.synthesis.thin_lens import distribute_power

        result = distribute_power(
            total_power=1.0 / 50.0,
            num_elements=6,
            topology="++--++",
        )
        assert len(result.powers) == 6
        signs = [1 if p >= 0 else -1 for p in result.powers]
        assert signs == [1, 1, -1, -1, 1, 1]

    def test_petzval_sum_near_zero(self):
        from optix.synthesis.thin_lens import distribute_power

        result = distribute_power(
            total_power=1.0 / 50.0,
            num_elements=3,
            topology="+-+",
        )
        assert abs(result.petzval_sum) < 0.05, f"Petzval too large: {result.petzval_sum}"

    def test_positive_spacings(self):
        from optix.synthesis.thin_lens import distribute_power

        result = distribute_power(
            total_power=1.0 / 50.0,
            num_elements=4,
            topology="+-+-",
        )
        for s in result.spacings:
            assert s >= 0.5, f"Spacing too small: {s}"

    def test_suggest_topology(self):
        from optix.synthesis.thin_lens import suggest_topology

        assert suggest_topology(2, 4.0, 10.0) == "+-"
        assert suggest_topology(3, 4.0, 20.0) == "+-+"
        assert suggest_topology(4, 4.0, 20.0) == "+-+-"
        assert suggest_topology(6, 2.0, 20.0) == "++--++"


# ---------------------------------------------------------------------------
# Glass selection
# ---------------------------------------------------------------------------

class TestGlassSelection:
    def test_select_glasses_triplet(self):
        from optix.synthesis.glass_selection import select_glasses

        result = select_glasses(
            powers=[0.02, -0.03, 0.02],
            topology="+-+",
        )
        assert len(result.glasses) == 3
        assert len(result.indices) == 3
        assert len(result.v_numbers) == 3
        assert result.v_numbers[0] > 40  # Crown
        assert result.v_numbers[1] < 45  # Flint
        assert result.v_numbers[2] > 40  # Crown

    def test_chromatic_residual_small(self):
        from optix.synthesis.glass_selection import select_glasses

        result = select_glasses(
            powers=[0.02, -0.03, 0.02],
            topology="+-+",
        )
        assert abs(result.chromatic_residual) < 0.001, (
            f"Chromatic residual too large: {result.chromatic_residual}"
        )

    def test_glass_count_matches_powers(self):
        from optix.synthesis.glass_selection import select_glasses

        for n in [2, 3, 4, 6]:
            powers = [0.01 * (-1) ** i for i in range(n)]
            result = select_glasses(powers)
            assert len(result.glasses) == n


# ---------------------------------------------------------------------------
# Thick lens conversion
# ---------------------------------------------------------------------------

class TestThickLens:
    def test_to_thick_lens_triplet(self):
        from optix.synthesis.thick_lens import to_thick_lens

        result = to_thick_lens(
            powers=[0.02, -0.03, 0.02],
            glasses=["N-BK7", "N-F2", "N-BK7"],
            indices=[1.5168, 1.6200, 1.5168],
            spacings=[5.0, 5.0],
            aperture_diameter=10.0,
        )
        assert len(result.surfaces) == 6  # 3 elements * 2 surfaces
        assert result.efl_computed > 0

    def test_surfaces_have_finite_radii(self):
        from optix.synthesis.thick_lens import to_thick_lens

        result = to_thick_lens(
            powers=[0.02, -0.03, 0.02],
            glasses=["N-BK7", "N-F2", "N-BK7"],
            indices=[1.5168, 1.6200, 1.5168],
            spacings=[5.0, 5.0],
            aperture_diameter=10.0,
        )
        for surf in result.surfaces:
            assert abs(surf.radius) < 1e16, f"Degenerate radius: {surf.radius}"

    def test_positive_thicknesses(self):
        from optix.synthesis.thick_lens import to_thick_lens

        result = to_thick_lens(
            powers=[0.02, -0.03, 0.02],
            glasses=["N-BK7", "N-F2", "N-BK7"],
            indices=[1.5168, 1.6200, 1.5168],
            spacings=[5.0, 5.0],
            aperture_diameter=10.0,
        )
        for surf in result.surfaces:
            assert surf.thickness >= 0, f"Negative thickness: {surf.thickness}"

    def test_shape_factor(self):
        from optix.synthesis.thick_lens import optimal_shape_factor

        q = optimal_shape_factor(0.02, 1.5, conjugate_factor=0.0)
        assert isinstance(q, float)
        assert abs(q) < 5.0

    def test_radii_from_power(self):
        from optix.synthesis.thick_lens import radii_from_power_and_shape

        R1, R2 = radii_from_power_and_shape(0.02, 1.5, q=0.0, thickness=3.0)
        assert abs(R1) < 1e10
        assert abs(R2) < 1e10
        c1 = 1.0 / R1
        c2 = 1.0 / R2
        phi_check = (1.5 - 1.0) * (c1 - c2)
        assert abs(phi_check - 0.02) < 0.001


# ---------------------------------------------------------------------------
# Aberration targets
# ---------------------------------------------------------------------------

class TestAberrationTargets:
    def test_coddington_spherical(self):
        from optix.synthesis.aberration_targets import coddington_spherical_minimum

        q = coddington_spherical_minimum(1.5, p=0.0)
        assert q == 0.0  # At infinite conjugate, q_opt = 0

    def test_coma_free_at_infinite_conjugate(self):
        from optix.synthesis.aberration_targets import coma_free_shape

        q = coma_free_shape(1.5, p=0.0)
        assert q == 0.0  # At infinite conjugate, coma-free also = 0

    def test_compromise_shape_interpolates(self):
        from optix.synthesis.aberration_targets import (
            coddington_spherical_minimum,
            coma_free_shape,
            compromise_shape,
        )

        n, p = 1.6, 0.5
        q_sph = coddington_spherical_minimum(n, p)
        q_coma = coma_free_shape(n, p)
        q_half = compromise_shape(n, p, alpha=0.5)

        expected = 0.5 * q_sph + 0.5 * q_coma
        assert abs(q_half - expected) < 1e-10

    def test_seidel_spherical_zero_power(self):
        from optix.synthesis.aberration_targets import seidel_spherical_coefficient

        s1 = seidel_spherical_coefficient(power=0.0, n=1.5, q=0.0, y=5.0)
        assert s1 == 0.0


# ---------------------------------------------------------------------------
# Forms library
# ---------------------------------------------------------------------------

class TestFormsLibrary:
    def test_list_forms(self):
        from optix.synthesis.forms_library import list_forms

        forms = list_forms()
        assert len(forms) >= 6
        names = [f.name for f in forms]
        assert "cooke_triplet" in names
        assert "double_gauss" in names

    def test_get_form_info(self):
        from optix.synthesis.forms_library import get_form_info

        info = get_form_info("cooke_triplet")
        assert info is not None
        assert info.num_elements == 3
        assert info.topology == "+-+"

    def test_match_form_cooke(self):
        from optix.synthesis.forms_library import match_form

        matches = match_form(num_elements=3, fno=4.5, half_field=20.0)
        assert len(matches) > 0
        assert matches[0][0] == "cooke_triplet"
        assert matches[0][1] > 0.8

    def test_match_form_double_gauss(self):
        from optix.synthesis.forms_library import match_form

        matches = match_form(num_elements=6, fno=2.0, half_field=20.0)
        assert matches[0][0] == "double_gauss"

    def test_load_form_prescription(self):
        from optix.synthesis.forms_library import load_form_prescription

        rx = load_form_prescription("cooke_triplet")
        if rx is not None:
            assert "surfaces" in rx
            assert "efl" in rx


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:
    def test_power_correlation_identical(self):
        from optix.synthesis.validation import _power_correlation

        powers = [0.02, -0.03, 0.02]
        corr = _power_correlation(powers, powers)
        assert abs(corr - 1.0) < 1e-10

    def test_power_correlation_opposite(self):
        from optix.synthesis.validation import _power_correlation

        a = [0.02, -0.03, 0.02]
        b = [-0.02, 0.03, -0.02]
        corr = _power_correlation(a, b)
        assert abs(corr - (-1.0)) < 1e-10

    def test_topology_string(self):
        from optix.synthesis.validation import _topology_string

        assert _topology_string([0.02, -0.03, 0.02]) == "+-+"
        assert _topology_string([-0.01, 0.02]) == "-+"

    def test_glass_family(self):
        from optix.synthesis.validation import _glass_family

        assert _glass_family("N-BK7") == "crown"
        assert _glass_family("N-SF11") == "flint"
        assert _glass_family("N-LAK9") == "crown"
        assert _glass_family("N-F2") == "flint"

    def test_validate_against_form(self):
        from optix.synthesis.validation import validate_against_form

        metrics = validate_against_form(
            synth_powers=[0.014, -0.030, 0.014],
            synth_glasses=["N-SK16", "N-F2", "N-SK16"],
            synth_indices=[1.6204, 1.6200, 1.6204],
            synth_efl=50.0,
            synth_fno=4.5,
            form_name="cooke_triplet",
        )
        assert metrics.topology_match
        assert abs(metrics.efl_error_pct) < 5.0


# ---------------------------------------------------------------------------
# End-to-end synthesis pipeline (no Optiland required)
# ---------------------------------------------------------------------------

class TestEndToEndSynthesis:
    """Test the full synthesis pipeline without Optiland dependency."""

    def _run_synthesis(self, efl, fno, n_elem, topology, hfov=20.0):
        from optix.synthesis.thin_lens import distribute_power
        from optix.synthesis.glass_selection import select_glasses
        from optix.synthesis.thick_lens import to_thick_lens

        total_power = 1.0 / efl
        epd = efl / fno

        power_result = distribute_power(
            total_power=total_power,
            num_elements=n_elem,
            topology=topology,
            total_track_target=efl * 1.2,
        )

        glass_result = select_glasses(
            powers=power_result.powers,
            topology=topology,
        )

        thick_result = to_thick_lens(
            powers=power_result.powers,
            glasses=glass_result.glasses,
            indices=glass_result.indices,
            spacings=power_result.spacings,
            aperture_diameter=epd,
        )

        return power_result, glass_result, thick_result

    def test_cooke_triplet_synthesis(self):
        pr, gr, tr = self._run_synthesis(50.0, 4.5, 3, "+-+")

        assert len(pr.powers) == 3
        assert len(gr.glasses) == 3
        assert len(tr.surfaces) == 6

        efl_err = abs(tr.efl_computed - 50.0) / 50.0 * 100
        assert efl_err < 30, f"EFL error too large: {efl_err:.1f}%"

    def test_tessar_synthesis(self):
        pr, gr, tr = self._run_synthesis(50.0, 3.5, 4, "+-+-")

        assert len(pr.powers) == 4
        assert len(gr.glasses) == 4
        assert len(tr.surfaces) == 8

    def test_double_gauss_synthesis(self):
        pr, gr, tr = self._run_synthesis(50.0, 2.0, 6, "++--++")

        assert len(pr.powers) == 6
        assert len(gr.glasses) == 6
        assert len(tr.surfaces) == 12

    def test_telephoto_synthesis(self):
        pr, gr, tr = self._run_synthesis(200.0, 5.6, 4, "++--")

        assert len(pr.powers) == 4
        signs = [1 if p >= 0 else -1 for p in pr.powers]
        assert signs == [1, 1, -1, -1]

    def test_retrofocus_synthesis(self):
        pr, gr, tr = self._run_synthesis(28.0, 3.5, 4, "--++", hfov=32.0)

        assert len(pr.powers) == 4
        signs = [1 if p >= 0 else -1 for p in pr.powers]
        assert signs == [-1, -1, 1, 1]

    def test_synthesis_validates_against_cooke(self):
        from optix.synthesis.validation import validate_against_form

        pr, gr, tr = self._run_synthesis(50.0, 4.5, 3, "+-+")

        metrics = validate_against_form(
            synth_powers=pr.powers,
            synth_glasses=gr.glasses,
            synth_indices=gr.indices,
            synth_efl=tr.efl_computed,
            synth_fno=4.5,
            form_name="cooke_triplet",
        )
        assert metrics.topology_match, "Topology should match +-+"
        assert metrics.power_correlation > 0.5, f"Low power correlation: {metrics.power_correlation}"
