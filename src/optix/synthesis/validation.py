"""Synthesis validation — compare synthesized designs against known forms.

Provides metrics to verify that the first-principles synthesis engine
produces physically reasonable starting points by comparing against
ground-truth classical lens prescriptions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from optix.synthesis.forms_library import KNOWN_FORMS, load_form_prescription


@dataclass
class ValidationMetrics:
    """Comparison metrics between synthesized and reference designs."""
    form_name: str
    efl_error_pct: float
    fno_error_pct: float
    power_correlation: float
    topology_match: bool
    glass_family_matches: int
    glass_family_total: int
    petzval_sum_synth: float
    petzval_sum_ref: float
    notes: list[str]

    @property
    def efl_pass(self) -> bool:
        return abs(self.efl_error_pct) < 5.0

    @property
    def fno_pass(self) -> bool:
        return abs(self.fno_error_pct) < 5.0

    @property
    def power_pass(self) -> bool:
        return self.power_correlation > 0.85

    @property
    def all_pass(self) -> bool:
        return self.efl_pass and self.fno_pass and self.power_pass and self.topology_match

    def summary(self) -> str:
        lines = [
            f"Validation vs '{self.form_name}':",
            f"  EFL error:  {self.efl_error_pct:+.2f}% {'PASS' if self.efl_pass else 'FAIL'}",
            f"  FNO error:  {self.fno_error_pct:+.2f}% {'PASS' if self.fno_pass else 'FAIL'}",
            f"  Power corr: {self.power_correlation:.3f} {'PASS' if self.power_pass else 'FAIL'}",
            f"  Topology:   {'MATCH' if self.topology_match else 'MISMATCH'}",
            f"  Glass match: {self.glass_family_matches}/{self.glass_family_total}",
            f"  Petzval: synth={self.petzval_sum_synth:.5f}, ref={self.petzval_sum_ref:.5f}",
        ]
        if self.notes:
            lines.append("  Notes: " + "; ".join(self.notes))
        lines.append(f"  Overall: {'PASS' if self.all_pass else 'FAIL'}")
        return "\n".join(lines)


def _power_correlation(powers_a: list[float], powers_b: list[float]) -> float:
    """Pearson correlation between two power distributions."""
    n = min(len(powers_a), len(powers_b))
    if n == 0:
        return 0.0

    a = powers_a[:n]
    b = powers_b[:n]

    mean_a = sum(a) / n
    mean_b = sum(b) / n

    cov = sum((a[i] - mean_a) * (b[i] - mean_b) for i in range(n))
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((x - mean_b) ** 2 for x in b)

    denom = math.sqrt(var_a * var_b)
    if denom < 1e-15:
        return 0.0
    return cov / denom


def _topology_string(powers: list[float]) -> str:
    """Convert power list to topology string like '+-+'."""
    return "".join("+" if p >= 0 else "-" for p in powers)


def _glass_family(glass_name: str) -> str:
    """Classify a glass into crown/flint family based on naming convention."""
    name = glass_name.upper()
    flint_prefixes = ("N-SF", "N-F", "N-BASF", "SF", "F2", "N-BAF")
    for prefix in flint_prefixes:
        if name.startswith(prefix):
            return "flint"
    return "crown"


def _compute_efl_from_surfaces(surfaces: list[dict]) -> float:
    """Estimate EFL from a surface prescription using paraxial raytrace."""
    y = 1.0
    u = 0.0
    n = 1.0

    for surf in surfaces:
        r = surf.get("radius", 1e18)
        t = surf.get("thickness", 0.0)
        mat = surf.get("material")

        c = 1.0 / r if abs(r) > 1e-6 else 0.0

        n_next = surf.get("index", 1.0) if mat else 1.0
        if mat and n_next == 1.0:
            n_next = 1.5

        u_next = u - y * c * (n_next - n) / n_next
        y_next = y + t * u_next

        n = n_next if mat else 1.0
        y = y_next
        u = u_next

    if abs(u) < 1e-12:
        return 1e6
    return -1.0 / u


def _extract_powers_from_surfaces(surfaces: list[dict]) -> list[float]:
    """Extract element powers from a surface-level prescription.

    Groups consecutive surfaces with the same glass material
    as belonging to one element.
    """
    powers = []
    i = 0
    while i < len(surfaces):
        surf = surfaces[i]
        mat = surf.get("material")
        if mat and mat.lower() != "air":
            r1 = surf.get("radius", 1e18)
            n = surf.get("index", 1.52)

            r2 = 1e18
            if i + 1 < len(surfaces):
                r2 = surfaces[i + 1].get("radius", 1e18)
                i += 1

            c1 = 1.0 / r1 if abs(r1) > 1e-6 else 0.0
            c2 = 1.0 / r2 if abs(r2) > 1e-6 else 0.0
            phi = (n - 1.0) * (c1 - c2)
            powers.append(phi)
        i += 1
    return powers


def validate_against_form(
    synth_powers: list[float],
    synth_glasses: list[str],
    synth_indices: list[float],
    synth_efl: float,
    synth_fno: float,
    form_name: str,
) -> ValidationMetrics:
    """Compare a synthesized design against a known form.

    Args:
        synth_powers: Element powers from synthesis (1/mm).
        synth_glasses: Glass names from synthesis.
        synth_indices: Refractive indices from synthesis.
        synth_efl: Computed EFL from synthesis (mm).
        synth_fno: Computed FNO from synthesis.
        form_name: Name of the known form to compare against.

    Returns:
        ValidationMetrics with comparison results.
    """
    form_info = KNOWN_FORMS.get(form_name)
    if form_info is None:
        return ValidationMetrics(
            form_name=form_name,
            efl_error_pct=100.0,
            fno_error_pct=100.0,
            power_correlation=0.0,
            topology_match=False,
            glass_family_matches=0,
            glass_family_total=0,
            petzval_sum_synth=0.0,
            petzval_sum_ref=0.0,
            notes=[f"Unknown form: {form_name}"],
        )

    notes: list[str] = []

    form_prescription = load_form_prescription(form_name)

    ref_efl = 50.0
    ref_fno = (form_info.typical_fno_min + form_info.typical_fno_max) / 2.0
    ref_powers: list[float] = []
    ref_glasses: list[str] = []
    ref_indices: list[float] = []

    if form_prescription:
        ref_efl = form_prescription.get("efl", ref_efl)
        ref_fno = form_prescription.get("fno", ref_fno)
        ref_powers = form_prescription.get("powers", [])
        ref_glasses = form_prescription.get("glasses", [])
        ref_indices = form_prescription.get("indices", [])

        if not ref_powers and "surfaces" in form_prescription:
            ref_powers = _extract_powers_from_surfaces(form_prescription["surfaces"])

    efl_error_pct = (synth_efl - ref_efl) / ref_efl * 100.0 if ref_efl != 0 else 0.0
    fno_error_pct = (synth_fno - ref_fno) / ref_fno * 100.0 if ref_fno != 0 else 0.0

    if ref_powers and synth_powers:
        ref_scaled = ref_powers
        if abs(ref_efl) > 1e-6 and abs(synth_efl) > 1e-6:
            scale = synth_efl / ref_efl
            ref_scaled = [p / scale for p in ref_powers]
        power_corr = _power_correlation(synth_powers, ref_scaled)
    else:
        power_corr = 0.0
        notes.append("No reference powers available for correlation")

    synth_topo = _topology_string(synth_powers)
    ref_topo = form_info.topology
    topology_match = synth_topo == ref_topo
    if not topology_match:
        notes.append(f"Topology: synth={synth_topo}, ref={ref_topo}")

    glass_matches = 0
    glass_total = min(len(synth_glasses), len(ref_glasses))
    if ref_glasses:
        for i in range(glass_total):
            if _glass_family(synth_glasses[i]) == _glass_family(ref_glasses[i]):
                glass_matches += 1
    else:
        glass_total = len(synth_glasses)
        for g in synth_glasses:
            fam = _glass_family(g)
            sign_idx = min(synth_glasses.index(g), len(synth_powers) - 1)
            expected = "crown" if synth_powers[sign_idx] >= 0 else "flint"
            if fam == expected:
                glass_matches += 1
        notes.append("Glass comparison by family convention (no ref glasses)")

    petzval_synth = sum(
        synth_powers[i] / synth_indices[i]
        for i in range(len(synth_powers))
    )
    if ref_powers and ref_indices:
        petzval_ref = sum(
            ref_powers[i] / ref_indices[i]
            for i in range(min(len(ref_powers), len(ref_indices)))
        )
    else:
        petzval_ref = 0.0
        notes.append("No reference Petzval available")

    return ValidationMetrics(
        form_name=form_name,
        efl_error_pct=efl_error_pct,
        fno_error_pct=fno_error_pct,
        power_correlation=power_corr,
        topology_match=topology_match,
        glass_family_matches=glass_matches,
        glass_family_total=glass_total,
        petzval_sum_synth=petzval_synth,
        petzval_sum_ref=petzval_ref,
        notes=notes,
    )


def validate_full_synthesis(
    synth_surfaces: list[dict[str, Any]],
    synth_efl: float,
    synth_fno: float,
    form_name: str,
) -> ValidationMetrics:
    """Validate a full surface prescription against a known form.

    Extracts powers and glasses from the surface list, then delegates
    to validate_against_form.
    """
    powers = _extract_powers_from_surfaces(synth_surfaces)

    glasses = []
    indices = []
    for surf in synth_surfaces:
        mat = surf.get("material")
        if mat and mat.lower() != "air":
            if mat not in glasses or len(glasses) < len(powers):
                glasses.append(mat)
                indices.append(surf.get("index", 1.52))

    fno = synth_fno
    return validate_against_form(
        synth_powers=powers,
        synth_glasses=glasses,
        synth_indices=indices,
        synth_efl=synth_efl,
        synth_fno=fno,
        form_name=form_name,
    )
