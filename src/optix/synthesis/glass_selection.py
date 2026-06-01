"""Achromatism-driven glass pairing and selection.

Selects glass materials from catalogs to satisfy chromatic
correction constraints for a given power distribution.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GlassData:
    """Data for a single glass type."""
    name: str
    nd: float       # Refractive index at d-line (587.6nm)
    vd: float       # Abbe V-number
    catalog: str    # Glass catalog name


# Common Schott glasses organized by category
# Crown glasses (high V, low dispersion) - positive elements
CROWN_GLASSES = [
    GlassData("N-BK7", 1.5168, 64.17, "schott"),
    GlassData("N-BK10", 1.4978, 66.95, "schott"),
    GlassData("N-K5", 1.5225, 59.48, "schott"),
    GlassData("N-SK2", 1.6074, 56.65, "schott"),
    GlassData("N-SK5", 1.5891, 61.27, "schott"),
    GlassData("N-SK11", 1.5638, 60.80, "schott"),
    GlassData("N-SK16", 1.6204, 60.32, "schott"),
    GlassData("N-SSK5", 1.6585, 50.88, "schott"),
    GlassData("N-SSK8", 1.6177, 49.83, "schott"),
    GlassData("N-BAK1", 1.5725, 57.55, "schott"),
    GlassData("N-BAK4", 1.5688, 55.98, "schott"),
    GlassData("N-PSK53A", 1.6200, 63.46, "schott"),
    GlassData("N-LAK9", 1.6910, 54.71, "schott"),
    GlassData("N-LAK21", 1.6400, 60.08, "schott"),
    GlassData("N-LAK22", 1.6510, 56.16, "schott"),
    GlassData("N-LAK33B", 1.7550, 52.30, "schott"),
    GlassData("N-LAK34", 1.7293, 54.68, "schott"),
]

# Flint glasses (low V, high dispersion) - negative elements
FLINT_GLASSES = [
    GlassData("N-F2", 1.6200, 36.37, "schott"),
    GlassData("N-SF1", 1.7174, 29.62, "schott"),
    GlassData("N-SF2", 1.6477, 33.85, "schott"),
    GlassData("N-SF4", 1.7552, 27.53, "schott"),
    GlassData("N-SF5", 1.6727, 32.21, "schott"),
    GlassData("N-SF6", 1.8052, 25.43, "schott"),
    GlassData("N-SF8", 1.6889, 31.18, "schott"),
    GlassData("N-SF10", 1.7283, 28.53, "schott"),
    GlassData("N-SF11", 1.7847, 25.68, "schott"),
    GlassData("N-SF14", 1.7618, 26.53, "schott"),
    GlassData("N-SF15", 1.6990, 30.20, "schott"),
    GlassData("N-SF57", 1.8467, 23.78, "schott"),
    GlassData("N-BASF2", 1.6643, 35.82, "schott"),
    GlassData("N-BASF64", 1.7040, 39.38, "schott"),
    GlassData("N-BAF10", 1.6700, 47.11, "schott"),
]


@dataclass
class GlassSelectionResult:
    """Result of glass selection."""
    glasses: list[str]          # Glass names per element
    indices: list[float]        # Refractive indices (nd)
    v_numbers: list[float]      # Abbe V-numbers
    chromatic_residual: float   # Residual achromatism


def select_glasses(
    powers: list[float],
    topology: str | None = None,
    catalog: str = "schott",
) -> GlassSelectionResult:
    """Select glass types from catalog for chromatic correction.

    For positive-power elements, selects crown glasses (high V).
    For negative-power elements, selects flint glasses (low V).
    Optimizes V-number matching to satisfy sum(phi_i / V_i) ~ 0.

    Args:
        powers: Element powers (1/mm).
        topology: Power sign string (optional, inferred from powers).
        catalog: Glass catalog to use (default: "schott").

    Returns:
        GlassSelectionResult with selected glasses.
    """
    num_elements = len(powers)

    # Determine sign of each element
    if topology:
        signs = [1 if c == "+" else -1 for c in topology]
    else:
        signs = [1 if p >= 0 else -1 for p in powers]

    # For each element, select candidate glasses
    candidates_per_element: list[list[GlassData]] = []
    for sign in signs:
        if sign > 0:
            candidates_per_element.append(CROWN_GLASSES)
        else:
            candidates_per_element.append(FLINT_GLASSES)

    # Greedy selection: pick glasses that minimize achromatism residual
    selected: list[GlassData] = []
    remaining_achro = 0.0

    for i in range(num_elements):
        phi = powers[i]
        best_glass = None
        best_residual = float("inf")

        for glass in candidates_per_element[i]:
            # Compute what the total achromatism would be
            trial_achro = remaining_achro + phi / glass.vd
            # Add estimated contributions from remaining elements
            est_remaining = 0.0
            for j in range(i + 1, num_elements):
                # Estimate using typical V for remaining elements
                avg_v = 55.0 if signs[j] > 0 else 30.0
                est_remaining += powers[j] / avg_v

            total_est = abs(trial_achro + est_remaining)
            if total_est < best_residual:
                best_residual = total_est
                best_glass = glass

        if best_glass is None:
            # Fallback
            best_glass = candidates_per_element[i][0]

        selected.append(best_glass)
        remaining_achro += phi / best_glass.vd

    # Compute final chromatic residual
    chromatic_residual = sum(
        powers[i] / selected[i].vd for i in range(num_elements)
    )

    return GlassSelectionResult(
        glasses=[g.name for g in selected],
        indices=[g.nd for g in selected],
        v_numbers=[g.vd for g in selected],
        chromatic_residual=chromatic_residual,
    )
