"""Thin-lens power distribution engine.

Computes element powers satisfying focal length, Petzval sum,
and achromatism constraints using constrained optimization.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from dataclasses import dataclass


@dataclass
class PowerDistributionResult:
    """Result of thin-lens power distribution."""
    powers: list[float]       # Element powers (1/mm)
    spacings: list[float]     # Inter-element spacings (mm)
    petzval_sum: float        # Petzval sum (should be ~0 for flat field)
    chromatic_residual: float # Achromatism residual
    total_track: float        # Total system length (mm)
    back_focal: float         # Back focal distance (mm)


def _parse_topology(topology: str) -> list[int]:
    """Parse topology string like '+-+-' to sign list [+1, -1, +1, -1]."""
    signs = []
    for ch in topology:
        if ch == "+":
            signs.append(1)
        elif ch == "-":
            signs.append(-1)
        else:
            raise ValueError(f"Invalid topology character: '{ch}'")
    return signs


def suggest_topology(num_elements: int, fno: float, half_field: float) -> str:
    """Suggest a power topology based on design specs.

    Args:
        num_elements: Number of lens elements.
        fno: F-number.
        half_field: Half field of view in degrees.

    Returns:
        Topology string (e.g., '+-+' for triplet).
    """
    if num_elements == 2:
        return "+-"  # Achromatic doublet
    elif num_elements == 3:
        return "+-+"  # Cooke triplet
    elif num_elements == 4:
        if fno <= 2.0:
            return "+--+"  # Sonnar-like for fast lenses
        else:
            return "+-+-"  # Tessar-like
    elif num_elements == 5:
        return "+--++"
    elif num_elements == 6:
        return "++--++"  # Double Gauss
    else:
        # Alternate + and -
        return "".join("+" if i % 2 == 0 else "-" for i in range(num_elements))


def distribute_power(
    total_power: float,
    num_elements: int,
    topology: str,
    v_numbers: list[float] | None = None,
    n_indices: list[float] | None = None,
    total_track_target: float | None = None,
    back_focal_target: float | None = None,
) -> PowerDistributionResult:
    """Compute element powers satisfying optical constraints.

    Uses constrained optimization to find powers that satisfy:
    - Total system power = target
    - Petzval sum ~ 0 (flat field)
    - Achromatism: sum(phi_i / V_i) ~ 0 (if V-numbers provided)
    - Total track and back focal constraints (if provided)

    Args:
        total_power: Target system power (1/EFL) in 1/mm.
        num_elements: Number of elements.
        topology: Power sign string (e.g., '+-+').
        v_numbers: Abbe V-numbers for each element (for achromatism).
        n_indices: Refractive indices for each element (for Petzval).
        total_track_target: Target total track in mm.
        back_focal_target: Target back focal distance in mm.

    Returns:
        PowerDistributionResult with optimized powers and spacings.
    """
    signs = _parse_topology(topology)
    assert len(signs) == num_elements

    efl = 1.0 / total_power if total_power != 0 else 1e6

    # Default V-numbers and indices if not provided
    if v_numbers is None:
        # Assume typical crown/flint values based on sign
        v_numbers = [60.0 if s > 0 else 30.0 for s in signs]
    if n_indices is None:
        n_indices = [1.52 if s > 0 else 1.62 for s in signs]

    # Initial guess: positive elements share the total power more heavily,
    # negative elements get compensating power scaled by V-number ratio
    # for achromatism.
    n_pos = sum(1 for s in signs if s > 0)
    n_neg = num_elements - n_pos

    if n_pos > 0 and n_neg > 0:
        avg_v_pos = np.mean([v_numbers[i] for i in range(num_elements) if signs[i] > 0])
        avg_v_neg = np.mean([v_numbers[i] for i in range(num_elements) if signs[i] < 0])
        phi_pos_each = total_power * avg_v_pos / (n_pos * avg_v_pos - n_neg * avg_v_neg) if abs(n_pos * avg_v_pos - n_neg * avg_v_neg) > 1e-10 else total_power / n_pos
        phi_neg_each = -phi_pos_each * avg_v_neg / avg_v_pos if avg_v_pos > 0 else -total_power / n_neg
        x0_powers = np.array([
            phi_pos_each if signs[i] > 0 else phi_neg_each
            for i in range(num_elements)
        ])
    else:
        x0_powers = np.array([signs[i] * abs(total_power) / num_elements * 2.0 for i in range(num_elements)])

    # Initial spacings: roughly equal
    if total_track_target is None:
        total_track_target = efl * 1.2
    spacing_each = total_track_target / (num_elements + 1)
    x0_spacings = np.array([spacing_each] * (num_elements - 1))

    x0 = np.concatenate([x0_powers, x0_spacings])

    # Scale Petzval weight by element count — triplets can't fully correct it
    petzval_weight = 10.0 * max(1, num_elements - 3)
    achro_weight = 30.0

    def objective(x):
        powers = x[:num_elements]
        spacings = x[num_elements:]

        cost = 0.0

        # 1. Total power constraint (highest priority)
        phi_total = np.sum(powers)
        for i in range(num_elements - 1):
            phi_total -= spacings[i] * powers[i] * powers[i + 1]
        cost += 1000.0 * (phi_total - total_power) ** 2

        # 2. Petzval sum ~ 0 (scaled by element count)
        petzval = sum(powers[i] / n_indices[i] for i in range(num_elements))
        cost += petzval_weight * petzval ** 2

        # 3. Achromatism: sum(phi_i / V_i) ~ 0
        achro = sum(powers[i] / v_numbers[i] for i in range(num_elements))
        cost += achro_weight * achro ** 2

        # 4. Sign constraints (hard barrier) + minimum magnitude
        min_power = abs(total_power) * 0.2
        for i in range(num_elements):
            if signs[i] * powers[i] < 0:
                cost += 1000.0 * powers[i] ** 2 + 10.0
            elif abs(powers[i]) < min_power:
                cost += 200.0 * (min_power - abs(powers[i])) ** 2

        # 5. Positive spacings
        for s in spacings:
            if s < 0.5:
                cost += 100.0 * (0.5 - s) ** 2

        # 6. Total track constraint
        tt = np.sum(spacings) + num_elements * 3.0
        if total_track_target:
            cost += 5.0 * (tt - total_track_target) ** 2

        # 7. Back focal distance (rough)
        if back_focal_target:
            bfl_approx = 1.0 / powers[-1] if abs(powers[-1]) > 1e-6 else efl
            cost += 5.0 * (bfl_approx - back_focal_target) ** 2

        return cost

    # Multi-start: try several initial guesses, keep best
    best_result = None
    best_cost = float("inf")
    perturbations = [1.0, 0.7, 1.3, 0.5]

    for scale in perturbations:
        x0_trial = x0.copy()
        x0_trial[:num_elements] *= scale
        res = minimize(
            objective,
            x0_trial,
            method="Nelder-Mead",
            options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-12},
        )
        if res.fun < best_cost:
            best_cost = res.fun
            best_result = res

    result = best_result

    opt_powers = result.x[:num_elements].tolist()
    opt_spacings = result.x[num_elements:].tolist()
    opt_spacings = [max(0.5, s) for s in opt_spacings]  # Ensure positive

    # Compute final metrics
    petzval = sum(opt_powers[i] / n_indices[i] for i in range(num_elements))
    achro = sum(opt_powers[i] / v_numbers[i] for i in range(num_elements))
    total_track = sum(opt_spacings) + num_elements * 3.0
    # Approximate BFL
    bfl = 1.0 / opt_powers[-1] if abs(opt_powers[-1]) > 1e-6 else efl

    return PowerDistributionResult(
        powers=opt_powers,
        spacings=opt_spacings,
        petzval_sum=petzval,
        chromatic_residual=achro,
        total_track=total_track,
        back_focal=bfl,
    )
