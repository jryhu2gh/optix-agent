"""Known design form catalog — loads and manages JSON design forms."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


FORMS_DIR = Path(__file__).parent.parent / "design_forms"


@dataclass
class DesignFormInfo:
    """Metadata about a known design form."""
    name: str
    display_name: str
    num_elements: int
    typical_fno_min: float
    typical_fno_max: float
    typical_field_max: float  # Half-field in degrees
    topology: str
    description: str


# Built-in form metadata
KNOWN_FORMS: dict[str, DesignFormInfo] = {
    "cooke_triplet": DesignFormInfo(
        name="cooke_triplet",
        display_name="Cooke Triplet",
        num_elements=3,
        typical_fno_min=3.5,
        typical_fno_max=5.6,
        typical_field_max=25.0,
        topology="+-+",
        description="Classic 3-element design. Good balance of correction and simplicity.",
    ),
    "tessar": DesignFormInfo(
        name="tessar",
        display_name="Tessar",
        num_elements=4,
        typical_fno_min=2.8,
        typical_fno_max=4.5,
        typical_field_max=25.0,
        topology="+-+-",
        description="4-element design with rear cemented group. Better correction than triplet.",
    ),
    "double_gauss": DesignFormInfo(
        name="double_gauss",
        display_name="Double Gauss",
        num_elements=6,
        typical_fno_min=1.4,
        typical_fno_max=2.8,
        typical_field_max=22.0,
        topology="++--++",
        description="Symmetric 6-element form. Excellent for fast lenses.",
    ),
    "petzval": DesignFormInfo(
        name="petzval",
        display_name="Petzval Lens",
        num_elements=4,
        typical_fno_min=1.0,
        typical_fno_max=2.5,
        typical_field_max=12.0,
        topology="++-+",
        description="Two positive groups with field flattener. Fast, narrow field.",
    ),
    "telephoto": DesignFormInfo(
        name="telephoto",
        display_name="Telephoto",
        num_elements=4,
        typical_fno_min=4.0,
        typical_fno_max=8.0,
        typical_field_max=8.0,
        topology="++--",
        description="Positive front, negative rear. Short total track for long EFL.",
    ),
    "retrofocus": DesignFormInfo(
        name="retrofocus",
        display_name="Retrofocus / Reverse Telephoto",
        num_elements=4,
        typical_fno_min=2.8,
        typical_fno_max=4.0,
        typical_field_max=35.0,
        topology="--++",
        description="Negative front, positive rear. Long BFL for wide-angle SLR lenses.",
    ),
}


def list_forms() -> list[DesignFormInfo]:
    """List all available design forms."""
    return list(KNOWN_FORMS.values())


def get_form_info(name: str) -> DesignFormInfo | None:
    """Get metadata for a specific design form."""
    return KNOWN_FORMS.get(name)


def match_form(
    num_elements: int,
    fno: float,
    half_field: float,
) -> list[tuple[str, float]]:
    """Match user specs to known design forms.

    Returns a ranked list of (form_name, confidence) tuples.

    Args:
        num_elements: Number of lens elements.
        fno: F-number.
        half_field: Half field of view in degrees.

    Returns:
        List of (form_name, confidence) sorted by confidence descending.
    """
    matches = []

    for name, form in KNOWN_FORMS.items():
        score = 0.0

        # Element count match (most important)
        if form.num_elements == num_elements:
            score += 50.0
        elif abs(form.num_elements - num_elements) == 1:
            score += 20.0
        else:
            score += 5.0

        # F-number compatibility
        if form.typical_fno_min <= fno <= form.typical_fno_max:
            score += 30.0
        elif fno < form.typical_fno_min:
            score += 15.0 * (1.0 - min(1.0, (form.typical_fno_min - fno) / 2.0))
        else:
            score += 15.0 * (1.0 - min(1.0, (fno - form.typical_fno_max) / 2.0))

        # Field compatibility
        if half_field <= form.typical_field_max:
            score += 20.0
        else:
            overshoot = half_field - form.typical_field_max
            score += 20.0 * max(0.0, 1.0 - overshoot / 20.0)

        confidence = score / 100.0
        matches.append((name, confidence))

    matches.sort(key=lambda x: x[1], reverse=True)
    return matches


def load_form_prescription(name: str) -> dict[str, Any] | None:
    """Load the full prescription for a known form from JSON.

    Returns None if the JSON file doesn't exist yet (form metadata
    is still available from KNOWN_FORMS).
    """
    filepath = FORMS_DIR / f"{name}.json"
    if filepath.exists():
        with open(filepath) as f:
            return json.load(f)
    return None
