"""Format data for agent text responses."""

from __future__ import annotations

from typing import Any


def format_table(
    headers: list[str],
    rows: list[list[Any]],
    col_widths: list[int] | None = None,
) -> str:
    """Format data as an aligned text table.

    Args:
        headers: Column header names.
        rows: List of rows, each a list of values.
        col_widths: Optional fixed column widths.

    Returns:
        Formatted table string.
    """
    if col_widths is None:
        col_widths = []
        for i, h in enumerate(headers):
            max_w = len(str(h))
            for row in rows:
                if i < len(row):
                    max_w = max(max_w, len(str(row[i])))
            col_widths.append(max_w + 2)

    # Header
    header_line = "".join(
        str(h).ljust(w) for h, w in zip(headers, col_widths)
    )
    separator = "".join("-" * w for w in col_widths)

    # Rows
    row_lines = []
    for row in rows:
        line = "".join(
            str(v).ljust(w) for v, w in zip(row, col_widths)
        )
        row_lines.append(line)

    return "\n".join([header_line, separator] + row_lines)


def format_metrics(metrics: dict[str, Any]) -> str:
    """Format a metrics dict as key-value pairs."""
    lines = []
    for key, value in metrics.items():
        if isinstance(value, float):
            lines.append(f"  {key}: {value:.6g}")
        else:
            lines.append(f"  {key}: {value}")
    return "\n".join(lines)


def format_design_list(designs: list[tuple[str, str]]) -> str:
    """Format a list of (name, domain) tuples."""
    if not designs:
        return "No designs in session."
    lines = ["Designs in session:"]
    for name, domain in designs:
        lines.append(f"  [{domain}] {name}")
    return "\n".join(lines)
