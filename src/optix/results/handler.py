"""Results handler — saves plots and data to disk."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for CLI
import matplotlib.pyplot as plt  # noqa: E402

from optix.config import OptixConfig


class ResultsHandler:
    """Manages saving plots and data files.

    All plots use matplotlib Agg backend (non-interactive).
    Files are auto-numbered and timestamped for uniqueness.
    """

    def __init__(self, config: OptixConfig) -> None:
        self.config = config
        self._counter = 0
        config.ensure_dirs()

    def save_figure(
        self,
        fig: plt.Figure,
        name: str,
        dpi: int = 150,
    ) -> str:
        """Save a matplotlib figure to the plots directory.

        Returns the file path as a string.
        """
        self._counter += 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self._counter:04d}_{name}_{timestamp}.png"
        filepath = self.config.plots_dir / filename
        fig.savefig(filepath, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return str(filepath)

    def save_data(
        self,
        data: dict | list,
        name: str,
        fmt: str = "json",
    ) -> str:
        """Save data to the data directory.

        Supports 'json' and 'csv' formats.
        Returns the file path as a string.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{name}_{timestamp}.{fmt}"
        filepath = self.config.data_dir / filename

        if fmt == "json":
            with open(filepath, "w") as f:
                json.dump(data, f, indent=2, default=str)
        elif fmt == "csv":
            import csv
            if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                with open(filepath, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=data[0].keys())
                    writer.writeheader()
                    writer.writerows(data)
            else:
                raise ValueError("CSV format requires a list of dicts")
        else:
            raise ValueError(f"Unsupported format: {fmt}")

        return str(filepath)

    def get_plot_path(self, name: str) -> Path:
        """Get a path for a new plot file without saving."""
        self._counter += 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self._counter:04d}_{name}_{timestamp}.png"
        return self.config.plots_dir / filename

    def get_export_path(self, filename: str) -> Path:
        """Get a path in the exports directory."""
        return self.config.exports_dir / filename
