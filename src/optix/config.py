"""Global configuration for OptixAgent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class OptixConfig:
    """Central configuration for the OptixAgent system."""

    anthropic_api_key: str = ""
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 8192
    output_dir: Path = field(default_factory=lambda: Path("./output"))
    gpu_device: str = "cuda:0"
    max_conversation_turns: int = 200

    def __post_init__(self):
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)

    @property
    def plots_dir(self) -> Path:
        return self.output_dir / "plots"

    @property
    def data_dir(self) -> Path:
        return self.output_dir / "data"

    @property
    def exports_dir(self) -> Path:
        return self.output_dir / "exports"

    def ensure_dirs(self) -> None:
        """Create output directories if they don't exist."""
        for d in [self.output_dir, self.plots_dir, self.data_dir, self.exports_dir]:
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> OptixConfig:
        """Load configuration from environment variables and .env file."""
        try:
            from dotenv import load_dotenv
            project_root = Path(__file__).resolve().parent.parent.parent
            load_dotenv(project_root / ".env", override=True)
            load_dotenv(override=True)
        except ImportError:
            pass

        return cls(
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", ""),
            model=os.environ.get("OPTIX_MODEL", "claude-sonnet-4-6"),
            max_tokens=int(os.environ.get("OPTIX_MAX_TOKENS", "8192")),
            output_dir=Path(os.environ.get("OPTIX_OUTPUT_DIR", "./output")),
            gpu_device=os.environ.get("OPTIX_GPU_DEVICE", "cuda:0"),
            max_conversation_turns=int(
                os.environ.get("OPTIX_MAX_TURNS", "200")
            ),
        )
