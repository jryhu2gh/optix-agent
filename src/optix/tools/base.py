"""Base tool class and result type for all OptixAgent tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    """Standardized result from any tool execution.

    Attributes:
        success: Whether the tool completed without error.
        summary: Short text summary for the agent to relay to user.
        data: Optional structured data (metrics, parameters).
        files: Optional list of saved file paths.
        error: Error message if success is False.
    """

    success: bool
    summary: str
    data: dict[str, Any] | None = None
    files: list[str] = field(default_factory=list)
    error: str | None = None

    def to_content_blocks(self) -> str:
        """Format as text for Claude tool_result content."""
        import json

        parts = []
        if self.error:
            parts.append(f"ERROR: {self.error}")
        parts.append(self.summary)
        if self.data:
            try:
                parts.append(f"Data: {json.dumps(self.data, default=str)}")
            except (TypeError, ValueError):
                parts.append(f"Data: {self.data}")
        if self.files:
            parts.append(f"Saved files: {', '.join(self.files)}")
        return "\n".join(parts)

    @classmethod
    def ok(
        cls,
        summary: str,
        data: dict[str, Any] | None = None,
        files: list[str] | None = None,
    ) -> ToolResult:
        """Create a successful result."""
        return cls(
            success=True,
            summary=summary,
            data=data,
            files=files or [],
        )

    @classmethod
    def fail(cls, error: str) -> ToolResult:
        """Create a failed result."""
        return cls(
            success=False,
            summary=f"Operation failed: {error}",
            error=error,
        )


class BaseTool(ABC):
    """Abstract base for all OptixAgent tools.

    Each tool:
    - Has a unique name (used in Claude tool_use)
    - Has a description (shown to Claude)
    - Has an input_schema (JSON Schema for Claude)
    - Executes and returns a ToolResult
    """

    @abstractmethod
    def name(self) -> str:
        """Unique tool name for Claude API."""
        ...

    @abstractmethod
    def description(self) -> str:
        """Description shown to Claude."""
        ...

    @abstractmethod
    def input_schema(self) -> dict:
        """JSON Schema for the tool's input parameters."""
        ...

    @abstractmethod
    def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with the given parameters."""
        ...
