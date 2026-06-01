"""Tool registry — collects all tools, builds Claude definitions, routes dispatch."""

from __future__ import annotations

from typing import Any

from optix.tools.base import BaseTool, ToolResult
from optix.state.session import SessionState


class ToolsRegistry:
    """Central registry of all available tools.

    Collects tool instances, generates Claude API tool definitions,
    and dispatches tool calls by name.
    """

    def __init__(self, session: SessionState) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._session = session
        self._register_all()

    def _register_all(self) -> None:
        """Import and register all tool groups."""
        tool_providers = []

        # Each module provides a get_*_tools(session) function
        # that returns a list of BaseTool instances.
        # We try-import each so missing optional deps don't break the system.

        try:
            from optix.tools.optiland_tools import get_optiland_tools
            tool_providers.append(get_optiland_tools)
        except ImportError:
            pass

        try:
            from optix.tools.synthesis_tools import get_synthesis_tools
            tool_providers.append(get_synthesis_tools)
        except ImportError:
            pass

        try:
            from optix.tools.fdtdx_tools import get_fdtdx_tools
            tool_providers.append(get_fdtdx_tools)
        except ImportError:
            pass

        try:
            from optix.tools.torchoptics_tools import get_torchoptics_tools
            tool_providers.append(get_torchoptics_tools)
        except ImportError:
            pass

        try:
            from optix.tools.optimization_tools import get_optimization_tools
            tool_providers.append(get_optimization_tools)
        except ImportError:
            pass

        try:
            from optix.tools.file_tools import get_file_tools
            tool_providers.append(get_file_tools)
        except ImportError:
            pass

        try:
            from optix.tools.analysis_tools import get_analysis_tools
            tool_providers.append(get_analysis_tools)
        except ImportError:
            pass

        for provider in tool_providers:
            for tool in provider(self._session):
                if tool.name() in self._tools:
                    raise ValueError(f"Duplicate tool name: {tool.name()}")
                self._tools[tool.name()] = tool

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Generate Claude API tool definitions from registered tools."""
        return [
            {
                "name": tool.name(),
                "description": tool.description(),
                "input_schema": tool.input_schema(),
            }
            for tool in self._tools.values()
        ]

    def dispatch(self, name: str, input_data: dict[str, Any]) -> ToolResult:
        """Execute a tool by name with the given input.

        Records the operation in session history.
        """
        if name not in self._tools:
            available = list(self._tools.keys())
            return ToolResult.fail(
                f"Unknown tool '{name}'. Available: {available}"
            )

        tool = self._tools[name]

        # Extract design name from input if present (for history)
        design_name = input_data.get("design") or input_data.get("name") or input_data.get("sim")

        try:
            result = tool.execute(**input_data)
        except Exception as e:
            result = ToolResult.fail(f"{type(e).__name__}: {str(e)}")

        # Record in history
        self._session.history.record(
            tool_name=name,
            design_name=design_name,
            params=input_data,
            success=result.success,
            summary=result.summary,
        )

        return result

    def list_tools(self) -> list[str]:
        """List all registered tool names."""
        return list(self._tools.keys())

    def tool_count(self) -> int:
        """Number of registered tools."""
        return len(self._tools)
