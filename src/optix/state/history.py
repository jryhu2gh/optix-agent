"""Operation history logging."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class HistoryEntry:
    """A single recorded tool operation."""

    timestamp: datetime
    tool_name: str
    design_name: str | None
    params_summary: str
    success: bool
    result_summary: str


class OperationHistory:
    """Log of all tool operations in the session.

    Provides audit trail and enables the agent to reference
    what has been done previously.
    """

    def __init__(self, max_entries: int = 500) -> None:
        self._entries: list[HistoryEntry] = []
        self._max = max_entries

    def record(
        self,
        tool_name: str,
        design_name: str | None,
        params: dict,
        success: bool,
        summary: str,
    ) -> None:
        """Record a tool operation."""
        entry = HistoryEntry(
            timestamp=datetime.now(),
            tool_name=tool_name,
            design_name=design_name,
            params_summary=str(params)[:200],
            success=success,
            result_summary=summary[:200],
        )
        self._entries.append(entry)
        if len(self._entries) > self._max:
            self._entries = self._entries[-self._max :]

    def recent(self, n: int = 20) -> list[HistoryEntry]:
        """Get the N most recent entries."""
        return self._entries[-n:]

    def for_design(self, name: str) -> list[HistoryEntry]:
        """Get all operations for a specific design."""
        return [e for e in self._entries if e.design_name == name]

    def format_recent(self, n: int = 10) -> str:
        """Format recent history as readable text."""
        entries = self.recent(n)
        if not entries:
            return "No operations recorded yet."
        lines = []
        for e in entries:
            status = "OK" if e.success else "FAIL"
            ts = e.timestamp.strftime("%H:%M:%S")
            design = f" [{e.design_name}]" if e.design_name else ""
            lines.append(f"  {ts} {status} {e.tool_name}{design}: {e.result_summary}")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._entries)
