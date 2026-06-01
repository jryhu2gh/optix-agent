"""Named design registry with snapshot-based undo."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StoredDesign:
    """A stored optical design object."""

    name: str
    domain: str  # "optiland" | "fdtdx" | "torchoptics"
    obj: Any  # Optic | FDTDXSimState | TorchOpticsSystemState
    metadata: dict = field(default_factory=dict)


class DesignStore:
    """Registry of named designs with undo capability.

    All designs are stored by name and referenced by string across all
    tool calls. Every mutation pushes a deep copy for rollback.
    """

    def __init__(self) -> None:
        self._designs: dict[str, StoredDesign] = {}
        self._snapshots: dict[str, list[Any]] = {}

    def store(
        self,
        name: str,
        obj: Any,
        domain: str,
        metadata: dict | None = None,
    ) -> None:
        """Store or update a design. Pushes undo snapshot if overwriting."""
        if name in self._designs:
            self._snapshots.setdefault(name, []).append(
                deepcopy(self._designs[name].obj)
            )
        self._designs[name] = StoredDesign(
            name=name,
            domain=domain,
            obj=obj,
            metadata=metadata or {},
        )

    def get(self, name: str) -> StoredDesign:
        """Retrieve a design by name."""
        if name not in self._designs:
            available = list(self._designs.keys())
            raise KeyError(
                f"No design named '{name}'. Available: {available}"
            )
        return self._designs[name]

    def get_obj(self, name: str, expected_domain: str | None = None) -> Any:
        """Get the raw design object, optionally type-checking the domain."""
        design = self.get(name)
        if expected_domain and design.domain != expected_domain:
            raise TypeError(
                f"Design '{name}' is domain '{design.domain}', "
                f"expected '{expected_domain}'"
            )
        return design.obj

    def undo(self, name: str) -> bool:
        """Restore the previous version of a design. Returns True if successful."""
        if name in self._snapshots and self._snapshots[name]:
            prev = self._snapshots[name].pop()
            self._designs[name].obj = prev
            return True
        return False

    def delete(self, name: str) -> bool:
        """Remove a design and its undo history."""
        if name in self._designs:
            del self._designs[name]
            self._snapshots.pop(name, None)
            return True
        return False

    def list_all(self) -> list[tuple[str, str]]:
        """List all designs as (name, domain) tuples."""
        return [(d.name, d.domain) for d in self._designs.values()]

    def has(self, name: str) -> bool:
        """Check if a design exists."""
        return name in self._designs

    def __len__(self) -> int:
        return len(self._designs)
