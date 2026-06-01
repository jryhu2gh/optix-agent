"""Session state container."""

from __future__ import annotations

from dataclasses import dataclass, field

from optix.config import OptixConfig
from optix.state.design_store import DesignStore
from optix.state.history import OperationHistory


@dataclass
class SessionState:
    """Central state for a single OptixAgent session.

    Holds all designs, operation history, and the results handler.
    Passed to every tool at construction time.
    """

    config: OptixConfig
    designs: DesignStore = field(default_factory=DesignStore)
    history: OperationHistory = field(default_factory=OperationHistory)

    # Lazy-initialized to avoid circular imports
    _results_handler: object | None = field(default=None, repr=False)

    @property
    def results(self):
        """Lazy-load the results handler."""
        if self._results_handler is None:
            from optix.results.handler import ResultsHandler
            self._results_handler = ResultsHandler(self.config)
        return self._results_handler
