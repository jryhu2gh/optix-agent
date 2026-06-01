"""Agent orchestrator — Claude API conversation loop and tool dispatch."""

from __future__ import annotations

from typing import Any

from anthropic import Anthropic
from anthropic.types import Message, ContentBlock

from optix.agent.system_prompt import SYSTEM_PROMPT
from optix.agent.tools_registry import ToolsRegistry
from optix.config import OptixConfig
from optix.state.session import SessionState


class AgentOrchestrator:
    """Central orchestrator for the OptixAgent system.

    Manages the conversation with Claude, dispatches tool calls,
    and feeds results back into the conversation loop.
    """

    def __init__(self, config: OptixConfig) -> None:
        self.config = config
        self.client = Anthropic(api_key=config.anthropic_api_key)
        self.session = SessionState(config)
        self.registry = ToolsRegistry(self.session)
        self.messages: list[dict[str, Any]] = []

        tool_count = self.registry.tool_count()
        print(f"  Registered {tool_count} tools across all domains.")

    def process_message(self, user_input: str) -> str:
        """Process a user message through the Claude API tool-use loop.

        This implements the agentic loop:
        1. Send user message + tool definitions to Claude
        2. If Claude returns tool_use blocks, execute them
        3. Feed results back, repeat until Claude returns text

        Returns the final text response.
        """
        self.messages.append({"role": "user", "content": user_input})

        max_iterations = 25  # Safety limit on tool-use loops
        iteration = 0

        while iteration < max_iterations:
            iteration += 1

            response = self._call_claude()
            assistant_content = response.content

            # Add assistant response to conversation
            self.messages.append({
                "role": "assistant",
                "content": self._serialize_content(assistant_content),
            })

            if response.stop_reason == "end_turn":
                return self._extract_text(assistant_content)

            if response.stop_reason == "tool_use":
                tool_results = self._process_tool_calls(assistant_content)
                self.messages.append({
                    "role": "user",
                    "content": tool_results,
                })
                continue

            # Unexpected stop reason
            return f"[Unexpected stop reason: {response.stop_reason}]"

        return "[Warning: Maximum tool-use iterations reached]"

    def _call_claude(self) -> Message:
        """Make a single Claude API call."""
        import json

        tools = self.registry.get_tool_definitions()

        # Sanitize messages to ensure they are JSON-serializable
        clean_messages = json.loads(json.dumps(self.messages, default=str))

        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "system": SYSTEM_PROMPT,
            "messages": clean_messages,
        }
        if tools:
            kwargs["tools"] = tools

        return self.client.messages.create(**kwargs)

    def _process_tool_calls(
        self, content: list[ContentBlock]
    ) -> list[dict[str, Any]]:
        """Execute all tool_use blocks in the response."""
        tool_results = []
        for block in content:
            if block.type == "tool_use":
                result = self.registry.dispatch(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result.to_content_blocks(),
                    **({"is_error": True} if not result.success else {}),
                })
        return tool_results

    def _extract_text(self, content: list[ContentBlock]) -> str:
        """Extract text from content blocks."""
        texts = []
        for block in content:
            if hasattr(block, "text"):
                texts.append(block.text)
        return "\n".join(texts) if texts else "[No text response]"

    def _serialize_content(
        self, content: list[ContentBlock]
    ) -> list[dict[str, Any]]:
        """Serialize content blocks for message storage."""
        serialized = []
        for block in content:
            if block.type == "text":
                serialized.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                serialized.append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })
        return serialized

    # --- Session management commands ---

    def print_history(self) -> str:
        """Format and return operation history."""
        return self.session.history.format_recent(20)

    def print_designs(self) -> str:
        """Format and return list of designs."""
        from optix.results.formatters import format_design_list
        return format_design_list(self.session.designs.list_all())

    def clear_conversation(self) -> str:
        """Clear conversation history (keep designs and operation history)."""
        self.messages.clear()
        return "Conversation cleared. Designs and history preserved."

    def undo_last(self) -> str:
        """Undo the last operation on the most recently modified design."""
        recent = self.session.history.recent(1)
        if not recent:
            return "Nothing to undo."
        entry = recent[0]
        if entry.design_name and self.session.designs.has(entry.design_name):
            if self.session.designs.undo(entry.design_name):
                return f"Undid last operation on '{entry.design_name}'."
            else:
                return f"No undo history for '{entry.design_name}'."
        return "Last operation didn't modify a named design."
