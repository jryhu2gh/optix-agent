"""Command-line interface for OptixAgent."""

from __future__ import annotations

import sys

from optix.agent.orchestrator import AgentOrchestrator
from optix.config import OptixConfig


BANNER = r"""
   ____        __  _       ___                    __
  / __ \____  / /_(_)  __ /   | ____ ____  ____  / /_
 / / / / __ \/ __/ / |/_/ / /| |/ __ `/ _ \/ __ \/ __/
/ /_/ / /_/ / /_/ />  < / ___ / /_/ /  __/ / / / /_
\____/ .___/\__/_/_/|_|/_/  |_\__, /\___/_/ /_/\__/
    /_/                      /____/

  Agent-Driven Automatic Optics Design System  v0.1.0
"""

HELP_TEXT = """
Commands:
  /quit      Exit OptixAgent
  /history   Show recent operation history
  /designs   List all designs in the current session
  /clear     Clear conversation (keeps designs and history)
  /undo      Undo the last design modification
  /help      Show this help message
"""


def run_cli() -> None:
    """Run the interactive CLI loop."""
    print(BANNER)

    config = OptixConfig.from_env()

    if not config.anthropic_api_key:
        print("ERROR: ANTHROPIC_API_KEY not set.")
        print("Set it in your environment or create a .env file.")
        print("See .env.example for reference.")
        sys.exit(1)

    config.ensure_dirs()

    print("Initializing...")
    agent = AgentOrchestrator(config)
    print(f"  Model: {config.model}")
    print(f"  Output: {config.output_dir.resolve()}")
    print(f"  GPU: {config.gpu_device}")
    print("\nReady. Type your optics design instructions.")
    print("Type /help for commands.\n")

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        # Handle CLI commands
        if user_input.startswith("/"):
            cmd = user_input.lower()
            if cmd == "/quit" or cmd == "/exit":
                print("Goodbye.")
                break
            elif cmd == "/help":
                print(HELP_TEXT)
            elif cmd == "/history":
                print(agent.print_history())
            elif cmd == "/designs":
                print(agent.print_designs())
            elif cmd == "/clear":
                print(agent.clear_conversation())
            elif cmd == "/undo":
                print(agent.undo_last())
            else:
                print(f"Unknown command: {user_input}. Type /help for options.")
            continue

        # Process through Claude
        try:
            response = agent.process_message(user_input)
            print(f"\n{response}\n")
        except Exception as e:
            print(f"\n[Error: {type(e).__name__}: {e}]\n")
