"""Run the agent end-to-end with a single user request.

Usage: python tests/run_agent_test.py "your prompt here"
"""

import sys
import os
import io
import time

# Ensure UTF-8 output on Windows
os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Force project root for dotenv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from optix.config import OptixConfig
from optix.agent.orchestrator import AgentOrchestrator


def main():
    prompt = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else (
        "Design an aspherical singlet lens for light source collimation. "
        "Focal length 35mm, NA 0.5, wavelength 520nm. Name it 'asph_collimator'."
    )

    print("=" * 70)
    print("OptixAgent End-to-End Test")
    print("=" * 70)

    config = OptixConfig.from_env()
    print(f"Model: {config.model}")
    print(f"Output: {config.output_dir.resolve()}")
    print()

    print("Initializing agent...")
    agent = AgentOrchestrator(config)
    print()

    print(f"USER: {prompt}")
    print("-" * 70)

    t0 = time.time()
    try:
        response = agent.process_message(prompt)
        elapsed = time.time() - t0
        print(f"\nAGENT RESPONSE:\n{response}")
        print("-" * 70)
        print(f"Time: {elapsed:.1f}s")
        print(f"Tool calls: {len(agent.session.history.recent(100))}")

        # Print history
        print("\nOperation History:")
        print(agent.session.history.format_recent(20))

        # Print designs
        designs = agent.session.designs.list_all()
        if designs:
            print(f"\nDesigns in session: {designs}")
    except Exception as e:
        elapsed = time.time() - t0
        print(f"\nERROR after {elapsed:.1f}s: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
