# Copyright 2026 Google LLC (protocol scaffolding) — harness logic in harness.py
"""Entry point: starts the WebSocket serve protocol with our solver."""
import taskbridge
from harness import solve

if __name__ == "__main__":
  taskbridge.run(solve)
