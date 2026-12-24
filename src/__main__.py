"""Entry point: python -m src <command>."""

import sys

import fire

from .cli import RagCLI

try:
    fire.Fire(RagCLI)
except KeyboardInterrupt:
    print("\nInterrupted.")
    sys.exit(130)
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")
    sys.exit(1)

