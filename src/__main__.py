"""Entry point: python -m src <command>."""

import fire

from .cli import RagCLI

fire.Fire(RagCLI)
