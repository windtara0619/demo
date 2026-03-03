"""
Training entry point.

Usage:
  python -m cuda_agent_tinker.scripts.train \\
    --config src/cuda_agent_tinker/config/train_config.yaml \\
    log_path=./runs/my_experiment

  # or via justfile:
  just train run=my_experiment
"""

from __future__ import annotations

import asyncio
import sys


def main() -> None:
    # Delegate to the training loop's CLI handler
    from cuda_agent_tinker.training.loop import run_training_loop_from_cli

    asyncio.run(run_training_loop_from_cli())


if __name__ == "__main__":
    main()
