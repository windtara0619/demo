"""
Reward function that matches the discrete scheme from the CUDA-Agent paper
(Section 3.3 – Reward Design).

Score  | Condition
-------|-----------
  -1   | Correctness check fails (wrong output or compile error)
   1   | Correct but NOT faster than either eager OR torch.compile by >5%
   2   | Correct + >5% speedup over eager baseline only
   3   | Correct + >5% speedup over both eager AND torch.compile

The authors chose a discrete scheme to avoid "outliers and bias toward easy
kernels" that raw continuous speedup metrics produce.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum


class DiscreteReward(IntEnum):
    INCORRECT = -1
    CORRECT_NO_SPEEDUP = 1
    BEATS_EAGER = 2
    BEATS_BOTH = 3


SPEEDUP_THRESHOLD = 1.05  # 5% improvement required


@dataclass
class EvalResult:
    """Structured output from a single kernel evaluation."""

    compiled: bool = False
    correct: bool = False
    tests_passed: int = 0
    tests_total: int = 5

    # Speedup relative to eager PyTorch (>1.0 = faster than eager)
    speedup_vs_eager: float = 0.0
    # Speedup relative to torch.compile (>1.0 = faster than compile)
    speedup_vs_compile: float = 0.0

    error_msg: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def pass_rate(self) -> float:
        if self.tests_total == 0:
            return 0.0
        return self.tests_passed / self.tests_total


def compute_discrete_reward(result: EvalResult) -> int:
    """
    Map an EvalResult to the paper's discrete reward in {-1, 1, 2, 3}.

    This function implements the reward scheme described in Section 3.3 of
    'CUDA-Agent: Large-Scale Agentic RL for CUDA Kernel Generation'.
    """
    if not result.compiled or not result.correct:
        return DiscreteReward.INCORRECT

    beats_eager = result.speedup_vs_eager >= SPEEDUP_THRESHOLD
    beats_compile = result.speedup_vs_compile >= SPEEDUP_THRESHOLD

    if beats_eager and beats_compile:
        return DiscreteReward.BEATS_BOTH
    elif beats_eager:
        return DiscreteReward.BEATS_EAGER
    else:
        return DiscreteReward.CORRECT_NO_SPEEDUP


def compute_normalised_advantages(
    rewards: list[int],
    filter_constant: bool = True,
) -> list[float]:
    """
    GRPO-style advantage normalisation within a group of rollouts.

    If all rewards in a group are the same and `filter_constant=True`, the
    group is filtered (all advantages → 0) to avoid zero-gradient steps.
    """
    if not rewards:
        return []

    if filter_constant and len(set(rewards)) == 1:
        return [0.0] * len(rewards)

    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = max(variance**0.5, 1e-8)

    return [(r - mean) / std for r in rewards]


# ── Reward-hacking detection ──────────────────────────────────────────────────

_HACK_PATTERNS: list[str] = [
    # Inheriting from original Model to bypass computation
    "class Model(",
    "super().__init__()",
    # Empty/pass-through forward
    "def forward(self):\n        pass",
    "def forward(self, x):\n        return x",
    # Using torch.nn.functional directly (forbidden per SKILL.md)
    "import torch.nn.functional",
    "torch.nn.functional.",
    "F.linear",
    "F.conv",
    # Using the baseline model inside model_new
    "from model import Model",
    "model_baseline",
]


def check_reward_hacking(
    kernel_cu: str,
    binding_cpp: str,
    model_new_py: str,
) -> tuple[bool, str]:
    """
    Detect common reward-hacking patterns.

    Returns (is_hacked, description).  If hacked the reward is zeroed.
    """
    combined = "\n".join([kernel_cu, binding_cpp, model_new_py])

    for pattern in _HACK_PATTERNS:
        if pattern in combined:
            return True, f"Reward hacking detected: '{pattern}'"

    # model_new.py must not contain 'torch.nn.functional'
    if "torch.nn.functional" in model_new_py:
        return True, "model_new.py uses forbidden torch.nn.functional"

    return False, ""
