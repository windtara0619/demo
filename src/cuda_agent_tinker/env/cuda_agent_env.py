"""
CUDA-Agent RL environment.

Implements the single-turn RL episode described in the paper:
  Observation  → formatted problem prompt (model.py + SKILL.md context)
  Action       → model generates kernel_cu + binding_cpp + model_new_py
  Step         → parse output → evaluate on Modal GPU → discrete reward {-1,1,2,3}

For the multi-turn agentic setting (Stage 4 of the paper) the environment
tracks conversation history and allows iterative compile/verify/profile steps.
The default here is single-turn (equivalent to Stage 1 PPO warm-up).
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from cuda_agent_tinker.dataset.cuda_ops_dataset import CUDAOpsProblem, build_problem_prompt
from cuda_agent_tinker.env.reward import (
    EvalResult,
    check_reward_hacking,
    compute_discrete_reward,
    compute_normalised_advantages,
)


# ── Response parsing ──────────────────────────────────────────────────────────

_CUDA_BLOCK_RE = re.compile(r"```cuda\n(.*?)```", re.DOTALL)
_CPP_BLOCK_RE = re.compile(r"```cpp\n(.*?)```", re.DOTALL)
_PY_BLOCK_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)


@dataclass
class ParsedResponse:
    kernel_cu: str = ""
    binding_cpp: str = ""
    model_new_py: str = ""
    parse_error: str = ""

    @property
    def is_valid(self) -> bool:
        return bool(self.kernel_cu and self.binding_cpp and self.model_new_py)


def parse_model_response(response: str) -> ParsedResponse:
    """
    Extract the three code blocks from a model response.

    Expected format (from system prompt):
        ```cuda
        // kernels/my_kernel.cu
        ```
        ```cpp
        // kernels/my_kernel_binding.cpp
        ```
        ```python
        # model_new.py
        ```
    """
    cuda_matches = _CUDA_BLOCK_RE.findall(response)
    cpp_matches = _CPP_BLOCK_RE.findall(response)
    py_matches = _PY_BLOCK_RE.findall(response)

    if not (cuda_matches and cpp_matches and py_matches):
        return ParsedResponse(
            parse_error=(
                f"Missing code blocks: "
                f"cuda={len(cuda_matches)}, cpp={len(cpp_matches)}, python={len(py_matches)}"
            )
        )

    return ParsedResponse(
        kernel_cu=cuda_matches[0].strip(),
        binding_cpp=cpp_matches[0].strip(),
        model_new_py=py_matches[0].strip(),
    )


# ── Environment ───────────────────────────────────────────────────────────────

@dataclass
class CUDAAgentEnv:
    """
    A single RL episode: one problem, one model response, one reward.

    This mirrors the KernelBenchEnv from kernelbench-tinker but is adapted
    for the CUDA-Agent-Ops-6K dataset and the paper's discrete reward scheme.
    """

    problem: CUDAOpsProblem
    skill_md: str
    modal_evaluator: object  # cuda_agent_tinker.modal.app.ModalEvaluator

    # Conversation history (for multi-turn agentic setting)
    _messages: list[dict] = field(default_factory=list, init=False)
    _eval_result: Optional[EvalResult] = field(default=None, init=False)

    def reset(self) -> tuple[str, str]:
        """
        Reset the environment.

        Returns the (system_prompt, user_prompt) for the first turn.
        """
        self._messages = []
        self._eval_result = None
        system_prompt, user_prompt = build_problem_prompt(self.problem, self.skill_md)
        self._messages.append({"role": "user", "content": user_prompt})
        return system_prompt, user_prompt

    def step(self, response: str) -> tuple[int, EvalResult, bool]:
        """
        Process a model response and return (reward, eval_result, done).

        In single-turn mode `done` is always True.
        In multi-turn mode the environment can feed back compile/verify output.
        """
        self._messages.append({"role": "assistant", "content": response})

        parsed = parse_model_response(response)

        if not parsed.is_valid:
            result = EvalResult(
                compiled=False,
                correct=False,
                error_msg=f"Parse failed: {parsed.parse_error}",
            )
            return -1, result, True

        # Reward-hacking check before expensive GPU eval
        hacked, hack_msg = check_reward_hacking(
            parsed.kernel_cu, parsed.binding_cpp, parsed.model_new_py
        )
        if hacked:
            result = EvalResult(compiled=False, correct=False, error_msg=hack_msg)
            return -1, result, True

        # GPU evaluation via Modal
        result = self.modal_evaluator.evaluate(
            model_code=self.problem.code,
            kernel_cu=parsed.kernel_cu,
            binding_cpp=parsed.binding_cpp,
            model_new_py=parsed.model_new_py,
        )

        self._eval_result = result
        reward = compute_discrete_reward(result)
        return reward, result, True

    @property
    def messages(self) -> list[dict]:
        return list(self._messages)


@dataclass
class CUDAAgentEnvGroup:
    """
    Groups `group_size` independent rollouts of the same problem for GRPO.

    All environments share the same problem and skill context.  Rewards are
    normalised within the group before being used for the loss computation.
    """

    problem: CUDAOpsProblem
    skill_md: str
    modal_evaluator: object
    group_size: int = 16

    _envs: list[CUDAAgentEnv] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._envs = [
            CUDAAgentEnv(
                problem=self.problem,
                skill_md=self.skill_md,
                modal_evaluator=self.modal_evaluator,
            )
            for _ in range(self.group_size)
        ]

    def get_prompts(self) -> list[tuple[str, str]]:
        """Reset all envs and return their (system, user) prompt pairs."""
        return [env.reset() for env in self._envs]

    def step_all(
        self, responses: list[str]
    ) -> list[tuple[int, EvalResult, bool]]:
        """Process responses for all envs; returns list of (reward, result, done)."""
        assert len(responses) == len(self._envs)
        return [env.step(resp) for env, resp in zip(self._envs, responses)]

    def compute_advantages(
        self, rewards: list[int], filter_constant: bool = True
    ) -> list[float]:
        return compute_normalised_advantages(rewards, filter_constant)
