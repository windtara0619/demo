"""
Dataset loader for CUDA-Agent-Ops-6K.

The dataset (BytedTsinghua-SIA/CUDA-Agent-Ops-6K) contains 6 000 synthesized
operator-level PyTorch tasks designed for agentic CUDA-kernel RL training.

Each sample has three fields:
  - ops        : list of operation names used (e.g. ["nn.BatchNorm3d", "torch.max"])
  - data_source: source classification (e.g. "torch#4")
  - code       : a complete, executable Python module containing a Model class,
                 get_inputs(), and get_init_inputs() helpers
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterator, Sequence

from datasets import load_dataset  # type: ignore[import]


@dataclass
class CUDAOpsProblem:
    """A single training problem from CUDA-Agent-Ops-6K."""

    ops: list[str]
    data_source: str
    code: str  # complete model.py content

    def __post_init__(self) -> None:
        # ops is stored as a string representation in the HF dataset; normalise it
        if isinstance(self.ops, str):
            import ast

            try:
                self.ops = ast.literal_eval(self.ops)
            except (ValueError, SyntaxError):
                self.ops = [self.ops]

    @property
    def ops_str(self) -> str:
        """Human-readable ops list for prompting."""
        return ", ".join(self.ops)


@dataclass
class CUDAOpsDataset:
    """
    Wrapper around the CUDA-Agent-Ops-6K HuggingFace dataset.

    Args:
        split:       Dataset split – only "train" is available.
        test_frac:   Fraction of problems held out for evaluation.
        seed:        Random seed for the train/test split.
        hf_name:     HuggingFace dataset repository name.
    """

    split: str = "train"
    test_frac: float = 0.05
    seed: int = 42
    hf_name: str = "BytedTsinghua-SIA/CUDA-Agent-Ops-6K"

    _train_problems: list[CUDAOpsProblem] = field(default_factory=list, init=False, repr=False)
    _test_problems: list[CUDAOpsProblem] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        raw = load_dataset(self.hf_name, split=self.split)
        problems = [
            CUDAOpsProblem(
                ops=row["ops"],
                data_source=row["data_source"],
                code=row["code"],
            )
            for row in raw
        ]

        rng = random.Random(self.seed)
        rng.shuffle(problems)
        n_test = max(1, int(len(problems) * self.test_frac))
        self._test_problems = problems[:n_test]
        self._train_problems = problems[n_test:]

    # ── Public accessors ──────────────────────────────────────────────────────

    @property
    def train_problems(self) -> list[CUDAOpsProblem]:
        return self._train_problems

    @property
    def test_problems(self) -> list[CUDAOpsProblem]:
        return self._test_problems

    def __len__(self) -> int:
        return len(self._train_problems)


class CUDAOpsDatasetBuilder:
    """
    Generates batches of problems for the RL training loop.

    Groups `group_size` rollouts around the same problem so that GRPO reward
    normalisation is computed within each group (same as kernelbench-tinker).
    """

    def __init__(
        self,
        dataset: CUDAOpsDataset,
        batch_size: int = 8,
        group_size: int = 16,
        epochs: int = 30,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.group_size = group_size
        self.epochs = epochs
        self._rng = random.Random(seed)

    def iter_batches(self) -> Iterator[list[tuple[CUDAOpsProblem, int]]]:
        """
        Yields batches as lists of (problem, group_size) tuples.

        Each element represents one problem that will receive `group_size`
        independent rollouts.
        """
        problems = list(self.dataset.train_problems)
        for epoch in range(self.epochs):
            self._rng.shuffle(problems)
            for start in range(0, len(problems), self.batch_size):
                batch = problems[start : start + self.batch_size]
                yield [(p, self.group_size) for p in batch]

    def sample_eval_batch(self, n: int = 50) -> list[CUDAOpsProblem]:
        """Return n random problems from the test set for validation."""
        problems = self.dataset.test_problems
        return self._rng.sample(problems, min(n, len(problems)))


def build_problem_prompt(problem: CUDAOpsProblem, skill_md: str) -> tuple[str, str]:
    """
    Build (system_prompt, user_prompt) for one CUDA optimisation problem.

    The system prompt injects SKILL.md so the model has the CUDA expert
    reference the paper describes.  The user prompt provides model.py.
    """
    system_prompt = f"""You are an expert GPU kernel engineer. Your task is to optimise PyTorch models by writing custom CUDA C++ extensions.

Follow the workflow and constraints described in the skill document below.

<skill_document>
{skill_md}
</skill_document>

Your response MUST contain exactly three fenced code blocks in this order:

```cuda
// kernels/my_kernel.cu  –  pure CUDA __global__ kernels (no torch:: ops in C++)
```

```cpp
// kernels/my_kernel_binding.cpp  –  PyTorch pybind11 bindings
```

```python
# model_new.py  –  optimised model using your custom ops (no torch.* ops except tensor creation)
```

If you cannot improve the kernel meaningfully, still output all three blocks."""

    user_prompt = f"""Optimise the following PyTorch model by writing a custom CUDA extension.

Operations used: {problem.ops_str}
Source: {problem.data_source}

<model_py>
{problem.code}
</model_py>

Write optimised CUDA kernels that beat torch.compile by at least 5%."""

    return system_prompt, user_prompt
