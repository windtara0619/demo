"""
Training configuration dataclass.

Mirrors the structure used in kernelbench-tinker but parameterised for
the CUDA-Agent-Ops-6K dataset and the paper's training hyper-parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ModelConfig:
    # Base model to fine-tune with Tinker LoRA.
    # The paper uses Seed1.6 (proprietary, 23B active / 230B total MoE).
    # Recommended open substitutes (from smallest to largest):
    #   - Qwen/Qwen2.5-Coder-7B-Instruct   (7B, good starting point)
    #   - Qwen/Qwen3-30B-A3B                (30B MoE, closest open model)
    #   - Qwen/Qwen2.5-Coder-32B-Instruct   (32B dense)
    model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct"

    # LoRA hyper-parameters
    lora_rank: int = 64
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # Generation settings
    max_new_tokens: int = 16_384
    temperature: float = 1.0
    top_p: float = 0.95


@dataclass
class TrainingConfig:
    # ── Dataset ──────────────────────────────────────────────────────────────
    hf_dataset_name: str = "BytedTsinghua-SIA/CUDA-Agent-Ops-6K"
    test_frac: float = 0.05
    dataset_seed: int = 42

    # ── Batching ─────────────────────────────────────────────────────────────
    # batch_size: number of distinct problems per gradient update
    batch_size: int = 8
    # group_size: rollouts per problem (for GRPO advantage normalisation)
    group_size: int = 16
    # n_substeps: gradient accumulation steps (mirrors Tinker substeps)
    n_substeps: int = 2
    epochs: int = 30

    # ── Optimisation ─────────────────────────────────────────────────────────
    learning_rate: float = 2e-6
    # KL regularisation (0 = disabled, as in the paper's PPO setup)
    kl_coeff: float = 0.0
    # Filter groups where all rollouts received the same reward
    filter_constant_groups: bool = True

    # ── Reward ───────────────────────────────────────────────────────────────
    # Discrete reward from the paper: {-1, 1, 2, 3}
    speedup_threshold: float = 1.05  # 5% improvement required

    # ── Logging ──────────────────────────────────────────────────────────────
    log_path: str = "./runs/default"
    checkpoint_every_n_batches: int = 10
    eval_every_n_batches: int = 50
    n_eval_problems: int = 50

    wandb_project: Optional[str] = None
    wandb_name: Optional[str] = None

    # ── Checkpoint resumption ─────────────────────────────────────────────────
    load_checkpoint_path: Optional[str] = None

    # ── Paths ─────────────────────────────────────────────────────────────────
    skill_md_path: str = "agent_workdir/SKILL.md"

    @property
    def log_dir(self) -> Path:
        return Path(self.log_path)

    @property
    def checkpoint_dir(self) -> Path:
        return self.log_dir / "checkpoints"

    @property
    def tensorboard_dir(self) -> Path:
        return self.log_dir / "tensorboard"


@dataclass
class EvalConfig:
    model_name: Optional[str] = None          # None = use checkpoint
    checkpoint_path: Optional[str] = None
    level: int = 1                             # KernelBench level (1/2/3)
    output_path: str = "./eval_results.json"
    num_problems: Optional[int] = None        # None = all problems in level
    max_new_tokens: int = 16_384
    temperature: float = 0.0                  # greedy at evaluation time
