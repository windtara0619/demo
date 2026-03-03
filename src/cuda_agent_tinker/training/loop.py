"""
GRPO-based RL training loop using the Tinker API.

Implements the training approach from the CUDA-Agent paper adapted to use
Tinker's three primitives:
  - SamplingClient.sample()      → generate kernel solutions
  - TrainingClient.forward_backward() → compute policy gradient loss
  - TrainingClient.optim_step()  → update model weights

Training algorithm: GRPO (Group Relative Policy Optimisation)
  - Same as the PPO warm-up described in the paper (Section 3.2)
  - Rewards are normalised within rollout groups for stable training
  - KL regularisation disabled to match the paper's setup

Paper reference: arxiv 2602.24286, Section 3.2 and Appendix A.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import yaml

logger = logging.getLogger(__name__)


# ── Metrics ───────────────────────────────────────────────────────────────────

@dataclass
class StepMetrics:
    batch_idx: int
    mean_reward: float
    std_reward: float
    min_reward: float
    max_reward: float
    correct_rate: float       # fraction of rollouts with reward >= 1
    beats_eager_rate: float   # fraction with reward >= 2
    beats_both_rate: float    # fraction with reward == 3
    compile_fail_rate: float
    n_constant_groups: int    # groups filtered due to uniform reward
    loss: float
    elapsed_s: float

    def to_dict(self) -> dict:
        return asdict(self)


def _compute_step_metrics(
    batch_idx: int,
    rewards: list[int],
    compile_fails: int,
    n_constant_groups: int,
    loss: float,
    elapsed_s: float,
) -> StepMetrics:
    n = max(len(rewards), 1)
    return StepMetrics(
        batch_idx=batch_idx,
        mean_reward=sum(rewards) / n,
        std_reward=(sum((r - sum(rewards) / n) ** 2 for r in rewards) / n) ** 0.5,
        min_reward=min(rewards) if rewards else 0,
        max_reward=max(rewards) if rewards else 0,
        correct_rate=sum(1 for r in rewards if r >= 1) / n,
        beats_eager_rate=sum(1 for r in rewards if r >= 2) / n,
        beats_both_rate=sum(1 for r in rewards if r == 3) / n,
        compile_fail_rate=compile_fails / n,
        n_constant_groups=n_constant_groups,
        loss=loss,
        elapsed_s=elapsed_s,
    )


# ── Training loop ─────────────────────────────────────────────────────────────

async def run_training_loop(
    training_cfg,
    model_cfg,
) -> None:
    """
    Main async training loop.

    Args:
        training_cfg: TrainingConfig instance
        model_cfg:    ModelConfig instance
    """
    # ── Lazy imports (not installed in all environments) ──────────────────────
    import tinker  # type: ignore[import]
    from tinker import TrainingClient, SamplingClient  # type: ignore[import]

    from cuda_agent_tinker.dataset.cuda_ops_dataset import (
        CUDAOpsDataset,
        CUDAOpsDatasetBuilder,
    )
    from cuda_agent_tinker.env.cuda_agent_env import CUDAAgentEnvGroup
    from cuda_agent_tinker.env.reward import compute_normalised_advantages
    from cuda_agent_tinker.modal.app import ModalEvaluator

    # ── Setup directories ─────────────────────────────────────────────────────
    training_cfg.log_dir.mkdir(parents=True, exist_ok=True)
    training_cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    training_cfg.tensorboard_dir.mkdir(parents=True, exist_ok=True)

    log_file = training_cfg.log_dir / "train.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file),
        ],
    )

    # ── Load SKILL.md ─────────────────────────────────────────────────────────
    skill_path = Path(training_cfg.skill_md_path)
    if not skill_path.exists():
        raise FileNotFoundError(
            f"SKILL.md not found at {skill_path}. "
            "Run: git clone https://github.com/BytedTsinghua-SIA/CUDA-Agent agent_workdir_src "
            "and copy agent_workdir/ into the project root."
        )
    skill_md = skill_path.read_text()
    logger.info("Loaded SKILL.md (%d chars)", len(skill_md))

    # ── Load dataset ──────────────────────────────────────────────────────────
    logger.info("Loading CUDA-Agent-Ops-6K dataset…")
    dataset = CUDAOpsDataset(
        hf_name=training_cfg.hf_dataset_name,
        test_frac=training_cfg.test_frac,
        seed=training_cfg.dataset_seed,
    )
    logger.info(
        "Dataset: %d train / %d test problems",
        len(dataset.train_problems),
        len(dataset.test_problems),
    )
    dataset_builder = CUDAOpsDatasetBuilder(
        dataset=dataset,
        batch_size=training_cfg.batch_size,
        group_size=training_cfg.group_size,
        epochs=training_cfg.epochs,
    )

    # ── Modal evaluator ───────────────────────────────────────────────────────
    evaluator = ModalEvaluator()

    # ── Tinker clients ────────────────────────────────────────────────────────
    tinker_api_key = os.environ.get("TINKER_API_KEY")
    if not tinker_api_key:
        raise EnvironmentError("TINKER_API_KEY environment variable not set.")

    logger.info("Initialising Tinker training client for model: %s", model_cfg.model_name)
    training_client = TrainingClient(
        model=model_cfg.model_name,
        api_key=tinker_api_key,
        lora_rank=model_cfg.lora_rank,
        lora_alpha=model_cfg.lora_alpha,
        learning_rate=training_cfg.learning_rate,
    )

    # Handle checkpoint resumption
    start_batch = 0
    if training_cfg.load_checkpoint_path:
        ckpt_path = Path(training_cfg.load_checkpoint_path)
        ckpt_index = ckpt_path / "checkpoints.jsonl"
        if ckpt_index.exists():
            lines = ckpt_index.read_text().strip().splitlines()
            if lines:
                last = json.loads(lines[-1])
                start_batch = last.get("batch_idx", 0) + 1
                logger.info("Resuming from checkpoint at batch %d", start_batch)
                training_client.load_checkpoint(last["checkpoint_path"])

    sampling_client = SamplingClient(training_client=training_client)

    # ── W&B ───────────────────────────────────────────────────────────────────
    wandb_run = None
    if training_cfg.wandb_project:
        try:
            import wandb  # type: ignore[import]
            wandb_run = wandb.init(
                project=training_cfg.wandb_project,
                name=training_cfg.wandb_name or training_cfg.log_dir.name,
                config={
                    "model": model_cfg.model_name,
                    "lora_rank": model_cfg.lora_rank,
                    "batch_size": training_cfg.batch_size,
                    "group_size": training_cfg.group_size,
                    "lr": training_cfg.learning_rate,
                    "epochs": training_cfg.epochs,
                    "dataset": training_cfg.hf_dataset_name,
                },
            )
        except ImportError:
            logger.warning("wandb not installed, skipping W&B logging")

    # ── TensorBoard ───────────────────────────────────────────────────────────
    try:
        from torch.utils.tensorboard import SummaryWriter  # type: ignore[import]
        tb_writer = SummaryWriter(log_dir=str(training_cfg.tensorboard_dir))
    except ImportError:
        tb_writer = None

    # ── Main training loop ────────────────────────────────────────────────────
    metrics_log: list[dict] = []
    global_step = 0

    logger.info("Starting GRPO training loop…")

    for batch_idx, problem_group_list in enumerate(dataset_builder.iter_batches()):
        if batch_idx < start_batch:
            continue

        t0 = time.perf_counter()

        # ── Build env groups ──────────────────────────────────────────────────
        env_groups = [
            CUDAAgentEnvGroup(
                problem=problem,
                skill_md=skill_md,
                modal_evaluator=evaluator,
                group_size=group_size,
            )
            for problem, group_size in problem_group_list
        ]

        # ── Collect prompts ───────────────────────────────────────────────────
        all_system_prompts: list[str] = []
        all_user_prompts: list[str] = []
        group_boundaries: list[tuple[int, int]] = []  # (start, end) indices

        idx = 0
        for grp in env_groups:
            prompts = grp.get_prompts()
            start = idx
            for sys_p, usr_p in prompts:
                all_system_prompts.append(sys_p)
                all_user_prompts.append(usr_p)
                idx += 1
            group_boundaries.append((start, idx))

        # ── Sample completions via Tinker ─────────────────────────────────────
        logger.debug("Sampling %d completions…", len(all_user_prompts))
        completions = await sampling_client.sample_batch(
            system_prompts=all_system_prompts,
            user_prompts=all_user_prompts,
            max_new_tokens=model_cfg.max_new_tokens,
            temperature=model_cfg.temperature,
        )

        # ── Evaluate on GPU ───────────────────────────────────────────────────
        all_rewards: list[int] = []
        compile_fails = 0
        n_constant_groups = 0
        all_advantages: list[float] = []

        for grp, (start, end) in zip(env_groups, group_boundaries):
            group_completions = completions[start:end]
            results = grp.step_all(group_completions)

            group_rewards = [r for r, _, _ in results]
            for reward, eval_res, _ in results:
                if not eval_res.compiled:
                    compile_fails += 1

            # GRPO: normalise rewards within the group
            advantages = grp.compute_advantages(
                group_rewards,
                filter_constant=training_cfg.filter_constant_groups,
            )
            if all(a == 0.0 for a in advantages):
                n_constant_groups += 1

            all_rewards.extend(group_rewards)
            all_advantages.extend(advantages)

        # ── Policy gradient update via Tinker ─────────────────────────────────
        # Build training data: (prompt, completion, advantage) triples
        training_data = [
            {
                "system": all_system_prompts[i],
                "user": all_user_prompts[i],
                "completion": completions[i],
                "advantage": all_advantages[i],
            }
            for i in range(len(completions))
        ]

        # Remove data with zero advantage (filtered constant groups)
        training_data = [d for d in training_data if d["advantage"] != 0.0]

        total_loss = 0.0
        if training_data:
            # Gradient accumulation across substeps
            chunk_size = max(1, len(training_data) // training_cfg.n_substeps)
            for sub_idx in range(training_cfg.n_substeps):
                chunk = training_data[
                    sub_idx * chunk_size : (sub_idx + 1) * chunk_size
                ]
                if not chunk:
                    continue
                loss = await training_client.forward_backward(
                    data=chunk,
                    kl_coeff=training_cfg.kl_coeff,
                )
                total_loss += loss

            await training_client.optim_step()

        elapsed = time.perf_counter() - t0
        metrics = _compute_step_metrics(
            batch_idx=batch_idx,
            rewards=all_rewards,
            compile_fails=compile_fails,
            n_constant_groups=n_constant_groups,
            loss=total_loss / max(training_cfg.n_substeps, 1),
            elapsed_s=elapsed,
        )
        metrics_log.append(metrics.to_dict())

        # ── Log ───────────────────────────────────────────────────────────────
        logger.info(
            "batch=%d reward=%.3f±%.3f correct=%.1f%% beats_both=%.1f%% "
            "compile_fail=%.1f%% loss=%.4f elapsed=%.1fs",
            batch_idx,
            metrics.mean_reward,
            metrics.std_reward,
            metrics.correct_rate * 100,
            metrics.beats_both_rate * 100,
            metrics.compile_fail_rate * 100,
            metrics.loss,
            metrics.elapsed_s,
        )

        if tb_writer:
            for k, v in metrics.to_dict().items():
                if isinstance(v, (int, float)):
                    tb_writer.add_scalar(f"train/{k}", v, global_step)

        if wandb_run:
            wandb_run.log({f"train/{k}": v for k, v in metrics.to_dict().items()}, step=global_step)

        global_step += 1

        # ── Checkpoint ────────────────────────────────────────────────────────
        if (batch_idx + 1) % training_cfg.checkpoint_every_n_batches == 0:
            ckpt_path = training_cfg.checkpoint_dir / f"batch_{batch_idx:06d}"
            ckpt_path.mkdir(exist_ok=True)
            await training_client.save_checkpoint(str(ckpt_path))
            with open(training_cfg.checkpoint_dir / "checkpoints.jsonl", "a") as f:
                f.write(
                    json.dumps({"batch_idx": batch_idx, "checkpoint_path": str(ckpt_path)})
                    + "\n"
                )
            logger.info("Checkpoint saved to %s", ckpt_path)

    # ── Final checkpoint ──────────────────────────────────────────────────────
    final_ckpt = training_cfg.checkpoint_dir / "final"
    final_ckpt.mkdir(exist_ok=True)
    await training_client.save_checkpoint(str(final_ckpt))
    logger.info("Training complete. Final checkpoint at %s", final_ckpt)

    # Save full metrics log
    with open(training_cfg.log_dir / "metrics.json", "w") as f:
        json.dump(metrics_log, f, indent=2)

    if tb_writer:
        tb_writer.close()
    if wandb_run:
        wandb_run.finish()


def main() -> None:
    asyncio.run(run_training_loop_from_cli())


async def run_training_loop_from_cli() -> None:
    """Entry point that parses CLI overrides and delegates to run_training_loop."""
    import sys

    from omegaconf import OmegaConf  # type: ignore[import]

    from cuda_agent_tinker.config.configs import ModelConfig, TrainingConfig

    # Collect --config path and additional key=value overrides
    config_path = None
    overrides = []
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]
            i += 2
        else:
            overrides.append(args[i])
            i += 1

    if config_path:
        base_cfg = OmegaConf.load(config_path)
    else:
        base_cfg = OmegaConf.structured({"training": {}, "model": {}})

    if overrides:
        cli_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(base_cfg, cli_cfg)
    else:
        cfg = base_cfg

    training_dict = OmegaConf.to_container(cfg.get("training", {}), resolve=True)
    model_dict = OmegaConf.to_container(cfg.get("model", {}), resolve=True)

    # Top-level keys like log_path, wandb_project etc.
    top_keys = {
        k: v
        for k, v in OmegaConf.to_container(cfg, resolve=True).items()
        if k not in ("training", "model")
    }
    training_dict.update(top_keys)

    training_cfg = TrainingConfig(**{k: v for k, v in training_dict.items() if hasattr(TrainingConfig, k)})
    model_cfg = ModelConfig(**{k: v for k, v in model_dict.items() if hasattr(ModelConfig, k)})

    await run_training_loop(training_cfg=training_cfg, model_cfg=model_cfg)
