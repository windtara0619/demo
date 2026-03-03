"""
Evaluation entry point.

Evaluates a fine-tuned Tinker checkpoint (or a base model) on KernelBench,
the benchmark used in the CUDA-Agent paper.

KernelBench has 250 tasks across 3 levels:
  Level 1 – 100 single operators
  Level 2 – 100 operator sequences
  Level 3 – 50 complex fused tasks

Metrics reported (from the paper):
  - Pass rate      : fraction of tasks producing correct output
  - Faster rate    : fraction of tasks where custom kernel beats torch.compile
  - Geomean speedup: geometric mean speedup ratio vs torch.compile

Usage:
  # Evaluate a fine-tuned checkpoint
  python -m cuda_agent_tinker.scripts.eval \\
    checkpoint_path=./runs/my_experiment/checkpoints/final \\
    level=1 \\
    output_path=./runs/my_experiment/eval_level1.json

  # Evaluate the base model (no fine-tuning)
  python -m cuda_agent_tinker.scripts.eval \\
    model_name=Qwen/Qwen2.5-Coder-7B-Instruct \\
    level=1 \\
    output_path=./runs/baseline_level1.json

  # or via justfile:
  just eval run=my_experiment level=1
  just eval-base
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class EvalSummary:
    level: int
    n_problems: int
    pass_rate: float
    faster_rate: float
    geomean_speedup: float
    mean_speedup: float
    results: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)

    def print_table(self) -> None:
        print(f"\n{'=' * 55}")
        print(f" KernelBench Level-{self.level} Evaluation Results")
        print(f"{'=' * 55}")
        print(f" Problems evaluated : {self.n_problems}")
        print(f" Pass rate          : {self.pass_rate * 100:.1f}%")
        print(f" Faster rate        : {self.faster_rate * 100:.1f}%  (vs torch.compile)")
        print(f" Geomean speedup    : {self.geomean_speedup:.3f}x  (vs torch.compile)")
        print(f" Mean speedup       : {self.mean_speedup:.3f}x")
        print(f"{'=' * 55}\n")


def _compute_summary(level: int, results: list[dict]) -> EvalSummary:
    n = len(results)
    if n == 0:
        return EvalSummary(level=level, n_problems=0, pass_rate=0, faster_rate=0,
                           geomean_speedup=0, mean_speedup=0, results=[])

    passes = sum(1 for r in results if r.get("correct", False))
    faster = sum(1 for r in results if r.get("speedup_vs_compile", 0) >= 1.05)

    speedups = [r.get("speedup_vs_compile", 0.0) for r in results if r.get("correct", False)]
    if speedups:
        geomean = math.exp(sum(math.log(max(s, 1e-6)) for s in speedups) / len(speedups))
        mean_s = sum(speedups) / len(speedups)
    else:
        geomean = 0.0
        mean_s = 0.0

    return EvalSummary(
        level=level,
        n_problems=n,
        pass_rate=passes / n,
        faster_rate=faster / n,
        geomean_speedup=geomean,
        mean_speedup=mean_s,
        results=results,
    )


async def run_eval(
    model_name: Optional[str],
    checkpoint_path: Optional[str],
    level: int,
    output_path: str,
    num_problems: Optional[int],
    max_new_tokens: int,
    temperature: float,
) -> EvalSummary:
    """
    Evaluate a model on KernelBench using the CUDA-Agent agent_workdir setup.

    Downloads the KernelBench problems, generates solutions via the Tinker
    SamplingClient, evaluates on Modal, and computes summary statistics.
    """
    # ── Lazy imports ──────────────────────────────────────────────────────────
    import tinker  # type: ignore[import]
    from tinker import SamplingClient  # type: ignore[import]

    from cuda_agent_tinker.env.cuda_agent_env import parse_model_response
    from cuda_agent_tinker.modal.app import ModalEvaluator

    skill_path = Path("agent_workdir/SKILL.md")
    if not skill_path.exists():
        raise FileNotFoundError("agent_workdir/SKILL.md not found.")
    skill_md = skill_path.read_text()

    # ── Load KernelBench problems ─────────────────────────────────────────────
    # KernelBench stores problems as Python files; we treat them like Ops-6K problems
    try:
        from datasets import load_dataset  # type: ignore[import]
        kb_dataset = load_dataset("ScalingIntelligence/KernelBench", split=f"level_{level}")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load KernelBench level {level}: {exc}\n"
            "Install KernelBench: pip install kernelbench  or  "
            "git clone https://github.com/ScalingIntelligence/KernelBench"
        )

    problems = list(kb_dataset)
    if num_problems:
        problems = problems[:num_problems]

    logger.info("Evaluating %d KernelBench level-%d problems", len(problems), level)

    # ── Tinker sampling client ────────────────────────────────────────────────
    tinker_api_key = os.environ.get("TINKER_API_KEY")
    if not tinker_api_key:
        raise EnvironmentError("TINKER_API_KEY not set.")

    if checkpoint_path:
        from tinker import TrainingClient  # type: ignore[import]
        tc = TrainingClient(api_key=tinker_api_key)
        tc.load_checkpoint(checkpoint_path)
        sampling_client = SamplingClient(training_client=tc)
    else:
        sampling_client = SamplingClient(
            model=model_name or "Qwen/Qwen2.5-Coder-7B-Instruct",
            api_key=tinker_api_key,
        )

    evaluator = ModalEvaluator()

    # ── Generate and evaluate solutions ──────────────────────────────────────
    from cuda_agent_tinker.dataset.cuda_ops_dataset import CUDAOpsProblem, build_problem_prompt

    system_prompts, user_prompts, raw_codes = [], [], []
    for prob in problems:
        # KernelBench uses "code" or "problem_code" field
        code = prob.get("code", prob.get("problem_code", ""))
        raw_codes.append(code)
        ops = prob.get("ops", ["unknown"])
        dummy = CUDAOpsProblem(ops=ops if isinstance(ops, list) else [ops],
                               data_source="kernelbench",
                               code=code)
        sys_p, usr_p = build_problem_prompt(dummy, skill_md)
        system_prompts.append(sys_p)
        user_prompts.append(usr_p)

    completions = await sampling_client.sample_batch(
        system_prompts=system_prompts,
        user_prompts=user_prompts,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )

    # ── Evaluate on Modal GPUs ────────────────────────────────────────────────
    eval_inputs = []
    parsed_results = []
    for code, completion in zip(raw_codes, completions):
        parsed = parse_model_response(completion)
        parsed_results.append(parsed)
        eval_inputs.append({
            "model_code": code,
            "kernel_cu": parsed.kernel_cu if parsed.is_valid else "",
            "binding_cpp": parsed.binding_cpp if parsed.is_valid else "",
            "model_new_py": parsed.model_new_py if parsed.is_valid else "",
        })

    eval_results = evaluator.evaluate_batch(eval_inputs)

    # ── Collate results ───────────────────────────────────────────────────────
    all_results = []
    for i, (prob, parsed, ev) in enumerate(zip(problems, parsed_results, eval_results)):
        all_results.append({
            "problem_idx": i,
            "problem_id": prob.get("id", str(i)),
            "parse_ok": parsed.is_valid,
            "compiled": ev.compiled,
            "correct": ev.correct,
            "tests_passed": ev.tests_passed,
            "tests_total": ev.tests_total,
            "speedup_vs_eager": ev.speedup_vs_eager,
            "speedup_vs_compile": ev.speedup_vs_compile,
            "error_msg": ev.error_msg,
        })

    summary = _compute_summary(level, all_results)
    summary.print_table()

    # Save to file
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(summary.to_dict(), f, indent=2)
    logger.info("Results saved to %s", output_file)

    return summary


async def run_eval_from_cli() -> None:
    """Parse CLI key=value args and delegate to run_eval."""
    from omegaconf import OmegaConf  # type: ignore[import]

    from cuda_agent_tinker.config.configs import EvalConfig

    args = sys.argv[1:]
    i = 0
    config_path = None
    overrides = []
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            config_path = args[i + 1]
            i += 2
        else:
            overrides.append(args[i])
            i += 1

    base = OmegaConf.structured(EvalConfig)
    if config_path:
        base = OmegaConf.merge(base, OmegaConf.load(config_path))
    if overrides:
        base = OmegaConf.merge(base, OmegaConf.from_dotlist(overrides))

    cfg = OmegaConf.to_object(base)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    await run_eval(
        model_name=cfg.model_name,
        checkpoint_path=cfg.checkpoint_path,
        level=cfg.level,
        output_path=cfg.output_path,
        num_problems=cfg.num_problems,
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature,
    )


def main() -> None:
    asyncio.run(run_eval_from_cli())


if __name__ == "__main__":
    main()
