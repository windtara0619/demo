# CUDA-Agent Tinker

Reproduction of **"CUDA-Agent: Large-Scale Agentic RL for CUDA Kernel Generation"**
([arxiv: 2602.24286](https://arxiv.org/abs/2602.24286)) using the [Tinker](https://thinkingmachines.ai/tinker/) RL fine-tuning API.

---

## What This Is

The CUDA-Agent paper trains a language model with reinforcement learning to write
optimised CUDA kernels that beat `torch.compile`.  This repo reproduces that
training pipeline using:

| Paper component | This repo |
|---|---|
| Seed1.6 (proprietary 230B MoE) | Any open model via Tinker LoRA (default: `Qwen3-30B-A3B`) |
| PPO + multi-stage training | GRPO via Tinker API (Stage 1 equivalent) |
| CUDA-Agent-Ops-6K dataset | Same public dataset from HuggingFace |
| Internal GPU sandbox | Modal Labs (same approach as kernelbench-tinker) |
| Discrete {-1, 1, 2, 3} reward | Exactly reproduced (Section 3.3 of paper) |
| KernelBench evaluation | Same benchmark |

---

## Repository Structure

```
cuda-agent-tinker/
├── pyproject.toml                      # Dependencies
├── justfile                            # Convenience task runner
├── .env.example                        # Required API keys
│
├── agent_workdir/                      # CUDA workspace template (from CUDA-Agent repo)
│   ├── SKILL.md                        # Skill doc injected as model context
│   ├── model.py                        # Reference model (replaced per-problem during training)
│   ├── model_new.py                    # Agent writes this (template placeholder)
│   ├── binding.cpp                     # pybind11 entry point (read-only)
│   ├── binding_registry.h              # REGISTER_OP macro (read-only)
│   └── utils/
│       ├── compile.sh / compile.py     # CUDA extension compilation
│       ├── verification.py             # Correctness check (5 trials, atol/rtol=1e-2)
│       └── profiling.py               # Performance benchmark
│
└── src/cuda_agent_tinker/
    ├── config/
    │   ├── configs.py                  # Typed configuration dataclasses
    │   └── train_config.yaml           # Training hyperparameters
    ├── dataset/
    │   └── cuda_ops_dataset.py         # CUDA-Agent-Ops-6K loader + prompt builder
    ├── env/
    │   ├── cuda_agent_env.py           # RL environment + response parser
    │   └── reward.py                   # Discrete {-1,1,2,3} reward + GRPO advantages
    ├── modal/
    │   └── app.py                      # Modal GPU sandbox for kernel evaluation
    ├── training/
    │   └── loop.py                     # Tinker GRPO training loop
    └── scripts/
        ├── train.py                    # Training entry point
        └── eval.py                     # KernelBench evaluation entry point
```

---

## Quick Start

### 1. Install dependencies

```bash
# Install uv (fast Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env and fill in:
#   TINKER_API_KEY  – from https://console.tinker.thinkingmachines.ai
#   MODAL_TOKEN_ID / MODAL_TOKEN_SECRET – from https://modal.com
```

Set up Modal authentication:
```bash
uv run modal setup
```

### 3. Deploy the GPU evaluation sandbox

```bash
just deploy
# or: uv run modal deploy src/cuda_agent_tinker/modal/app.py
```

### 4. Launch training

```bash
just train run=my_experiment
```

This will:
- Load CUDA-Agent-Ops-6K (5,700 training problems)
- For each batch: sample completions → evaluate on Modal GPU → compute discrete rewards → GRPO update

### 5. Evaluate on KernelBench

```bash
just eval run=my_experiment level=1
just eval run=my_experiment level=2
just eval run=my_experiment level=3
```

---

## Training Details

### Reward Scheme (from paper Section 3.3)

| Score | Condition |
|-------|-----------|
| **-1** | Kernel fails to compile or produces wrong output |
| **1** | Correct but not meaningfully faster than baselines |
| **2** | Correct + >5% speedup over eager PyTorch only |
| **3** | Correct + >5% speedup over **both** eager and `torch.compile` |

This discrete scheme was chosen by the authors to avoid "outliers and bias toward
easy kernels" that raw continuous speedup metrics produce.

### Algorithm: GRPO (Group Relative Policy Optimisation)

Each problem is rolled out `group_size` times.  Rewards are normalised within
each group before computing the policy gradient loss:

```
advantage_i = (reward_i - mean(group)) / std(group)
```

Groups where all rewards are identical are filtered out (zero gradient).

### Hyperparameters (from `train_config.yaml`)

| Parameter | Value | Paper value |
|-----------|-------|-------------|
| Base model | Qwen3-30B-A3B | Seed1.6 (230B MoE) |
| LoRA rank | 64 | N/A (full fine-tune) |
| Batch size | 8 problems | Global batch 1024 |
| Group size | 16 rollouts/problem | N/A |
| Learning rate | 2e-6 | actor LR: 3e-6 |
| Context length | 16,384 tokens | 131,072 (stage 4) |
| KL coefficient | 0.0 | 0.0 |
| Training epochs | 30 | 150 steps |

### Multi-stage training (paper Section 3.2)

The paper uses 4 stages:
1. **Single-turn PPO warm-up** – this repo implements this stage
2. **Rejection Fine-Tuning (RFT)** – use positive-reward trajectories for SFT
3. **Value pretraining** – critic initialisation (requires PPO, not GRPO)
4. **Full agentic PPO** – 131k context, up to 150 turns

This repo implements **Stage 1 equivalent** via GRPO.  Stages 2–4 require
infrastructure beyond what Tinker currently exposes but are tracked in the
paper's ablation study (removing RFT or value pretraining causes training collapse).

---

## Monitoring

```bash
just logs run=my_experiment   # TensorBoard
just status run=my_experiment  # tail training log
```

---

## Datasets and References

- **Training dataset**: [CUDA-Agent-Ops-6K](https://huggingface.co/datasets/BytedTsinghua-SIA/CUDA-Agent-Ops-6K) (CC-BY-4.0)
- **Evaluation benchmark**: [KernelBench](https://github.com/ScalingIntelligence/KernelBench)
- **Paper**: [arxiv 2602.24286](https://arxiv.org/abs/2602.24286)
- **Official code**: [BytedTsinghua-SIA/CUDA-Agent](https://github.com/BytedTsinghua-SIA/CUDA-Agent)
- **Tinker**: [thinkingmachines.ai/tinker](https://thinkingmachines.ai/tinker/)
- **KernelBench-Tinker** (inspiration): [ScalingIntelligence/kernelbench-tinker](https://github.com/ScalingIntelligence/kernelbench-tinker)
