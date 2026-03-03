# CUDA-Agent Tinker – convenience task runner
# Usage: just <recipe> [args]

set dotenv-load := true

# ── Setup ─────────────────────────────────────────────────────────────────────

# Install dependencies with uv
install:
    curl -LsSf https://astral.sh/uv/install.sh | sh
    uv sync

# Deploy Modal evaluation app (required before training)
deploy:
    uv run modal deploy src/cuda_agent_tinker/modal/app.py

# ── Training ──────────────────────────────────────────────────────────────────

# Start a new training run
train run="default":
    uv run python -m cuda_agent_tinker.scripts.train \
        --config src/cuda_agent_tinker/config/train_config.yaml \
        log_path=./runs/{{run}}

# Resume a training run from last checkpoint
resume run="default":
    uv run python -m cuda_agent_tinker.scripts.train \
        --config src/cuda_agent_tinker/config/train_config.yaml \
        log_path=./runs/{{run}} \
        load_checkpoint_path=./runs/{{run}}

# ── Evaluation ────────────────────────────────────────────────────────────────

# Evaluate a fine-tuned checkpoint on KernelBench
eval run="default" level="1":
    uv run python -m cuda_agent_tinker.scripts.eval \
        checkpoint_path=./runs/{{run}}/checkpoints/final \
        level={{level}} \
        output_path=./runs/{{run}}/eval_level{{level}}.json

# Evaluate the base model (no fine-tuning)
eval-base model="Qwen/Qwen2.5-Coder-7B-Instruct" level="1":
    uv run python -m cuda_agent_tinker.scripts.eval \
        model_name={{model}} \
        level={{level}} \
        output_path=./runs/baseline_level{{level}}.json

# ── Monitoring ────────────────────────────────────────────────────────────────

# Launch TensorBoard
logs run="default":
    uv run tensorboard --logdir ./runs/{{run}}/tensorboard --port 6006

# Show training status (last N log lines)
status run="default" n="50":
    tail -n {{n}} ./runs/{{run}}/train.log 2>/dev/null || echo "No log found at ./runs/{{run}}/train.log"
