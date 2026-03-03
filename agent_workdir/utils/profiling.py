"""
Performance profiling for CUDA extension vs PyTorch baselines.

Benchmarks three implementations:
  1. Torch baseline  – original model.py with standard PyTorch ops
  2. Torch compile   – model.py wrapped with torch.compile()
  3. CUDA extension  – model_new.py using the custom kernel

Metrics: CUDA device time (microseconds per iteration)
  - 5 warmup iterations (not measured)
  - 10 profiling iterations (averaged)

Usage:
  sudo python3 -m utils.profiling          # full benchmark
  sudo python3 -m utils.profiling --single-run baseline    # single target
  sudo python3 -m utils.profiling --iters 20
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from typing import Callable

import torch


# ── Helpers ───────────────────────────────────────────────────────────────────

def transform_tensors(data, fn):
    if isinstance(data, torch.Tensor):
        return fn(data)
    elif isinstance(data, (list, tuple)):
        return type(data)(transform_tensors(d, fn) for d in data)
    elif isinstance(data, dict):
        return {k: transform_tensors(v, fn) for k, v in data.items()}
    return data


def initialize_models():
    model_mod = importlib.import_module("model")
    model_new_mod = importlib.import_module("model_new")

    init_inputs = model_mod.get_init_inputs()
    m_ref = model_mod.Model(*init_inputs).cuda().eval()
    m_new = model_new_mod.ModelNew(*init_inputs).cuda().eval()

    # Sync weights
    with torch.no_grad():
        ref_sd = m_ref.state_dict()
        new_sd = m_new.state_dict()
        for k in new_sd:
            if k in ref_sd and new_sd[k].shape == ref_sd[k].shape:
                new_sd[k].copy_(ref_sd[k])
        m_new.load_state_dict(new_sd, strict=False)

    return m_ref, m_new


def build_inputs():
    model_mod = importlib.import_module("model")
    inputs = model_mod.get_inputs()
    return transform_tensors(inputs, lambda t: t.cuda())


def benchmark_model(
    fn: Callable,
    inputs,
    warmup: int = 5,
    iters: int = 10,
) -> float:
    """Return average elapsed wall-clock time in seconds over `iters` iterations."""
    if not isinstance(inputs, (list, tuple)):
        inputs = [inputs]

    with torch.no_grad():
        for _ in range(warmup):
            fn(*inputs)
        torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(iters):
            fn(*inputs)
        torch.cuda.synchronize()
        end = time.perf_counter()

    return (end - start) / iters


def print_results(
    t_baseline: float,
    t_compile: float,
    t_new: float,
) -> None:
    """Print a formatted comparison table."""
    print("\n" + "=" * 60)
    print(f"{'Implementation':<25} {'Time (µs/iter)':>15} {'Speedup vs compile':>20}")
    print("-" * 60)

    def _fmt(t: float, ref: float) -> str:
        return f"{t * 1e6:>15.2f} {ref / max(t, 1e-12):>20.2f}x"

    print(f"{'Torch baseline':<25}" + _fmt(t_baseline, t_compile))
    print(f"{'Torch compile':<25}" + _fmt(t_compile, t_compile))
    print(f"{'CUDA extension':<25}" + _fmt(t_new, t_compile))
    print("=" * 60)

    speedup_vs_eager = t_baseline / max(t_new, 1e-12)
    speedup_vs_compile = t_compile / max(t_new, 1e-12)
    print(f"\nSPEEDUP_VS_EAGER={speedup_vs_eager:.6f}")
    print(f"SPEEDUP_VS_COMPILE={speedup_vs_compile:.6f}")

    if speedup_vs_compile >= 1.05:
        print("\n[PASS] CUDA extension beats torch.compile by ≥5%")
    else:
        pct = (speedup_vs_compile - 1) * 100
        print(f"\n[INFO] CUDA extension is {pct:+.1f}% vs torch.compile (need ≥5%)")


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Profile CUDA extension vs PyTorch baselines")
    p.add_argument("--iters", type=int, default=10, help="Number of timed iterations")
    p.add_argument("--warmup", type=int, default=5, help="Number of warmup iterations")
    p.add_argument(
        "--single-run",
        choices=["baseline", "compile", "extension"],
        help="Run only one target (no timing output)",
    )
    return p.parse_args()


def run_single(target: str, m_ref, m_new, inputs: list) -> None:
    """Execute a single target without benchmarking (for debugging)."""
    with torch.no_grad():
        if target == "baseline":
            out = m_ref(*inputs)
        elif target == "compile":
            m_c = torch.compile(m_ref)
            out = m_c(*inputs)
        else:
            out = m_new(*inputs)
    print(f"[{target}] Output shape: {out.shape if hasattr(out, 'shape') else type(out)}")


def main() -> int:
    args = parse_args()
    m_ref, m_new = initialize_models()
    inputs = build_inputs()
    if not isinstance(inputs, (list, tuple)):
        inputs = [inputs]

    if args.single_run:
        run_single(args.single_run, m_ref, m_new, inputs)
        return 0

    m_compile = torch.compile(m_ref)

    print("Benchmarking… (warmup + timed iterations)")
    t_baseline = benchmark_model(m_ref, inputs, warmup=args.warmup, iters=args.iters)
    t_compile = benchmark_model(m_compile, inputs, warmup=args.warmup, iters=args.iters)
    t_new = benchmark_model(m_new, inputs, warmup=args.warmup, iters=args.iters)

    print_results(t_baseline, t_compile, t_new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
