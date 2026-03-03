"""
Correctness verification for a CUDA extension.

Runs 5 independent trials with different random inputs and checks that the
CUDA extension's output matches the reference PyTorch model within:
  atol = 1e-2  (absolute tolerance)
  rtol = 1e-2  (relative tolerance)

Also blocks torch.nn.functional calls inside ModelNew.forward to ensure the
custom CUDA code is actually being used (anti-reward-hacking measure from
the CUDA-Agent paper, Section 3.1).

Usage:
  sudo python3 -m utils.verification
"""

from __future__ import annotations

import contextlib
import sys
from typing import Any

import torch
import torch.nn.functional as F


# ── Helpers ───────────────────────────────────────────────────────────────────

def transform_tensors(data: Any, fn) -> Any:
    """Recursively apply fn to tensors in nested structures."""
    if isinstance(data, torch.Tensor):
        return fn(data)
    elif isinstance(data, (list, tuple)):
        transformed = [transform_tensors(d, fn) for d in data]
        return type(data)(transformed)
    elif isinstance(data, dict):
        return {k: transform_tensors(v, fn) for k, v in data.items()}
    return data


def check_equal(actual: Any, expected: Any, atol: float = 1e-2, rtol: float = 1e-2) -> None:
    """Recursively assert that actual and expected are numerically close."""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    elif isinstance(expected, (list, tuple)):
        for a, e in zip(actual, expected):
            check_equal(a, e, atol=atol, rtol=rtol)
    elif isinstance(expected, dict):
        for k in expected:
            check_equal(actual[k], expected[k], atol=atol, rtol=rtol)


@contextlib.contextmanager
def block_torch_functional():
    """
    Context manager that temporarily replaces torch.nn.functional methods
    with functions that raise RuntimeError if called.

    Ensures ModelNew does not fall back on torch.nn.functional ops.
    """
    blocked = {}
    for name in dir(F):
        fn = getattr(F, name)
        if callable(fn) and not name.startswith("_"):
            def _blocked(*args, _name=name, **kwargs):
                raise RuntimeError(
                    f"torch.nn.functional.{_name} is forbidden inside ModelNew.forward"
                )
            try:
                setattr(F, name, _blocked)
                blocked[name] = fn
            except (AttributeError, TypeError):
                pass
    try:
        yield
    finally:
        for name, fn in blocked.items():
            try:
                setattr(F, name, fn)
            except (AttributeError, TypeError):
                pass


def initialize_models():
    """Import and instantiate both Model and ModelNew, synchronising weights."""
    import importlib
    model_mod = importlib.import_module("model")
    model_new_mod = importlib.import_module("model_new")

    init_inputs = model_mod.get_init_inputs()
    m_ref = model_mod.Model(*init_inputs).cuda().eval()
    m_new = model_new_mod.ModelNew(*init_inputs).cuda().eval()

    # Synchronise shared weights
    with torch.no_grad():
        ref_sd = m_ref.state_dict()
        new_sd = m_new.state_dict()
        for k in new_sd:
            if k in ref_sd and new_sd[k].shape == ref_sd[k].shape:
                new_sd[k].copy_(ref_sd[k])
        m_new.load_state_dict(new_sd, strict=False)

    return m_ref, m_new


def build_inputs():
    """Generate and move a fresh set of inputs to the GPU."""
    import importlib
    model_mod = importlib.import_module("model")
    inputs = model_mod.get_inputs()
    return transform_tensors(inputs, lambda t: t.cuda())


# ── Main ──────────────────────────────────────────────────────────────────────

NUM_CHECKS = 5


def main() -> int:
    m_ref, m_new = initialize_models()
    passed = 0

    for trial in range(NUM_CHECKS):
        inputs = build_inputs()
        if not isinstance(inputs, (list, tuple)):
            inputs = [inputs]

        try:
            with torch.no_grad():
                out_ref = m_ref(*inputs)
                with block_torch_functional():
                    out_new = m_new(*inputs)
            check_equal(out_new, out_ref)
            passed += 1
        except Exception as exc:
            print(f"[FAIL] Trial {trial + 1}/{NUM_CHECKS}: {exc}", file=sys.stderr)

    print(f"VERIFICATION_PASSES={passed}/{NUM_CHECKS}")

    if passed < NUM_CHECKS:
        print(f"[FAIL] {NUM_CHECKS - passed} trial(s) failed.", file=sys.stderr)
        return 1

    print("[PASS] All verification trials passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
