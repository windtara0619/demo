"""
Modal GPU sandbox for CUDA kernel evaluation.

This module deploys an isolated containerised environment on Modal Labs that:
  1. Accepts model.py + kernel code from the RL training loop
  2. Writes the files to a temporary workspace mirroring agent_workdir/
  3. Compiles the CUDA extension
  4. Runs correctness verification (5 random input sets, atol/rtol=1e-2)
  5. Profiles performance vs eager and torch.compile baselines
  6. Returns an EvalResult with speedup metrics

Mirrors the Modal setup from kernelbench-tinker but adapted for the
CUDA-Agent-Ops-6K problem format (3-file output: .cu + _binding.cpp + model_new.py).
"""

from __future__ import annotations

import os
import tempfile
import textwrap
from pathlib import Path

import modal

from cuda_agent_tinker.env.reward import EvalResult

# ── Modal image ───────────────────────────────────────────────────────────────

cuda_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install(
        "gcc-12",
        "g++-12",
        "build-essential",
        "git",
    )
    .pip_install(
        "torch>=2.9.0",
        "numpy>=1.26.0",
    )
    .env({"TORCH_CUDA_ARCH_LIST": "9.0"})  # H100/H20 target
)

app = modal.App(name="cuda-agent-evaluator")

# ── GPU evaluation function ───────────────────────────────────────────────────

_VERIFICATION_TEMPLATE = """\
import sys, os
sys.path.insert(0, "{workdir}")
import torch

# ── load model and model_new ──────────────────────────────────────────────────
import importlib.util as _ilu

def _load(path, name):
    spec = _ilu.spec_from_file_location(name, path)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

model_mod = _load("{workdir}/model.py", "model")
model_new_mod = _load("{workdir}/model_new.py", "model_new")

Model = model_mod.Model
ModelNew = model_new_mod.ModelNew

get_inputs      = model_mod.get_inputs
get_init_inputs = model_mod.get_init_inputs

import contextlib
import torch.nn.functional as _F_orig

@contextlib.contextmanager
def block_torch_functional():
    import torch.nn.functional as F
    _orig_funcs = {{k: getattr(F, k) for k in dir(F) if callable(getattr(F, k))}}
    for k in _orig_funcs:
        def _blocked(*a, _name=k, **kw):
            raise RuntimeError(f"torch.nn.functional.{{_name}} is forbidden in model_new")
        try:
            setattr(F, k, _blocked)
        except (AttributeError, TypeError):
            pass
    try:
        yield
    finally:
        for k, v in _orig_funcs.items():
            try:
                setattr(F, k, v)
            except (AttributeError, TypeError):
                pass

def build_inputs():
    init_inputs = get_init_inputs()
    inputs = get_inputs()
    return [t.cuda() if isinstance(t, torch.Tensor) else t for t in inputs], init_inputs

results = []
for _ in range(5):
    try:
        inputs, init_inputs = build_inputs()
        m_ref = Model(*init_inputs).cuda().eval()
        m_new = ModelNew(*init_inputs).cuda().eval()
        # sync weights
        with torch.no_grad():
            ref_state = m_ref.state_dict()
            new_state = m_new.state_dict()
            for k in new_state:
                if k in ref_state and new_state[k].shape == ref_state[k].shape:
                    new_state[k].copy_(ref_state[k])
            m_new.load_state_dict(new_state, strict=False)
        with torch.no_grad():
            out_ref = m_ref(*inputs)
            with block_torch_functional():
                out_new = m_new(*inputs)
        if isinstance(out_ref, torch.Tensor):
            torch.testing.assert_close(out_new, out_ref, atol=1e-2, rtol=1e-2)
        else:
            for a, b in zip(out_new, out_ref):
                if isinstance(a, torch.Tensor):
                    torch.testing.assert_close(a, b, atol=1e-2, rtol=1e-2)
        results.append(True)
    except Exception as e:
        results.append(False)

passes = sum(results)
print(f"VERIFICATION_PASSES={{passes}}/{{len(results)}}")
"""

_PROFILING_TEMPLATE = """\
import sys, time
sys.path.insert(0, "{workdir}")
import torch

import importlib.util as _ilu

def _load(path, name):
    spec = _ilu.spec_from_file_location(name, path)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

model_mod = _load("{workdir}/model.py", "model")
model_new_mod = _load("{workdir}/model_new.py", "model_new")

Model = model_mod.Model
ModelNew = model_new_mod.ModelNew
get_inputs = model_mod.get_inputs
get_init_inputs = model_mod.get_init_inputs

init_inputs = get_init_inputs()
inputs = [t.cuda() if isinstance(t, torch.Tensor) else t for t in get_inputs()]

m_ref = Model(*init_inputs).cuda().eval()
m_new = ModelNew(*init_inputs).cuda().eval()

def benchmark(fn, warmup=5, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters

with torch.no_grad():
    t_baseline = benchmark(lambda: m_ref(*inputs))
    m_compile  = torch.compile(m_ref)
    t_compile  = benchmark(lambda: m_compile(*inputs))
    t_new      = benchmark(lambda: m_new(*inputs))

speedup_vs_eager   = t_baseline / max(t_new, 1e-12)
speedup_vs_compile = t_compile  / max(t_new, 1e-12)

print(f"SPEEDUP_VS_EAGER={{speedup_vs_eager:.6f}}")
print(f"SPEEDUP_VS_COMPILE={{speedup_vs_compile:.6f}}")
print(f"T_BASELINE={{t_baseline*1e6:.2f}}us T_COMPILE={{t_compile*1e6:.2f}}us T_NEW={{t_new*1e6:.2f}}us")
"""


@app.function(
    image=cuda_image,
    gpu=modal.gpu.A100(),
    timeout=180,
    max_containers=32,
    retries=modal.Retries(max_retries=3, backoff_coefficient=2.0, initial_delay=1.0),
)
def evaluate_kernel(
    model_code: str,
    kernel_cu: str,
    binding_cpp: str,
    model_new_py: str,
    num_verify_trials: int = 5,
) -> dict:
    """
    Compile and evaluate a CUDA kernel inside an isolated Modal container.

    Returns a dict that can be deserialised into an EvalResult.
    """
    import subprocess

    with tempfile.TemporaryDirectory() as workdir:
        wd = Path(workdir)

        # ── Write source files ────────────────────────────────────────────────
        (wd / "model.py").write_text(model_code)
        (wd / "model_new.py").write_text(model_new_py)

        kernels_dir = wd / "kernels"
        kernels_dir.mkdir()
        (kernels_dir / "my_kernel.cu").write_text(kernel_cu)
        (kernels_dir / "my_kernel_binding.cpp").write_text(binding_cpp)

        # Write compile.py (simplified version)
        compile_script = textwrap.dedent(f"""\
            import os, sys
            from pathlib import Path
            import torch
            from torch.utils.cpp_extension import load

            wd = Path("{workdir}")
            sources = list((wd / "kernels").glob("*.cu")) + \\
                      list((wd / "kernels").glob("*.cpp"))
            sources = [str(s) for s in sources]

            try:
                ext = load(
                    name="cuda_extension",
                    sources=sources,
                    extra_cflags=["-O3"],
                    extra_cuda_cflags=["-O3", "--use_fast_math"],
                    build_directory=str(wd / "build"),
                    verbose=False,
                )
                import shutil
                so = list((wd / "build").glob("*.so"))
                if so:
                    shutil.copy(so[0], wd / "cuda_extension.so")
                print("COMPILE_SUCCESS")
            except Exception as e:
                print(f"COMPILE_FAILED: {{e}}")
                sys.exit(1)
        """)
        (wd / "compile_ext.py").write_text(compile_script)

        # ── Compile ───────────────────────────────────────────────────────────
        compile_proc = subprocess.run(
            ["python3", str(wd / "compile_ext.py")],
            capture_output=True,
            text=True,
            timeout=90,
        )
        compiled = "COMPILE_SUCCESS" in compile_proc.stdout

        if not compiled:
            return {
                "compiled": False,
                "correct": False,
                "tests_passed": 0,
                "tests_total": num_verify_trials,
                "speedup_vs_eager": 0.0,
                "speedup_vs_compile": 0.0,
                "error_msg": compile_proc.stderr[:500] if compile_proc.stderr else compile_proc.stdout[:500],
            }

        # ── Verification ──────────────────────────────────────────────────────
        verify_script = _VERIFICATION_TEMPLATE.format(workdir=workdir)
        verify_proc = subprocess.run(
            ["python3", "-c", verify_script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        tests_passed = 0
        if "VERIFICATION_PASSES=" in verify_proc.stdout:
            try:
                info = verify_proc.stdout.split("VERIFICATION_PASSES=")[1].split("/")
                tests_passed = int(info[0])
                tests_total = int(info[1].split()[0])
            except (IndexError, ValueError):
                tests_total = num_verify_trials
        else:
            tests_total = num_verify_trials

        correct = tests_passed == tests_total

        if not correct:
            return {
                "compiled": True,
                "correct": False,
                "tests_passed": tests_passed,
                "tests_total": tests_total,
                "speedup_vs_eager": 0.0,
                "speedup_vs_compile": 0.0,
                "error_msg": verify_proc.stderr[:300] if verify_proc.stderr else "",
            }

        # ── Profiling ─────────────────────────────────────────────────────────
        profile_script = _PROFILING_TEMPLATE.format(workdir=workdir)
        profile_proc = subprocess.run(
            ["python3", "-c", profile_script],
            capture_output=True,
            text=True,
            timeout=90,
        )

        speedup_vs_eager = 0.0
        speedup_vs_compile = 0.0
        if "SPEEDUP_VS_EAGER=" in profile_proc.stdout:
            for line in profile_proc.stdout.splitlines():
                if line.startswith("SPEEDUP_VS_EAGER="):
                    speedup_vs_eager = float(line.split("=")[1])
                elif line.startswith("SPEEDUP_VS_COMPILE="):
                    speedup_vs_compile = float(line.split("=")[1])

        return {
            "compiled": True,
            "correct": True,
            "tests_passed": tests_passed,
            "tests_total": tests_total,
            "speedup_vs_eager": speedup_vs_eager,
            "speedup_vs_compile": speedup_vs_compile,
            "error_msg": "",
        }


# ── Python-side evaluator wrapper ─────────────────────────────────────────────

class ModalEvaluator:
    """
    Thin wrapper around the Modal function for use in the training loop.

    Calls are dispatched as remote Modal function invocations.
    """

    def evaluate(
        self,
        model_code: str,
        kernel_cu: str,
        binding_cpp: str,
        model_new_py: str,
    ) -> EvalResult:
        try:
            result_dict = evaluate_kernel.remote(
                model_code=model_code,
                kernel_cu=kernel_cu,
                binding_cpp=binding_cpp,
                model_new_py=model_new_py,
            )
        except Exception as exc:
            return EvalResult(
                compiled=False,
                correct=False,
                error_msg=f"Modal call failed: {exc}",
            )

        return EvalResult(
            compiled=result_dict["compiled"],
            correct=result_dict["correct"],
            tests_passed=result_dict["tests_passed"],
            tests_total=result_dict["tests_total"],
            speedup_vs_eager=result_dict["speedup_vs_eager"],
            speedup_vs_compile=result_dict["speedup_vs_compile"],
            error_msg=result_dict["error_msg"],
        )

    def evaluate_batch(
        self,
        problems: list[dict],
    ) -> list[EvalResult]:
        """
        Evaluate a batch of problems concurrently via Modal map.

        Each dict in `problems` must have keys:
          model_code, kernel_cu, binding_cpp, model_new_py
        """
        try:
            results = list(
                evaluate_kernel.map(
                    [p["model_code"] for p in problems],
                    [p["kernel_cu"] for p in problems],
                    [p["binding_cpp"] for p in problems],
                    [p["model_new_py"] for p in problems],
                )
            )
        except Exception as exc:
            return [
                EvalResult(compiled=False, correct=False, error_msg=f"Modal map failed: {exc}")
                for _ in problems
            ]

        return [
            EvalResult(
                compiled=r["compiled"],
                correct=r["correct"],
                tests_passed=r["tests_passed"],
                tests_total=r["tests_total"],
                speedup_vs_eager=r["speedup_vs_eager"],
                speedup_vs_compile=r["speedup_vs_compile"],
                error_msg=r["error_msg"],
            )
            for r in results
        ]
