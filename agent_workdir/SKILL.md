# CUDA Kernel Optimisation Skill Guide

This document defines the **workflow constraints and optimisation rules** for writing
high-performance CUDA C++ extensions that replace PyTorch operations.

---

## Critical Restrictions

The following are **hard rules** – violating any of them will cause verification to fail
or be penalised:

1. **No `torch::` or `torch::nn::functional::` calls in C++ kernel files.**
   Use raw CUDA or cuBLAS/cuDNN APIs only.
2. **No `torch.*` operations in `model_new.py`**, except tensor creation
   (`torch.zeros`, `torch.empty`, `torch.tensor`, etc.) and your custom extension calls.
3. **No third-party libraries** other than:
   - cuBLAS (GEMM operations)
   - cuDNN (Conv/ConvTranspose operations)
4. **Do not modify** `binding.cpp`, `binding_registry.h`, or any file in `utils/`.
5. **Do not use** web search, retrieval, or copying from external sources.

---

## Workspace Structure

```
agent_workdir/
├── model.py                ← ORIGINAL PyTorch model (read-only reference)
├── model_new.py            ← YOUR optimised model (import and call custom ops)
├── binding.cpp             ← Python extension entry point (DO NOT MODIFY)
├── binding_registry.h      ← Op registration header (DO NOT MODIFY)
├── kernels/
│   ├── my_kernel.cu        ← Pure CUDA __global__ kernels
│   └── my_kernel_binding.cpp ← PyTorch pybind11 bindings for your kernels
└── utils/
    ├── compile.sh          ← Compiles the CUDA extension
    ├── compile.py          ← Compilation logic
    ├── verification.py     ← Correctness check (5 random input sets)
    └── profiling.py        ← Performance benchmark vs eager + torch.compile
```

---

## Unified Workflow

Follow these steps **in order** for each optimisation attempt:

### Step 1 – Analyse the baseline

Read `model.py` carefully.  Identify:
- Which operations dominate compute time (attention, matmul, elementwise, etc.)
- Memory access patterns (read-once vs repeatedly accessed tensors)
- Fusion opportunities (consecutive elementwise ops, fused matmul+bias+activation)

### Step 2 – Write the CUDA kernel (`kernels/my_kernel.cu`)

```cuda
// kernels/my_kernel.cu
// Use ONLY raw CUDA – no torch:: headers
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void my_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        output[idx] = /* your computation */;
    }
}
```

Use these two headers instead of `torch/extension.h` for **faster compilation**:
```cpp
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
```

### Step 3 – Write the PyTorch binding (`kernels/my_kernel_binding.cpp`)

```cpp
// kernels/my_kernel_binding.cpp
#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include "binding_registry.h"  // provides REGISTER_OP macro

torch::Tensor my_op(torch::Tensor input) {
    // launch kernel, return output tensor
}

REGISTER_OP(my_op);
```

### Step 4 – Write the optimised model (`model_new.py`)

```python
# model_new.py
import torch
import cuda_extension  # the compiled .so

class ModelNew(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        # same init as Model, but store params as plain tensors
        ...

    def forward(self, x):
        return cuda_extension.my_op(x)  # call your custom op
```

### Step 5 – Compile

```bash
TORCH_CUDA_ARCH_LIST=9.0 bash utils/compile.sh
```

### Step 6 – Verify correctness

```bash
sudo python3 -m utils.verification
```

This runs 5 independent trials with random inputs and checks
`torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)`.
All 5 must pass.

### Step 7 – Profile performance

```bash
sudo python3 -m utils.profiling
```

Reports execution time for: torch baseline | torch.compile | cuda_extension.
**Goal: at least 5% faster than torch.compile**.

### Step 8 – Iterate

If the kernel is slower or incorrect:
- Read the error output carefully
- Identify the bottleneck
- Revise the kernel and repeat from Step 4

### Step 9 – Clean up

Keep only your **final, best-performing** kernel files in `kernels/`.
Remove intermediate experiments.

---

## Optimisation Priority Checklist

### Priority 1 – High impact (>50% speedup potential)

- [ ] **Kernel fusion**: Combine multiple elementwise ops into a single kernel pass
      (eliminates repeated global memory round-trips)
- [ ] **Shared memory tiling**: Load data into fast on-chip shared memory before
      reusing it (critical for matmul, conv, reduction patterns)
- [ ] **Memory coalescing**: Ensure adjacent threads access adjacent memory
      locations (transforms scattered into contiguous access patterns)

### Priority 2 – Medium impact (20–50%)

- [ ] **Vectorised loads**: Use `float2` / `float4` / `int4` for 2×–4× memory
      bandwidth improvement per thread
- [ ] **Warp-level primitives**: `__shfl_sync`, `__ballot_sync`, `__reduce_sync`
      for register-level communication without shared memory overhead
- [ ] **Occupancy tuning**: Adjust `blockDim` to maximise active warps per SM
      (check with `cudaOccupancyMaxPotentialBlockSize`)

### Priority 3 – Fine-tuning (<20%)

- [ ] **Instruction-level parallelism (ILP)**: Unroll loops so each thread computes
      multiple outputs, hiding memory latency
- [ ] **Mixed precision**: Use FP16 / TF32 for matmul-heavy kernels where accuracy
      permits (verify with atol=1e-2)
- [ ] **Prefetching / double buffering**: Overlap data loading with computation
      using `__pipeline_memcpy_async` or manual double buffering

---

## Common Issues and Solutions

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| Compilation fails: `undefined reference` | Missing `#include` or wrong function signature | Check that kernel .cu and binding .cpp are consistent |
| Verification fails: large numerical error | FP precision loss in fast-math ops | Use `--use_fast_math` carefully; add `__fadd_rn` for critical accumulations |
| Kernel slower than baseline | Poor occupancy or memory access pattern | Profile with `ncu` or check shared memory bank conflicts |
| `CUDA error: device-side assert triggered` | Out-of-bounds indexing | Add bounds checks; verify `gridDim` and `blockDim` calculations |
| `import cuda_extension` fails | Compilation succeeded but .so not in path | Check that `compile.sh` copied the .so to the workspace root |

---

## Success Criteria

| Criterion | Requirement |
|-----------|-------------|
| Correctness | All 5 verification trials pass (atol=1e-2, rtol=1e-2) |
| Performance (minimum) | > 5% faster than torch.compile |
| Performance (target) | Maximum possible speedup |
| Code organisation | `kernels/` contains only final implementation files |
| No forbidden ops | No torch.nn.functional in model_new.py; no torch:: in C++ |

---

## Key Reminders

- **Think before you code**: Estimate the expected speedup before implementing.
  If the operation is already memory-bound and you cannot reduce memory accesses,
  a CUDA kernel may not help.
- **One kernel per operation**: It is usually cleaner to write one fused kernel
  per logical operation group than many small kernels.
- **Check the architecture**: The target GPU is CUDA arch 9.0 (H100/H20).
  Use `sm_90` features: warp group matmul (WGMMA), async pipelines, TMA.
- **The profiling script is authoritative**: Do not report speedups you have not
  measured via `utils/profiling.py`.
