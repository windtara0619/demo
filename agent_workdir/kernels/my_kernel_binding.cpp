/**
 * kernels/my_kernel_binding.cpp  –  PyTorch bindings for my_kernel.cu (TEMPLATE)
 *
 * This file is written by the RL agent.  Replace with your actual bindings.
 *
 * Rules:
 *  - Use REGISTER_OP(fn_name) to expose ops to Python
 *  - No torch::nn::functional:: calls
 *  - Use torch/types.h and torch/csrc/utils/pybind.h (faster than torch/extension.h)
 */

#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include "../binding_registry.h"

// Forward declaration (defined in my_kernel.cu)
void fused_layernorm_gelu_kernel(
    const float*, const float*, const float*,
    float*, int, int, float);

// ── Python-facing binding function ───────────────────────────────────────────

torch::Tensor fused_layernorm_gelu(
    torch::Tensor input,   // [N, H] float32 CUDA
    torch::Tensor weight,  // [H]    float32 CUDA
    torch::Tensor bias,    // [H]    float32 CUDA
    float eps = 1e-5f)
{
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.dim() == 2, "input must be 2D [N, H]");

    int N = input.size(0);
    int H = input.size(1);

    auto output = torch::empty_like(input);

    int threads = std::min(H, 1024);
    // Shared memory: 2 arrays of `threads` floats
    size_t smem_bytes = 2 * threads * sizeof(float);

    fused_layernorm_gelu_kernel<<<N, threads, smem_bytes>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, H, eps
    );

    return output;
}

// Register with Python module
REGISTER_OP(fused_layernorm_gelu);
