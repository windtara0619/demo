/**
 * kernels/my_kernel.cu  –  EXAMPLE kernel (TEMPLATE)
 *
 * This file is written by the RL agent.  Replace with your actual CUDA kernels.
 *
 * Rules:
 *  - Pure CUDA only (no torch:: ops, no ATen)
 *  - Pair every kernel with a corresponding binding in my_kernel_binding.cpp
 *  - Use the headers below (faster compilation than torch/extension.h):
 *      #include <torch/types.h>
 *      #include <torch/csrc/utils/pybind.h>
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/types.h>

// ── Example: fused LayerNorm + GELU ──────────────────────────────────────────
// Replace this with your actual optimised implementation.

__device__ inline float gelu_approx(float x) {
    // Tanh approximation of GELU (matches PyTorch's default)
    const float c = 0.044715f;
    const float sqrt_2_over_pi = 0.7978845608f;
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + c * x3)));
}

__global__ void fused_layernorm_gelu_kernel(
    const float* __restrict__ input,   // [N, H]
    const float* __restrict__ weight,  // [H]
    const float* __restrict__ bias,    // [H]
    float* __restrict__ output,        // [N, H]
    int N,
    int H,
    float eps)
{
    // Each block handles one row of the input
    int row = blockIdx.x;
    if (row >= N) return;

    const float* x = input + row * H;
    float* y = output + row * H;

    // Compute mean and variance using shared memory reduction
    extern __shared__ float smem[];
    float* s_sum  = smem;
    float* s_sum2 = smem + blockDim.x;

    float local_sum = 0.f, local_sum2 = 0.f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = x[i];
        local_sum  += v;
        local_sum2 += v * v;
    }
    s_sum[threadIdx.x]  = local_sum;
    s_sum2[threadIdx.x] = local_sum2;
    __syncthreads();

    // Tree reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x]  += s_sum[threadIdx.x + stride];
            s_sum2[threadIdx.x] += s_sum2[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float mean = s_sum[0] / H;
    float var  = s_sum2[0] / H - mean * mean;
    float inv_std = rsqrtf(var + eps);

    // Normalise + scale/shift + GELU
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float norm_val = (x[i] - mean) * inv_std;
        float scaled   = norm_val * weight[i] + bias[i];
        y[i] = gelu_approx(scaled);
    }
}
