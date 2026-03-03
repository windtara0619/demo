"""
model_new.py – Optimised model using a custom CUDA extension (TEMPLATE).

During training the model writes this file.  This placeholder shows the
required interface:
  class ModelNew(torch.nn.Module)   – the optimised model
  (same __init__ signature as Model, same forward signature)

Rules (from SKILL.md):
  - No torch.nn.functional.* calls
  - Only tensor creation ops from torch (torch.zeros, torch.empty, etc.)
  - All computation must go through cuda_extension.<your_op>
"""

import torch
import torch.nn as nn

# Import the compiled CUDA extension
# (cuda_extension.so must exist in the workspace root after compile.sh)
try:
    import cuda_extension  # noqa: F401
except ImportError:
    pass  # Not yet compiled; will fail at runtime if ops are called


class ModelNew(nn.Module):
    """Placeholder – replace with your optimised implementation."""

    def __init__(self, hidden_size: int = 768) -> None:
        super().__init__()
        # Mirror the original model's learnable parameters
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: call cuda_extension.fused_layernorm_gelu(x, self.weight, self.bias)
        raise NotImplementedError("Replace this with your custom CUDA op calls.")
