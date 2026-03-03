"""
model.py – Reference PyTorch model (TEMPLATE / PLACEHOLDER).

During training this file is replaced per-problem with the `code` field from
the CUDA-Agent-Ops-6K dataset.  This placeholder demonstrates the required
interface that every model.py must implement.

Required interface:
  class Model(torch.nn.Module)      – the baseline PyTorch model
  def get_inputs() -> list          – returns a list of sample input tensors
  def get_init_inputs() -> list     – returns constructor arguments for Model
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    """Example: fused LayerNorm + GELU activation."""

    def __init__(self, hidden_size: int = 768) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(self.norm(x))


# ── Required helpers ──────────────────────────────────────────────────────────

batch_size = 32
seq_len = 128
hidden_size = 768


def get_inputs() -> list[torch.Tensor]:
    return [torch.randn(batch_size, seq_len, hidden_size)]


def get_init_inputs() -> list:
    return [hidden_size]
