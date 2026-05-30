"""LoRA adapters — §4.

Implements: LoRALinear, apply_lora_to_attention.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from basics.model import Head


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping an existing nn.Linear layer.

    Computes:  W' x = base_layer(x) + (alpha / rank) * (B A x)

    where:
      - base_layer is the frozen pretrained linear (weights not trained).
      - A in R^{rank x d_in}  is initialized with kaiming_uniform_.
      - B in R^{d_out x rank} is initialized to zero, so the adapted layer
        starts exactly equal to the base layer.

    Only A and B receive gradients; base_layer's parameters are frozen.
    """

    def __init__(self, base_layer: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.base_layer = base_layer

        # Freeze the base layer.
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        d_out, d_in = base_layer.weight.shape

        # A: (rank, d_in) kaiming-uniform, B: (d_out, rank) zeros.
        self.A = nn.Parameter(torch.empty(rank, d_in))
        self.B = nn.Parameter(torch.zeros(d_out, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # base_layer(x) + scaling * (x @ A.T @ B.T)
        base_out = self.base_layer(x)
        lora_out = self.scaling * (x @ self.A.t() @ self.B.t())
        return base_out + lora_out


def apply_lora_to_attention(model: nn.Module, rank: int, alpha: float) -> nn.Module:
    """Replace `q_proj` and `v_proj` in every attention Head with LoRA-wrapped
    versions (following the original LoRA paper: adapt only Q and V).

    Modifies `model` in place AND returns it.
    """
    for module in model.modules():
        if isinstance(module, Head):
            module.q_proj = LoRALinear(module.q_proj, rank, alpha)
            module.v_proj = LoRALinear(module.v_proj, rank, alpha)
    return model
