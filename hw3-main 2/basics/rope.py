"""Rotary Position Embeddings — §6.

Implements: RoPE1D, RoPE2D.

NOTE: This file was not present in the source notebook; it follows the recipe
in the writeup directly. Uses the interleaved-pair convention: dimensions are
grouped into (x_{2i}, x_{2i+1}) pairs and each pair is rotated by m * theta_i.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def _apply_interleaved_rotation(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate interleaved (even, odd) pairs of the last dim.

    Args:
        x:   (B, num_heads, T, D)
        cos: (T, D // 2)  cosines for each position/frequency pair
        sin: (T, D // 2)
    Returns:
        (B, num_heads, T, D) with each pair rotated.
    """
    cos = cos[None, None, :, :]  # (1, 1, T, D//2)
    sin = sin[None, None, :, :]

    x_even = x[..., 0::2]  # (B, H, T, D//2)
    x_odd = x[..., 1::2]

    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos

    # Interleave back: stack on a new last axis then flatten.
    out = torch.stack((out_even, out_odd), dim=-1)  # (B, H, T, D//2, 2)
    out = out.flatten(-2)  # (B, H, T, D)
    return out.type_as(x)


class RoPE1D(nn.Module):
    """1D Rotary Position Embedding.

    For a vector x at position m, rotates each (x_{2i}, x_{2i+1}) pair by angle
    m * theta_i, where theta_i = base ** (-2i / head_dim).

    Apply to queries and keys (not values) before computing q @ k^T.
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10_000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base

        inv_freq = base ** (
            -torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        )  # (head_dim // 2,)
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim // 2)

        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:         (B, num_heads, T, head_dim)
            positions: (T,) integer token positions.
        Returns:
            (B, num_heads, T, head_dim) with RoPE applied.
        """
        cos = self.cos_cached[positions]  # (T, head_dim // 2)
        sin = self.sin_cached[positions]
        return _apply_interleaved_rotation(x, cos, sin)


class RoPE2D(nn.Module):
    """2D Rotary Position Embedding for image patches.

    Splits head_dim in half: the first half rotates by the patch's x-coordinate,
    the second half by its y-coordinate. After rotation the dot product between
    two patches depends on their 2D *relative* offset.
    """

    def __init__(self, head_dim: int, grid_size: int, base: float = 10_000.0) -> None:
        super().__init__()
        assert head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
        self.head_dim = head_dim
        self.grid_size = grid_size
        self.base = base

        # Each axis gets head_dim // 2 dims -> head_dim // 4 frequency pairs.
        half = head_dim // 2
        inv_freq = base ** (
            -torch.arange(0, half, 2, dtype=torch.float32) / half
        )  # (head_dim // 4,)
        t = torch.arange(grid_size, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (grid_size, head_dim // 4)

        # Same table reused for x and y (looked up at different coordinates).
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        x_coords: torch.Tensor,
        y_coords: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x:        (B, num_heads, T, head_dim)
            x_coords: (T,) integer x positions on the grid.
            y_coords: (T,) integer y positions on the grid.
        Returns:
            (B, num_heads, T, head_dim) with 2D RoPE applied.
        """
        half = self.head_dim // 2
        x_first = x[..., :half]   # rotated by x-coordinate
        x_second = x[..., half:]  # rotated by y-coordinate

        cos_x = self.cos_cached[x_coords]  # (T, head_dim // 4)
        sin_x = self.sin_cached[x_coords]
        cos_y = self.cos_cached[y_coords]
        sin_y = self.sin_cached[y_coords]

        out_first = _apply_interleaved_rotation(x_first, cos_x, sin_x)
        out_second = _apply_interleaved_rotation(x_second, cos_y, sin_y)

        return torch.cat((out_first, out_second), dim=-1)
