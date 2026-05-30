"""Vision Transformer — §2.

Implements: PatchEmbeddings, ViT.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from basics.model import Block


class PatchEmbeddings(nn.Module):
    """Split an image into non-overlapping patches and project each to d_model.

    Implemented with a strided Conv2d whose kernel size and stride both equal
    `patch_size`.

    Forward:
        x: (B, 3, img_size, img_size) float tensor.
        returns: (B, num_patches, d_model), num_patches = (img_size // patch_size) ** 2.
    """

    def __init__(self, img_size: int, patch_size: int, d_model: int) -> None:
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        # A Conv2d with kernel_size=patch_size, stride=patch_size extracts
        # non-overlapping patches and linearly projects each to d_model dims.
        self.proj = nn.Conv2d(
            in_channels=3,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 3, H, W) -> (B, d_model, H/P, W/P)
        x = self.proj(x)
        # (B, d_model, H/P, W/P) -> (B, d_model, num_patches)
        x = x.flatten(2)
        # (B, d_model, num_patches) -> (B, num_patches, d_model)
        x = x.transpose(1, 2)
        return x


class ViT(nn.Module):
    """Vision Transformer.

    Pipeline: patchify -> prepend [CLS] -> add learned positional embedding ->
    num_blocks Transformer Blocks (is_decoder=False) -> final LayerNorm ->
    return the [CLS] slice (or all tokens if return_all_tokens=True).
    """

    def __init__(
        self,
        img_size: int,
        patch_size: int,
        d_model: int,
        num_heads: int,
        num_blocks: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.patch_embeddings = PatchEmbeddings(img_size, patch_size, d_model)
        self.num_patches = self.patch_embeddings.num_patches

        # Learnable CLS token and positional embedding (CLS + all patches).
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, d_model)
        )

        # Provided Block still requires block_size even with is_decoder=False;
        # the full sequence length is N + 1 (patches + CLS).
        self.blocks = nn.ModuleList(
            [
                Block(
                    d_model=d_model,
                    num_heads=num_heads,
                    dropout=dropout,
                    is_decoder=False,
                    block_size=self.num_patches + 1,
                )
                for _ in range(num_blocks)
            ]
        )

        self.norm = nn.LayerNorm(d_model)

        # Small init for the learned tokens/positions helps early training.
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(
        self, x: torch.Tensor, return_all_tokens: bool = False
    ) -> torch.Tensor:
        """
        Args:
            x: (B, 3, img_size, img_size) float tensor.
        Returns:
            (B, d_model) CLS embedding after the final LayerNorm, or
            (B, N + 1, d_model) if return_all_tokens=True.
        """
        B = x.shape[0]

        x = self.patch_embeddings(x)  # (B, num_patches, d_model)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, d_model)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, N+1, d_model)

        x = x + self.pos_embedding

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        if return_all_tokens:
            return x  # (B, N+1, d_model)
        return x[:, 0, :]  # (B, d_model) — CLS only
