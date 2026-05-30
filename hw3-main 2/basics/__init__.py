import basics
from basics.model import Block, MultiHeadAttention

import torch
import torch.nn as nn

class PatchEmbeddings(nn.Module):
    def __init__(self, img_size: int, patch_size: int, d_model: int):
        super().__init__()
        assert img_size % patch_size == 0, "img_size must be divisible by patch_size"
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        print(self.num_patches)
        
        # A Conv2d with kernel_size=patch_size and stride=patch_size
        # extracts non-overlapping patches and projects each to d_model dims
        self.proj = nn.Conv2d(
            in_channels=3,
            out_channels=d_model,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, 3, img_size, img_size)
        Returns:
            (B, num_patches, d_model)
        """
        # (B, 3, H, W) -> (B, d_model, H/P, W/P)
        x = self.proj(x)
        print(x)
        # (B, d_model, H/P, W/P) -> (B, d_model, num_patches)
        x = x.flatten(2)
        # (B, d_model, num_patches) -> (B, num_patches, d_model)
        x = x.transpose(1, 2)
        return x

class ViT(nn.Module):
    def __init__(
        self,
        img_size: int,
        patch_size: int,
        d_model: int,
        num_heads: int,
        num_blocks: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.patch_embeddings = PatchEmbeddings(img_size, patch_size, d_model)
        self.num_patches = self.patch_embeddings.num_patches

        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        print(self.cls_token)

        # Learnable positional embedding for CLS + all patches
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.num_patches + 1, d_model))
        print(self.pos_embedding)

        self.blocks = nn.ModuleList([
            Block(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                is_decoder=False,
                block_size=self.num_patches + 1,
            )
            for _ in range(num_blocks)
        ])

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, return_all_tokens: bool = False):
        B = x.shape[0]
        # (B, num_patches, d_model)
        x = self.patch_embeddings(x)

        # Expand CLS token to batch size and prepend
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, d_model)
        x = torch.cat([cls_tokens, x], dim=1)          # (B, num_patches+1, d_model)

        # Add positional embeddings
        x = x + self.pos_embedding

        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final LayerNorm
        x = self.norm(x)

        if return_all_tokens:
            return x  # (B, num_patches+1, d_model)
        
        return x[:, 0, :]  # (B, d_model) — CLS token only
        
