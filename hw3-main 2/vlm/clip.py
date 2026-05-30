"""CLIP-style contrastive learning — §3.

You implement: clip_loss, ProjectionHeads.

The frozen text encoder is provided in `basics.text_encoder.FrozenTextEncoder`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHeads(nn.Module):
    def __init__(self, d_image: int, d_text: int, d_proj: int = 256):
        super().__init__()
        # No bias, as in original CLIP
        self.image_proj = nn.Linear(d_image, d_proj, bias=False)
        self.text_proj = nn.Linear(d_text, d_proj, bias=False)

    def forward(self, image_embeds: torch.Tensor, text_embeds: torch.Tensor):
        """
        Args:
            image_embeds: (B, d_image)
            text_embeds:  (B, d_text)
        Returns:
            image_proj: (B, d_proj) L2-normalized
            text_proj:  (B, d_proj) L2-normalized
        """
        image_proj = self.image_proj(image_embeds)
        text_proj = self.text_proj(text_embeds)

        # L2 normalize both
        image_proj = F.normalize(image_proj, p=2, dim=-1)
        text_proj = F.normalize(text_proj, p=2, dim=-1)

        return image_proj, text_proj

def init_logit_scale() -> nn.Parameter:
    """CLIP-style learnable temperature, initialized to ln(1/0.07)."""
    return nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))


def clip_loss(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    """Symmetric InfoNCE loss.

    Computes
        L = 0.5 * ( CE(S, y) + CE(S^T, y) )
    where
        S = image_embeds @ text_embeds.T * exp(logit_scale)
        y = arange(B).

    `logit_scale` should be clamped to a maximum of ln(100) to prevent runaway
    growth (do this OUTSIDE this function, e.g. in your training loop, with
    `logit_scale.data.clamp_(max=math.log(100.0))`).

    Args:
        image_embeds: (B, d), L2-normalized.
        text_embeds:  (B, d), L2-normalized.
        logit_scale:  Scalar tensor (learnable).

    Returns:
        Scalar loss tensor.
    """
    # scale similarities
    logit_scale_exp = torch.exp(logit_scale)
    similarity = logit_scale_exp * image_embeds @ text_embeds.T  # (B, B)
    
    # correct class for each row/col is the diagonal index
    labels = torch.arange(image_embeds.shape[0], device=image_embeds.device)
    
    # image->text and text->image
    loss_i = F.cross_entropy(similarity, labels)
    loss_t = F.cross_entropy(similarity.T, labels)
    
    return (loss_i + loss_t) / 2
