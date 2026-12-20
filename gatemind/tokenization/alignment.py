"""Cross-modal alignment between pooled scene tokens and frozen visual features of the rendered frame."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameEncoder(nn.Module):
    """Interface: uint8 frames [B, 3, H, W] -> (patch features [B, P, d_v], pooled feature [B, d_v])."""

    d_out: int

    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class ConvFrameEncoder(FrameEncoder):
    """Frozen, randomly initialised convolutional stand-in for a pretrained vision tower (used for tests and ablations)."""

    def __init__(self, d_out: int = 128, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.net = nn.Sequential(nn.Conv2d(3, 32, 5, stride=2, padding=2), nn.GELU(), nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Conv2d(64, d_out, 3, stride=2, padding=1))
        with torch.no_grad():
            for p in self.net.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 / math.sqrt(max(p[0].numel(), 1))) if p.dim() > 1 else torch.zeros_like(p))
        for p in self.parameters():
            p.requires_grad_(False)
        self.d_out = d_out

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = frames.float() / 255.0
        feats = self.net(x).flatten(2).transpose(1, 2)
        return feats, feats.mean(dim=1)


class HFVisionEncoder(FrameEncoder):
    """Frozen CLIP/SigLIP vision tower from ``transformers``."""

    def __init__(self, name: str, image_size: int = 224):
        super().__init__()
        from transformers import AutoModel

        model = AutoModel.from_pretrained(name)
        self.tower = model.vision_model if hasattr(model, "vision_model") else model
        for p in self.tower.parameters():
            p.requires_grad_(False)
        self.d_out = self.tower.config.hidden_size
        self.image_size = image_size
        self.register_buffer("mean", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1), persistent=False)

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.interpolate(frames.float() / 255.0, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        out = self.tower(pixel_values=(x - self.mean) / self.std)
        feats = out.last_hidden_state
        pooled = out.pooler_output if getattr(out, "pooler_output", None) is not None else feats.mean(dim=1)
        return feats, pooled


class SigmoidAlignment(nn.Module):
    """Pairwise sigmoid contrastive loss between pooled scene tokens and frame features of the same batch."""

    def __init__(self, d_tokens: int, d_vision: int, d_align: int = 128):
        super().__init__()
        self.tok_proj = nn.Linear(d_tokens, d_align)
        self.vis_proj = nn.Linear(d_vision, d_align)
        self.log_t = nn.Parameter(torch.tensor(math.log(10.0)))
        self.bias = nn.Parameter(torch.tensor(-10.0))

    def forward(self, tok_pooled: torch.Tensor, vis_pooled: torch.Tensor) -> torch.Tensor:
        u = F.normalize(self.tok_proj(tok_pooled), dim=-1)
        v = F.normalize(self.vis_proj(vis_pooled), dim=-1)
        logits = u @ v.t() * self.log_t.exp() + self.bias
        labels = 2.0 * torch.eye(logits.shape[0], device=logits.device) - 1.0
        return -F.logsigmoid(labels * logits).sum() / logits.shape[0]
