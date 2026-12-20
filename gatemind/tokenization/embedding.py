"""Learned token embeddings: periodic attribute embeddings, salience gate, field encoder and resampler."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from gatemind.config import TokenizerConfig

NEG_SCORE = -1.0e4
POS_SCORE = 1.0e4


class PeriodicEmbedding(nn.Module):
    """Log-spaced sin/cos features of every scalar attribute followed by a joint projection (inputs of shape [..., A])."""

    def __init__(self, n_attr: int, n_freq: int, f_min: float, f_max: float, d_out: int):
        super().__init__()
        self.register_buffer("freqs", torch.logspace(math.log10(f_min), math.log10(f_max), n_freq), persistent=False)
        self.proj = nn.Linear(n_attr * 2 * n_freq, d_out)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        ang = x.unsqueeze(-1) * self.freqs
        feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1) * mask.unsqueeze(-1)
        return self.proj(feat.flatten(-2))


class EntityEmbedding(nn.Module):
    def __init__(self, cfg: TokenizerConfig, d_model: int, n_types: int = 8, max_ids: int = 16):
        super().__init__()
        self.periodic = PeriodicEmbedding(cfg.n_attr, cfg.n_freq, cfg.freq_min, cfg.freq_max, d_model)
        self.type_emb = nn.Embedding(n_types, d_model)
        self.id_emb = nn.Embedding(max_ids, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.max_ids = max_ids

    def forward(self, attrs: torch.Tensor, attr_mask: torch.Tensor, types: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        h = self.periodic(attrs, attr_mask) + self.type_emb(types) + self.id_emb(ids.clamp(max=self.max_ids - 1))
        return self.norm(h)


class SalienceGate(nn.Module):
    """Scores entities, keeps the top ``budget`` (pinned entities first) and rescales kept tokens by a soft gate.

    Selection is a hard top-k; the gate ``sigmoid((s_j - s_(B)) / T)`` is the differentiable path that lets the language
    loss train the scorer. ``soft_count`` is the expected number of retained tokens used by the budget penalty.
    """

    def __init__(self, d_model: int, temperature: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.temperature = temperature

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor, pinned: torch.Tensor, budget: int):
        B, E, _ = tokens.shape
        s = self.net(tokens).squeeze(-1)
        prio = s.masked_fill(~valid, NEG_SCORE).masked_fill(pinned & valid, POS_SCORE)
        k = min(budget, E)
        top = prio.topk(k, dim=1)
        idx, _ = top.indices.sort(dim=1)
        theta = top.values[:, -1:]
        sel_valid = valid.gather(1, idx)
        sel_pinned = pinned.gather(1, idx)
        gate = torch.sigmoid((s.gather(1, idx) - theta) / self.temperature)
        gate = torch.where(sel_pinned, torch.ones_like(gate), gate)
        soft_all = torch.where(pinned, torch.ones_like(s), torch.sigmoid((s - theta) / self.temperature))
        soft_count = (soft_all * valid.float()).sum(dim=1)
        return idx, sel_valid, gate, soft_count, s


class FieldEncoder(nn.Module):
    """Conv patchifier over the rasterised fields -> P patch features [B, P, d_field]."""

    def __init__(self, cfg: TokenizerConfig, d_field: int, n_channels: int = 5):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(n_channels, d_field // 2, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(d_field // 2, d_field, cfg.patch, stride=cfg.patch))
        n_patches = (cfg.field_height // cfg.patch) * (cfg.field_width // cfg.patch)
        self.pos = nn.Parameter(torch.randn(1, n_patches, d_field) * 0.02)
        self.norm = nn.LayerNorm(d_field)
        self.n_patches = n_patches

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        x = self.stem(field).flatten(2).transpose(1, 2)
        return self.norm(x + self.pos)


class Resampler(nn.Module):
    """Perceiver-style cross-attention that compresses P features into M latent tokens of width ``d_model``."""

    def __init__(self, d_in: int, d_model: int, n_latents: int, n_heads: int = 4):
        super().__init__()
        heads = 8 if d_model % 8 == 0 else n_heads
        self.latents = nn.Parameter(torch.randn(n_latents, d_model) * 0.02)
        self.kv = nn.Linear(d_in, d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.ln_q = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        B = feats.shape[0]
        kv = self.ln_kv(self.kv(feats))
        q = self.ln_q(self.latents).unsqueeze(0).expand(B, -1, -1)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        x = q + out
        return x + self.ff(self.ln_ff(x))
