"""Decoder backbones with LoRA adapters: a pretrained causal LM from ``transformers`` or a compact local decoder."""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from gatemind.config import BackboneConfig


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.drop(x) @ self.lora_a.t() @ self.lora_b.t()) * self.scale


def inject_lora(module: nn.Module, targets: Iterable[str], rank: int, alpha: float, dropout: float = 0.0) -> int:
    targets = set(targets)
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, rank, alpha, dropout))
            count += 1
        else:
            count += inject_lora(child, targets, rank, alpha, dropout)
    return count


class Backbone(nn.Module):
    hidden_size: int

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode(self, embeds: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class _Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d)
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(d, d) for _ in range(4))
        self.ln2 = nn.LayerNorm(d)
        self.up_proj = nn.Linear(d, 4 * d)
        self.down_proj = nn.Linear(4 * d, d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.ln1(x)
        split = lambda t: t.view(B, L, self.heads, D // self.heads).transpose(1, 2)
        att = F.scaled_dot_product_attention(split(self.q_proj(h)), split(self.k_proj(h)), split(self.v_proj(h)), attn_mask=mask)
        x = x + self.o_proj(att.transpose(1, 2).reshape(B, L, D))
        return x + self.down_proj(F.gelu(self.up_proj(self.ln2(x))))


class TinyBackbone(Backbone):
    """Causal pre-LN transformer used for CPU runs, unit tests, and scaled-down experiments."""

    def __init__(self, cfg: BackboneConfig):
        super().__init__()
        d = cfg.tiny_dim
        self.hidden_size = d
        self.tok_emb = nn.Embedding(cfg.tiny_vocab, d)
        self.pos_emb = nn.Embedding(cfg.tiny_max_len, d)
        self.blocks = nn.ModuleList(_Block(d, cfg.tiny_heads) for _ in range(cfg.tiny_layers))
        self.norm = nn.LayerNorm(d)

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        return self.tok_emb(ids)

    def encode(self, embeds: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, L, _ = embeds.shape
        pos = torch.arange(L, device=embeds.device)
        x = embeds + self.pos_emb(pos)[None]
        causal = torch.ones(L, L, dtype=torch.bool, device=embeds.device).tril()
        mask = causal[None, None] & attn_mask[:, None, None, :]
        mask = mask | torch.eye(L, dtype=torch.bool, device=embeds.device)[None, None]
        for blk in self.blocks:
            x = blk(x, mask)
        return self.norm(x)


class HFBackbone(Backbone):
    """Pretrained decoder (e.g. Qwen2.5) driven through ``inputs_embeds`` with LoRA adapters from ``peft``."""

    def __init__(self, cfg: BackboneConfig):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel

        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[cfg.dtype]
        base = AutoModel.from_pretrained(cfg.name, torch_dtype=dtype)
        for p in base.parameters():
            p.requires_grad_(False)
        lora = LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, target_modules=list(cfg.lora_targets), bias="none")
        self.model = get_peft_model(base, lora)
        self.hidden_size = base.config.hidden_size
        self._embed = base.get_input_embeddings()
        self.dtype = dtype

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        return self._embed(ids)

    def encode(self, embeds: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        out = self.model(inputs_embeds=embeds.to(self.dtype), attention_mask=attn_mask.long())
        return out.last_hidden_state.float()


def build_backbone(cfg: BackboneConfig, train_base: bool = False) -> Backbone:
    """Builds the backbone; with ``kind='tiny'`` LoRA is injected unless ``train_base`` requests full fine-tuning."""
    if cfg.kind == "hf":
        return HFBackbone(cfg)
    if cfg.kind != "tiny":
        raise ValueError(f"unknown backbone kind '{cfg.kind}'")
    net = TinyBackbone(cfg)
    if not train_base:
        for p in net.parameters():
            p.requires_grad_(False)
        inject_lora(net, cfg.lora_targets, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout)
        net.tok_emb.weight.requires_grad_(False)
    return net
