"""Entity-set transformer policy with independent per-vehicle heads (MAPPO-style baseline, Indep-RL, and exploiters)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gatemind.config import TokenizerConfig
from gatemind.models.batch import TorchBatch
from gatemind.tokenization.embedding import EntityEmbedding

NEG = -1.0e9


@dataclass
class NetOutput:
    log_pi: torch.Tensor
    mode_logits: torch.Tensor
    value: torch.Tensor


class DirectivePolicyNet(nn.Module):
    def __init__(self, cfg: TokenizerConfig, d_model: int = 128, layers: int = 3, heads: int = 4, n_modes: int = 4, kappa_eta: float = 0.15):
        super().__init__()
        self.entity = EntityEmbedding(cfg, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.q_own = nn.Linear(d_model, d_model)
        self.k_obj = nn.Linear(d_model, d_model)
        self.mode_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n_modes))
        self.value_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.scale = d_model ** -0.5
        self.kappa_eta = kappa_eta

    def forward(self, batch: TorchBatch) -> NetOutput:
        n = batch.eta_own.shape[1]
        tokens = self.entity(batch.attrs, batch.attr_mask, batch.types, batch.ids)
        hidden = self.encoder(tokens, src_key_padding_mask=~batch.entity_mask)
        h_own = hidden[:, :n]
        Q = batch.n_objectives
        q = torch.arange(Q, device=hidden.device).view(1, Q, 1)
        match = (batch.objective_of.unsqueeze(1) == q) & batch.entity_mask.unsqueeze(1)
        pos = match.float().argmax(-1)
        z = hidden.gather(1, pos.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
        logits = torch.einsum("bnd,bqd->bnq", self.q_own(h_own), self.k_obj(z)) * self.scale - self.kappa_eta * batch.eta_own
        logits = torch.where(batch.mask_own > 0, logits, torch.full_like(logits, NEG))
        pooled = (hidden * batch.entity_mask.unsqueeze(-1)).sum(1) / batch.entity_mask.sum(1, keepdim=True).clamp(min=1)
        return NetOutput(F.log_softmax(logits, dim=-1), self.mode_head(h_own), self.value_head(pooled).squeeze(-1))

    def evaluate_actions(self, batch: TorchBatch, obj: torch.Tensor, mode: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self(batch)
        lp = out.log_pi.gather(-1, obj.unsqueeze(-1)).squeeze(-1) + F.log_softmax(out.mode_logits, -1).gather(-1, mode.unsqueeze(-1)).squeeze(-1)
        p = out.log_pi.exp()
        ent = -(p * out.log_pi.clamp(min=-30.0)).sum(-1) - (F.softmax(out.mode_logits, -1) * F.log_softmax(out.mode_logits, -1)).sum(-1)
        return lp.sum(-1), ent.sum(-1), out.value
