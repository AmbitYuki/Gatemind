"""The GateMind commander: semantic field tokenization, a LoRA-adapted decoder, and structured directive heads."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from gatemind.config import Config
from gatemind.models.backbone import build_backbone
from gatemind.models.batch import TorchBatch
from gatemind.models.heads import DirectiveHeads, HeadOutput
from gatemind.tokenization.alignment import FrameEncoder, SigmoidAlignment
from gatemind.tokenization.embedding import EntityEmbedding, FieldEncoder, Resampler, SalienceGate
from gatemind.tokenization.text import TextTokenizer


@dataclass
class GateMindOutput:
    heads: HeadOutput
    soft_count: torch.Tensor
    budget_loss: torch.Tensor
    pooled: torch.Tensor
    scores: torch.Tensor
    n_tokens: int

    @property
    def log_P(self) -> torch.Tensor:
        return self.heads.log_P

    @property
    def mode_logits(self) -> torch.Tensor:
        return self.heads.mode_logits

    @property
    def log_Q(self) -> torch.Tensor:
        return self.heads.log_Q

    @property
    def value_sg(self) -> torch.Tensor:
        return self.heads.value_sg


class GateMind(nn.Module):
    def __init__(self, cfg: Config, tokenizer: TextTokenizer, frame_encoder: Optional[FrameEncoder] = None, field_source: str = "state",
                 train_base: bool = False, max_team_size: int = 8):
        super().__init__()
        self.cfg = cfg
        self.text_tokenizer = tokenizer
        self.field_source = field_source
        tcfg = cfg.tokenizer
        self.backbone = build_backbone(cfg.backbone, train_base)
        d = self.backbone.hidden_size
        self.hidden_size = d
        self.entity = EntityEmbedding(tcfg, d)
        self.salience = SalienceGate(d, tcfg.salience_temp)
        self.field_encoder = FieldEncoder(tcfg, d_field=128)
        self.resampler = Resampler(128, d, tcfg.n_field_tokens)
        self.frame_encoder = frame_encoder
        if frame_encoder is not None:
            self.frame_resampler = Resampler(frame_encoder.d_out, d, tcfg.n_field_tokens)
            self.alignment = SigmoidAlignment(d, frame_encoder.d_out)
        self.team_query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.own_queries = nn.Parameter(torch.randn(1, max_team_size, d) * 0.02)
        self.opp_queries = nn.Parameter(torch.randn(1, max_team_size, d) * 0.02)
        self.missing_objective = nn.Parameter(torch.zeros(d))
        self.heads = DirectiveHeads(d, cfg.heads)

    def n_tokens(self, n_own: int, n_opp: int) -> int:
        t = self.cfg.tokenizer
        return t.prefix_tokens + t.n_field_tokens + t.budget + t.event_len * t.event_tokens + 1 + n_own + n_opp

    def field_tokens(self, batch: TorchBatch) -> torch.Tensor:
        if self.field_source == "frame" and batch.frames is not None and self.frame_encoder is not None:
            feats, _ = self.frame_encoder(batch.frames)
            return self.frame_resampler(feats)
        return self.resampler(self.field_encoder(batch.field))

    def objective_states(self, sel_hidden: torch.Tensor, sel_obj: torch.Tensor, sel_valid: torch.Tensor, n_objectives: int):
        q = torch.arange(n_objectives, device=sel_obj.device).view(1, n_objectives, 1)
        match = (sel_obj.unsqueeze(1) == q) & sel_valid.unsqueeze(1)
        present = match.any(dim=-1)
        pos = match.float().argmax(dim=-1)
        z = sel_hidden.gather(1, pos.unsqueeze(-1).expand(-1, -1, sel_hidden.shape[-1]))
        z = torch.where(present.unsqueeze(-1), z, self.missing_objective.view(1, 1, -1).expand_as(z))
        return z, present

    def forward(self, batch: TorchBatch) -> GateMindOutput:
        tcfg = self.cfg.tokenizer
        B = batch.size
        n_e, n_o = batch.eta_own.shape[1], batch.eta_opp.shape[1]
        ent = self.entity(batch.attrs, batch.attr_mask, batch.types, batch.ids)
        idx, sel_valid, gate, soft_count, scores = self.salience(ent, batch.entity_mask, batch.pinned, tcfg.budget)
        k = idx.shape[1]
        sel_tok = ent.gather(1, idx.unsqueeze(-1).expand(-1, -1, ent.shape[-1])) * gate.unsqueeze(-1)
        sel_obj = batch.objective_of.gather(1, idx)

        zf = self.field_tokens(batch)
        ev_emb = self.backbone.embed_ids(batch.event_ids.flatten(1)).float()
        ev_mask = batch.event_mask.flatten(1)
        prefix = self.backbone.embed_ids(batch.prefix_ids).float().unsqueeze(0).expand(B, -1, -1)
        prefix_mask = batch.prefix_mask.unsqueeze(0).expand(B, -1)
        queries = torch.cat([self.team_query.expand(B, -1, -1), self.own_queries[:, :n_e].expand(B, -1, -1), self.opp_queries[:, :n_o].expand(B, -1, -1)], dim=1)

        seq = torch.cat([prefix, zf, sel_tok, ev_emb, queries], dim=1)
        ones = lambda n: torch.ones(B, n, dtype=torch.bool, device=seq.device)
        mask = torch.cat([prefix_mask, ones(zf.shape[1]), sel_valid, ev_mask, ones(queries.shape[1])], dim=1)
        hidden = self.backbone.encode(seq, mask)

        start = prefix.shape[1] + zf.shape[1]
        sel_hidden = hidden[:, start:start + k]
        hq = hidden[:, -queries.shape[1]:]
        h_team, h_own, h_opp = hq[:, 0], hq[:, 1:1 + n_e], hq[:, 1 + n_e:]
        z, present = self.objective_states(sel_hidden, sel_obj, sel_valid, batch.n_objectives)

        exclusive = torch.zeros_like(batch.values)
        exclusive[:, :-1] = 1.0
        heads = self.heads(h_team, h_own, h_opp, z, batch.eta_own, batch.eta_opp, batch.mask_own * present.unsqueeze(1), batch.mask_opp * present.unsqueeze(1),
                           batch.values, exclusive)

        pool_tokens = torch.cat([zf, sel_tok], dim=1)
        pool_mask = torch.cat([ones(zf.shape[1]), sel_valid], dim=1).float().unsqueeze(-1)
        pooled = (pool_tokens * pool_mask).sum(dim=1) / pool_mask.sum(dim=1).clamp(min=1.0)
        budget_loss = torch.relu(soft_count - float(tcfg.budget)).pow(2).mean()
        return GateMindOutput(heads, soft_count, budget_loss, pooled, scores, seq.shape[1])

    def alignment_loss(self, batch: TorchBatch, out: GateMindOutput) -> torch.Tensor:
        if self.frame_encoder is None or batch.frames is None:
            return out.pooled.new_zeros(())
        _, vis = self.frame_encoder(batch.frames)
        return self.alignment(out.pooled, vis)

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if k in names}

    def load_trainable_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        missing = self.load_state_dict(state, strict=False)
        unexpected = [k for k in missing.unexpected_keys]
        if unexpected:
            raise KeyError(f"unexpected keys in checkpoint: {unexpected[:5]}")

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
