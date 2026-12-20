from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from gatemind.config import TokenizerConfig
from gatemind.tokenization.scene import SceneBatch
from gatemind.tokenization.text import TextTokenizer, encode_event_lines, encode_prefix


@dataclass
class TorchBatch:
    attrs: torch.Tensor
    attr_mask: torch.Tensor
    types: torch.Tensor
    ids: torch.Tensor
    pinned: torch.Tensor
    entity_mask: torch.Tensor
    objective_of: torch.Tensor
    eta_own: torch.Tensor
    eta_opp: torch.Tensor
    mask_own: torch.Tensor
    mask_opp: torch.Tensor
    values: torch.Tensor
    field: torch.Tensor
    event_ids: torch.Tensor
    event_mask: torch.Tensor
    prefix_ids: torch.Tensor
    prefix_mask: torch.Tensor
    frames: Optional[torch.Tensor] = None
    label_objective: Optional[torch.Tensor] = None
    label_mode: Optional[torch.Tensor] = None
    label_opp_target: Optional[torch.Tensor] = None

    @property
    def size(self) -> int:
        return self.attrs.shape[0]

    @property
    def n_objectives(self) -> int:
        return self.values.shape[1]


def to_torch(batch: SceneBatch, tokenizer: TextTokenizer, cfg: TokenizerConfig, device: torch.device | str) -> TorchBatch:
    t = lambda a, dtype=None: torch.as_tensor(a, device=device, dtype=dtype)
    events = [encode_event_lines(lines, tokenizer, cfg.event_len, cfg.event_tokens) for lines in batch.event_lines]
    prefix_ids, prefix_mask = encode_prefix(tokenizer, cfg.prefix_tokens)
    out = TorchBatch(
        attrs=t(batch.attrs), attr_mask=t(batch.attr_mask), types=t(batch.types), ids=t(batch.ids), pinned=t(batch.pinned), entity_mask=t(batch.entity_mask),
        objective_of=t(batch.objective_of), eta_own=t(batch.eta_own), eta_opp=t(batch.eta_opp), mask_own=t(batch.mask_own), mask_opp=t(batch.mask_opp),
        values=t(batch.values), field=t(batch.field), event_ids=t(np.stack([e[0] for e in events])), event_mask=t(np.stack([e[1] for e in events])),
        prefix_ids=t(prefix_ids), prefix_mask=t(prefix_mask))
    if batch.frames is not None:
        out.frames = t(batch.frames)
    if batch.label_objective is not None:
        out.label_objective, out.label_mode, out.label_opp_target = t(batch.label_objective), t(batch.label_mode), t(batch.label_opp_target)
    return out
