"""Directive distribution utilities: sampling, log-likelihood, entropy and KL for the factorised policy."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gatemind.models.gatemind import GateMindOutput
from gatemind.sim.observation import Directive


def sample_directives(out: GateMindOutput, group: int, generator: Optional[torch.Generator] = None, greedy: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (objective, mode), each [B, G, n]. ``greedy`` returns the arg-max directive with G = 1."""
    P = out.log_P.exp()
    B, n, Q = P.shape
    mode_p = F.softmax(out.mode_logits, dim=-1)
    if greedy:
        return P.argmax(-1).unsqueeze(1), mode_p.argmax(-1).unsqueeze(1)
    dev = P.device
    obj = torch.multinomial(P.detach().reshape(B * n, Q).cpu(), group, replacement=True, generator=generator).to(dev).view(B, n, group).permute(0, 2, 1)
    mode = torch.multinomial(mode_p.detach().reshape(B * n, -1).cpu(), group, replacement=True, generator=generator).to(dev).view(B, n, group).permute(0, 2, 1)
    return obj, mode


def log_prob(out: GateMindOutput, obj: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
    """Exact log-likelihood of directives [B, G, n] under the factorised policy -> [B, G]."""
    G = obj.shape[1]
    lp_obj = out.log_P.unsqueeze(1).expand(-1, G, -1, -1).gather(-1, obj.unsqueeze(-1)).squeeze(-1)
    lp_mode = F.log_softmax(out.mode_logits, dim=-1).unsqueeze(1).expand(-1, G, -1, -1).gather(-1, mode.unsqueeze(-1)).squeeze(-1)
    return (lp_obj + lp_mode).sum(dim=-1)


def entropy(out: GateMindOutput) -> torch.Tensor:
    P = out.log_P.exp()
    h_obj = -(P * out.log_P.clamp(min=-30.0)).sum(-1)
    lm = F.log_softmax(out.mode_logits, dim=-1)
    h_mode = -(lm.exp() * lm).sum(-1)
    return (h_obj + h_mode).sum(-1)


def kl_to_reference(out: GateMindOutput, ref: GateMindOutput) -> torch.Tensor:
    """Closed-form KL(pi || pi_ref) of the product of per-vehicle categoricals -> [B]."""
    P = out.log_P.exp()
    kl_obj = (P * (out.log_P.clamp(min=-30.0) - ref.log_P.clamp(min=-30.0))).sum(-1)
    lm, lr = F.log_softmax(out.mode_logits, dim=-1), F.log_softmax(ref.mode_logits, dim=-1)
    kl_mode = (lm.exp() * (lm - lr)).sum(-1)
    return (kl_obj + kl_mode).sum(-1)


def to_directive(obj: torch.Tensor, mode: torch.Tensor) -> Directive:
    return Directive(obj.detach().cpu().numpy().astype(np.int64), mode.detach().cpu().numpy().astype(np.int64))
