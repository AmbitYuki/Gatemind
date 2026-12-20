"""Structured directive heads: Sinkhorn assignment, maneuver mode, opponent intent, and the differentiable contest value."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from gatemind.config import HeadConfig
from gatemind.models import functional as Fn

_OPS = None


def _ops():
    global _OPS
    if _OPS is None:
        _OPS = Fn.torch_ops()
    return _OPS


@dataclass
class HeadOutput:
    log_P: torch.Tensor
    mode_logits: torch.Tensor
    log_Q: torch.Tensor
    log_nu: torch.Tensor
    value: torch.Tensor
    value_sg: torch.Tensor
    win: torch.Tensor
    t_own: torch.Tensor
    t_opp: torch.Tensor
    effort: torch.Tensor


class DirectiveHeads(nn.Module):
    """Reads one team directive from the final states of the directive queries and of the objective tokens.

    ``h_team`` [B, d], ``h_own`` [B, n, d], ``h_opp`` [B, m, d], ``z`` [B, Q, d] (state of the token of every objective).
    """

    def __init__(self, d_model: int, cfg: HeadConfig, n_modes: int = 4):
        super().__init__()
        self.cfg = cfg
        dh = cfg.d_head
        self.q_team, self.q_own, self.q_opp = (nn.Linear(d_model, dh) for _ in range(3))
        self.k_own, self.k_opp = (nn.Linear(d_model, dh) for _ in range(2))
        self.mode_head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, n_modes))
        self.scale = dh ** -0.5

    def forward(self, h_team: torch.Tensor, h_own: torch.Tensor, h_opp: torch.Tensor, z: torch.Tensor, eta_own: torch.Tensor, eta_opp: torch.Tensor,
                mask_own: torch.Tensor, mask_opp: torch.Tensor, values: torch.Tensor, exclusive: torch.Tensor) -> HeadOutput:
        ops, cfg = _ops(), self.cfg
        k_own = self.k_own(z)
        affinity = torch.einsum("bnd,bqd->bnq", self.q_own(h_own), k_own) * self.scale - cfg.kappa_eta * eta_own
        nu_logits = torch.einsum("bd,bqd->bq", self.q_team(h_team), k_own) * self.scale
        team_valid = (mask_own.sum(dim=1) > 0).float()
        log_nu = Fn.masked_log_softmax(ops, nu_logits, team_valid, axis=-1)
        log_P = Fn.sinkhorn_log_plan(ops, affinity, mask_own, log_nu, cfg.sinkhorn_eps, cfg.sinkhorn_iters)
        mode_logits = self.mode_head(h_own)

        intent = torch.einsum("bmd,bqd->bmq", self.q_opp(h_opp), self.k_opp(z)) * self.scale - cfg.kappa_eta * eta_opp
        log_Q = Fn.masked_log_softmax(ops, intent, mask_opp, axis=-1)

        P, Qhat = log_P.exp(), log_Q.exp()
        t_own = Fn.soft_arrival(ops, P, eta_own, cfg.tau_s, cfg.eta_cap)
        t_opp = Fn.soft_arrival(ops, Qhat, eta_opp, cfg.tau_s, cfg.eta_cap)
        t_opp_sg = Fn.soft_arrival(ops, Qhat.detach(), eta_opp, cfg.tau_s, cfg.eta_cap)
        effort = P.sum(dim=1)
        value, win = Fn.contest_value(ops, t_own, t_opp, effort, values, exclusive, cfg.kappa_w)
        value_sg, _ = Fn.contest_value(ops, t_own, t_opp_sg, effort, values, exclusive, cfg.kappa_w)
        return HeadOutput(log_P, mode_logits, log_Q, log_nu, value, value_sg, win, t_own, t_opp, effort)
