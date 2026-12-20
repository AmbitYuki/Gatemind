from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from gatemind.config import Stage1Config, Stage2Config
from gatemind.models.batch import TorchBatch
from gatemind.models.gatemind import GateMind, GateMindOutput
from gatemind.models.policy import kl_to_reference, log_prob

LOG_FLOOR = -30.0


def _gather_last(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return x.gather(-1, idx.unsqueeze(-1)).squeeze(-1)


def intent_loss(out: GateMindOutput, opp_target: torch.Tensor) -> torch.Tensor:
    return -_gather_last(out.log_Q.clamp(min=LOG_FLOOR), opp_target).sum(-1).mean()


def game_loss(out: GateMindOutput, batch: TorchBatch) -> torch.Tensor:
    """Negative contest value with a stop-gradient on the intent distribution, normalised by the total gate value."""
    norm = batch.values[:, :-1].sum(dim=-1).clamp(min=1.0)
    return -(out.value_sg / norm).mean()


def stage1_loss(model: GateMind, out: GateMindOutput, batch: TorchBatch, cfg: Stage1Config) -> Tuple[torch.Tensor, Dict[str, float]]:
    lp = _gather_last(out.log_P.clamp(min=LOG_FLOOR), batch.label_objective)
    lm = _gather_last(F.log_softmax(out.mode_logits, dim=-1), batch.label_mode)
    l_dir = -(lp + lm).sum(-1).mean()
    l_int = intent_loss(out, batch.label_opp_target)
    l_game = game_loss(out, batch)
    l_al = model.alignment_loss(batch, out)
    l_bud = out.budget_loss
    total = l_dir + cfg.lambda_int * l_int + cfg.lambda_game * l_game + cfg.lambda_align * l_al + cfg.lambda_budget * l_bud
    stats = {"loss": total.item(), "dir": l_dir.item(), "intent": l_int.item(), "game": l_game.item(), "align": float(l_al.item()), "budget": l_bud.item()}
    return total, stats


def cgro_loss(out: GateMindOutput, ref: GateMindOutput, obj: torch.Tensor, mode: torch.Tensor, old_logp: torch.Tensor, adv: torch.Tensor,
              batch: TorchBatch, cfg: Stage2Config) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Clipped group-relative policy gradient with a closed-form KL to the Stage-1 reference and the auxiliary heads' losses."""
    logp = log_prob(out, obj, mode)
    ratio = torch.exp(logp - old_logp)
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv)
    pg = -surrogate.mean()
    kl = kl_to_reference(out, ref).mean()
    l_int = intent_loss(out, batch.label_opp_target)
    l_game = game_loss(out, batch)
    total = pg + cfg.kl_beta * kl + cfg.lambda_int * l_int + cfg.lambda_game * l_game
    stats = {"loss": total.item(), "pg": pg.item(), "kl": kl.item(), "intent": l_int.item(), "game": l_game.item(), "ratio": ratio.mean().item(),
             "clip_frac": ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()}
    return total, stats
