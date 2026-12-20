"""Evaluation protocol: both sides of every pairing, per-opponent win rates, worst case, and fresh exploiters."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gatemind.config import Config, arena_preset
from gatemind.eval.metrics import SeriesResult, league_exploitability, summarize
from gatemind.eval.runner import play_match
from gatemind.scripted.registry import build_scripted
from gatemind.sim.env import GateContestEnv
from gatemind.tokenization.text import TextTokenizer
from gatemind.utils.seeding import derive_seed


def build_opponent(name: str, cfg: Config, tokenizer: Optional[TextTokenizer] = None, device: str = "cpu"):
    if name == "indep_rl":
        import torch

        from gatemind.models.policy_net import DirectivePolicyNet
        from gatemind.training.opponents import NetPolicy

        if cfg.eval.indep_rl_checkpoint is None:
            raise ValueError("opponent 'indep_rl' needs cfg.eval.indep_rl_checkpoint; train it with scripts/train_mappo.py")
        net = DirectivePolicyNet(cfg.tokenizer, d_model=cfg.league.exploiter_net_dim)
        net.load_state_dict(torch.load(cfg.eval.indep_rl_checkpoint, map_location=device))
        return NetPolicy(net, cfg, tokenizer, device, greedy=False, name="indep_rl")
    return build_scripted(name)


def play_series(commander: Any, opponent: Any, arena: str, n_matches: int, cfg: Config, seed0: int, envs: Optional[Dict[str, GateContestEnv]] = None) -> SeriesResult:
    envs = envs if envs is not None else {}
    if arena not in envs:
        envs[arena] = GateContestEnv(arena_preset(arena, cfg.arena), cfg.executor)
    env = envs[arena]
    out = SeriesResult()
    for m in range(n_matches):
        side = m % 2
        policies = [commander, opponent] if side == 0 else [opponent, commander]
        res = play_match(env, policies, cfg.timing, seed=derive_seed("eval", arena, seed0, m // 2))
        win = 0.5 if res.winner == -1 else float(res.winner == side)
        minutes = cfg.arena.team_size * res.duration / 60.0
        out.add(win, float(res.scores[side] - res.scores[1 - side]), float(res.collisions[side]), minutes, float(res.interventions[side]),
                res.decision_latency[side], res.tokens[side])
    return out


def evaluate_commander(commander: Any, cfg: Config, opponents: Optional[Sequence[str]] = None, arenas: Optional[Sequence[str]] = None,
                       matches_per_pair: Optional[int] = None, seed0: int = 0, tokenizer: Optional[TextTokenizer] = None, device: str = "cpu") -> Dict[str, SeriesResult]:
    ec = cfg.eval
    opponents = list(opponents) if opponents is not None else list(ec.seen) + list(ec.unseen)
    arenas = list(arenas) if arenas is not None else list(ec.arenas)
    n = matches_per_pair if matches_per_pair is not None else ec.matches_per_pair
    envs: Dict[str, GateContestEnv] = {}
    results: Dict[str, SeriesResult] = {}
    for name in opponents:
        opp = build_opponent(name, cfg, tokenizer, device)
        acc = SeriesResult()
        for arena in arenas:
            acc = acc.merge(play_series(commander, opp, arena, n, cfg, seed0, envs))
        results[name] = acc
    return results


def report(results: Dict[str, SeriesResult], cfg: Config) -> Dict[str, float]:
    out = summarize(results, cfg.eval.seen, cfg.eval.unseen)
    out["league_exploitability_estimate"] = league_exploitability(results)
    return out


def fresh_exploiter_win_rate(target: Any, cfg: Config, tokenizer: TextTokenizer, device: str = "cpu", steps: Optional[int] = None, count: Optional[int] = None,
                             eval_matches: int = 60, seed: int = 0) -> Dict[str, float]:
    """Trains independent exploiters against ``target`` and returns their mean win rate (an empirical exploitability proxy)."""
    from gatemind.models.policy_net import DirectivePolicyNet
    from gatemind.training.opponents import NetPolicy
    from gatemind.training.ppo import PPOConfig, PPOTrainer

    steps = steps if steps is not None else cfg.eval.exploiter_steps
    count = count if count is not None else cfg.eval.exploiter_count
    rates: List[float] = []
    for k in range(count):
        net = DirectivePolicyNet(cfg.tokenizer, d_model=cfg.league.exploiter_net_dim)
        trainer = PPOTrainer(net, cfg, tokenizer, device, lambda rng: target, PPOConfig(episodes_per_update=8), cfg.eval.arenas, seed + k)
        trainer.train(steps, log_every=20, log_prefix=f"exploiter{k}")
        expl = NetPolicy(net, cfg, tokenizer, device, greedy=True, name=f"fresh_exploiter_{k}")
        envs: Dict[str, GateContestEnv] = {}
        total = SeriesResult()
        for arena in cfg.eval.arenas:
            total = total.merge(play_series(expl, target, arena, max(eval_matches // len(cfg.eval.arenas), 2), cfg, seed + 100 + k, envs))
        rates.append(total.win_rate)
    return {"exploiter_wr_mean": float(np.mean(rates)), "exploiter_wr_std": float(np.std(rates)), "n": count}
