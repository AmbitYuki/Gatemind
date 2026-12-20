"""PPO for directive policies: MAPPO-style baselines, League-MAPPO, Indep-RL, and exploiters."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from gatemind.config import Config, arena_preset
from gatemind.models.batch import to_torch
from gatemind.models.policy_net import DirectivePolicyNet
from gatemind.sim.env import GateContestEnv
from gatemind.sim.observation import Directive
from gatemind.tokenization.scene import SceneEncoder, SceneFeatures, collate
from gatemind.tokenization.text import TextTokenizer


@dataclass
class PPOConfig:
    lr: float = 3.0e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    value_coef: float = 0.5
    epochs: int = 4
    minibatch: int = 64
    episodes_per_update: int = 8
    grad_clip: float = 0.5
    progress_shaping: float = 2.0
    safety_penalty: float = 0.02
    terminal_bonus: float = 5.0


@dataclass
class Trajectory:
    feats: List[SceneFeatures] = field(default_factory=list)
    obj: List[np.ndarray] = field(default_factory=list)
    mode: List[np.ndarray] = field(default_factory=list)
    logp: List[float] = field(default_factory=list)
    value: List[float] = field(default_factory=list)
    reward: List[float] = field(default_factory=list)
    outcome: float = 0.5


def _team_stats(env: GateContestEnv, team: int):
    return env.scores[team] - env.scores[1 - team], env.route_progress(team) - env.route_progress(1 - team), env.counters["interventions"][team]


@torch.no_grad()
def collect_episode(net: DirectivePolicyNet, env: GateContestEnv, opponent: Any, ego_team: int, seed: int, cfg: Config, tokenizer: TextTokenizer, device,
                    ppo: PPOConfig, generator: torch.Generator) -> Trajectory:
    env.reset(seed)
    encoder = SceneEncoder(cfg.tokenizer)
    rival = opponent
    rival.reset(1 - ego_team, seed)
    traj = Trajectory()
    net.eval()
    prev = _team_stats(env, ego_team)
    while not env.done:
        obs = env.observe(ego_team)
        eta = env.eta(obs)
        feat = encoder.encode(obs, eta)
        batch = to_torch(collate([feat]), tokenizer, cfg.tokenizer, device)
        out = net(batch)
        n, Q = out.log_pi.shape[1:]
        dev = out.log_pi.device
        obj = torch.multinomial(out.log_pi.exp().reshape(n, Q).cpu(), 1, generator=generator).to(dev).view(1, n)
        mode = torch.multinomial(torch.softmax(out.mode_logits, -1).reshape(n, -1).cpu(), 1, generator=generator).to(dev).view(1, n)
        lp = out.log_pi.gather(-1, obj.unsqueeze(-1)).squeeze(-1) + torch.log_softmax(out.mode_logits, -1).gather(-1, mode.unsqueeze(-1)).squeeze(-1)
        env.submit(ego_team, Directive(obj[0].cpu().numpy().astype(np.int64), mode[0].cpu().numpy().astype(np.int64)), 0.1)
        o_obs = env.observe(1 - ego_team)
        env.submit(1 - ego_team, rival.act(o_obs, env.eta(o_obs)), rival.decision_latency(o_obs))
        env.advance(cfg.timing.t_c)
        cur = _team_stats(env, ego_team)
        reward = (cur[0] - prev[0]) / cfg.arena.lambda_gate + ppo.progress_shaping * (cur[1] - prev[1]) - ppo.safety_penalty * (cur[2] - prev[2])
        prev = cur
        traj.feats.append(feat)
        traj.obj.append(obj[0].cpu().numpy())
        traj.mode.append(mode[0].cpu().numpy())
        traj.logp.append(float(lp.sum().item()))
        traj.value.append(float(out.value.item()))
        traj.reward.append(float(reward))
    w = env.winner()
    traj.outcome = 0.5 if w == -1 else float(w == ego_team)
    traj.reward[-1] += ppo.terminal_bonus * (2.0 * traj.outcome - 1.0)
    return traj


def gae(traj: Trajectory, ppo: PPOConfig):
    rewards, values = np.array(traj.reward), np.array(traj.value + [0.0])
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + ppo.gamma * values[t + 1] - values[t]
        last = delta + ppo.gamma * ppo.gae_lambda * last
        adv[t] = last
    return adv, adv + values[:-1]


class PPOTrainer:
    def __init__(self, net: DirectivePolicyNet, cfg: Config, tokenizer: TextTokenizer, device, opponent_sampler: Callable[[np.random.Generator], Any],
                 ppo: Optional[PPOConfig] = None, arenas: Sequence[str] = ("open", "dynamic", "windy"), seed: int = 0,
                 on_episode: Optional[Callable[[str, float], None]] = None):
        self.net, self.cfg, self.tokenizer, self.device = net.to(device), cfg, tokenizer, device
        self.ppo = ppo or PPOConfig()
        self.sampler = opponent_sampler
        self.arenas = list(arenas)
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.opt = torch.optim.Adam(net.parameters(), lr=self.ppo.lr)
        self.envs = {a: GateContestEnv(arena_preset(a, cfg.arena), cfg.executor) for a in self.arenas}
        self.on_episode = on_episode
        self.steps = 0

    def _update(self, trajs: List[Trajectory]) -> Dict[str, float]:
        feats = [f for t in trajs for f in t.feats]
        obj = torch.as_tensor(np.stack([o for t in trajs for o in t.obj]), device=self.device)
        mode = torch.as_tensor(np.stack([m for t in trajs for m in t.mode]), device=self.device)
        old_lp = torch.as_tensor([l for t in trajs for l in t.logp], device=self.device, dtype=torch.float32)
        adv_np, ret_np = zip(*[gae(t, self.ppo) for t in trajs])
        adv = torch.as_tensor(np.concatenate(adv_np), device=self.device, dtype=torch.float32)
        ret = torch.as_tensor(np.concatenate(ret_np), device=self.device, dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        N = len(feats)
        self.net.train()
        stats: Dict[str, float] = {}
        for _ in range(self.ppo.epochs):
            perm = self.rng.permutation(N)
            for s in range(0, N, self.ppo.minibatch):
                idx = perm[s:s + self.ppo.minibatch]
                batch = to_torch(collate([feats[i] for i in idx]), self.tokenizer, self.cfg.tokenizer, self.device)
                lp, ent, val = self.net.evaluate_actions(batch, obj[idx], mode[idx])
                ratio = torch.exp(lp - old_lp[idx])
                surrogate = torch.minimum(ratio * adv[idx], ratio.clamp(1 - self.ppo.clip, 1 + self.ppo.clip) * adv[idx])
                loss = -surrogate.mean() + self.ppo.value_coef * (val - ret[idx]).pow(2).mean() - self.ppo.entropy * ent.mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.ppo.grad_clip)
                self.opt.step()
                stats = {"loss": loss.item(), "entropy": ent.mean().item(), "ratio": ratio.mean().item()}
        return stats

    def train(self, total_steps: int, log_every: int = 1, log_prefix: str = "ppo") -> List[Dict[str, float]]:
        history: List[Dict[str, float]] = []
        t0 = time.time()
        update = 0
        while self.steps < total_steps:
            trajs = []
            for _ in range(self.ppo.episodes_per_update):
                arena = self.arenas[int(self.rng.integers(len(self.arenas)))]
                opp = self.sampler(self.rng)
                name = getattr(opp, "name", "opponent")
                side = int(self.rng.integers(2))
                traj = collect_episode(self.net, self.envs[arena], opp, side, int(self.rng.integers(2**31)), self.cfg, self.tokenizer, self.device, self.ppo,
                                       self.generator)
                trajs.append(traj)
                self.steps += len(traj.reward)
                if self.on_episode:
                    self.on_episode(name, traj.outcome)
            stats = self._update(trajs)
            stats.update({"steps": self.steps, "win_rate": float(np.mean([t.outcome for t in trajs])), "elapsed": time.time() - t0})
            history.append(stats)
            update += 1
            if update % log_every == 0:
                print(f"[{log_prefix}] steps {self.steps}/{total_steps} wr {stats['win_rate']:.2f} loss {stats['loss']:.3f} ent {stats['entropy']:.2f}")
        return history
