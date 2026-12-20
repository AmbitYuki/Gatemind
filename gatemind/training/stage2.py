"""Stage 2: league-regularised counterfactual group-relative optimisation (CGRO)."""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional

import numpy as np
import torch

from gatemind.config import Config, arena_preset
from gatemind.eval.runner import play_match
from gatemind.models import functional as Fn
from gatemind.models.batch import to_torch
from gatemind.models.commander import GateMindCommander
from gatemind.models.gatemind import GateMind
from gatemind.models.policy import log_prob, sample_directives, to_directive
from gatemind.models.policy_net import DirectivePolicyNet
from gatemind.models.swap import use_parameters
from gatemind.sim.env import EnvSnapshot, GateContestEnv
from gatemind.tokenization.scene import DirectiveLabel, SceneFeatures, collate
from gatemind.training.league import League, LeagueEntry
from gatemind.training.losses import cgro_loss
from gatemind.training.opponents import SnapshotCommander, make_league_policy
from gatemind.training.ppo import PPOConfig, PPOTrainer
from gatemind.training.rollout import BranchContext, BranchEvaluator, BranchJob
from gatemind.utils.checkpoint import save_checkpoint

NUMPY_OPS = Fn.NumpyOps()


@dataclass
class SnapshotRecord:
    snapshot: EnvSnapshot
    ego_team: int
    feat: SceneFeatures
    arena: str


class CGROTrainer:
    def __init__(self, model: GateMind, cfg: Config, device: torch.device | str, league: League, out_dir: str, workers: int = 1):
        self.model, self.cfg, self.device, self.league = model.to(device), cfg, device, league
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        s2 = cfg.stage2
        self.rng = np.random.default_rng(cfg.seed)
        self.generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=s2.lr)
        self.ref_state = model.trainable_state_dict()
        self.buffer: Deque[SnapshotRecord] = deque(maxlen=s2.buffer_size)
        self.envs: Dict[str, GateContestEnv] = {}
        self.evaluators: Dict[str, BranchEvaluator] = {}
        self.workers = workers
        self.iteration = 0
        tm = cfg.timing
        self.ego_latency = tm.t_tokenize + tm.t0 + tm.tau_p * model.n_tokens(cfg.arena.team_size, cfg.arena.team_size)
        self.policy_cache: Dict[str, object] = {}
        self.arenas = list(cfg.eval.arenas)

    def _env(self, arena: str) -> GateContestEnv:
        if arena not in self.envs:
            self.envs[arena] = GateContestEnv(arena_preset(arena, self.cfg.arena), self.cfg.executor)
        return self.envs[arena]

    def _evaluator(self, arena: str) -> BranchEvaluator:
        if arena not in self.evaluators:
            ctx = BranchContext(arena_preset(arena, self.cfg.arena), self.cfg.executor, self.cfg.timing, self.cfg.stage2, self.ego_latency)
            self.evaluators[arena] = BranchEvaluator(ctx, self.workers)
        return self.evaluators[arena]

    def _policy(self, entry: LeagueEntry):
        if entry.kind == "scripted":
            return entry.name
        key = f"{entry.name}"
        if key not in self.policy_cache:
            self.policy_cache[key] = make_league_policy(entry, self.model, self.cfg, self.model.text_tokenizer, self.device)
        return self.policy_cache[key]

    def collect_matches(self) -> Dict[str, float]:
        s2 = self.cfg.stage2
        outcomes = []
        for _ in range(s2.collect_matches_per_iter):
            entry = self.league.sample(1)[0]
            arena = self.arenas[int(self.rng.integers(len(self.arenas)))]
            ego, seed = int(self.rng.integers(2)), int(self.rng.integers(2**31))
            env = self._env(arena)
            env.reset(seed)
            commander = GateMindCommander(self.model, self.cfg, self.device, greedy=False)
            commander.reset(ego, seed)
            rival = self._policy(entry)
            rival = make_league_policy(LeagueEntry(entry.name, "scripted"), None, self.cfg, self.model.text_tokenizer, self.device) if isinstance(rival, str) else rival
            rival.reset(1 - ego, seed)
            self.model.eval()
            tick = 0
            while not env.done:
                obs = env.observe(ego)
                eta = env.eta(obs)
                if tick % s2.snapshot_stride == 0:
                    feat = commander.encoder.encode(obs, eta)
                    snap = env.snapshot()
                directive = commander.act(obs, eta)
                if tick % s2.snapshot_stride == 0:
                    feat.label = DirectiveLabel(directive.objective.copy(), directive.mode.copy(), obs.opp.target.copy())
                    self.buffer.append(SnapshotRecord(snap, ego, feat, arena))
                env.submit(ego, directive, commander.decision_latency(obs))
                o_obs = env.observe(1 - ego)
                env.submit(1 - ego, rival.act(o_obs, env.eta(o_obs)), rival.decision_latency(o_obs))
                env.advance(self.cfg.timing.t_c)
                tick += 1
            w = env.winner()
            outcome = 0.5 if w == -1 else float(w == ego)
            self.league.update(entry.name, outcome)
            outcomes.append(outcome)
        return {"collect_wr": float(np.mean(outcomes))}

    def branch_returns(self, rec: SnapshotRecord, obj: torch.Tensor, mode: torch.Tensor) -> np.ndarray:
        """Returns R[g, r] for the G sampled directives of one snapshot against K_o league opponents (shared noise seeds across g)."""
        s2 = self.cfg.stage2
        opponents = self.league.sample(s2.opponents_per_group)
        seeds = [int(self.rng.integers(2**31)) for _ in opponents]
        jobs = []
        for g in range(obj.shape[0]):
            d = to_directive(obj[g], mode[g])
            for entry, seed in zip(opponents, seeds):
                jobs.append(BranchJob(rec.snapshot, rec.ego_team, d, self._policy(entry), seed))
        return self._evaluator(rec.arena).evaluate(jobs).reshape(obj.shape[0], len(opponents))

    def step(self) -> Dict[str, float]:
        s2 = self.cfg.stage2
        info = self.collect_matches()
        n = min(s2.snapshots_per_iter, len(self.buffer))
        picks = [self.buffer[i] for i in self.rng.choice(len(self.buffer), size=n, replace=False)]
        self.model.eval()
        objs, modes, old_lps, advs, soft_returns = [], [], [], [], []
        for start in range(0, n, s2.minibatch):
            chunk = picks[start:start + s2.minibatch]
            batch = to_torch(collate([r.feat for r in chunk]), self.model.text_tokenizer, self.cfg.tokenizer, self.device)
            with torch.no_grad():
                out = self.model(batch)
                obj, mode = sample_directives(out, s2.group_size, self.generator)
                old = log_prob(out, obj, mode)
            for b, rec in enumerate(chunk):
                R = self.branch_returns(rec, obj[b], mode[b])
                soft = Fn.softmin_aggregate(NUMPY_OPS, R, s2.softmin_lambda, axis=-1)
                adv = (soft - soft.mean()) / (soft.std() + 1e-6)
                advs.append(adv)
                soft_returns.append(soft.mean())
            objs.append(obj)
            modes.append(mode)
            old_lps.append(old)
        obj_all, mode_all, old_all = torch.cat(objs), torch.cat(modes), torch.cat(old_lps)
        adv_all = torch.as_tensor(np.stack(advs), device=self.device, dtype=torch.float32)
        stats = {}
        self.model.train()
        for _ in range(s2.ppo_epochs):
            order = self.rng.permutation(n)
            for start in range(0, n, s2.minibatch):
                idx = order[start:start + s2.minibatch]
                batch = to_torch(collate([picks[i].feat for i in idx]), self.model.text_tokenizer, self.cfg.tokenizer, self.device)
                out = self.model(batch)
                with torch.no_grad(), use_parameters(self.model, self.ref_state):
                    ref = self.model(batch)
                loss, stats = cgro_loss(out, ref, obj_all[idx], mode_all[idx], old_all[idx], adv_all[idx], batch, s2)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params, s2.grad_clip)
                self.opt.step()
        self.iteration += 1
        stats.update(info)
        stats.update({"iteration": self.iteration, "soft_return": float(np.mean(soft_returns)), "buffer": len(self.buffer)})
        return stats

    def add_snapshot(self) -> None:
        name = f"snapshot_{self.iteration:04d}"
        self.league.add(LeagueEntry(name, "snapshot", payload=self.model.trainable_state_dict(), wr=0.5, created=self.iteration))

    def train_exploiter(self) -> Optional[str]:
        """Trains a fresh policy as an approximate best response to the frozen commander; admits it if it wins by a margin."""
        lc = self.cfg.league
        frozen = SnapshotCommander(self.model, self.model.trainable_state_dict(), self.cfg, self.device, greedy=False, name="frozen_commander")
        net = DirectivePolicyNet(self.cfg.tokenizer, d_model=lc.exploiter_net_dim)
        trainer = PPOTrainer(net, self.cfg, self.model.text_tokenizer, self.device, lambda rng: frozen, PPOConfig(episodes_per_update=4), self.arenas, self.cfg.seed + self.iteration)
        trainer.train(lc.exploiter_steps, log_every=10, log_prefix="exploiter")
        from gatemind.training.opponents import NetPolicy

        expl = NetPolicy(net, self.cfg, self.model.text_tokenizer, self.device, greedy=True, name=f"exploiter_{self.iteration:04d}")
        diffs = []
        for m in range(lc.exploiter_eval_matches):
            env = self._env(self.arenas[m % len(self.arenas)])
            side = m % 2
            frozen.reset(1 - side, m)
            res = play_match(env, [expl, frozen] if side == 0 else [frozen, expl], self.cfg.timing, seed=10_000 + m)
            diffs.append(res.scores[side] - res.scores[1 - side])
        margin = float(np.mean(diffs))
        print(f"[stage2] exploiter mean score differential vs commander {margin:.1f} (admit if > {lc.exploiter_margin})")
        if margin > lc.exploiter_margin:
            self.league.add(LeagueEntry(expl.name, "exploiter", payload=net, wr=0.5, created=self.iteration))
            return expl.name
        return None

    def train(self, iterations: Optional[int] = None, log_every: int = 1, checkpoint_every: int = 10) -> List[Dict[str, float]]:
        s2, lc = self.cfg.stage2, self.cfg.league
        history: List[Dict[str, float]] = []
        t0 = time.time()
        for _ in range(iterations or s2.iterations):
            stats = self.step()
            stats["elapsed"] = time.time() - t0
            history.append(stats)
            if self.iteration % lc.snapshot_every == 0:
                self.add_snapshot()
            if lc.exploiter_every > 0 and self.iteration % lc.exploiter_every == 0:
                self.train_exploiter()
            if self.iteration % log_every == 0:
                print(f"[stage2] it {self.iteration} soft_return {stats['soft_return']:.2f} pg {stats['pg']:.3f} kl {stats['kl']:.4f} collect_wr {stats['collect_wr']:.2f} league {len(self.league)}")
            if self.iteration % checkpoint_every == 0:
                save_checkpoint(self.model, str(self.out_dir / "stage2.pt"), {"iteration": self.iteration})
                (self.out_dir / "league.json").write_text(json.dumps(self.league.state(), indent=2))
        for ev in self.evaluators.values():
            ev.close()
        return history
