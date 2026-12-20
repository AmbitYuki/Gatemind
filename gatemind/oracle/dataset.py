"""Stage-1 corpus collection: oracle-labelled scene snapshots from matches against scripted rivals."""
from __future__ import annotations

import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

from gatemind.config import Config, arena_preset
from gatemind.oracle.search import SearchOracle
from gatemind.scripted.registry import build_scripted
from gatemind.sim.env import GateContestEnv
from gatemind.sim.observation import Directive
from gatemind.tokenization.scene import DirectiveLabel, SceneEncoder, SceneFeatures
from gatemind.utils.seeding import make_rng


def _perturb(directive: Directive, obs, rng: np.random.Generator, eps: float) -> Directive:
    """Epsilon-random reassignment so that the corpus visits states the oracle alone would not reach."""
    d = directive.copy()
    K = obs.n_gates
    for i in range(len(d.objective)):
        if rng.random() < eps:
            d.objective[i] = int(rng.integers(0, K + 1))
            d.mode[i] = int(rng.choice([0, 0, 1, 2]))
    return d


def collect_episode(cfg: Config, arena_name: str, opponent: str, seed: int, ego_team: int, explore: float, stride: int = 1,
                    with_frame: bool = False) -> List[SceneFeatures]:
    env = GateContestEnv(arena_preset(arena_name, cfg.arena), cfg.executor)
    env.reset(seed)
    encoder = SceneEncoder(cfg.tokenizer)
    oracle = SearchOracle(cfg.tokenizer, cfg.heads, cfg.stage1.oracle_beam, cfg.stage1.oracle_fp_iters)
    rival = build_scripted(opponent)
    rival.reset(1 - ego_team, seed)
    rng = make_rng("corpus", arena_name, opponent, seed, ego_team)
    out: List[SceneFeatures] = []
    tick = 0
    while not env.done:
        obs = env.observe(ego_team)
        eta = env.eta(obs)
        res = oracle.label(obs, eta)
        if tick % stride == 0:
            feat = encoder.encode(obs, eta, with_frame=with_frame)
            feat.label = DirectiveLabel(res.objective, res.mode, res.opp_target)
            out.append(feat)
        ego_dir = _perturb(Directive(res.objective, res.mode), obs, rng, explore)
        env.submit(ego_team, ego_dir, cfg.timing.t_lat * 0.2)
        opp_obs = env.observe(1 - ego_team)
        env.submit(1 - ego_team, rival.act(opp_obs, env.eta(opp_obs)), 0.005)
        env.advance(cfg.timing.t_c)
        tick += 1
    return out


def _worker(args) -> str:
    cfg, arena, opp, seed, team, explore, stride, path = args
    feats = collect_episode(cfg, arena, opp, seed, team, explore, stride)
    with open(path, "wb") as f:
        pickle.dump(feats, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def collect_corpus(cfg: Config, out_dir: str, n_snapshots: int, arenas: Sequence[str], opponents: Sequence[str], seed: int = 0, explore: float = 0.15,
                   workers: int = 1, stride: int = 1) -> List[str]:
    """Plays oracle-driven matches and stores snapshots in per-episode shards until ``n_snapshots`` are collected."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    rng = make_rng("corpus-plan", seed)
    per_episode = max(int(cfg.arena.match_length / cfg.timing.t_c * 0.25) // max(stride, 1), 1)
    n_eps = int(np.ceil(n_snapshots / per_episode))
    jobs = []
    for e in range(n_eps):
        arena = arenas[int(rng.integers(len(arenas)))]
        opp = opponents[int(rng.integers(len(opponents)))]
        jobs.append((cfg, arena, opp, int(rng.integers(2**31)), int(rng.integers(2)), explore, stride, str(Path(out_dir) / f"shard_{e:06d}.pkl")))
    if workers <= 1:
        return [_worker(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_worker, jobs))


def load_shards(paths: Iterable[str], limit: Optional[int] = None) -> List[SceneFeatures]:
    items: List[SceneFeatures] = []
    for p in paths:
        with open(p, "rb") as f:
            items.extend(pickle.load(f))
        if limit is not None and len(items) >= limit:
            break
    return items[:limit] if limit else items
