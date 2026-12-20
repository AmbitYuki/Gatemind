"""MAPPO, League-MAPPO, and the independently trained RL opponent (Indep-RL)."""
import argparse

import numpy as np
import torch

from common import add_common, load
from gatemind.builders import build_tokenizer, resolve_device
from gatemind.models.policy_net import DirectivePolicyNet
from gatemind.scripted.registry import build_scripted
from gatemind.training.league import League, LeagueEntry
from gatemind.training.opponents import NetPolicy
from gatemind.training.ppo import PPOConfig, PPOTrainer


def main() -> None:
    ap = add_common(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--mode", choices=["mappo", "league", "indep"], default="mappo")
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--snapshot-every", type=int, default=200_000, help="steps between self-play snapshots in league mode")
    args = ap.parse_args()
    cfg = load(args)
    device = resolve_device(args.device)
    tok = build_tokenizer(cfg)
    net = DirectivePolicyNet(cfg.tokenizer, d_model=cfg.league.exploiter_net_dim)
    league = League(cfg.league, cfg.seed)
    state = {"next": args.snapshot_every}
    scripted = {n: build_scripted(n) for n in cfg.league.initial}

    def sampler(rng):
        if args.mode == "mappo":
            return scripted["greedy"]
        if args.mode == "indep":
            return scripted[cfg.league.initial[int(rng.integers(len(cfg.league.initial)))]]
        entry = league.sample(1)[0]
        if entry.kind == "scripted":
            return scripted[entry.name]
        clone = DirectivePolicyNet(cfg.tokenizer, d_model=cfg.league.exploiter_net_dim)
        clone.load_state_dict(entry.payload)
        return NetPolicy(clone, cfg, tok, device, greedy=False, name=entry.name)

    trainer = PPOTrainer(net, cfg, tok, device, sampler, PPOConfig(), cfg.eval.arenas, cfg.seed, on_episode=lambda name, outcome: name in league.entries and league.update(name, outcome))
    while trainer.steps < args.steps:
        trainer.train(min(trainer.steps + args.snapshot_every, args.steps), log_prefix=args.mode)
        if args.mode == "league" and trainer.steps >= state["next"]:
            snap = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            league.add(LeagueEntry(f"self_{trainer.steps}", "snapshot", snap, 0.5, 0, trainer.steps))
            state["next"] += args.snapshot_every
    torch.save(net.state_dict(), f"{cfg.output_dir}/{args.mode}_policy.pt")


if __name__ == "__main__":
    main()
