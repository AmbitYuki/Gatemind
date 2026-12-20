"""Renders a match between two policies as a sequence of top-down frames."""
import argparse

from common import add_common, load
from gatemind.config import arena_preset
from gatemind.scripted.registry import build_scripted
from gatemind.sim.env import GateContestEnv
from gatemind.viz import render_match


def main() -> None:
    ap = add_common(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--a", default="eta_hungarian")
    ap.add_argument("--b", default="flank")
    ap.add_argument("--arena", default="dynamic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=float, default=2.0)
    args = ap.parse_args()
    cfg = load(args)
    env = GateContestEnv(arena_preset(args.arena, cfg.arena), cfg.executor)
    paths = render_match(env, [build_scripted(args.a), build_scripted(args.b)], cfg, f"{cfg.output_dir}/frames", args.seed, args.every)
    print(f"wrote {len(paths)} frames to {cfg.output_dir}/frames")


if __name__ == "__main__":
    main()
