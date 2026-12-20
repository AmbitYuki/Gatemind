"""Stage 2: league-regularised counterfactual group-relative optimisation."""
import argparse

from common import add_common, load
from gatemind.builders import build_model, resolve_device
from gatemind.training.league import League
from gatemind.training.stage2 import CGROTrainer
from gatemind.utils.checkpoint import load_checkpoint


def main() -> None:
    ap = add_common(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--init", default=None, help="Stage-1 checkpoint (default: <output_dir>/stage1.pt)")
    ap.add_argument("--workers", type=int, default=1, help="rollout worker processes (scripted opponents only)")
    ap.add_argument("--iterations", type=int, default=None)
    args = ap.parse_args()
    cfg = load(args)
    device = resolve_device(args.device)
    model = build_model(cfg, device)
    load_checkpoint(model, args.init or f"{cfg.output_dir}/stage1.pt", device)
    league = League(cfg.league, cfg.seed)
    trainer = CGROTrainer(model, cfg, device, league, cfg.output_dir, workers=args.workers)
    trainer.train(args.iterations)


if __name__ == "__main__":
    main()
