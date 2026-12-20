"""Collects the Stage-1 corpus of oracle-labelled scene snapshots."""
import argparse

from common import add_common, load
from gatemind.oracle.dataset import collect_corpus


def main() -> None:
    ap = add_common(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--n", type=int, default=None, help="number of snapshots (default: cfg.stage1.corpus_size)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--explore", type=float, default=0.15)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    cfg = load(args)
    n = args.n or cfg.stage1.corpus_size
    shards = collect_corpus(cfg, f"{cfg.output_dir}/corpus", n, cfg.eval.arenas, cfg.league.initial, cfg.seed, args.explore, args.workers, args.stride)
    print(f"wrote {len(shards)} shards to {cfg.output_dir}/corpus")


if __name__ == "__main__":
    main()
