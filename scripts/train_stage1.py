"""Stage 1: oracle distillation."""
import argparse
import glob

from common import add_common, load
from gatemind.builders import build_model, resolve_device
from gatemind.config import dump_config
from gatemind.oracle.dataset import load_shards
from gatemind.training.stage1 import train_stage1


def main() -> None:
    ap = add_common(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--corpus", default=None, help="directory of shards (default: <output_dir>/corpus)")
    ap.add_argument("--frames", action="store_true", help="use rendered frames for the field tokens and the alignment loss")
    args = ap.parse_args()
    cfg = load(args)
    device = resolve_device(args.device)
    shards = sorted(glob.glob(f"{args.corpus or cfg.output_dir + '/corpus'}/shard_*.pkl"))
    features = load_shards(shards, cfg.stage1.corpus_size)
    print(f"loaded {len(features)} snapshots from {len(shards)} shards")
    model = build_model(cfg, device, use_frames=args.frames)
    print(f"trainable parameters: {model.num_trainable():,}")
    dump_config(cfg, f"{cfg.output_dir}/config.yaml")
    train_stage1(model, features, cfg, device, out_dir=cfg.output_dir)


if __name__ == "__main__":
    main()
