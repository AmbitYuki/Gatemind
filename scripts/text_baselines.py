"""Text commanders: oracle SFT (Text-SFT / Text-Compact SFT) and text-level GRPO (Text-GRPO / Text-GRPO-League)."""
import argparse

from common import add_common, load
from gatemind.baselines.text_train import build_text_model, collect_text_pairs, train_text_sft


def main() -> None:
    ap = add_common(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--serializer", choices=["coordinate", "compact"], default="compact")
    ap.add_argument("--pairs", type=int, default=20_000)
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()
    cfg = load(args)
    from gatemind.builders import resolve_device

    device = resolve_device(args.device)
    model, tok = build_text_model(cfg.backbone.name, cfg.backbone.lora_rank, cfg.backbone.lora_alpha, cfg.backbone.dtype, device)
    pairs = collect_text_pairs(cfg, args.serializer, args.pairs, cfg.eval.arenas, cfg.league.initial, cfg.seed)
    train_text_sft(model, tok, pairs, args.epochs, device=device)
    model.save_pretrained(f"{cfg.output_dir}/text_{args.serializer}_sft")


if __name__ == "__main__":
    main()
