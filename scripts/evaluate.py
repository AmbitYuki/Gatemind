"""Evaluates a commander over the seen/unseen opponent pools and reports win rates, worst case, collisions, and latency."""
import argparse
import json

from common import add_common, load
from gatemind.eval.evaluate import evaluate_commander, fresh_exploiter_win_rate, report
from gatemind.scripted.registry import build_scripted, scripted_names


def main() -> None:
    ap = add_common(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--commander", default="gatemind", help="'gatemind' or one of: " + ", ".join(scripted_names()))
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--matches", type=int, default=None, help="matches per opponent and arena")
    ap.add_argument("--exploiters", action="store_true", help="also train fresh exploiters against the commander")
    ap.add_argument("--exploiter-steps", type=int, default=None)
    args = ap.parse_args()
    cfg = load(args)
    tokenizer, device = None, "cpu"
    if args.commander == "gatemind":
        from gatemind.builders import build_model, resolve_device
        from gatemind.models.commander import GateMindCommander
        from gatemind.utils.checkpoint import load_checkpoint

        device = resolve_device(args.device)
        model = build_model(cfg, device)
        load_checkpoint(model, args.checkpoint or f"{cfg.output_dir}/stage2.pt", device)
        model.eval()
        tokenizer = model.text_tokenizer
        commander = GateMindCommander(model, cfg, device, greedy=True)
    else:
        commander = build_scripted(args.commander)
    results = evaluate_commander(commander, cfg, matches_per_pair=args.matches, tokenizer=tokenizer, device=device)
    summary = report(results, cfg)
    per_opponent = {k: {"wr": v.win_rate, "score_diff": v.sd, "n": v.n} for k, v in results.items()}
    if args.exploiters:
        summary.update(fresh_exploiter_win_rate(commander, cfg, tokenizer, device, args.exploiter_steps))
    print(json.dumps({"summary": summary, "per_opponent": per_opponent}, indent=2))
    if args.out:
        import os

        os.makedirs(args.out, exist_ok=True)
        json.dump({"summary": summary, "per_opponent": per_opponent}, open(f"{args.out}/eval_{args.commander}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
