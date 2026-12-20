from __future__ import annotations

import argparse
import ast
from typing import Any, Dict, List

from gatemind.config import Config, load_config
from gatemind.utils.seeding import seed_everything


def add_common(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", default=None, help="YAML file overriding the defaults")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="dotted overrides, e.g. stage2.group_size=8")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default=None, help="output directory (defaults to cfg.output_dir)")
    return parser


def _nest(pairs: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in pairs:
        key, raw = item.split("=", 1)
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return out


def load(args: argparse.Namespace) -> Config:
    cfg = load_config(args.config, _nest(args.set))
    if args.out:
        cfg.output_dir = args.out
    seed_everything(cfg.seed)
    return cfg
