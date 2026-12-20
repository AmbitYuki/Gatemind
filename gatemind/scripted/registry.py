from __future__ import annotations

from typing import Any

from gatemind.baselines.rule import ETAHungarian, GreedyGate
from gatemind.scripted.opponents import SCRIPTED

RULE_BASED = {"greedy_gate": GreedyGate, "eta_hungarian": ETAHungarian}


def build_scripted(name: str, **kwargs: Any):
    if name in SCRIPTED:
        return SCRIPTED[name](**kwargs)
    if name in RULE_BASED:
        return RULE_BASED[name](**kwargs)
    raise KeyError(f"unknown scripted policy '{name}'")


def scripted_names() -> list[str]:
    return sorted(list(SCRIPTED) + list(RULE_BASED))
