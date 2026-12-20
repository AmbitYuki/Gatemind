"""Opponent league with prioritised sampling by running win rate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from gatemind.config import LeagueConfig


@dataclass
class LeagueEntry:
    name: str
    kind: str
    payload: Any = None
    wr: float = 0.5
    games: int = 0
    created: int = 0


class League:
    """Scripted rivals, frozen snapshots of the commander, and learned exploiters.

    ``sample`` draws opponents with weights ``omega_phi ~ (1 - wr_phi)^p`` so that training concentrates on the opponents
    the commander currently handles worst; scripted rivals are never evicted.
    """

    def __init__(self, cfg: LeagueConfig, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.entries: Dict[str, LeagueEntry] = {n: LeagueEntry(n, "scripted") for n in cfg.initial}

    def __len__(self) -> int:
        return len(self.entries)

    def names(self) -> List[str]:
        return list(self.entries)

    def omega(self) -> Dict[str, float]:
        w = np.array([(1.0 - e.wr + 1e-3) ** self.cfg.pfsp_p for e in self.entries.values()])
        w = w / w.sum()
        return dict(zip(self.entries, w))

    def sample(self, k: int = 1, replace: bool = True) -> List[LeagueEntry]:
        probs = np.array(list(self.omega().values()))
        names = list(self.entries)
        picks = self.rng.choice(len(names), size=k, replace=replace or k > len(names), p=probs)
        return [self.entries[names[i]] for i in picks]

    def update(self, name: str, outcome: float) -> None:
        """``outcome`` is 1 for a commander win, 0.5 for a tie, 0 for a loss."""
        e = self.entries[name]
        e.wr = self.cfg.wr_ema * e.wr + (1.0 - self.cfg.wr_ema) * outcome if e.games > 0 else outcome
        e.games += 1

    def add(self, entry: LeagueEntry) -> Optional[str]:
        """Adds an entry; when the league is full the learned entry with the highest win rate (easiest opponent) is evicted."""
        self.entries[entry.name] = entry
        if len(self.entries) <= self.cfg.max_size:
            return None
        learned = [e for e in self.entries.values() if e.kind != "scripted" and e.name != entry.name]
        if not learned:
            return None
        victim = max(learned, key=lambda e: (e.wr, -e.created))
        self.entries.pop(victim.name)
        return victim.name

    def state(self) -> Dict[str, Dict[str, float]]:
        return {n: {"wr": e.wr, "games": e.games, "kind": e.kind} for n, e in self.entries.items()}
