from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence

import numpy as np


@dataclass
class SeriesResult:
    """Aggregate of a series of matches from the evaluated team's viewpoint."""

    n: int = 0
    wins: float = 0.0
    score_diff: float = 0.0
    collisions: float = 0.0
    uav_minutes: float = 0.0
    interventions: float = 0.0
    latency: List[float] = field(default_factory=list)
    tokens: List[float] = field(default_factory=list)

    def add(self, win: float, sd: float, collisions: float, uav_minutes: float, interventions: float, latency: Sequence[float], tokens: float | None) -> None:
        self.n += 1
        self.wins += win
        self.score_diff += sd
        self.collisions += collisions
        self.uav_minutes += uav_minutes
        self.interventions += interventions
        self.latency.extend(latency)
        if tokens is not None:
            self.tokens.append(tokens)

    def merge(self, other: "SeriesResult") -> "SeriesResult":
        out = SeriesResult(self.n + other.n, self.wins + other.wins, self.score_diff + other.score_diff, self.collisions + other.collisions,
                           self.uav_minutes + other.uav_minutes, self.interventions + other.interventions, self.latency + other.latency, self.tokens + other.tokens)
        return out

    @property
    def win_rate(self) -> float:
        return 100.0 * self.wins / max(self.n, 1)

    @property
    def sd(self) -> float:
        return self.score_diff / max(self.n, 1)

    @property
    def collisions_per_100(self) -> float:
        return 100.0 * self.collisions / max(self.uav_minutes, 1e-9)


def summarize(results: Dict[str, SeriesResult], seen: Iterable[str], unseen: Iterable[str]) -> Dict[str, float]:
    seen, unseen = [s for s in seen if s in results], [u for u in unseen if u in results]
    wr = {k: v.win_rate for k, v in results.items()}
    total = SeriesResult()
    for v in results.values():
        total = total.merge(v)
    return {
        "wr_seen": float(np.mean([wr[s] for s in seen])) if seen else float("nan"),
        "wr_unseen": float(np.mean([wr[u] for u in unseen])) if unseen else float("nan"),
        "wr_worst": float(min(wr.values())) if wr else float("nan"),
        "score_diff": float(np.mean([v.sd for v in results.values()])) if results else float("nan"),
        "collisions_per_100_uav_min": total.collisions_per_100,
        "latency_ms": 1000.0 * float(np.mean(total.latency)) if total.latency else float("nan"),
        "tokens": float(np.mean(total.tokens)) if total.tokens else float("nan"),
    }


def league_exploitability(results: Dict[str, SeriesResult]) -> float:
    """League-restricted exploitability estimate: the negative of the worst mean score differential over the league."""
    return -min(v.sd for v in results.values())


def mean_std_over_seeds(per_seed: Sequence[Dict[str, float]]) -> Dict[str, tuple]:
    keys = per_seed[0].keys()
    return {k: (float(np.mean([d[k] for d in per_seed])), float(np.std([d[k] for d in per_seed]))) for k in keys}
