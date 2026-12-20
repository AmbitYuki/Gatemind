from __future__ import annotations

import time
from typing import Any, Callable, List

import numpy as np

from gatemind.config import TimingConfig


class LatencyModel:
    """Directive latency of a single prefill pass over N tokens: T_tok + T0 + tau_p * N (+ per-token decoding for text commanders)."""

    def __init__(self, timing: TimingConfig):
        self.t = timing

    def prefill(self, n_tokens: int) -> float:
        return self.t.t_tokenize + self.t.t0 + self.t.tau_p * n_tokens

    def decode(self, n_prompt: int, n_generated: int) -> float:
        return self.t.t0 + self.t.tau_p * n_prompt + self.t.t_decode_token * n_generated

    def max_tokens(self, t_lat: float | None = None) -> int:
        t_lat = self.t.t_lat if t_lat is None else t_lat
        return int((t_lat - self.t.t0 - self.t.t_tokenize) // self.t.tau_p)


def measure(fn: Callable[[], Any], warmup: int = 3, repeats: int = 20, sync: Callable[[], None] | None = None) -> dict:
    for _ in range(warmup):
        fn()
    times: List[float] = []
    for _ in range(repeats):
        if sync:
            sync()
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        times.append(time.perf_counter() - t0)
    arr = np.array(times) * 1000.0
    return {"mean_ms": float(arr.mean()), "p50_ms": float(np.percentile(arr, 50)), "p95_ms": float(np.percentile(arr, 95))}
