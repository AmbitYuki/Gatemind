"""Free-form text commanders: scene serialisers, directive JSON schema and parser, and the generation-based policy wrapper."""
from __future__ import annotations

import json
import re
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from gatemind.config import TimingConfig
from gatemind.eval.latency import LatencyModel
from gatemind.scripted.base import EtaPair
from gatemind.sim.entities import MODES, STATES
from gatemind.sim.observation import Directive, Observation
from gatemind.tokenization.arbitration import objective_mask

INSTRUCTION = ("You command team A in a quadrotor gate contest. Reply with JSON only: "
               '{"assign": [{"uav": "A1", "objective": "G3" | "GOAL", "mode": "advance" | "yield" | "detour" | "hold"}, ...]} '
               "with one entry per vehicle of team A.")


def objective_name(q: int, n_gates: int) -> str:
    return "GOAL" if q == n_gates else f"G{q + 1}"


def coordinate_dump(obs: Observation, eta: EtaPair) -> str:
    """Verbose serialisation of every entity with raw coordinates (the Text-SFT interface)."""
    K = obs.n_gates
    lines = [INSTRUCTION, f"time={obs.t:.2f} score_A={obs.scores[0]:.0f} score_B={obs.scores[1]:.0f}"]
    for tag, view, e in (("A", obs.own, eta[0]), ("B", obs.opp, eta[1])):
        for i in range(view.n):
            p, v = view.pos[i], view.vel[i]
            lines.append(f"uav {tag}{i + 1}: pos=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) vel=({v[0]:.3f},{v[1]:.3f},{v[2]:.3f}) state={STATES[int(view.state[i])]} "
                         f"risk={view.risk[i]:.3f} arrived={bool(view.arrived[i])} eta=[" + ",".join(f"{x:.2f}" for x in e[i]) + "]")
    for g in obs.arena.gates:
        owner = "none" if obs.gate_owner[g.index] == -1 else ("A" if obs.gate_owner[g.index] == 0 else "B")
        lines.append(f"gate G{g.index + 1}: center=({g.center[0]:.3f},{g.center[1]:.3f},{g.center[2]:.3f}) normal=({g.normal[0]:.3f},{g.normal[1]:.3f}) radius={g.radius:.3f} claimed_by={owner}")
    for k, b in enumerate(obs.arena.boxes):
        lines.append(f"obstacle S{k + 1}: center=({obs.box_centers[k][0]:.3f},{obs.box_centers[k][1]:.3f}) half=({b.half[0]:.3f},{b.half[1]:.3f}) yaw={obs.box_yaws[k]:.3f} "
                     f"height={b.z_top:.2f} vel=({obs.box_vels[k][0]:.3f},{obs.box_vels[k][1]:.3f}) moving={b.moving}")
    for w in obs.arena.winds:
        lines.append(f"wind W{w.index + 1}: center=({w.center[0]:.3f},{w.center[1]:.3f}) radii=({w.radii[0]:.3f},{w.radii[1]:.3f}) vec=({w.wind[0]:.3f},{w.wind[1]:.3f})")
    lines.append(f"goal A: {obs.goal_own.round(3).tolist()} goal B: {obs.goal_opp.round(3).tolist()}")
    return "\n".join(lines)


def compact_summary(obs: Observation, eta: EtaPair) -> str:
    """Entity summaries with rounded positions, speeds, and best objectives (the Text-Compact interface)."""
    K = obs.n_gates
    lines = [INSTRUCTION, f"t={obs.t:.0f}s score A{obs.scores[0]:.0f}:B{obs.scores[1]:.0f}"]
    m_own = objective_mask(obs.own, obs.gate_owner, K) > 0
    for tag, view, e, mask in (("A", obs.own, eta[0], m_own), ("B", obs.opp, eta[1], objective_mask(obs.opp, obs.gate_owner, K) > 0)):
        for i in range(view.n):
            best = np.where(mask[i], e[i], np.inf)
            q = int(np.argmin(best))
            lines.append(f"{tag}{i + 1} ({view.pos[i][0]:.0f},{view.pos[i][1]:.0f}) v{np.linalg.norm(view.vel[i]):.1f} {STATES[int(view.state[i])]} best {objective_name(q, K)} {best[q]:.1f}s")
    for g in obs.arena.gates:
        owner = "-" if obs.gate_owner[g.index] == -1 else ("A" if obs.gate_owner[g.index] == 0 else "B")
        lines.append(f"G{g.index + 1} ({g.center[0]:.0f},{g.center[1]:.0f}) owner {owner}")
    moving = [k for k, b in enumerate(obs.arena.boxes) if b.moving]
    for k in moving:
        lines.append(f"S{k + 1} moving ({obs.box_centers[k][0]:.0f},{obs.box_centers[k][1]:.0f}) v({obs.box_vels[k][0]:.1f},{obs.box_vels[k][1]:.1f})")
    for w in obs.arena.winds:
        lines.append(f"W{w.index + 1} ({w.center[0]:.0f},{w.center[1]:.0f}) wind ({w.wind[0]:.1f},{w.wind[1]:.1f})")
    return "\n".join(lines)


SERIALIZERS: Dict[str, Callable[[Observation, EtaPair], str]] = {"coordinate": coordinate_dump, "compact": compact_summary}


def directive_to_json(objective: Sequence[int], mode: Sequence[int], n_gates: int) -> str:
    entries = [{"uav": f"A{i + 1}", "objective": objective_name(int(q), n_gates), "mode": MODES[int(m)]} for i, (q, m) in enumerate(zip(objective, mode))]
    return json.dumps({"assign": entries}, separators=(",", ":"))


def _first_json_object(text: str) -> Optional[str]:
    start = text.find("{")
    while start != -1:
        depth = 0
        for j in range(start, len(text)):
            depth += (text[j] == "{") - (text[j] == "}")
            if depth == 0:
                return text[start:j + 1]
        start = text.find("{", start + 1)
    return None


def parse_directive(text: str, n_vehicles: int, n_gates: int) -> Optional[Directive]:
    """Parses a completion into a directive; returns ``None`` when the JSON is malformed or infeasible."""
    blob = _first_json_object(text)
    if blob is None:
        return None
    try:
        entries = json.loads(blob)["assign"]
    except (ValueError, KeyError, TypeError):
        return None
    objective = np.full(n_vehicles, -1, dtype=np.int64)
    mode = np.full(n_vehicles, -1, dtype=np.int64)
    for e in entries:
        try:
            idx = int(re.fullmatch(r"A(\d+)", str(e["uav"])).group(1)) - 1
            name = str(e["objective"]).upper()
            q = n_gates if name == "GOAL" else int(re.fullmatch(r"G(\d+)", name).group(1)) - 1
            m = MODES.index(str(e["mode"]).lower())
        except (KeyError, AttributeError, ValueError):
            return None
        if not (0 <= idx < n_vehicles and 0 <= q <= n_gates):
            return None
        objective[idx], mode[idx] = q, m
    if (objective < 0).any():
        return None
    return Directive(objective, mode)


class TextCommander:
    """Wraps any ``generate(prompt) -> completion`` callable (LLM or VLM text interface) into a team policy."""

    def __init__(self, generate: Callable[[str], str], serializer: str, timing: TimingConfig, count_tokens: Optional[Callable[[str], int]] = None, name: str = "text"):
        self.generate = generate
        self.serialize = SERIALIZERS[serializer]
        self.latency_model = LatencyModel(timing)
        self.count = count_tokens or (lambda s: max(len(s) // 4, 1))
        self.name = name
        self.previous: Optional[Directive] = None
        self.invalid = 0
        self.calls = 0
        self._last_latency = 0.0
        self.last_tokens = 0

    def reset(self, team: int, seed: int) -> None:
        self.previous = None

    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        prompt = self.serialize(obs, eta)
        completion = self.generate(prompt)
        n_prompt, n_gen = self.count(prompt), self.count(completion)
        self.last_tokens = n_prompt
        self._last_latency = self.latency_model.decode(n_prompt, n_gen)
        self.calls += 1
        directive = parse_directive(completion, obs.own.n, obs.n_gates)
        if directive is None:
            self.invalid += 1
            directive = self.previous.copy() if self.previous is not None else Directive.default(obs.own.n, obs.n_gates)
        self.previous = directive
        return directive

    def decision_latency(self, obs: Observation) -> float:
        return self._last_latency

    @property
    def validity(self) -> float:
        return 1.0 - self.invalid / max(self.calls, 1)
