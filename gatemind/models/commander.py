"""Environment-facing wrapper that turns observations into directives with the GateMind model."""
from __future__ import annotations

from typing import Optional

import torch

from gatemind.config import Config
from gatemind.models.batch import to_torch
from gatemind.models.gatemind import GateMind
from gatemind.models.policy import sample_directives, to_directive
from gatemind.scripted.base import EtaPair
from gatemind.sim.observation import Directive, Observation
from gatemind.tokenization.scene import SceneEncoder, collate


class GateMindCommander:
    name = "gatemind"

    def __init__(self, model: GateMind, cfg: Config, device: torch.device | str = "cpu", greedy: bool = True, use_frames: bool = False, name: str = "gatemind"):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.greedy = greedy
        self.use_frames = use_frames
        self.name = name
        self.encoder = SceneEncoder(cfg.tokenizer)
        self.generator: Optional[torch.Generator] = None
        self.team = 0
        self.last_tokens = 0

    def reset(self, team: int, seed: int) -> None:
        self.team = team
        self.encoder.reset()
        self.encoder.delta_hat = self.cfg.timing.t_lat * 0.2
        if not self.greedy:
            self.generator = torch.Generator(device="cpu").manual_seed(seed)

    @torch.no_grad()
    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        feat = self.encoder.encode(obs, eta, with_frame=self.use_frames)
        batch = to_torch(collate([feat]), self.model.text_tokenizer, self.cfg.tokenizer, self.device)
        out = self.model(batch)
        self.last_tokens = out.n_tokens
        obj, mode = sample_directives(out, 1, self.generator, self.greedy)
        return to_directive(obj[0, 0], mode[0, 0])

    def decision_latency(self, obs: Observation) -> float:
        tm = self.cfg.timing
        n = self.model.n_tokens(obs.own.n, obs.opp.n)
        latency = tm.t_tokenize + tm.t0 + tm.tau_p * n
        self.encoder.update_latency(latency, tm.delta_ema)
        return latency
