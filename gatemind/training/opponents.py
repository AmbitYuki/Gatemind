"""Policy wrappers for learned league members and the factory that instantiates league entries."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch

from gatemind.config import Config
from gatemind.models.batch import to_torch
from gatemind.models.commander import GateMindCommander
from gatemind.models.gatemind import GateMind
from gatemind.models.policy_net import DirectivePolicyNet
from gatemind.models.swap import use_parameters
from gatemind.scripted.base import EtaPair
from gatemind.scripted.registry import build_scripted
from gatemind.sim.observation import Directive, Observation
from gatemind.tokenization.scene import SceneEncoder, collate
from gatemind.tokenization.text import TextTokenizer
from gatemind.training.league import LeagueEntry


class NetPolicy:
    """Directive policy backed by ``DirectivePolicyNet``; sampling by default, greedy for evaluation."""

    latency = 0.012

    def __init__(self, net: DirectivePolicyNet, cfg: Config, tokenizer: TextTokenizer, device: torch.device | str = "cpu", greedy: bool = False, name: str = "net"):
        self.net = net
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.device = device
        self.greedy = greedy
        self.name = name
        self.encoder = SceneEncoder(cfg.tokenizer)
        self.generator = torch.Generator(device="cpu")

    def reset(self, team: int, seed: int) -> None:
        self.encoder.reset()
        self.generator.manual_seed(seed)

    @torch.no_grad()
    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        was_training = self.net.training
        self.net.eval()
        batch = to_torch(collate([self.encoder.encode(obs, eta)]), self.tokenizer, self.cfg.tokenizer, self.device)
        out = self.net(batch)
        if self.greedy:
            obj, mode = out.log_pi.argmax(-1), out.mode_logits.argmax(-1)
        else:
            n, Q = out.log_pi.shape[1:]
            dev = out.log_pi.device
            obj = torch.multinomial(out.log_pi.exp().reshape(n, Q).cpu(), 1, generator=self.generator).to(dev).view(1, n)
            mode = torch.multinomial(torch.softmax(out.mode_logits, -1).reshape(n, -1).cpu(), 1, generator=self.generator).to(dev).view(1, n)
        self.net.train(was_training)
        return Directive(obj[0].cpu().numpy().astype(np.int64), mode[0].cpu().numpy().astype(np.int64))

    def decision_latency(self, obs: Observation) -> float:
        return self.latency


class SnapshotCommander(GateMindCommander):
    """Frozen copy of the commander: temporarily swaps stored parameters into the shared model while acting."""

    def __init__(self, model: GateMind, state: dict, cfg: Config, device: torch.device | str = "cpu", greedy: bool = False, name: str = "snapshot"):
        super().__init__(model, cfg, device, greedy=greedy, name=name)
        self.state = state

    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        was_training = self.model.training
        self.model.eval()
        with use_parameters(self.model, self.state):
            directive = super().act(obs, eta)
        self.model.train(was_training)
        return directive


def make_league_policy(entry: LeagueEntry, model: Optional[GateMind], cfg: Config, tokenizer: TextTokenizer, device: torch.device | str) -> Any:
    if entry.kind == "scripted":
        return build_scripted(entry.name)
    if entry.kind == "snapshot":
        return SnapshotCommander(model, entry.payload, cfg, device, greedy=False, name=entry.name)
    if entry.kind == "exploiter":
        return NetPolicy(entry.payload, cfg, tokenizer, device, greedy=False, name=entry.name)
    raise KeyError(f"unknown league entry kind '{entry.kind}'")
