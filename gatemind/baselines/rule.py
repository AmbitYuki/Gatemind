"""Rule-based commanders that share the directive interface of the learned ones."""
from __future__ import annotations


from gatemind.scripted import common as C
from gatemind.scripted.base import EtaPair, ScriptedPolicy
from gatemind.sim.observation import Directive, Observation


class GreedyGate(ScriptedPolicy):
    name = "greedy_gate"

    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        return C.directive(C.greedy_objectives(obs, eta[0]))


class ETAHungarian(ScriptedPolicy):
    name = "eta_hungarian"

    def act(self, obs: Observation, eta: EtaPair) -> Directive:
        return C.directive(C.hungarian_objectives(obs, eta[0]))
