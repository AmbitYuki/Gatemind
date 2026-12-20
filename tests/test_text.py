import numpy as np

from gatemind.baselines.text import TextCommander, compact_summary, coordinate_dump, directive_to_json, parse_directive
from gatemind.config import TimingConfig, arena_preset
from gatemind.sim.env import GateContestEnv


def test_directive_json_roundtrip():
    obj, mode = [0, 3, 6, 2], [0, 1, 2, 3]
    d = parse_directive("prefix " + directive_to_json(obj, mode, 6) + " suffix", 4, 6)
    assert d.objective.tolist() == obj and d.mode.tolist() == mode


def test_parser_rejects_malformed_and_infeasible_output():
    good = directive_to_json([0, 1, 2, 3], [0, 0, 0, 0], 6)
    assert parse_directive("no json here", 4, 6) is None
    assert parse_directive('{"assign": [{"uav": "A1"}]}', 4, 6) is None
    assert parse_directive(good.replace("G3", "G9"), 4, 6) is None
    assert parse_directive(good.replace("advance", "teleport"), 4, 6) is None
    assert parse_directive(good.replace('"A2"', '"A1"'), 4, 6) is None


def test_compact_is_shorter_than_coordinate_dump_and_commander_falls_back_on_invalid_output():
    env = GateContestEnv(arena_preset("windy"))
    env.reset(2)
    obs = env.observe(0)
    eta = env.eta(obs)
    assert len(compact_summary(obs, eta)) < 0.5 * len(coordinate_dump(obs, eta))
    outputs = iter([directive_to_json([0, 1, 2, 3], [0, 0, 0, 0], 6), "garbage"])
    tc = TextCommander(lambda p: next(outputs), "compact", TimingConfig())
    tc.reset(0, 0)
    first = tc.act(obs, eta)
    second = tc.act(obs, eta)
    assert np.array_equal(first.objective, second.objective) and tc.validity == 0.5
