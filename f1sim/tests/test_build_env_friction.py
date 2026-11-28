"""`state_rl.build_env`'s friction (2026-11-29, compbench2): pinned at x1.0 / front 0.92 by default (every world as before);
`friction="config"` leaves the Config's ranges for an exam condition's physics profile."""
import argparse
import json
import os

import pytest

WORLD = os.path.join(os.path.dirname(__file__), "..", "f1sim", "learn", "configs", "plan_world_korea26scan_qual.json")


class _Built(Exception):
    pass


def _cfg_of(monkeypatch, **over):
    from f1sim.learn import common
    from f1sim.learn import state_rl as SR
    seen = {}

    def make_env(*a, **k):
        seen["cfg"] = k["cfg"]
        raise _Built()
    monkeypatch.setattr(common, "make_env", make_env)
    a = argparse.Namespace(**json.load(open(WORLD)))
    a.envs, a.seed, a.device, a.warps, a.track_scales = 2, 0, "cpu", 0, None
    a.stage, a.opp_present = "race", 0.0
    a.opp_slot = json.dumps({"kind": "ftg", "kind_mix": [], "reactive": {}, "events": [], "event_rate": 0.0})
    for k, v in over.items():
        setattr(a, k, v)
    with pytest.raises(_Built):
        SR.build_env(a, "cpu")
    return seen["cfg"]


@pytest.mark.slow
def test_friction_pinned_by_default(monkeypatch):
    cfg = _cfg_of(monkeypatch)
    assert cfg.rand.ranges["vehicle.mu"] == (1.0, 1.0) and cfg.rand.ranges["vehicle.mu_f_scale"] == (0.92, 0.92)


@pytest.mark.slow
def test_friction_config_keeps_the_config_ranges(monkeypatch):
    from f1sim.params import Config
    cfg = _cfg_of(monkeypatch, friction="config")
    base = Config().rand.ranges
    assert cfg.rand.ranges["vehicle.mu"] == base["vehicle.mu"]
    assert cfg.rand.ranges["vehicle.mu_f_scale"] == base["vehicle.mu_f_scale"]


@pytest.mark.slow
def test_friction_unknown_mode_refused(monkeypatch):
    from f1sim.learn import common
    from f1sim.learn import state_rl as SR
    a = argparse.Namespace(**json.load(open(WORLD)))
    a.envs, a.seed, a.device, a.warps, a.track_scales, a.friction = 2, 0, "cpu", 0, None, "wide"
    a.stage, a.opp_present = "race", 0.0
    a.opp_slot = json.dumps({"kind": "ftg", "kind_mix": [], "reactive": {}, "events": [], "event_rate": 0.0})
    monkeypatch.setattr(common, "make_env", lambda *x, **k: (_ for _ in ()).throw(_Built()))
    with pytest.raises(ValueError):
        SR.build_env(a, "cpu")
