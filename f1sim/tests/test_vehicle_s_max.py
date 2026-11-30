"""(11-30, recipe section "vehicle"; p1_s19 / p1_m1) the steering lock s_max = 0.333 rad (19 deg) given once reaches every place
that limits the steering: `state_rl.build_env`'s Config, the simulator's parameters (one value, not randomised), the servo
target (`actuators.servo_target`), the car's response model on ideal execution (`exec_response`), the dynamic car's wheel,
the plan's limits (`plan_steps.Limits`: lock and curvature), and MAP's table grid and command (`map_controller`)."""
import argparse
import json
import math
import os

import numpy as np
import pytest
import torch

from f1sim import dynamics as dyn
from f1sim import map_controller as M
from f1sim import plan_steps as PS
from f1sim.actuators import servo_target
from f1sim.exec_response import CarResponse, load_config
from f1sim.params import Config
from f1sim.sim import Simulator
from f1sim.track import Track

S19 = 0.333
WORLD = os.path.join(os.path.dirname(__file__), "..", "f1sim", "learn", "configs", "plan_world_korea26scan_qual.json")


class _Built(Exception):
    pass


def test_build_env_takes_the_recipe_vehicle(monkeypatch):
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
    a.vehicle_cfg = {"s_max": S19}
    with pytest.raises(_Built):
        SR.build_env(a, "cpu")
    assert seen["cfg"].vehicle.s_max == pytest.approx(S19)
    assert "vehicle.s_max" not in seen["cfg"].rand.ranges           # one value for every car
    a.vehicle_cfg = {"s_maxx": 0.3}
    with pytest.raises(ValueError):
        SR.build_env(a, "cpu")


@pytest.fixture(scope="module")
def sim19():
    cfg = Config()
    cfg.vehicle.s_max = S19
    cfg.sim.device, cfg.sim.compile = "cpu", False
    cfg.lidar.n_beams = 8
    cfg.imu.enabled = False
    r = 60.0
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    tr = Track.from_waypoints(np.stack([r * np.cos(th), r * np.sin(th)], 1), width=8.0, resolution=0.1, n_clutter=0)
    return Simulator(tr, cfg, num_envs=6, device="cpu")


def test_parameters_and_servo(sim19):
    P = sim19.params.P
    assert torch.allclose(P["s_max"], torch.full_like(P["s_max"], S19))
    assert float(sim19.params.nominal["s_max"]) == pytest.approx(S19)
    one = {k: v[:1] for k, v in P.items() if torch.is_tensor(v) and v.ndim == 1}
    one["steer_gain"] = torch.ones(1); one["steer_bias"] = torch.zeros(1)
    assert float(servo_target(torch.tensor([0.6]), one)) == pytest.approx(S19)
    assert float(servo_target(torch.tensor([-0.6]), one)) == pytest.approx(-S19)


def _wheels(sim, steer, ideal):
    n = sim.B
    poses = torch.zeros(n, 3); poses[:, 0] = 60.0; poses[:, 2] = math.pi / 2
    if ideal:
        resp = CarResponse(load_config(None), n, "cpu", sim.dt, sim.control_dt, seed=0, nominal=True)
        sim.set_ideal_response(resp)
        sim.ideal_rows = torch.ones(n, dtype=torch.bool)
    sim.reset(torch.arange(n), poses=poses, speed=torch.full((n,), 2.0))
    cmd = torch.zeros(n, 2); cmd[:, 0] = steer; cmd[:, 1] = 2.0
    top = 0.0
    for _ in range(40):
        sim.step(cmd)
        top = max(top, float(sim.state[:, dyn.ISTEER].abs().max()))
    if ideal:
        sim.ideal_resp = None
        sim.ideal_rows = torch.zeros(n, dtype=torch.bool)
    return top


def test_dynamic_wheel_and_response_model_stop_at_the_lock(sim19):
    assert _wheels(sim19, 0.6, ideal=False) == pytest.approx(S19, abs=2e-3)
    assert _wheels(sim19, -0.6, ideal=True) == pytest.approx(S19, abs=2e-3)


def test_plan_limits_and_map(sim19):
    nom = sim19.params.nominal
    steers = torch.linspace(0, S19, 21); vels = torch.linspace(0.5, 10.0, 20)
    lut = M.SteerLUT(steers, vels, (vels[None, :] ** 2 * torch.tan(steers)[:, None] / 0.33)[None])
    lim = PS.Limits.from_nominal(nom, lut, 0, "cpu")
    L = float(nom["lf"]) + float(nom["lr"])
    assert lim.s_max == pytest.approx(S19)
    assert float(lim.k_tyre.max()) <= math.tan(S19) / L + 1e-6
    # a plan asked for full lock every step steers no more than the lock
    B = 3
    a = torch.zeros(B, PS.ACT_DIM); a[:, :PS.N_STEP] = 1.0
    p = PS.roll(a, torch.full((B,), 1.0), torch.zeros(B), lim)
    assert float(p["delta"].abs().max()) <= S19 + 1e-6 and float(p["cmd_d"].abs().max()) <= S19 + 1e-6
    # MAP: its table's grid ends at the lock and its command is clipped there
    assert float(M.lut_grids(S19)[0].max()) == pytest.approx(S19)
    R_ = 0.6
    th = torch.arange(200) * 0.1 / R_
    path = torch.stack([R_ * torch.sin(th), R_ * (1 - torch.cos(th))], 1)[None]
    c = M.MAPController(lut, M.MAPParams(steer_rate_limit=10.0), 1, "cpu", S19, wheelbase=L)
    s_, _ = c(torch.tensor([[0.0, 0.0]]), torch.tensor([0.0]), torch.tensor([3.0]), path, torch.full((1, 200), 3.0),
              torch.full((1, 200), 1.0 / R_), torch.tensor([0.1]), torch.tensor([0.0]), torch.zeros(1, dtype=torch.long))
    assert float(s_) == pytest.approx(S19, abs=1e-6)
