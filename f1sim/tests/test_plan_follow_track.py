"""(12-01) The time follower (`plan_follow.PlanFollower`) as the simulator app's real-car default and the rules exam's:
its steering lead and time origin, the speed read 0.24 s ahead exactly as training's executor reads it, the feedback on the
pose it dead-reckons from the wheel speed and the gyro, and its constants against the response config training uses."""
import math

import pytest
import torch

from f1sim import plan_follow as PF
from f1sim import plan_steps as PS
from f1sim import dynamics as dyn
from f1sim.exec_response import CarResponse, load_config

H = PS.DT / PS.SUB
M = PS.N_STEP * PS.SUB + 1


def _plan(n=1, v=None, d=None):
    """dense plan arrays (n, M): straight along x at the given speed / steering profiles (functions of t)"""
    t = torch.arange(M, dtype=torch.float32) * H
    V = (v(t) if v is not None else torch.full((M,), 3.0))[None].repeat(n, 1)
    D = (d(t) if d is not None else torch.zeros(M))[None].repeat(n, 1)
    X = torch.cumsum(torch.cat([torch.zeros(n, 1), 0.5 * (V[:, 1:] + V[:, :-1]) * H], 1), 1)
    return X, torch.zeros(n, M), torch.zeros(n, M), V, D


def _bare(n=1, **kw):
    """no table, no feedback: what is left is the feedforward"""
    k = dict(k_lat=0.0, k_head=0.0, k_v=0.0, k_yaw=0.0, slow_tau=0.0, lut=None)
    k.update(kw)
    return PF.PlanFollower(n, "cpu", **k)


def test_constants_are_the_training_response_configs():
    c = PF.response_constants()
    assert c["delay"] == pytest.approx(0.027 + 0.010) and c["delay"] == pytest.approx(PF.STEER_DELAY)
    assert c["servo_tau"] == pytest.approx(PF.SERVO_TAU) == pytest.approx(0.03)
    assert c["speed_lead"] == pytest.approx(PF.SPEED_LEAD) == pytest.approx(0.24)
    f = PF.PlanFollower(1, "cpu")
    assert (f.delay, f.servo_tau, f.speed_lead) == (PF.STEER_DELAY, PF.SERVO_TAU, PF.SPEED_LEAD)
    assert (f.k_lat, f.k_head, f.k_v, f.k_yaw, f.slow_tau) == (PF.K_LAT, PF.K_HEAD, PF.K_V, PF.K_YAW, PF.SLOW_TAU)


def test_feedforward_is_the_training_command_schedule():
    """(12-01 night, model reference) the steering sent at a control step is the plan's own command of that step (the mean
    of its steering over the step, `plan_steps.roll`'s cmd_d) -- no lead, no servo inversion: the car's delays play the
    modelled ones"""
    c = 0.8                                                           # [rad/s] a steering ramp
    X, Y, P, V, D = _plan(d=lambda t: c * t)
    f = _bare()
    f.set_plan(slice(None), X, Y, P, V, D, k0=0, origin=torch.zeros(1, 3))
    for k in range(6):
        f.observe(torch.tensor([3.0]), torch.tensor([0.0]))
        assert float(f.command_dr()[0, 0]) == pytest.approx(c * (k + 0.5) * H, abs=1e-6), k


def test_time_origin_is_the_observation():
    """a plan that reaches the follower n control steps after its scan starts its clock at n: it sends the plan's command
    of step n, and its reference (training's executor) ran the previous plan's commands for those n steps"""
    c = 0.8
    X, Y, P, V, D = _plan(d=lambda t: c * t)
    for n in (0, 1, 2, 3):
        f = _bare()
        f.set_plan(slice(None), X, Y, P, V, D, k0=n, origin=torch.zeros(1, 3))
        f.observe(torch.tensor([3.0]), torch.tensor([0.0]))
        assert float(f.command_dr()[0, 0]) == pytest.approx(c * (n + 0.5) * H, abs=1e-6), n
        assert int(f.k[0]) == n + 1                                   # the clock steps on from there
    X2, Y2, P2, V2, D2 = _plan(n=2, d=lambda t: c * t)
    f = _bare(n=2)                                                     # per row
    f.set_plan(slice(None), X2, Y2, P2, V2, D2, k0=torch.tensor([0, 2]), origin=torch.zeros(2, 3))
    f.observe(torch.full((2,), 3.0), torch.zeros(2))
    s = f.command_dr()[:, 0]
    assert float(s[1] - s[0]) == pytest.approx(c * 2 * H, abs=1e-6)
    # the reference through a delay: a straight plan, then a turning one 2 steps late -- for those 2 steps it goes straight on
    g = _bare(n=2)
    Xs, Ys, Ps, Vs, Ds = _plan(n=2)
    g.set_plan(slice(None), Xs, Ys, Ps, Vs, Ds, k0=0, origin=torch.zeros(2, 3))
    g.k[:] = PS.SUB + torch.tensor([0, 2])
    Xt, Yt, Pt, Vt, Dt = _plan(n=2, d=lambda t: 0.3 + 0 * t)
    g.set_plan(slice(None), Xt, Yt, Pt, Vt, Dt, k0=torch.tensor([0, 2]), origin=torch.zeros(2, 3))
    assert float(g.RPSI[1, 8]) < float(g.RPSI[0, 8]) - 1e-3        # the late one turned less by the same time


def _training_speed_reads(v_fn, steps):
    """the speed command training's executor sends for a plan (`CarResponse.on_step`, la6 nominal), control steps 0..steps-1"""
    cfg = load_config(PF.RESPONSE_CONFIG)
    cfg.pop("curriculum", None)
    r = CarResponse(cfg, 1, "cpu", 0.001, H, nominal=True)
    st = torch.zeros(1, dyn.STATE_DIM)
    r.reset(torch.arange(1), st)
    t = torch.arange(M, dtype=torch.float32) * H
    V = v_fn(t)[None]
    cmd_v = 0.5 * (V[:, 1:] + V[:, :-1])
    r.new_plan(torch.arange(1), torch.zeros(1, M - 1), cmd_v)
    out = []
    for j in range(steps):
        c = torch.stack([torch.zeros(1), cmd_v[:, min(j, M - 2)]], 1)
        out.append(float(r.on_step(c, torch.ones(1, dtype=torch.bool))[0, 1]))
    return out


@pytest.mark.parametrize("v_fn", [lambda t: 2.0 + 3.0 * t,                       # accelerating
                                  lambda t: (5.0 - 4.0 * t).clamp(min=0.0),      # braking to a stop
                                  lambda t: 1.0 - 2.5 * t])                      # through a stop into reverse
def test_speed_is_read_0_24_s_ahead_as_training_reads_it(v_fn):
    X, Y, P, V, D = _plan(v=v_fn)
    f = _bare()
    f.set_plan(slice(None), X, Y, P, V, D, k0=0, origin=torch.zeros(1, 3))
    ours = []
    for j in range(PS.N_STEP * PS.SUB):
        f.observe(V[:, min(j, M - 1)], torch.zeros(1))
        ours.append(float(f.command_dr()[0, 1]))
    assert ours == pytest.approx(_training_speed_reads(v_fn, len(ours)), abs=1e-5)
    # the read itself: 0.24 s ahead on the plan's command schedule (mean speed of each control step)
    if v_fn(torch.tensor(1.0)) > 0 and v_fn(torch.tensor(0.0)) > 0:
        la = 0.24 / H
        assert ours[0] == pytest.approx(float(v_fn(torch.tensor((la + 0.5) * H))), abs=1e-4)


def test_speed_feedback_on_the_measured_wheel_speed():
    X, Y, P, V, D = _plan()
    f = _bare(k_v=1.5)
    f.set_plan(slice(None), X, Y, P, V, D, k0=0, origin=torch.zeros(1, 3))
    f.observe(torch.tensor([2.5]), torch.tensor([0.0]))               # the VESC reads 0.5 m/s under the plan's 3.0
    assert float(f.command_dr()[0, 1]) == pytest.approx(3.0 + 1.5 * 0.5, abs=1e-5)


def test_dead_reckoning_from_wheel_speed_and_gyro():
    """constant wheel speed and yaw rate: the rear axle on the exact arc (the yaw by the gyro's mean rate, the position along
    the mean heading); the pose is taken since the plan's origin"""
    v, r, n = 4.0, 0.6, 12
    f = _bare()
    for _ in range(5):                                                # some motion before the plan's observation
        f.observe(torch.tensor([v]), torch.tensor([r]))
    o = f.pose()
    X, Y, P, V, D = _plan()
    f.set_plan(slice(None), X, Y, P, V, D, k0=0, origin=o)
    for _ in range(n):
        f.observe(torch.tensor([v]), torch.tensor([r]))
    p = f.rel_pose()[0]
    T = n * H
    R = v / r
    # the rear axle starts at (-lr, 0) heading along x; on an arc of radius R about (-lr, R)
    assert float(p[2]) == pytest.approx(r * T, abs=1e-5)
    assert float(p[0]) == pytest.approx(-f.lr + R * math.sin(r * T), abs=2e-4)
    assert float(p[1]) == pytest.approx(R * (1 - math.cos(r * T)), abs=2e-4)


def test_feedback_steers_back_to_the_plan():
    """the car measured turning left off a straight plan: the lateral / heading / yaw-rate feedback steers right"""
    X, Y, P, V, D = _plan()
    f = PF.PlanFollower(1, "cpu", lut=None, k_lat=1.0, k_head=1.0, k_v=0.0, k_yaw=0.5)
    f.observe(torch.tensor([3.0]), torch.tensor([0.0]))
    f.set_plan(slice(None), X, Y, P, V, D, k0=0, origin=f.pose())
    for _ in range(4):
        f.observe(torch.tensor([3.0]), torch.tensor([0.8]))
        s = float(f.command_dr()[0, 0])
    assert s < -0.05
    g = PF.PlanFollower(1, "cpu", lut=None, k_lat=1.0, k_head=1.0, k_v=0.0, k_yaw=0.5)   # on the plan: nothing to correct
    g.observe(torch.tensor([3.0]), torch.tensor([0.0]))
    g.set_plan(slice(None), X, Y, P, V, D, k0=0, origin=g.pose())
    for _ in range(4):
        g.observe(torch.tensor([3.0]), torch.tensor([0.0]))
        assert abs(float(g.command_dr()[0, 0])) < 1e-5


def test_old_form_is_unchanged_for_the_mpc_fallback():
    """`plan_mpc.PlanMPC` falls back on the 11-10 law: world poses, the true state, motor_tau inversion (speed_lead 0)"""
    X, Y, P, V, D = _plan(v=lambda t: 2.0 + 3.0 * t)
    f = PF.PlanFollower(1, "cpu", motor_tau=0.2, servo_tau=0.04, delay=0.03, k_v=2.0, k_lat=1.0, k_head=1.0, lut=None,
                        slow_tau=0.0, k_yaw=0.0, speed_lead=0.0)
    f.set_plan(slice(None), X, Y, P, V, D)
    st = torch.tensor([[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]])
    v_ff = 2.0 + 3.0 * (0.03 + 0.5 * H)
    assert float(f.command(st)[0, 1]) == pytest.approx(v_ff + 0.2 * 3.0, abs=1e-5)
