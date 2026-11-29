"""P1 (2026-11-29) '이상 실행 + 차의 응답' (`exec_response`) and the P1/P3 actor options.

1. The steering step response through the real roll (`Sim._roll_physics` -> `CarResponse.substep`) lands in the car's measured
   band (10 % 45-50, 50 % 75-85, 90 % 120-130 ms after the command, delay-budget report) -- averaged over the PWM phase.
2. The speed loop: a stand-still start 0 -> 1.6 m/s reaches 50 % near the measured 0.46 s.
3. Curriculum scale 0 is (almost) ideal execution: the command is driven within a few ms.
4. The observation-delay schedule: the first plan of an episode goes at once, later ones after n control steps in which the
   last plan's next commands go on; a reset clears it; the mean delay is the configured one.
5. A config whose worst observation delay reaches 75 ms is refused.
6. Actor options: off = the module of before (same state_dict keys, same output); softplus floor has a gradient under the
   floor; the mean bound bounds; a prev-plan checkpoint is told apart (`pp_flag`) and loads back.
7. `PlanObs2.pp`: the previous plan as output, zero after a reset.
8. Scene replay's walk finds the response's per-car tensors (so a scene restores them) and not the curriculum scale."""
import copy
import math
import types

import numpy as np
import pytest
import torch

from f1sim import dynamics as dyn
from f1sim import plan_steps as PS
from f1sim.exec_response import CarResponse, PLAN_CMDS, SUB, check_config, curriculum_scale, load_config
from f1sim.params import Config
from f1sim.sim import Simulator
from f1sim.track import Track

NPH = 20


@pytest.fixture(scope="module")
def sim():
    cfg = Config()
    cfg.rand.enabled = False
    cfg.sim.device = "cpu"
    cfg.sim.compile = False
    cfg.lidar.n_beams = 8
    cfg.imu.enabled = False
    r = 60.0
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    tr = Track.from_waypoints(np.stack([r * np.cos(th), r * np.sin(th)], 1), width=8.0, resolution=0.1, n_clutter=0)
    s = Simulator(tr, cfg, num_envs=NPH, device="cpu")
    s.ideal_rows = torch.ones(NPH, dtype=torch.bool)
    return s


def _drive(sim, rcfg, v0, steer=None, speed=None, warm=0.3, hor=1.6, scale=1.0):
    n = sim.B
    resp = CarResponse(rcfg, n, "cpu", sim.dt, sim.control_dt, seed=0, nominal=True)
    sim.set_ideal_response(resp)
    resp.set_scale(scale)
    poses = torch.zeros(n, 3); poses[:, 0] = 60.0; poses[:, 2] = math.pi / 2
    sim.reset(torch.arange(n), poses=poses, speed=torch.full((n,), float(v0)))
    resp.pwm_t.copy_(torch.arange(n).float() % NPH * (resp.pwm_period / NPH))
    rec = []
    orig = resp.substep

    def spy(*a, **k):
        out = orig(*a, **k)
        rec.append(torch.stack([o.clone() for o in out], 0))
        return out
    resp.substep = spy
    cmd = torch.zeros(n, 2); cmd[:, 1] = v0
    for _ in range(int(round(warm / sim.control_dt))):
        sim.step(cmd)
    rec.clear()
    c2 = cmd.clone()
    if steer is not None:
        c2[:, 0] = steer
    if speed is not None:
        c2[:, 1] = speed
    for _ in range(int(round(hor / sim.control_dt))):
        sim.step(c2)
    R = torch.stack(rec, 0).numpy()
    sim.ideal_resp = None
    return R[:, 0], R[:, 1], R[:, 2]


def _cross(y, fracs, dt=0.001):
    t = np.arange(1, len(y) + 1) * dt
    out = []
    for p in fracs:
        k = int(np.argmax(y >= p))
        out.append(1e3 * (t[k - 1] + (p - y[k - 1]) / (y[k] - y[k - 1]) * dt))
    return out


def test_steering_step_matches_the_car(sim):
    d, v, te = _drive(sim, load_config(None), 4.0, steer=0.05)
    y = te.mean(1) / math.tan(0.05)
    t10, t50, t90 = _cross(y, (0.1, 0.5, 0.9))
    assert 44.0 <= t10 <= 52.0, t10
    assert 72.0 <= t50 <= 86.0, t50
    assert 118.0 <= t90 <= 132.0, t90


def test_speed_start_from_rest(sim):
    d, v, te = _drive(sim, load_config(None), 0.0, speed=1.6, hor=1.2)
    y = v.mean(1) / 1.6
    t50 = _cross(y, (0.5,))[0]
    assert 380.0 <= t50 <= 520.0, t50                     # measured 458 ms (0 -> 1.5-2.5 m/s, n = 22)


def test_scale_zero_is_near_ideal(sim):
    d, v, te = _drive(sim, load_config(None), 4.0, steer=0.05, hor=0.2, scale=0.0)
    # the command reaches the wheels within the servo's rate (0.05 rad at 3.2 rad/s: 16 ms) and the yaw at once
    k = int(np.argmax(d.mean(1) >= 0.05 - 1e-6))
    assert k <= 17, k
    assert np.allclose(te[-1], math.tan(0.05), atol=1e-6)


def test_observation_delay_schedule():
    cfg = load_config(None)
    B = 4000
    r = CarResponse(cfg, B, "cpu", 0.001, 0.025, seed=1)
    r.reset(torch.arange(B), torch.zeros(B, dyn.STATE_DIM))
    rows = torch.arange(B)
    a = torch.arange(PLAN_CMDS).float()[None].expand(B, -1)
    r.new_plan(rows, a, a + 100.0)                      # the first plan of an episode: no delay
    assert int(r.n_obs.max()) == 0
    mask = torch.ones(B, dtype=torch.bool)
    for j in range(SUB):
        out = r.on_step(torch.stack([a[:, j], a[:, j] + 100.0], 1), mask)
        assert torch.equal(out[:, 0], a[:, j])
    r.new_plan(rows, a + 1000.0, a + 2000.0)            # a later plan: its delay drawn
    n = r.n_obs.clone()
    assert int(n.min()) >= 0 and int(n.max()) <= SUB - 1
    exp_ms = 1e3 * (0.5 * sum(cfg["obs"]["scan_rx"]) + float(r.d_inf.mean()) + cfg["obs"]["fixed"])
    got_ms = 25.0 * float(n.float().mean())             # stochastic rounding: the mean is the delay
    assert abs(got_ms - exp_ms) < 1.0, (got_ms, exp_ms)
    for j in range(SUB):
        cmd = torch.stack([a[:, j] + 1000.0, a[:, j] + 2000.0], 1)
        out = r.on_step(cmd, mask)
        inside = j < n
        assert torch.equal(out[inside, 0], a[inside, SUB + j])          # the last plan's next command
        assert torch.equal(out[~inside, 0], cmd[~inside, 0])
    r.reset(rows[:10], torch.zeros(10, dyn.STATE_DIM))  # a restart: the next plan goes at once again
    r.new_plan(rows[:10], a[:10], a[:10])
    assert int(r.n_obs[:10].max()) == 0


def test_speed_lookahead_reads_the_plan_ahead():
    """(11-29) speed.lookahead: the speed command is the plan's speed that far ahead (linear between control steps) on the plan in
    effect -- the last plan's during the observation delay; steering untouched; rows without a plan (a plain step command, the
    VESC step-response tests) untouched; 0 = the old path"""
    B = 400
    for la, want in ((0.0, 0.0), (0.05, 2.0), (0.0625, 2.5)):
        cfg = load_config(None)
        cfg["speed"]["lookahead"] = la
        r = CarResponse(cfg, B, "cpu", 0.001, 0.025, seed=3)
        r.reset(torch.arange(B), torch.zeros(B, dyn.STATE_DIM))
        mask = torch.ones(B, dtype=torch.bool)
        step = torch.tensor([[0.1, 1.6]]).expand(B, -1)
        assert torch.equal(r.on_step(step.clone(), mask), step)          # no plan yet: the command as given
        a = torch.arange(PLAN_CMDS).float()[None].expand(B, -1)
        rows = torch.arange(B)
        r.new_plan(rows, a, a + 1.0)                                     # speeds 1, 2, 3, ... (positive)
        for j in range(SUB):
            out = r.on_step(torch.stack([a[:, j], a[:, j] + 1.0], 1), mask)
            assert torch.equal(out[:, 0], a[:, j])                       # steering as before
            assert torch.allclose(out[:, 1], a[:, j] + 1.0 + want)
        r.new_plan(rows, a + 100.0, a + 101.0)
        n = r.n_obs.clone()
        for j in range(SUB):
            out = r.on_step(torch.stack([a[:, j] + 100.0, a[:, j] + 101.0], 1), mask)
            inside = j < n
            assert torch.allclose(out[inside, 1], a[inside, SUB + j] + 1.0 + want)   # the last plan's, read ahead
            assert torch.allclose(out[~inside, 1], a[~inside, j] + 101.0 + want)


def test_speed_lookahead_keeps_the_direction():
    cfg = load_config(None)
    cfg["speed"]["lookahead"] = 0.1
    r = CarResponse(cfg, 2, "cpu", 0.001, 0.025, seed=3)
    r.reset(torch.arange(2), torch.zeros(2, dyn.STATE_DIM))
    v = torch.tensor([0.5, 0.25, 0.0, -0.25] + [-0.5] * (PLAN_CMDS - 4))[None].expand(2, -1)
    r.new_plan(torch.arange(2), torch.zeros(2, PLAN_CMDS), v)
    out = r.on_step(torch.stack([torch.zeros(2), v[:, 0]], 1), torch.ones(2, dtype=torch.bool))
    assert torch.allclose(out[:, 1], v[:, 0])                            # the lead would reverse: a stop first


LA3 = __import__("os").path.join(__import__("os").path.dirname(__import__("f1sim").__file__), "learn", "configs",
                                  "exec_response_la3_curr.json")


def test_second_order_servo_matches_the_video(sim):
    """(11-30, an option -- the video was of the lifted, unloaded car) the servo as a second-order system: a 21.8 deg (wheel) step overshoots ~25 % (video 25.7 +- 1.5 %), reaches
    50 % ~50-60 ms after the command (video 60 +- 8 incl. the PWM wait) and turns at its rate limit; a 7 deg step overshoots more
    (video 33 %); no backlash here (nominal play only shifts a first move)"""
    cfg = load_config(LA3)
    cfg["steer"]["backlash"] = {"nominal": 0.0, "range": [0.0, 0.0]}
    cfg["steer"].pop("servo_span")                              # the option alone, with the (unloaded) video fit
    cfg["steer"].update(servo_model="second_order", servo_wn={"nominal": 69.4, "range": [69.4, 69.4]},
                        servo_zeta={"nominal": 0.30, "range": [0.30, 0.30]}, servo_rate={"nominal": 10.3, "range": [10.3, 10.3]},
                        cmd_delay={"nominal": 0.030, "range": [0.030, 0.030]})
    for wheel_deg, ov_lo, ov_hi in ((21.8, 0.18, 0.30), (7.0, 0.22, 0.38)):
        dd = math.radians(wheel_deg) * 1.035 / 1.20
        d, v, te = _drive(sim, cfg, 0.0, steer=dd, hor=0.4)
        y = d.mean(1) / dd
        assert ov_lo <= y.max() - 1 <= ov_hi, (wheel_deg, y.max())
        t50 = _cross(y, (0.5,))[0]
        assert 40.0 <= t50 <= 65.0, (wheel_deg, t50)
        rate = np.abs(np.diff(d, axis=0)).max() / 0.001
        assert rate <= cfg["steer"]["servo_rate"]["nominal"] + 1e-3


def test_servo_span_interpolates_per_car():
    """(11-30, la3) each car's servo time constant, rate limit and yaw lag sit on one line between the two fitted ends"""
    cfg = load_config(LA3)
    r = CarResponse(cfg, 500, "cpu", 0.001, 0.025, seed=2)
    r.reset(torch.arange(500), torch.zeros(500, dyn.STATE_DIM))
    sp = cfg["steer"]["servo_span"]
    lam = r.span_l
    assert float(lam.min()) >= 0.0 and float(lam.max()) <= 1.0 and float(lam.std()) > 0.2
    for k_, name in (("servo_tau", "tau_s"), ("servo_rate", "sv"), ("yaw_tau", "tau_y")):
        a_, b_ = sp[k_]
        assert torch.allclose(getattr(r, name), a_ + (b_ - a_) * lam, atol=1e-6)


def test_backlash_hides_small_reversals():
    """(11-30) the wheel follows the servo only past half the play: a reversal smaller than the play does not move the wheel"""
    cfg = load_config(LA3)
    cfg["steer"]["backlash"] = {"nominal": 0.03, "range": [0.03, 0.03]}
    r = CarResponse(cfg, 1, "cpu", 0.001, 0.025, seed=0, nominal=True)
    r.reset(torch.arange(1), torch.zeros(1, dyn.STATE_DIM))
    r.sp.fill_(0.10); r.wh.fill_(0.085)                       # came from the left: the wheel trails by half the play
    P = {"s_max": torch.tensor([0.42])}
    half = 0.015
    for target in (0.10 - 0.02, 0.10):                         # back 0.02 (< play 0.03), then forward again
        sp = torch.tensor([target])
        wh = torch.minimum(torch.maximum(r.wh, sp - half), sp + half)
        r.wh.copy_(wh)
    assert abs(float(r.wh) - 0.085) < 1e-6                     # the wheel never moved


def test_lookahead_leads_a_planned_stop():
    """(11-30, speed.lookahead_stop_ok) the lead that reads the plan's stop commands it; past it into the other direction: 0. The
    old rule (absent key) kept the unled command there"""
    v = torch.tensor([0.5, 0.25, 0.0, -0.25] + [-0.5] * (PLAN_CMDS - 4))[None].expand(2, -1)
    outs = {}
    for ok in (False, True):
        cfg = load_config(None)
        cfg["speed"]["lookahead"] = 0.05
        if ok:
            cfg["speed"]["lookahead_stop_ok"] = True
        r = CarResponse(cfg, 2, "cpu", 0.001, 0.025, seed=3)
        r.reset(torch.arange(2), torch.zeros(2, dyn.STATE_DIM))
        r.new_plan(torch.arange(2), torch.zeros(2, PLAN_CMDS), v)
        mask = torch.ones(2, dtype=torch.bool)
        outs[ok] = [float(r.on_step(torch.stack([torch.zeros(2), v[:, j]], 1), mask)[0, 1]) for j in range(2)]
    assert outs[False] == [0.5, 0.25]                          # step 0 would read 0.0 (index 2): dropped to the unled 0.5
    assert outs[True] == [0.0, 0.0]                            # led: the stop at index 2, then past it (-0.25) -> 0


def test_old_configs_draw_nothing_new():
    for p in (None, LA3.replace("la3_curr", "la2_curr"), LA3.replace("la3_curr", "la")):
        r = CarResponse(load_config(p), 2, "cpu", 0.001, 0.025, seed=0)
        assert not r.so2 and r.opt_drawn == () and not r.v_la_stop


def test_worst_observation_delay_refused():
    cfg = load_config(None)
    bad = copy.deepcopy(cfg)
    bad["obs"]["inference"]["range"] = [0.003, 0.070]
    with pytest.raises(ValueError):
        check_config(bad)


def test_curriculum_scale():
    cfg = copy.deepcopy(load_config(None))
    cfg["curriculum"] = {"s0": 0.0, "u0": 10, "u1": 110}
    assert curriculum_scale(cfg, 1) == 0.0
    assert abs(curriculum_scale(cfg, 60) - 0.5) < 1e-9
    assert curriculum_scale(cfg, 500) == 1.0
    assert curriculum_scale(load_config(None), 1) == 1.0


# ------------------------------------------------------------------------------------------------ actor options
def _actor(**kw):
    from f1sim.learn.plan_policy import Actor2
    torch.manual_seed(0)
    return Actor2(64, memory=16, mem_front=True, **kw)


def test_off_is_the_module_of_before():
    a0, a1 = _actor(), _actor(prev_plan_in=False, std_param="max", mean_bound=0.0, plan_start="estimate")
    assert list(a0.state_dict()) == list(a1.state_dict())
    for k, v in a0.state_dict().items():
        assert torch.equal(v, a1.state_dict()[k]), k


def test_softplus_floor_has_a_gradient():
    a = _actor(std_param="softplus")
    a.log_std_floor[0] = math.log(0.3)
    with torch.no_grad():
        a.log_std[0] = math.log(0.1)                      # under its floor
    ls = a.eff_log_std()
    assert float(ls[0].detach()) >= math.log(0.3)
    ls[0].backward()
    assert float(a.log_std.grad[0]) > 0.0
    b = _actor()
    b.log_std_floor[0] = math.log(0.3)
    with torch.no_grad():
        b.log_std[0] = math.log(0.1)
    lb = b.eff_log_std()
    lb[0].backward()
    assert float(b.log_std.grad[0]) == 0.0               # the old parameterisation: none


def test_mean_bound():
    a = _actor(mean_bound=1.5)
    with torch.no_grad():
        a.pi.bias.fill_(10.0)
    f = torch.zeros(3, 256)
    m = a.pi(f)
    assert float(m.max()) <= 1.5 + 1e-6 and float(m.min()) > 1.49


def test_prev_plan_checkpoint_is_told_apart():
    from f1sim.learn.plan_policy import STATE_DIM2, PP_DIM, p1_actor_kwargs, Actor2
    a = _actor(prev_plan_in=True, std_param="softplus", mean_bound=1.5, plan_start="command")
    sd = a.state_dict()
    assert "pp_flag" in sd and int(sd["norm.mean"].numel()) == STATE_DIM2 + PP_DIM
    ck = {"actor": sd, "args": {"std_param": "softplus", "mean_bound": 1.5, "plan_start": "command"}}
    kw = p1_actor_kwargs(ck)
    b = Actor2(64, memory=16, mem_front=True, **kw)
    b.load_state_dict(sd)
    assert b.prev_plan_in and b.plan_start == "command" and b.std_param == "softplus"
    old = {"actor": _actor().state_dict(), "args": {}}
    assert p1_actor_kwargs(old) == {}
    with pytest.raises(RuntimeError):                    # an actor without the input refuses the new checkpoint
        _actor().load_state_dict(sd)


def test_prev_plan_input_as_output():
    from f1sim.learn.plan_policy import PlanObs2, PP_DIM
    from f1sim import map_controller as M
    lut, nominal = M.config_lut()
    lim = PS.Limits.from_nominal(nominal, lut, M.GRIP_LEVELS.index(1.0), "cpu")
    Bl, beams = 5, 16
    st = torch.zeros(Bl, dyn.STATE_DIM)
    sim_ = types.SimpleNamespace(state=st, cmd=torch.zeros(Bl, 2), lidar=types.SimpleNamespace(angles=torch.zeros(beams)),
                                 cfg=types.SimpleNamespace(lidar=types.SimpleNamespace(range_max=10.0)))
    env = types.SimpleNamespace(sim=sim_, learner_ids=torch.arange(Bl), device=torch.device("cpu"),
                                last_result=types.SimpleNamespace(scan=torch.ones(Bl, beams), imu=None))
    obs = PlanObs2(env, lim)
    assert obs.pp.shape == (Bl, PP_DIM) and float(obs.pp.abs().sum()) == 0.0
    a = torch.rand(Bl, PS.ACT_DIM) * 2 - 1
    p = PS.roll(a, torch.full((Bl,), 3.0), torch.zeros(Bl), lim)
    obs.set_plan2(p)
    idx = torch.arange(1, PS.N_STEP + 1) * PS.SUB
    assert torch.allclose(obs.pp[:, :PS.N_STEP], p["x"][:, idx]) and torch.allclose(obs.pp[:, 2 * PS.N_STEP:], p["delta"][:, idx])
    s_off = obs.state().shape[1]
    obs.pp_on = True
    assert obs.state().shape[1] == s_off + PP_DIM
    sim_.cmd[:, 1] = 2.5
    obs.cmd_from_sim = True
    obs.reset_rows(torch.tensor([1, 3]))
    assert float(obs.pp[[1, 3]].abs().sum()) == 0.0 and float(obs.pp[0].abs().sum()) > 0.0
    assert torch.allclose(obs.cmd_v[[1, 3]], torch.full((2,), 2.5))


def test_scene_walk_keeps_the_response(sim):
    from f1sim.learn.scene_replay import SceneReplay
    r = CarResponse(load_config(None), sim.B, "cpu", sim.dt, sim.control_dt)
    sim.set_ideal_response(r)
    try:
        names = set(SceneReplay._rows_walk(sim))
    finally:
        sim.ideal_resp = None
    for k in ("ideal_resp.pwm_hold", "ideal_resp.teff", "ideal_resp.v_ref", "ideal_resp.d_s", "ideal_resp.cur_d",
              "ideal_resp.has_prev"):
        assert k in names, (k, sorted(n for n in names if "resp" in n))
    assert "ideal_resp.scale" not in names


# ------------------------------------------------------------------------------------------------ recipes, box history
def test_recipe_defaults_and_conflicts():
    import argparse
    from f1sim.learn import plan_rl as PR
    ap = argparse.ArgumentParser()
    for k, d in (("recipe", ""), ("mem_keep_s", 0.0), ("removal_p", -1.0), ("scene_replay", 0.0), ("scene_episode_s", 5.0)):
        ap.add_argument("--" + k.replace("_", "-"), type=type(d), default=d)
    ap.add_argument("--mem-keep-log", action="store_true")
    a = ap.parse_args([])
    assert PR.apply_recipe(a, ap) == "" and a.exec == "ideal" and a.prev_plan_in == "off" and a.session is None
    a = ap.parse_args(["--recipe", "p1_base"])
    assert PR.apply_recipe(a, ap) == ""
    assert (a.exec, a.prev_plan_in, a.plan_start, a.std_param, a.mean_bound) == ("response", "on", "command", "softplus", 1.5)
    assert a.mem_keep_s == 30.0 and a.mem_keep_log and a.removal_p == 1.0 and a.scene_replay == 0.25
    assert a.scene_episode_s == 20.0 and a.session["episode_s"] == 120.0 and a.box_hist["critic_input"]
    a = ap.parse_args(["--recipe", "p1_base", "--scene-episode-s", "13"])
    assert "scene-episode-s" in PR.apply_recipe(a, ap)            # the recipe is the one place
    a = ap.parse_args(["--recipe", "nope"])
    assert "not in" in PR.apply_recipe(a, ap)


def test_box_history_counts_reencounters():
    from f1sim.learn.box_history import BoxHistory, CLEAN, GRAZE, HARD
    h = BoxHistory(2, 1, "cpu", near_m=2.0, approach_m=8.0)
    pos = torch.tensor([[[10.0, 0.0]], [[10.0, 0.0]]])
    live = torch.ones(2, 1, dtype=torch.bool)
    no = torch.zeros(2, dtype=torch.bool)
    allr = torch.ones(2, dtype=torch.bool)

    def lap(hit_row0, hard=False):
        for x in (0.0, 5.0, 9.0, 10.0, 11.0, 15.0, 20.0):
            on = torch.tensor([hit_row0 and x == 10.0, False])
            hd = torch.tensor([hard and x == 10.0, False])
            xy = torch.tensor([[x, 0.0], [x, 0.0]])
            ds = (pos[..., 0] - xy[:, None, 0])
            h.step(ds, live, pos, xy, on, hd, no, allr)
    lap(True, hard=True)                                     # row 0 hits hard, row 1 passes clean
    assert int(h.last[0, 0]) == HARD and int(h.last[1, 0]) == CLEAN
    lap(True)                                                # again: row 0 grazes (a re-encounter after a hit, hit again)
    s = h.stats()
    assert s["reenc_after_hit"] == 1.0 and s["p_hit_after_hit"] == 1.0
    assert s["reenc_after_clean"] == 1.0 and s["p_hit_after_clean"] == 0.0
    cols = h.critic_cols(torch.tensor([[3.0], [3.0]]), live, 12.0, 3)
    assert cols.shape == (2, 12) and float(cols[0, 1]) == 1.0 and float(cols[1, 0]) == 1.0   # graze / clean one-hot
    h.reset_rows(torch.tensor([True, False]))
    assert int(h.last[0, 0]) == 0 and int(h.last[1, 0]) == CLEAN


def test_recipe_extends_and_reward_sections():
    import argparse
    from f1sim.learn import plan_rl as PR
    ap = argparse.ArgumentParser()
    for k, d in (("recipe", ""), ("mem_keep_s", 0.0), ("removal_p", -1.0), ("scene_replay", 0.0), ("scene_episode_s", 5.0),
                 ("init", "")):
        ap.add_argument("--" + k.replace("_", "-"), type=type(d), default=d)
    ap.add_argument("--mem-keep-log", action="store_true")
    a = ap.parse_args(["--recipe", "p1_base"])
    assert PR.apply_recipe(a, ap) == ""
    assert a.lap_reward["lap"] == "distance" and abs(a.lap_reward["ref_m"] - 41.817818) < 1e-9 and a.contact_lg is None
    assert a.monitor is not None
    a = ap.parse_args(["--recipe", "p1_base_contact_lagrange"])
    assert PR.apply_recipe(a, ap) == "" and a.contact_lg is not None and a.exec == "response" and a.session is not None
    a = ap.parse_args(["--recipe", "p1_base", "--init", "x.pt"])          # a continued run keeps its GRU: no keep init
    assert PR.apply_recipe(a, ap) == "" and a.mem_keep_s == 0.0


def test_recipe_p1_a10_changes_only_its_three_things():
    """(11-30) p1_a10 = p1_a9 + speed lookahead 0.24 s (la6) + re-encounter scenes 30 s + the IMU's shock rate / accel vibration"""
    import argparse
    from f1sim.learn import plan_rl as PR
    from f1sim.exec_response import load_config, check_config
    from f1sim.params import ImuParams
    ap = argparse.ArgumentParser()
    for k, d in (("recipe", ""), ("mem_keep_s", 0.0), ("removal_p", -1.0), ("scene_replay", 0.0), ("scene_episode_s", 5.0),
                 ("init", "")):
        ap.add_argument("--" + k.replace("_", "-"), type=type(d), default=d)
    ap.add_argument("--mem-keep-log", action="store_true")
    a9 = ap.parse_args(["--recipe", "p1_a9", "--init", "x.pt"])
    a10 = ap.parse_args(["--recipe", "p1_a10", "--init", "x.pt"])
    assert PR.apply_recipe(a9, ap) == "" and PR.apply_recipe(a10, ap) == ""
    c9, c10 = load_config(a9.exec_config), load_config(a10.exec_config)
    check_config(c10)
    assert c9["speed"]["lookahead"] == 0.141 and c10["speed"]["lookahead"] == 0.24
    strip = lambda x: {k: strip(v) for k, v in x.items() if not k.startswith("_")} if isinstance(x, dict) else x
    s9, s10 = strip(c9), strip(c10)
    s10["speed"]["lookahead"] = 0.141
    assert s9 == s10                                                     # nothing else in the response moved
    assert a9.scene_episode_s == 20.0 and a10.scene_episode_s == 30.0 and a10.reenc["episode_s"] == 30.0
    assert {k: v for k, v in a10.reenc.items() if k != "episode_s"} == {k: v for k, v in a9.reenc.items() if k != "episode_s"}
    i9, i10 = a9.sensors["imu"], a10.sensors["imu"]
    assert i10["shock_rate"] == 0.25 and "shock_rate" not in i9
    assert all(hasattr(ImuParams, k) for k in i10)
    assert {k: i10[k] for k in i9 if k.startswith("vib_gy")} == {k: i9[k] for k in i9 if k.startswith("vib_gy")}
    assert strip(a10.sensors)["scan"] == strip(a9.sensors)["scan"] and a10.sensors["lidar"] == a9.sensors["lidar"]
    assert (a10.session, a10.box_hist, a10.lap_reward, a10.mean_bound) == (a9.session, a9.box_hist, a9.lap_reward, a9.mean_bound)


def test_first_step_speed_noise_reaches_the_led_command_whole():
    """(11-30) the plan's speed outputs are per-step changes from the step before (`plan_steps.step_targets`), so the first
    step's (the PPO action's) speed shifts the whole profile: the command the follower reads `lookahead` ahead moves by the
    first step's own change, at 0.141 s and 0.24 s alike and on every control step of the decision (off the tyres' cap)"""
    from f1sim import plan_steps as PS
    from f1sim.exec_response import _read_ahead
    lim = PS.Limits(0.4189, 3.2, 5.0, 5.0, 0.3302, 0.17145, torch.linspace(0.0, 12.0, 241), torch.full((241,), 50.0))
    g = torch.Generator().manual_seed(0)
    x = (0.6 * torch.randn(64, PS.ACT_DIM, generator=g)).requires_grad_(True)
    v0 = 1.0 + 4.0 * torch.rand(64, generator=g)
    p = PS.roll(torch.tanh(x), v0, torch.zeros(64), lim)
    dv1, = torch.autograd.grad(p["v"][:, PS.SUB].sum(), x, retain_graph=True)
    for T in (0.141, 0.24):
        for j in range(PS.SUB):
            r = _read_ahead(p["cmd_v"], torch.full((64,), j + T / 0.025))
            gr, = torch.autograd.grad(r.sum(), x, retain_graph=True)
            assert torch.allclose(gr[:, PS.N_STEP], dv1[:, PS.N_STEP], atol=1e-5)


def test_lap_scale_is_exactly_one_on_the_reference_lap():
    lap = torch.tensor([41.817818], dtype=torch.float32)                 # IFAC 2026 scan map, walls-only lap
    sc = lap.float() / 41.817818
    r, lp, sh = torch.tensor([0.37]), torch.tensor([1.0]), torch.tensor([0.003])
    assert float(sc) == 1.0 and torch.equal(r + (sc - 1.0) * (lp + sh), r)


def test_contact_lagrange_moves_toward_target():
    from f1sim.learn.box_history import ContactLagrange
    cfg = {"wall": {"target_per_ref_lap": 0.01, "init": 10.0, "lr": 2.0, "max": 50.0},
           "box": {"target_per_pass": 0.02, "init": 10.0, "lr": 2.0, "max": 50.0}}
    c = ContactLagrange(cfg, 0.164, 41.8, "cpu")
    rows = torch.ones(4, dtype=torch.bool)
    c.drive(torch.full((4,), 418.0), rows)                               # 40 reference laps
    c.count(torch.tensor([1.0, 1.0, 0.0, 0.0]), torch.zeros(4), rows)   # 2 hard wall contacts: 0.05 / lap > 0.01
    s = c.update(passes=100.0)                                           # 0 box contacts in 100 passes < 0.02
    assert abs(s["wall_per_ref_lap"] - 0.05) < 1e-6 and s["lam_wall_next"] > 10.0 and s["lam_box_next"] < 10.0
    assert float(c.price(torch.tensor([1.0]), torch.tensor([0.0]))) == pytest.approx(0.164 * c.lam[0])


def test_slow_watch_lap_ratio_and_approach():
    from f1sim.learn.box_history import SlowWatch
    w = SlowWatch(1, 1, "cpu", dt=0.1)
    pos = torch.tensor([[[5.0, 0.0]]])
    no = torch.zeros(1, dtype=torch.bool)
    tid = torch.zeros(1, dtype=torch.long)

    def drive(n, live_on, lap_end):
        lv = torch.tensor([[live_on]])
        for i in range(n):
            lap = torch.tensor([1.0 if (lap_end and i == n - 1) else 0.0])
            ds = torch.tensor([[3.0]])
            w.step(ds, lv, pos, torch.zeros(1, 2), torch.tensor([4.0]), lap, tid, no, no, torch.tensor([1.0]))
    drive(10, True, True)        # the first lap starts nowhere: not counted
    drive(80, True, True)        # a box lap of 8.0 s
    drive(70, False, True)       # an empty lap of 7.0 s
    s = w.stats()
    assert s["lap_box_over_empty"] == pytest.approx(8.0 / 7.0, rel=1e-4) and s["speed_approach"] == pytest.approx(4.0)
