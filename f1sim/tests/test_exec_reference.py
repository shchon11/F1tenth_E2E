"""(12-01 night) The model-reference follower's reference (`exec_reference.ExecReference`) is training's executor: the plan's
command schedule through `exec_response.CarResponse` (la6, nominal car) onto the simulator's kinematic bicycle -- checked
here against that class itself, step for step, on plans from a steady start and through an observation delay."""
import math

import numpy as np
import pytest
import torch

from f1sim import dynamics as dyn
from f1sim import plan_steps as PS
from f1sim.exec_reference import ExecReference
from f1sim.exec_response import CarResponse, load_config
from f1sim.params import Config
from f1sim.randomization import ParamSet
from f1sim import plan_follow as PF

H = PS.DT / PS.SUB


def _plans(n=3):
    """three plans from a steady start: a dodge at 4 m/s, a braking turn from 5 m/s, an accelerating S at 2 m/s"""
    t = torch.arange(PS.N_STEP * PS.SUB + 1, dtype=torch.float32) * H
    D = torch.stack([0.25 * torch.sin(2 * math.pi * t / 0.6) * (t < 0.6), 0.1 + 0.15 * (t > 0.2), 0.3 * torch.sin(2 * math.pi * t)])
    V = torch.stack([torch.full_like(t, 4.0), (5.0 - 3.0 * t).clamp(min=1.0), 2.0 + 2.5 * t])
    return D[:n], V[:n]


def _car_response(D, V, prev=None, n_obs=0):
    """training's executor as the simulator runs it: CarResponse (nominal, 1 ms) + the ideal rows' kinematic bicycle. With a
    previous plan: steady at its first command (the reference's warm-up start), one decision of it, then the new plan"""
    B = D.shape[0]
    cfg = load_config(PF.RESPONSE_CONFIG); cfg.pop("curriculum", None)
    P = ParamSet(Config(), B, "cpu", torch.Generator()).P
    r = CarResponse(cfg, B, "cpu", 0.001, H, nominal=True)
    Hh = int(math.ceil(r.max_delay() / H)) + 2
    st = torch.zeros(B, dyn.STATE_DIM)
    d0, v0 = D[:, 0], V[:, 0]
    if prev is not None:
        d0 = 0.5 * (prev[0][:, 0] + prev[0][:, 1])
    L = P["lf"] + P["lr"]
    st[:, dyn.ISTEER] = d0; st[:, dyn.IVX] = v0
    r.reset(torch.arange(B), st)
    hist = torch.stack([d0, v0], 1)[:, None, :].repeat(1, Hh, 1)
    cd = 0.5 * (D[:, 1:] + D[:, :-1]); cv = 0.5 * (V[:, 1:] + V[:, :-1])
    if prev is not None:                                     # a plan before: its schedule is in effect, its clock at 0
        r.new_plan(torch.arange(B), 0.5 * (prev[0][:, 1:] + prev[0][:, :-1]), 0.5 * (prev[1][:, 1:] + prev[1][:, :-1]))
        for _ in range(PS.SUB):                              # one decision of it before the new plan's observation
            c = torch.stack([0.5 * (prev[0][:, 1:] + prev[0][:, :-1])[:, r.j[0]], 0.5 * (prev[1][:, 1:] + prev[1][:, :-1])[:, r.j[0]]], 1)
            hist, st = _step(r, P, L, hist, st, c)
        st[:, :3] = 0.0
    r.new_plan(torch.arange(B), cd, cv)
    r.n_obs[:] = n_obs
    S = [st[:, :3].clone()]
    for j in range(PS.N_STEP * PS.SUB):
        hist, st = _step(r, P, L, hist, st, torch.stack([cd[:, j], cv[:, j]], 1))
        S.append(st[:, :3].clone())
    return torch.stack(S, 1).numpy()


def _step(r, P, L, hist, st, c):
    c = r.on_step(c, torch.ones(c.shape[0], dtype=torch.bool))
    hist = torch.cat([c[:, None, :], hist[:, :-1]], 1)
    for k in range(25):
        st_prev = st
        d_i, v_i, tan_i = r.substep(k, st_prev, hist, P, hist.shape[1], torch.arange(c.shape[0]))
        b = torch.atan(P["lr"] / L * tan_i); rr = v_i * torch.cos(b) * tan_i / L; vy = v_i * torch.tan(b)
        pm = st_prev[:, dyn.IYAW] + 0.5 * rr * 0.001
        st = st_prev.clone()
        st[:, dyn.IX] += (v_i * torch.cos(pm) - vy * torch.sin(pm)) * 0.001
        st[:, dyn.IY] += (v_i * torch.sin(pm) + vy * torch.cos(pm)) * 0.001
        st[:, dyn.IYAW] += rr * 0.001; st[:, dyn.IVX] = v_i; st[:, dyn.ISTEER] = d_i
    return hist, st


def _follower_ref(D, V, prev=None, n_obs=0, dt=0.001):
    f = PF.PlanFollower(D.shape[0], "cpu", lut=None)
    f._xref = ExecReference(dt=dt, warm=PF.REF_WARM, T=PF.REF_T)
    z = torch.zeros_like(D)
    if prev is not None:
        f.set_plan(slice(None), z, z, z, prev[1], prev[0], k0=0, origin=torch.zeros(D.shape[0], 3))
        f.k[:] = PS.SUB + n_obs                                # the previous plan's clock when the new one arrives
    f.set_plan(slice(None), z, z, z, V, D, k0=n_obs, origin=torch.zeros(D.shape[0], 3))
    return np.stack([f.RX.numpy(), f.RY.numpy(), f.RPSI.numpy()], -1)


def test_reference_is_training_executor_from_a_steady_start():
    D, V = _plans()
    want = _car_response(D, V)
    got = _follower_ref(D, V)[:, :want.shape[1]]
    err = np.abs(got - want).max(axis=(0, 1))
    assert err[0] < 2e-3 and err[1] < 2e-3 and err[2] < 2e-3, err


def test_reference_through_the_observation_delay():
    """the previous plan's commands in effect for n_obs steps after the new plan's observation, as training's env sends them"""
    D, V = _plans()
    Dp, Vp = D.roll(1, 0) * 0.5, V[:, :1].expand_as(V).clone()       # the previous plans held the new plans' start speed
    for n_obs in (0, 1, 2):
        want = _car_response(D, V, prev=(Dp, Vp), n_obs=n_obs)
        got = _follower_ref(D, V, prev=(Dp, Vp), n_obs=n_obs)[:, :want.shape[1]]
        err = np.abs(got - want).max(axis=(0, 1))
        assert err.max() < 6e-3, (n_obs, err)


def test_reference_at_the_follower_s_step_is_close():
    """the follower runs the reference at 2.5 ms substeps: within a few mm of the 1 ms executor over the plan's second"""
    D, V = _plans()
    want = _car_response(D, V)
    got = _follower_ref(D, V, dt=0.0025)[:, :want.shape[1]]
    assert np.abs(got[..., :2] - want[..., :2]).max() < 0.015                      # over the whole second
    assert np.abs(got[:, :7, :2] - want[:, :7, :2]).max() < 0.003                  # over a plan's life (<= 0.15 s)


def test_scalar_path_is_the_numpy_path():
    """one or two cars (the app) run the reference in plain floats: the same numbers as the batched numpy path"""
    from f1sim import exec_reference as ER
    x = ER.ExecReference()
    d = 0.2 * np.sin(np.linspace(0, 6, x.warm + x.T))[None].repeat(3, 0) * np.array([[1.0], [-0.5], [0.3]])
    v = np.stack([np.full(x.warm + x.T, 4.0), np.linspace(5, 1, x.warm + x.T), np.linspace(0.05, 3, x.warm + x.T)])
    a = x(d, v, np.array([4.0, 5.0, 0.0]))
    old = ER.SCALAR_ROWS
    try:
        ER.SCALAR_ROWS = 0
        b = x(d, v, np.array([4.0, 5.0, 0.0]))
    finally:
        ER.SCALAR_ROWS = old
    assert max(np.abs(a[k] - b[k]).max() for k in a) < 1e-9
