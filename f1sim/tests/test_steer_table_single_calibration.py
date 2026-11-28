"""The steering table carries no servo correction (2026-11-29, docs/pm/app-drive-diag-2026-11-29).

MAP's steering table used to be built through the car's own servo trim and gain (`map_controller.nominal_lut` ->
`lut_for` -> `build_lut`'s `servo_target`), and the env took the same trim and gain out of MAP's command once more
(`F1VecEnv._calibrate_tracker`): on a profile with gain 1.035 / trim -0.023 rad the wheel angle near straight ahead
jumped +-1.3 deg. The table is now built for the car with gain 1 and trim 0 (`map_controller.servo_neutral`, in
`lut_for`), and the env's calibration is the one correction.

(a) the old default car (gain 1, trim 0): the table, its inputs and an env driven through it are bit-identical to before
(b) the new default profile: no step near straight ahead
(c) the new simulator server's own neutral table (`server.engine._neutral_lut`, the stop-gap) gives the same table:
    nothing is corrected twice whether that wrapper is in place or not
"""
import types

import numpy as np
import pytest
import torch

from f1sim import map_controller as M

PROFILE = "default_comp_car_pre_place"


def _sim_of(cfg):
    nominal, wheel, dt = M.config_nominal(cfg)
    return types.SimpleNamespace(params=types.SimpleNamespace(nominal=nominal), wheel_model=wheel, dt=dt,
                                 state=torch.zeros(1, 8)), nominal


def _old_sim():
    from f1sim.params import Config
    return _sim_of(Config())


def _new_sim():
    from f1sim.profiles.loader import config_from_profile
    return _sim_of(config_from_profile(PROFILE))


def _capture(monkeypatch, tmp_path):
    """`build_lut` replaced by a recorder (no physics), the cache in a temp dir: what `lut_for` asks to be built"""
    seen = []

    def fake_build(P_row, grip_mu, **kw):
        seen.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in P_row.items()})
        return torch.zeros(len(grip_mu), kw["steers"].numel(), kw["vels"].numel())
    monkeypatch.setattr(M, "build_lut", fake_build)
    monkeypatch.setenv("HOME", str(tmp_path))
    return seen


def _same(a, b):
    """bit-identical, NaN where NaN (the table leaves unsettled cells NaN)"""
    return torch.equal(torch.isnan(a), torch.isnan(b)) and torch.equal(torch.nan_to_num(a, nan=0.0), torch.nan_to_num(b, nan=0.0))


def _rows(nominal):
    return {k: torch.tensor([float(v)]) for k, v in nominal.items()}


# ------------------------------------------------------------------------------------------------ (a) old car
def test_old_car_table_inputs_unchanged(monkeypatch, tmp_path):
    sim, nominal = _old_sim()
    assert nominal["steer_gain"] == 1.0 and nominal["steer_bias"] == 0.0
    seen = _capture(monkeypatch, tmp_path)
    M.nominal_lut(sim, device="cpu")
    files_fixed = sorted(p.name for p in (tmp_path / ".cache" / "f1sim" / "map_lut").iterdir())
    raw = _rows(nominal)
    assert set(seen[0]) == set(raw)
    for k, v in raw.items():
        assert torch.equal(seen[0][k], v), k                  # the very same parameters reach build_lut
    # and the same cache key as the table built before the fix (servo_neutral switched off = the old code)
    import shutil
    shutil.rmtree(tmp_path / ".cache")
    monkeypatch.setattr(M, "servo_neutral", lambda P: P)
    M.nominal_lut(sim, device="cpu")
    files_old = sorted(p.name for p in (tmp_path / ".cache" / "f1sim" / "map_lut").iterdir())
    assert files_fixed == files_old


def test_old_car_env_bit_identical(monkeypatch):
    """the env driven by MAP on the old default physics: the same states with the fix and with the old table code"""
    from f1sim import Config, maps
    from f1sim.gym_env import EnvConfig
    from f1sim.learn import common

    def run():
        cfg = Config(); cfg.sim.compile = False; cfg.sim.compile_mode = "none"
        env = common.make_env([maps.load("real:korea_2025_iccas")], 2, "cpu",
                              EnvConfig(max_steps=400, hist_len=0, action_mode="plan", plan_follower="map",
                                        compile_tracker=False), cfg=cfg, seed=3)
        env.reset(seed=3)
        g = torch.Generator().manual_seed(5)
        out = []
        for _ in range(40):
            a = (torch.rand(env.B, env.act_dim, generator=g) * 2 - 1) * 0.5
            env.step(a)
            out.append(env.sim.state.clone())
        return torch.stack(out), env.tracker.map.lut.table.clone()
    s_fix, t_fix = run()
    monkeypatch.setattr(M, "servo_neutral", lambda P: P)          # the code before the fix
    s_old, t_old = run()
    assert _same(t_fix, t_old)
    assert _same(s_fix, s_old)


# ------------------------------------------------------------------------------------------------ (b) new profile
def _wheel_near_zero(lut, nominal, v=4.0):
    """desired lateral acceleration near 0 -> table -> env calibration ((raw - trim) / gain) -> servo (gain x cmd + trim)"""
    a = torch.linspace(-0.3, 0.3, 61)
    raw = lut.lookup(a, torch.full_like(a, v), torch.full_like(a, M.GRIP_LEVELS.index(1.0), dtype=torch.long))
    gain, bias = float(nominal["steer_gain"]), float(nominal["steer_bias"])
    cmd = (raw - bias) / gain
    return a.numpy(), (gain * cmd + bias).numpy()


def test_new_profile_table_is_servo_neutral(monkeypatch, tmp_path):
    sim, nominal = _new_sim()
    assert abs(nominal["steer_gain"] - 1.0) > 0.02 and abs(nominal["steer_bias"]) > 0.01      # this car has a servo correction
    seen = _capture(monkeypatch, tmp_path)
    M.nominal_lut(sim, device="cpu")
    assert float(seen[0]["steer_gain"][0]) == 1.0 and float(seen[0]["steer_bias"][0]) == 0.0
    for k, v in _rows(nominal).items():                                # every other parameter is the car's own
        if k not in ("steer_gain", "steer_bias"):
            assert torch.equal(seen[0][k], v), k


@pytest.mark.slow
def test_new_profile_no_step_near_straight():
    sim, nominal = _new_sim()
    a, w = _wheel_near_zero(M.nominal_lut(sim, device="cpu"), nominal)
    assert np.degrees(np.abs(np.diff(w)).max()) < 0.25
    assert np.degrees(np.abs(w[np.abs(a) < 0.011]).max()) < 0.25


# ------------------------------------------------------------------------------------------------ (c) server wrapper
def test_servo_neutral_idempotent():
    sim, nominal = _new_sim()
    once = M.servo_neutral(_rows(nominal))
    twice = M.servo_neutral(once)
    assert all(torch.equal(once[k], twice[k]) for k in once)


@pytest.mark.slow
def test_server_wrapper_gives_the_same_table():
    from f1sim.server.engine import _neutral_lut
    for sim, _ in (_new_sim(), _old_sim()):
        assert _same(_neutral_lut(sim, device="cpu").table, M.nominal_lut(sim, device="cpu").table)
