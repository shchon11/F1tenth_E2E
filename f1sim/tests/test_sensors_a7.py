"""(2026-11-30, recipe p1_a7) the real sensors: the shared invalid-beam fill, the policy input's scan model (occluded sectors,
range / incidence noise), the IMU's per-axis vibration multipliers (1.0 = before, exactly) and the motor release at a zero command."""
import math

import numpy as np
import torch

from f1sim import dynamics as dyn
from f1sim.exec_response import CarResponse, load_config
from f1sim.scan_fill import fill_invalid, invalid_mask
from f1sim.scan_model import ScanModel

SECTORS = [[-112.25, -112.25], [59.75, 64.5], [66.25, 67.75], [68.75, 71.0], [72.5, 74.5], [117.5, 119.0], [126.25, 126.25],
           [127.25, 127.75]]


def test_fill_same_in_numpy_and_torch():
    r = np.array([[1.0, 65.533, 2.0, np.inf, np.nan, 3.0, 0.0, 4.0]])
    inv = invalid_mask(r)
    assert inv.tolist() == [[False, True, False, True, True, False, True, False]]
    for mode in ("max", "interp"):
        a = fill_invalid(r, mode=mode, range_max=10.0)
        b = fill_invalid(torch.tensor(r, dtype=torch.float64), mode=mode, range_max=10.0).numpy()
        assert np.allclose(a, b), (mode, a, b)
    assert fill_invalid(r, mode="max")[0, 1] == 10.0
    assert np.allclose(fill_invalid(r, mode="interp")[0, [1, 3, 4]], [1.5, 2.0 + 1 / 3, 2.0 + 2 / 3])


def test_policy_input_unchanged_in_max_mode():
    """'max' gives the policy exactly what it read before: a no-return (65.533) / range_max clipped to 1"""
    r = torch.tensor([[1.0, 65.533, 9.0]])
    before = (r / 10.0).clamp(0, 1)
    after = (fill_invalid(r, range_max=10.0) / 10.0).clamp(0, 1)
    assert torch.equal(before, after)


def _model(**kw):
    cfg = dict(sectors_deg=SECTORS, jitter_beams=0, p_drop_sector=0.0, p_add_sector=0.0, edge_dropout=0.0,
               noise=dict(range_edges_m=[0, 0.5, 1, 2, 4, 8], range_sd_mm=[3.2, 3.5, 6.9, 8.2, 13.4],
                          incidence_edges_deg=[0, 50, 65, 80, 90.01], incidence_factor=[1.0, 1.16, 1.36, 2.0],
                          beam_lognormal_sigma=0.0), fill="max")
    cfg.update(kw)
    return ScanModel(cfg, 1081, math.radians(270), 10.0, 64, "cpu", seed=1)


def test_occluded_beams_are_the_measured_58():
    m = _model()
    assert int(m.occl[0].sum()) == 58
    r = torch.full((64, 1081), 2.0)
    out = m.apply(r)
    assert torch.all(out[:, m.occl[0]] == 10.0)
    m2 = _model(jitter_beams=2, p_drop_sector=0.2, p_add_sector=0.2)
    n = m2.occl.sum(1).float()
    assert n.std() > 0 and 20 <= float(n.mean()) <= 90          # varied per episode, about the measured count


def test_range_noise_matches_the_fit():
    m = _model(sectors_deg=[])
    for r0, sd_mm in ((0.3, 3.2), (1.5, 6.9), (6.0, 13.4)):
        r = torch.full((64, 1081), r0)                          # a circle of radius r0: incidence 0
        d = torch.stack([m.apply(r) - r0 for _ in range(4)])
        assert abs(float(d.std()) * 1e3 - sd_mm) < 0.15 * sd_mm, (r0, float(d.std()))


def test_imu_axis_multipliers_default_to_one():
    from f1sim.params import ImuParams
    p = ImuParams()
    assert all(getattr(p, k) == 1.0 for k in ("vib_ax_x", "vib_ax_y", "vib_ax_z", "vib_gy_x", "vib_gy_y", "vib_gy_z"))


def test_zero_command_releases_the_motor():
    """a zero speed command: with `speed.zero_release` the car rolls out on its resistance (slow), without it the loop brakes"""
    from f1sim.params import Config
    from f1sim.sim import Simulator
    from f1sim.track import Track
    cfg = Config(); cfg.rand.enabled = False; cfg.sim.device = "cpu"; cfg.sim.compile = False; cfg.lidar.n_beams = 8
    cfg.imu.enabled = False
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    tr = Track.from_waypoints(np.stack([60 * np.cos(th), 60 * np.sin(th)], 1), width=8.0, resolution=0.1, n_clutter=0)
    out = {}
    for rel in (0.0, 0.071):
        sim = Simulator(tr, cfg, num_envs=1, device="cpu")
        sim.ideal_rows = torch.ones(1, dtype=torch.bool)
        rc = load_config(None)
        if rel:
            rc["speed"]["zero_release"] = rel
        r = CarResponse(rc, 1, "cpu", sim.dt, sim.control_dt, seed=0, nominal=True)
        sim.set_ideal_response(r)
        poses = torch.tensor([[60.0, 0.0, math.pi / 2]])
        sim.reset(torch.arange(1), poses=poses, speed=torch.full((1,), 2.0))
        c = torch.tensor([[0.0, 2.0]])
        for _ in range(20):
            sim.step(c)
        c = torch.tensor([[0.0, 0.0]])
        for _ in range(48):                                   # 1.2 s of a zero command
            sim.step(c)
        out[rel] = float(sim.state[0, dyn.IVX])
    assert out[0.0] < 0.2 and out[0.071] > 1.5, out
