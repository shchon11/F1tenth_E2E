"""M6-S 1단계: 센서 부품의 LiDAR 모형 -- 센서 시계(10/20 Hz 프레임 유지와 프레임에 걸친 움직임 왜곡), 360° 빔 간격,
몸체 가림, 삼각측량 거리² 잡음. 기본 구성(UST-10LX, 40 Hz, 시계 꺼짐)은 그대로임을 docs/pm/sim-m6-2026-11-29/tools/scan_regress.py가
비트 단위로 따로 확인한다."""
import math

import numpy as np
import pytest
import torch

from f1sim import Config, Simulator, Track
from f1sim.lidar import HIT_NONE, scan_schedule


def strip_track(res=0.05, size=16.0, wall_x=6.0):
    """Floor everywhere and a tall wall at x = wall_x (spanning y)."""
    n = int(size / res)
    xs = (np.arange(n) - n / 2) * res
    gx, _ = np.meshgrid(xs, xs)
    tall = np.abs(gx - wall_x) <= 0.1
    duct = np.zeros_like(tall)
    return Track.from_occupancy(tall, res, (xs[0], xs[0]), duct=duct, tall=tall, duct_height=0.2)


def make(B=1, **lidar):
    cfg = Config()
    cfg.rand.enabled = False
    cfg.lidar.noise_std = 0.0
    cfg.lidar.noise_std_rel = 0.0
    cfg.lidar.dropout_prob = 0.0
    cfg.lidar.spike_prob = 0.0
    for k, v in lidar.items():
        setattr(cfg.lidar, k, v)
    sim = Simulator(strip_track(), cfg, num_envs=B, device="cpu")
    sim.reset(poses=torch.zeros(B, 3))
    return sim


def test_schedule_divides_and_realigns():
    assert scan_schedule(10.0, 0.025) == ([None, None, None, 0.0], 4)
    assert scan_schedule(20.0, 0.025) == ([None, 0.0], 2)
    assert scan_schedule(40.0, 0.025) == ([0.0], 1)
    ends, cycle = scan_schedule(15.0, 0.025)                      # 3 frames per 8 control steps
    assert cycle == 8 and sum(e is not None for e in ends) == 3
    assert all(0.0 <= e < 0.025 + 1e-12 for e in ends if e is not None)
    ends, cycle = scan_schedule(5.5, 0.025)                       # RPLIDAR A1 default: 11 frames in 80 steps
    assert cycle == 80 and sum(e is not None for e in ends) == 11
    with pytest.raises(ValueError):
        scan_schedule(50.0, 0.025)


def test_default_has_no_clock():
    sim = make()
    r = sim.step(torch.tensor([[0.0, 2.0]]))
    assert not sim.scan_clock and r.scan_age is None and not sim.lidar.noise_quad and sim.lidar.occl is None


def test_10hz_frame_is_held_between_ticks_and_ages():
    sim = make(sensor_clock=True, rate=10.0)
    scans, ages = [], []
    for _ in range(9):
        r = sim.step(torch.tensor([[0.0, 3.0]]))
        scans.append(r.scan_true.clone())
        ages.append(float(r.scan_age[0]))
    # step 0: the first frame (a fresh car); steps 1-2 hold it; step 3 ends a frame (cycle phase 3), 4-6 hold, 7 new
    assert torch.equal(scans[0], scans[1]) and torch.equal(scans[1], scans[2])
    assert not torch.equal(scans[2], scans[3])
    assert torch.equal(scans[3], scans[4]) and torch.equal(scans[4], scans[6])
    assert not torch.equal(scans[6], scans[7])
    dt = sim.control_dt
    assert ages[0] == pytest.approx(0.0) and ages[1] == pytest.approx(dt) and ages[2] == pytest.approx(2 * dt)
    assert ages[3] == pytest.approx(0.0) and ages[6] == pytest.approx(3 * dt) and ages[7] == pytest.approx(0.0)
    # the wall straight ahead is 6 m away less the distance driven; a held frame reads the older, longer range
    mid = sim.cfg.lidar.n_beams // 2
    assert scans[6][0, mid] > scans[7][0, mid]


def test_frame_spreads_beams_over_the_frame_period():
    """A car turning at a constant rate: the first and the last beam of a 10 Hz frame leave from headings that differ by
    yaw rate x the time between them (time_frac x 0.1 s), four times what one control step (the 40 Hz path) spans."""
    sim = make(sensor_clock=True, rate=10.0)
    got = {}
    orig = sim.lidar.scan_beams

    def spy(pb, ab, P, **kw):
        got["pb"] = pb.clone()
        return orig(pb, ab, P, **kw)
    sim.lidar.scan_beams = spy
    w = 1.0                                                        # rad/s
    H = sim.pose_hist.shape[1]
    # history: newest first, j steps before the end of this step; the step pushes the newest pose itself
    yaw_now = 0.5
    sim.pose_hist = torch.stack([torch.zeros(H), torch.zeros(H), yaw_now - w * sim.control_dt * (1 + torch.arange(H))],
                                -1)[None].float()
    sim.scan_fresh.zero_()
    sim._scan_held = tuple(torch.zeros(1, sim.cfg.lidar.n_beams) for _ in range(2)) + (torch.zeros(1, sim.cfg.lidar.n_beams, dtype=torch.int32),)
    sim._scan_phase = 3                                            # the tick step
    pose = torch.tensor([[0.0, 0.0, yaw_now]])
    sim._clocked_scan(pose, torch.zeros(1, 2), sim.P, None)
    yaw = got["pb"][0, :, 2]
    tf = sim.lidar.time_frac
    want = w * float(tf[0] - tf[-1]) * 0.1
    assert float(yaw[-1] - yaw[0]) == pytest.approx(want, rel=1e-4)
    assert float(yaw[-1]) == pytest.approx(yaw_now, abs=1e-6)     # the last beam fires at the frame's end


def test_360_spacing_has_no_repeated_direction():
    li = make(fov=2 * math.pi, n_beams=400).lidar
    d = torch.diff(li.angles)
    assert torch.allclose(d, torch.full_like(d, 2 * math.pi / 400), atol=1e-6)
    assert float(li.angles[-1] - li.angles[0]) == pytest.approx(2 * math.pi - 2 * math.pi / 400, abs=1e-5)
    assert li.angle_increment == pytest.approx(2 * math.pi / 400)
    assert float(li.time_frac[0]) == pytest.approx(399 / 400) and float(li.time_frac[-1]) == 0.0


def test_body_occlusion_beams_never_return():
    sim = make(fov=2 * math.pi, n_beams=360, occlusion=((2.6, math.pi), (-math.pi, -2.6)))
    r = sim.step(torch.tensor([[0.0, 0.0]]))
    a = torch.remainder(sim.lidar.angles + math.pi, 2 * math.pi) - math.pi
    back = a.abs() >= 2.6
    assert bool((r.scan_type[0, back] == HIT_NONE).all())
    assert bool((r.scan[0, back] == sim.cfg.lidar.dropout_value).all())
    fwd = a.abs() < 0.3
    assert bool((r.scan_type[0, fwd] != HIT_NONE).all())           # the wall ahead is still seen


def test_triangulation_noise_grows_with_range_squared():
    B = 400
    q = 0.004                                                      # sigma = q r^2: 4 mm at 1 m, ~14 cm at 5.9 m
    sim = make(B=B, noise_std_quad=q, fov=math.radians(10), n_beams=11)
    assert sim.lidar.noise_quad
    r = sim.step(torch.zeros(B, 2))
    mid = 5
    d = r.scan[:, mid] - r.scan_true[:, mid]
    rt = float(r.scan_true[:, mid].mean())
    assert float(d.std()) == pytest.approx(q * rt * rt, rel=0.15)
