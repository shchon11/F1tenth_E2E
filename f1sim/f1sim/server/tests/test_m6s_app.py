"""M6-S 앱 쪽 자료: 차고 기종 목록의 규격서 이름(pdf·verdict), 주행 LiDAR 머리(시뮬이 실제로 쏘는 각도), 센서 시계 프레임의
자세(유지된 스캔을 그 프레임을 찍은 자리에서 그리게)."""
import math
import types

import numpy as np
import pytest
import torch
import yaml

from f1sim.server import cars as C
from f1sim.server.quali import QualiSession
from f1sim.server.server import RaceServer

PART = {"name": "Test 360", "principle": "tof", "verdict": "verified", "pdf": "TEST-360_v1.0_en_mirror-somewhere.pdf",
        "values": {
            "fov": {"v": 2 * math.pi, "u": "rad", "src": "spec", "ref": "t p.1"},
            "beams": {"v": 400.0, "u": "-", "src": "spec", "ref": "t p.1"},
            "rate": {"v": 10.0, "u": "Hz", "src": "spec", "ref": "t p.1"},
            "range_max": {"v": 12.0, "u": "m", "src": "spec", "ref": "t p.1"},
            "occlusion": {"v": [[2.35619, 3.14159], [-3.14159, -2.35619]], "u": "rad", "src": "assumed", "ref": "가정",
                          "status": "not_identified"}}}
NOPDF = {"name": "Test No PDF", "principle": "tof", "verdict": "no_pdf", "pdf": None,
         "values": {"fov": {"v": 4.71238898, "u": "rad", "src": "spec", "ref": "page", "status": "unverified"}}}
IMU = {"name": "Test IMU", "verdict": "verified", "pdf": "x.pdf",
       "values": {"gyro_noise": {"v": 0.002, "u": "rad/s", "src": "spec", "ref": "x p.2"}}}


@pytest.fixture
def lib(tmp_path, monkeypatch):
    (tmp_path / "parts").mkdir()
    for fn, ps in (("lidars.parts.yaml", [PART, NOPDF]), ("imus.parts.yaml", [IMU])):
        (tmp_path / "parts" / fn).write_text(yaml.safe_dump({"schema": "tenth.parts/1", "parts": ps}, allow_unicode=True))
    monkeypatch.setattr(C, "LIBRARY", str(tmp_path))
    root = str(tmp_path / "cars")
    C.ensure_default(root)
    return root


def test_car_view_carries_datasheet_per_part(lib):
    v = RaceServer._car_view(C.default(lib))
    lid = {p["name"]: p for p in v["presets"]["lidar.model"]}
    assert lid["Test 360"]["pdf"] == PART["pdf"] and lid["Test 360"]["verdict"] == "verified"
    assert lid["Test No PDF"]["pdf"] == "" and lid["Test No PDF"]["verdict"] == "no_pdf"
    assert v["presets"]["imu.model"][0]["pdf"] == "x.pdf"
    assert "pdf" not in v["presets"]["compute.model"][0]           # 컴퓨터 기종은 부품 목록이 아님
    # 고른 기종의 딸린 줄 출처는 서버 그대로: 가림만 가정
    rows = lid["Test 360"]["rows"]
    assert ["출처", "가정"] in rows["lidar.occlusion"]["detail"] and ["출처", "제원"] in rows["lidar.fov"]["detail"]


def _clocked_sim():
    """360° 400빔 10 Hz(센서 시계) + 뒤 90° 가림 시뮬: 차 문서를 거치지 않고 설정을 직접(차 문서 경로는 test_m6s가 본다)"""
    from f1sim import Config, Simulator, Track
    cfg = Config()
    cfg.lidar.fov, cfg.lidar.n_beams, cfg.lidar.rate = 2 * math.pi, 400, 10.0
    cfg.lidar.sensor_clock = True
    cfg.lidar.occlusion = ((2.35619, 3.14159), (-3.14159, -2.35619))
    cfg.rand.enabled = False
    n = 200
    xs = (np.arange(n) - n / 2) * 0.05
    gx, _ = np.meshgrid(xs, xs)
    tall = np.abs(gx - 4.5) <= 0.1
    tr = Track.from_occupancy(tall, 0.05, (xs[0], xs[0]), duct=np.zeros_like(tall), tall=tall, duct_height=0.2)
    sim = Simulator(tr, cfg, num_envs=1, device="cpu")
    sim.reset(poses=torch.zeros(1, 3))
    return sim


def test_lidar_meta_and_held_frame_pose():
    sim = _clocked_sim()
    fake = types.SimpleNamespace(engine=types.SimpleNamespace(sim=sim, last={}), t=0.0)
    meta = QualiSession.lidar_meta(fake)
    assert meta["n"] == 400 and meta["angle_min"] == pytest.approx(-math.pi)
    assert meta["angle_increment"] == pytest.approx(2 * math.pi / 400)       # 360°: 2π/n (fov/(n−1)이 아님)
    assert len(meta["occlusion"]) == 2
    fake._frame_poses = lambda P_: QualiSession._frame_poses(fake, P_)
    P_ = {"mount_x": 0.1, "mount_y": 0.0, "mount_yaw": 0.0}
    seen = {}
    for k in range(24):
        r = sim.step(torch.tensor([[0.0, 2.0]]))
        st = r.state[0].numpy()
        fake.t = (k + 1) * float(sim.control_dt)
        fake.engine.last = {"x": float(st[0]), "y": float(st[1]), "yaw": float(st[2])}
        msg = QualiSession.scan_message(fake, {"P": P_, "scan": r.scan[0].numpy(), "scan_type": r.scan_type[0].numpy()})
        assert "pose0" in msg and "t_frame" in msg
        seen.setdefault(msg["t_frame"], []).append((msg["pose"], msg["pose0"], float(st[0])))
    assert 5 <= len(seen) <= 8, sorted(seen)                    # 0.6 s에 10 Hz 프레임 6개 남짓(40 Hz 상태 24개)
    for tf, items in seen.items():
        dev = max(abs(a - b) for p in items for a, b in zip(p[0], items[0][0]))
        assert dev < 1e-6, "같은 프레임의 자세는 바뀌지 않음(유지된 스캔을 지금 자세에서 그리지 않음)"
    last = seen[max(seen)][-1]
    pose, pose0, x_now = last
    assert pose0[0] < pose[0] <= x_now + 0.1 + 1e-6, "첫 빔 자리는 끝 자리보다 뒤(앞으로 달리는 중)"
    tf0 = float(sim.lidar.time_frac[0])
    v_est = (pose[0] - pose0[0]) / (tf0 * float(sim.scan_T))
    assert 0.1 < v_est < 3.0
