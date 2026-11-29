"""M6-S 2단계: 차고의 3D LiDAR 부품 -> 값·출처, 내장 IMU, 시뮬 적용(3D 빔 표·사각·센서 시계), 2D 드라이버 거절, 앱 점 구름(pts3)."""
import math
import os

import numpy as np
import pytest
import torch
import yaml

from f1sim.server import cars as C

D = math.radians


def _q(v, u="-", src="spec", ref="t p.1", **kw):
    return dict({"v": v, "u": u, "src": src, "ref": ref}, **kw)


PART3 = {"name": "Test Livox", "verdict": "verified", "pdf": "t.pdf",
         "weight": _q(0.265, "kg"),
         "values": {
             "kind": _q("3d"), "fov": _q(2 * math.pi, "rad"), "fov_v_min": _q(D(-7), "rad"), "fov_v_max": _q(D(52), "rad"),
             "pattern": _q("livox"), "channels": _q(4.0, src="assumed", status="not_identified", ref="가정"),
             "scan_lines": _q(60.0, src="assumed", status="not_identified", ref="가정"),
             "beams": _q(4000.0), "points_per_s": _q(40000.0, "1/s"), "rate": _q(10.0, "Hz"),
             "range_max": _q(20.0, "m"), "range_min": _q(0.1, "m"), "min_mode": _q("blind"),
             "noise": _q(0.02, "m"), "noise_rel": _q(0.0), "noise_quad": _q(0.0, "1/m"),
             "occlusion": _q([[2.35619, 3.14159], [-3.14159, -2.35619]], "rad", src="assumed", ref="가정",
                             status="not_identified")},
         "imu": {"name": "Test Livox 내장 (ICM40609)", "ref": "t.pdf p.16",
                 "values": {"rate": _q(200.0, "Hz", ref="t.pdf p.22")},
                 "mount": _q([0.011, 0.02329, -0.04412], "m", ref="t.pdf p.16")}}
PART2 = {"name": "Test 2D", "principle": "tof", "verdict": "verified", "pdf": None,
         "values": {"fov": _q(4.71238898, "rad"), "beams": _q(1081.0), "rate": _q(40.0, "Hz"), "range_max": _q(10.0, "m"),
                    "range_min": _q(0.06, "m"), "noise": _q(0.0074, "m"), "noise_rel": _q(0.001), "noise_quad": _q(0.0, "1/m"),
                    "occlusion": _q([], "rad")}}
DRV2D = {"requires": {"control_rate_hz": 40, "lidar": {"adapt": "none", "beams": 1081, "fov_deg": 270, "rate_hz": 40,
                                                       "range_max_m": 10.0}}}
FTG = {"requires": {"lidar": {"adapt": "angles"}}}


@pytest.fixture
def lib(tmp_path, monkeypatch):
    (tmp_path / "parts").mkdir()
    for fn, p in (("lidars.parts.yaml", PART2), ("lidars3d.parts.yaml", PART3)):
        (tmp_path / "parts" / fn).write_text(yaml.safe_dump({"schema": "tenth.parts/1", "parts": [p]}, allow_unicode=True))
    (tmp_path / "parts" / "imus.parts.yaml").write_text(yaml.safe_dump({"schema": "tenth.parts/1", "parts": []}))
    monkeypatch.setattr(C, "LIBRARY", str(tmp_path))
    root = str(tmp_path / "cars")
    C.ensure_default(root)
    return root


def test_3d_part_listed_after_2d_with_its_rows(lib):
    v = C.view(C.default(lib))
    names = [p["name"] for p in v["presets"]["lidar.model"]]
    assert names == ["Test 2D", "Test Livox"]
    rows = v["presets"]["lidar.model"][1]["rows"]
    assert rows["lidar.kind"]["text"] == "3D" and rows["lidar.pattern"]["text"] == "비반복 (Livox)"
    assert rows["lidar.min_mode"]["text"] == "안 나옴 (사각)" and rows["imu.rate"]["v"] == 200.0
    assert rows["imu.mount"]["text"] == "LiDAR에서 (11, 23, −44) mm"
    rows2 = v["presets"]["lidar.model"][0]["rows"]
    assert rows2["lidar.kind"]["text"] == "2D" and rows2["lidar.points_per_s"]["v"] == pytest.approx(1081 * 40)
    mine = {r["key"]: r for b in v["branches"] for r in b["rows"]}
    assert mine["lidar.kind"]["text"] == "2D" and mine["lidar.kind"]["readonly"]
    assert mine["imu.mount"]["text"] == "뒤 차축에서 (160, 50, 45) mm"


def test_pick_3d_part_sets_values_imu_and_composes(lib):
    d = C.save(C.default(lib), {"lidar.model": "Test Livox"}, "3D 차", as_new=True, root=lib)
    d = C.get(d["id"], lib)
    assert d["parts"]["lidar"] == "Test Livox" and d["parts"]["imu"] == "Test Livox 내장 (ICM40609)"
    assert C._get(d, "imu.model")["builtin"] and C._get(d, "imu.mount")["frame"] == "lidar"
    assert C._get(d, "imu.gyro_noise")["v"] == C._get(C.default(lib), "imu.gyro_noise")["v"]   # 없는 값은 그대로
    ov, _ = C.compose(d)
    lp = ov["lidar"]
    assert lp["kind"] == "3d" and lp["pattern"] == "livox" and lp["channels"] == 4 and lp["n_beams"] == 4000
    assert lp["min_mode"] == "blind" and lp["sensor_clock"] is True and lp["fov_v_max"] == pytest.approx(D(52))
    mx, mz, lr = C._get(d, "lidar.mount_x")["v"], C._get(d, "lidar.mount_z")["v"], C._get(d, "chassis.cog_to_rear")["v"]
    assert ov["imu"]["imu_rate"] == 200.0
    assert ov["imu"]["imu_x"] == pytest.approx(lr + mx + 0.011) and ov["imu"]["imu_z"] == pytest.approx(mz - 0.04412)
    # 2D 기종으로 돌아오면 3D 값과 내장 IMU가 남지 않음
    d2 = C.get(C.save(d, {"lidar.model": "Test 2D"}, "3D 차", as_new=False, root=lib)["id"], lib)
    assert C._get(d2, "lidar.kind")["v"] == "2d" and C._get(d2, "lidar.min_mode")["v"] == "clamp"
    assert C._get(d2, "imu.model")["v"].startswith("VESC") and C._get(d2, "imu.mount")["frame"] == "base_link"
    ov2, _ = C.compose(d2)
    assert ov2["lidar"]["kind"] == "2d" and ov2["imu"]["imu_x"] == pytest.approx(0.16)


def test_default_car_composes_to_the_2d_defaults(lib):
    from f1sim import Config
    ov, _ = C.compose(C.default(lib))
    base = Config()
    for k in ("kind", "pattern", "channels", "fov_v_min", "fov_v_max", "scan_lines", "min_mode"):
        assert ov["lidar"][k] == getattr(base.lidar, k), k
    for k in ("imu_x", "imu_y", "imu_z"):
        assert ov["imu"][k] == pytest.approx(getattr(base.imu, k)), k


def test_2d_drivers_refused_on_a_3d_lidar(lib):
    d = C.get(C.save(C.default(lib), {"lidar.model": "Test Livox"}, "3D 차", as_new=True, root=lib)["id"], lib)
    r = C.check_driver(d, DRV2D)
    assert r["level"] == "no" and r["reasons"][0] == "2D 1081빔으로 학습함(지금 3D)"
    assert C.check_driver(d, FTG) == {"level": "no", "reasons": ["2D LiDAR용(지금 3D)"]}   # 기준선 표시 없음: 거절(3단계 시험 참고)
    assert C.check_driver(d, {"requires": {"lidar": {"kind": "3d", "input": "range_image"}}})["level"] == "ok"
    assert C.check_driver(C.default(lib), {"requires": {"lidar": {"kind": "3d"}}})["reasons"] == ["3D LiDAR로 학습함(지금 2D)"]
    assert C.check_driver(C.default(lib), DRV2D)["level"] == "ok"


def test_composed_3d_part_builds_a_3d_sim(lib):
    from f1sim import Config, Simulator, Track
    d = C.get(C.save(C.default(lib), {"lidar.model": "Test Livox"}, "3D 차", as_new=True, root=lib)["id"], lib)
    ov, _ = C.compose(d)
    cfg = C.apply_config(Config(), ov)
    cfg.rand.enabled = False
    n = 200
    xs = (np.arange(n) - n / 2) * 0.05
    gx, _ = np.meshgrid(xs, xs)
    tall = np.abs(gx - 3.0) <= 0.1
    tr = Track.from_occupancy(tall, 0.05, (xs[0], xs[0]), duct=np.zeros_like(tall), tall=tall, duct_height=0.2)
    sim = Simulator(tr, cfg, num_envs=1, device="cpu")
    sim.reset(poses=torch.zeros(1, 3))
    r = sim.step(torch.zeros(1, 2))
    assert r.scan.shape == (1, 4000) and sim.lidar.per_frame and sim.lidar.blind and sim.scan_clock
    assert sim.lidar.elevations is not None and float(sim.lidar.elevations.max()) <= D(52) + 1e-5
    chk = C.applied_check(sim, ov)
    assert not chk["differs"], chk


def test_live_frame_carries_pts3(monkeypatch, tmp_path):
    """앱 계약: 3D LiDAR면 상태 프레임의 scans[0]에 pts3 (n, 3) float32 세계 좌표·pts3_new, 2D면 없음"""
    from f1sim.server import quali as Q
    from f1sim.server import wire
    from f1sim.server.library import Library
    if not os.path.isfile(os.path.expanduser("~/f1sim_runs/pick_scan31b_u475/state_latest.pt")):
        pytest.skip("기준선의 실행기 저장 파일이 없음")
    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "lidars3d.parts.yaml").write_text(yaml.safe_dump({"schema": "tenth.parts/1", "parts": [PART3]},
                                                                           allow_unicode=True))
    monkeypatch.setattr(C, "LIBRARY", str(tmp_path))
    root = str(tmp_path / "cars")
    monkeypatch.setattr(C, "CARS_ROOT", root)
    monkeypatch.setattr(Q, "RESULTS", os.path.join(str(tmp_path), "results"))
    C.ensure_default()
    car = C.save(C.default(), {"lidar.model": "Test Livox"}, "3D 시험 차", as_new=True)
    # (3단계) FTG는 3D 차에서 수평 단면으로 달림(호환 '바꿔 읽음'): 세션이 드라이버를 단면 감싸개로 바꿔 끼우고 궤적은 보내지 않음
    q = Q.QualiSession(Library(), {"course": "kr26-hall", "driver": "ftg", "car": car["id"], "duration_s": 5.0,
                                   "boxes": {"source": "none"}}, device="cpu")
    try:
        assert q.lidar3d and q.lidar_meta()["kind"] == "3d"
        assert q.engine.scan_slice is not None and q.engine.facts()["scan_adapter"]["beams"] == 1081
        assert q.engine.env.external_drivers[0] is q.engine.scan_slice and not q.sends_plan
        news, ns = [], []
        for _ in range(9):
            q.step()
            m = q.scan_message(q.engine.snapshot())
            assert m["kind"] == "3d" and m["pts3"].dtype == np.float32 and m["pts3"].shape[1] == 3
            news.append(m["pts3_new"])
            ns.append(m["pts3"].shape[0])
            assert q.plan_message(q.engine.snapshot()) is None
        assert 0 < max(ns) <= Q.QualiSession.PTS3_MAX
        assert any(news) and not all(news)                    # 10 Hz 센서: 40 Hz 프레임 중 일부만 새 프레임
        p = m["pts3"]
        x, y = q.engine.last["x"], q.engine.last["y"]
        assert float(np.hypot(p[:, 0] - x, p[:, 1] - y).max()) < 20.5 and float(p[:, 2].min()) > -0.05
        b = wire.packb({"k": "state", "scans": [m]})
        back = wire.unpackb(b)["scans"][0]["pts3"]
        assert back["$nd"] == "f4" and back["shape"] == list(p.shape) and len(back["data"]) == p.size * 4
    finally:
        q.close()
