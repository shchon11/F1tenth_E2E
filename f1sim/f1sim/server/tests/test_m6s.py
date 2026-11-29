"""M6-S 1단계: 차고 센서 부품(LiDAR·IMU) 고르기 -> 값·출처·상태, 시뮬 적용(빔·주기·센서 시계·잡음·가림·IMU), 드라이버 호환."""
import math
import os

import numpy as np
import pytest
import torch
import yaml

from f1sim.server import cars as C

PART = {"name": "Test 360 Tri", "principle": "triangulation", "verdict": "no_pdf", "pdf": None,
        "values": {
            "fov": {"v": 2 * math.pi, "u": "rad", "src": "spec", "ref": "t p.1", "status": "unverified"},
            "beams": {"v": 400.0, "u": "-", "src": "spec", "ref": "t p.1", "status": "unverified"},
            "rate": {"v": 10.0, "u": "Hz", "src": "spec", "ref": "t p.1", "status": "unverified"},
            "range_max": {"v": 12.0, "u": "m", "src": "spec", "ref": "t p.1"},
            "range_min": {"v": 0.15, "u": "m", "src": "spec", "ref": "t p.1"},
            "noise": {"v": 0.0, "u": "m", "src": "spec", "ref": "t"},
            "noise_rel": {"v": 0.002, "u": "-", "src": "spec", "ref": "t"},
            "noise_quad": {"v": 0.0018, "u": "1/m", "src": "spec", "ref": "t"},
            "occlusion": {"v": [[2.35619, 3.14159], [-3.14159, -2.35619]], "u": "rad", "src": "assumed", "ref": "가정",
                          "status": "not_identified"}}}
IMU = {"name": "Test IMU", "verdict": "verified", "pdf": "x.pdf",
       "values": {"rate": {"v": 100.0, "u": "Hz", "src": "assumed", "ref": "가정"},
                  "gyro_noise": {"v": 0.002, "u": "rad/s", "src": "spec", "ref": "x p.2"},
                  "accel_noise": {"v": 0.01, "u": "m/s^2", "src": "spec", "ref": "x p.2"}}}


@pytest.fixture
def lib(tmp_path, monkeypatch):
    (tmp_path / "parts").mkdir()
    for fn, p in (("lidars.parts.yaml", PART), ("imus.parts.yaml", IMU)):
        (tmp_path / "parts" / fn).write_text(yaml.safe_dump({"schema": "tenth.parts/1", "parts": [p]}, allow_unicode=True))
    monkeypatch.setattr(C, "LIBRARY", str(tmp_path))
    root = str(tmp_path / "cars")
    C.ensure_default(root)
    return root


def test_pick_lidar_part_sets_values_sources_and_status(lib):
    base = C.default(lib)
    new = C.save(base, {"lidar.model": "Test 360 Tri", "imu.model": "Test IMU"}, "부품 차", as_new=True, root=lib)
    d = C.get(new["id"], lib)
    assert d["parts"]["lidar"] == "Test 360 Tri" and d["parts"]["imu"] == "Test IMU"
    assert C._get(d, "lidar.beams")["v"] == 400.0 and C._get(d, "lidar.fov")["status"] == "unverified"
    assert C._get(d, "lidar.occlusion")["src"] == "assumed"
    v = C.view(d)
    rows = {r["key"]: r for b in v["branches"] for r in b["rows"]}
    assert ["상태", "미확인"] in rows["lidar.fov"]["detail"] and rows["lidar.occlusion"]["text"] == "뒤 90°"
    names = [p["name"] for p in v["presets"]["lidar.model"]]
    assert names == ["Test 360 Tri"] and "lidar.beams" in v["presets"]["lidar.model"][0]["rows"]
    assert [p["name"] for p in v["presets"]["compute.model"]][0] == "Jetson AGX Orin"
    ov, _ = C.compose(d)
    lp = ov["lidar"]
    assert lp["n_beams"] == 400 and lp["rate"] == 10.0 and lp["sensor_clock"] is True
    assert lp["noise_std_quad"] == pytest.approx(0.0018) and lp["occlusion"][0][0] == pytest.approx(2.35619)
    assert ov["imu"]["imu_rate"] == 100.0 and ov["imu"]["gyro_noise"] == pytest.approx(0.002)


def test_default_car_composes_no_clock_and_no_occlusion(lib):
    ov, _ = C.compose(C.default(lib))
    assert "sensor_clock" not in ov.get("lidar", {}) and "occlusion" not in ov.get("lidar", {})
    assert ov["lidar"]["n_beams"] == 1081 and ov["lidar"]["noise_std_quad"] == 0.0


def test_old_car_file_without_new_rows_still_loads(lib):
    p = C.ensure_default(lib)
    d = yaml.safe_load(open(p))
    for k in ("range_min", "noise_rel", "noise_quad", "occlusion"):
        d["lidar"].pop(k, None)
    d["imu"] = {"rate": d["imu"]["rate"]}
    open(p, "w").write(yaml.safe_dump(d, allow_unicode=True))
    got = C.default(lib)
    assert C._get(got, "lidar.occlusion")["v"] == [] and C._get(got, "imu.model")["v"].startswith("VESC")


def test_learned_driver_refused_on_other_lidar(lib):
    d = C.save(C.default(lib), {"lidar.model": "Test 360 Tri"}, "부품 차", as_new=True, root=lib)
    drv = {"requires": {"control_rate_hz": 40, "lidar": {"adapt": "none", "beams": 1081, "fov_deg": 270, "rate_hz": 40,
                                                         "range_max_m": 10.0}}}
    r = C.check_driver(C.get(d["id"], lib), drv)
    assert r["level"] == "no" and any("1081" in s for s in r["reasons"]) and any("40 Hz" in s for s in r["reasons"])
    assert C.check_driver(C.get(d["id"], lib), {"requires": {"lidar": {"adapt": "angles"}}})["level"] == "ok"


def test_composed_part_builds_a_clocked_sim(lib):
    from f1sim import Config, Simulator, Track
    d = C.save(C.default(lib), {"lidar.model": "Test 360 Tri"}, "부품 차", as_new=True, root=lib)
    ov, _ = C.compose(C.get(d["id"], lib))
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
    assert sim.scan_clock and r.scan.shape == (1, 400) and r.scan_age is not None
    assert sim.lidar.noise_quad and sim.lidar.occl is not None and int(sim.lidar.occl.sum()) == 100
    chk = C.applied_check(sim, ov)
    assert not chk["differs"], chk
