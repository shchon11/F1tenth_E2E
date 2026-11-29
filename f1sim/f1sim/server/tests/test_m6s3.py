"""M6-S 3단계: 3D 차를 FTG가 몬다(수평 단면 -> 2D 부채꼴), 궤적을 내지 않는 드라이버는 궤적을 보내지 않음, 점 구름의 반환 없음 빔."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from f1sim.server import cars as C
from f1sim.server import quali as Q
from f1sim.server import scan_slice as SL

FAN_N, FAN_FOV = 1081, 1.5 * math.pi
FTG_DOC = {"id": "ftg", "kind": "baseline", "output": {"kind": "direct"}, "baseline": {"kind": "ftg"},
           "requires": {"lidar": {"adapt": "angles"}}}


def _rotating(channels=32, cols=1024, e_lo=-0.37, e_hi=0.37):
    """회전형 빔 표(lidar.beam_table_3d와 같은 배치: 방위 칸 x 채널, 같은 방위의 채널이 이웃)"""
    az = -math.pi + (2 * math.pi / cols) * (np.arange(cols) + 0.5)
    el = np.linspace(e_lo, e_hi, channels)
    return np.repeat(az, channels), np.tile(el, cols)


def _room(az, el, h=0.11, wall=None, rmax=90.0):
    """센서 높이 h, 평평한 바닥, 방위마다 벽까지 수평 거리 wall(az) -> 빔마다 참 거리(벽이 먼저면 벽, 아니면 바닥, 아니면 rmax)"""
    d_wall = wall(az)
    r_wall = d_wall / np.cos(el)
    down = el < -1e-9
    r_floor = np.where(down, h / np.sin(np.where(down, -el, 1.0)), np.inf)
    r = np.minimum(r_wall, r_floor)
    return np.minimum(r, rmax)[None]


def test_slice_reads_the_wall_at_sensor_height_not_the_floor():
    az, el = _rotating()
    wall = lambda a: np.full_like(a, 2.0)                          # 2 m 둘레 벽
    fan = SL.fan_from_3d(_room(az, el, wall=wall), az, el, n=FAN_N, fov=FAN_FOV, range_max=10.0)
    assert fan.shape == (1, FAN_N)
    assert np.allclose(fan, 2.0, atol=1e-4)                       # 바닥(센서 0.11 m 아래)은 띠 밖: 벽만
    # 벽 없이 바닥만: 띠 안 점이 없음 -> 거리 한계(가짜 장애물 없음)
    far = SL.fan_from_3d(_room(az, el, wall=lambda a: np.full_like(a, 1e4)), az, el, n=FAN_N, fov=FAN_FOV, range_max=10.0)
    assert np.allclose(far, 10.0)


def test_slice_bins_by_bearing_and_fills_sparse_bins():
    az, el = _rotating(cols=512)                                   # 0.70° 간격 > 칸 0.25°: 빈 칸이 생김
    # 왼쪽(+방위)은 1 m, 오른쪽은 3 m: 부채꼴 칸 순서 = −135°(오른쪽)부터
    wall = lambda a: np.where(a > 0, 1.0, 3.0)
    fan = SL.fan_from_3d(_room(az, el, wall=wall), az, el, n=FAN_N, fov=FAN_FOV, range_max=10.0)[0]
    ang = np.linspace(-FAN_FOV / 2, FAN_FOV / 2, FAN_N)
    assert np.isfinite(fan).all()
    assert np.allclose(fan[ang > 0.02], 1.0, atol=1e-4) and np.allclose(fan[ang < -0.02], 3.0, atol=1e-4)
    # 빈 칸은 양옆에서 방위로 보간: 1 m 벽과 3 m 벽 사이에도 거리 한계(가짜 빈 틈)가 없음
    assert fan.max() <= 3.0 + 1e-4


def test_band_drops_points_above_and_below():
    az = np.zeros(3)
    el = np.array([0.0, math.radians(5.0), math.radians(-5.0)])
    r = np.array([[4.0, 1.0, 1.0]])                                 # 고도 ±5°·1 m = 높이 ±8.7 cm: 띠(±5 cm) 밖
    fan = SL.fan_from_3d(r, az, el, n=FAN_N, fov=FAN_FOV, range_max=10.0)[0]
    assert fan[FAN_N // 2] == pytest.approx(4.0)
    r2 = np.array([[4.0, 0.5, 0.5]])                                # 0.5 m면 ±4.4 cm: 띠 안, 더 가까움
    assert SL.fan_from_3d(r2, az, el, n=FAN_N, fov=FAN_FOV, range_max=10.0)[0][FAN_N // 2] == pytest.approx(0.5 * math.cos(el[1]))


def test_ftg_through_the_slice_matches_ftg_on_the_same_2d_scan():
    from f1sim.learn.baselines import reactive
    az, el = _rotating()
    wall = lambda a: 1.2 + 0.8 * np.cos(a) ** 2                     # 앞뒤로 긴 방
    r3 = _room(az, el, wall=wall)
    lid = SimpleNamespace(per_frame=False, frame_k=0,
                          frame_table=lambda: (torch.as_tensor(az, dtype=torch.float32), torch.as_tensor(el, dtype=torch.float32)))
    inner = reactive.load_ftg()
    s = SL.SliceDriver(inner, lid, range_max=90.0)
    assert s.KIND == "ftg" and s.needs_speed and s.stateless and not hasattr(s, "command_env")
    a = s.adapt(r3)
    assert a.shape == (1, FAN_N)
    ang = np.linspace(-FAN_FOV / 2, FAN_FOV / 2, FAN_N)
    ref = reactive.load_ftg()
    ref.bind_scanner(n_beams=FAN_N, fov=FAN_FOV, range_max=10.0)
    r2 = np.minimum(wall(ang), 10.0)[None].astype(np.float32)
    v = np.array([2.0], np.float32)
    np.testing.assert_allclose(a, ref.adapt(r2), atol=5e-3)
    np.testing.assert_allclose(s.command(a, v), ref.command(ref.adapt(r2), v), atol=1e-2)
    assert s.describe()["scan_adapter"]["kind"] == "slice3d"


def test_install_only_for_a_3d_lidar_and_a_scan_baseline():
    from f1sim.learn.baselines import reactive
    az, el = _rotating(channels=4, cols=64)
    lid3 = SimpleNamespace(elevations=torch.as_tensor(el), per_frame=False, frame_k=0,
                           frame_table=lambda: (torch.as_tensor(az), torch.as_tensor(el)))
    env = lambda lid, drv: SimpleNamespace(sim=SimpleNamespace(lidar=lid), external_drivers={0: drv},
                                           cfg=SimpleNamespace(lidar=SimpleNamespace(range_max=40.0)))
    e = env(lid3, reactive.load_ftg())
    s = SL.install(e)
    assert s is not None and e.external_drivers[0] is s and SL.install(e) is None      # 두 번 감싸지 않음
    assert SL.install(env(SimpleNamespace(elevations=None), reactive.load_ftg())) is None   # 2D: 그대로
    planner = SimpleNamespace(command_env=lambda *a: None)
    assert SL.install(env(lid3, planner)) is None                                     # 계획기: 스캔을 안 읽음
    assert SL.install(env(lid3, SimpleNamespace(KIND="tinylidarnet"))) is None         # 학습된 망: 그대로


def test_check_driver_lets_ftg_run_a_3d_car_and_keeps_learned_drivers_refused(tmp_path, monkeypatch):
    import yaml
    from test_m6s3d import PART2, PART3, DRV2D          # 같은 폴더(pytest가 sys.path에 넣음)
    (tmp_path / "parts").mkdir()
    for fn, p in (("lidars.parts.yaml", PART2), ("lidars3d.parts.yaml", PART3)):
        (tmp_path / "parts" / fn).write_text(yaml.safe_dump({"schema": "tenth.parts/1", "parts": [p]}, allow_unicode=True))
    monkeypatch.setattr(C, "LIBRARY", str(tmp_path))
    root = str(tmp_path / "cars")
    C.ensure_default(root)
    d = C.get(C.save(C.default(root), {"lidar.model": "Test Livox"}, "3D 차", as_new=True, root=root)["id"], root)
    assert C.check_driver(d, FTG_DOC) == {"level": "adapt", "reasons": ["수평 단면 ±5 cm"]}
    learned = dict(DRV2D, kind="learned")
    assert C.check_driver(d, learned)["level"] == "no"
    # 학습된 드라이버가 방위로 읽는다고 적혀 있어도 3D 단면은 기준선만
    assert C.check_driver(d, {"kind": "learned", "requires": {"lidar": {"adapt": "angles"}}})["level"] == "no"
    assert C.check_driver(C.default(root), FTG_DOC) == {"level": "ok", "reasons": []}             # 2D 차: 그대로
    t = C.compat_table(d, [FTG_DOC, dict(learned, id="x")])
    assert t["ftg"]["level"] == "adapt" and t["x"]["level"] == "no"


def test_no_plan_for_a_direct_output_driver():
    q = Q.QualiSession.__new__(Q.QualiSession)
    plan = np.zeros((25, 3), np.float32)
    q.sends_plan = False
    assert q.plan_message({"plan": plan}) is None
    q.sends_plan = True
    assert q.plan_message({"plan": plan}).shape == (25, 3)


def test_points3_drops_no_return_beams_inside_range():
    """반환 없음 값(65.533 m)이 거리 한계(90 m) 안이면 last_valid가 걸러내지 못한다 -> 거리 배열로 뺀다"""
    n = 6
    pts = torch.arange(n * 3, dtype=torch.float32).reshape(1, n, 3)
    valid = torch.tensor([[True, True, True, True, False, True]])
    lid = SimpleNamespace(last_points=pts, last_valid=valid, frame_count=3)
    sim = SimpleNamespace(lidar=lid, P={"dropout_value": torch.tensor([65.533])},
                          cfg=SimpleNamespace(lidar=SimpleNamespace(range_max=90.0)))
    q = Q.QualiSession.__new__(Q.QualiSession)
    q.engine = SimpleNamespace(sim=sim)
    q._pts3_sent = -1
    rng = np.array([1.0, 65.533, 2.0, 65.533, 3.0, 4.0], np.float32)
    out = q.points3(rng)
    assert out["pts3"].shape == (3, 3) and out["pts3_new"]
    np.testing.assert_array_equal(out["pts3"][:, 0], [0.0, 6.0, 15.0])
    # 거리 한계가 반환 없음 값보다 짧은 기종(20 m 등)은 그대로(그 값은 이미 last_valid가 거름)
    sim.cfg.lidar.range_max = 20.0
    q2 = Q.QualiSession.__new__(Q.QualiSession)
    q2.engine = SimpleNamespace(sim=sim)
    q2._pts3_sent = -1
    assert q2.points3(rng)["pts3"].shape == (5, 3)


# ------------------------------------------------------------------ 차고 3D 그림: 실제 빔 표(server/lidar_preview.py)
@pytest.fixture
def lib3(tmp_path, monkeypatch):
    import yaml
    from test_m6s3d import PART2, PART3
    (tmp_path / "parts").mkdir()
    for fn, p in (("lidars.parts.yaml", PART2), ("lidars3d.parts.yaml", PART3)):
        (tmp_path / "parts" / fn).write_text(yaml.safe_dump({"schema": "tenth.parts/1", "parts": [p]}, allow_unicode=True))
    monkeypatch.setattr(C, "LIBRARY", str(tmp_path))
    root = str(tmp_path / "cars")
    C.ensure_default(root)
    return root


def test_garage_preview_is_the_parts_beam_table_in_a_round_room(lib3):
    from f1sim.server import lidar_preview as LP
    assert LP.preview(C.default(lib3)) is None                                  # 2D: 그림용 부채꼴 그대로
    doc, _ = C.apply_edits(C.default(lib3), {"lidar.model": "Test Livox"}, "x")
    pv = LP.preview(doc)
    assert pv["model"] == "Test Livox" and pv["frames"] == 10
    f, s = pv["fast"], pv["slow"]
    assert f.dtype == np.float32 and f.shape[1] == 3 and 0 < f.shape[0] <= LP.FAST_MAX and 0 < s.shape[0] <= LP.SLOW_MAX
    ov, _ = C.compose(doc)
    lp = C.apply_config(__import__("f1sim").Config(), ov).lidar
    o = np.array([lp.mount_x, lp.mount_y, lp.mount_z])
    rh = np.hypot(f[:, 0] - o[0], f[:, 1] - o[1])
    on_floor, on_wall = np.abs(f[:, 2]) < 1e-4, np.abs(rh - LP.ROOM_R) < 1e-3
    assert (on_floor | on_wall).all() and on_floor.any() and on_wall.any()        # 바닥 아니면 벽
    assert np.linalg.norm(f - o, axis=1).min() >= lp.range_min - 1e-6            # 사각(blind) 안은 점 없음
    a = np.arctan2(f[:, 1] - o[1], f[:, 0] - o[0])
    assert not (np.abs(a) > math.radians(136)).any()                             # 뒤 90° 몸체 가림
    assert f[:, 2].max() <= lp.mount_z + LP.ROOM_R * math.tan(lp.fov_v_max) + 1e-3


def test_garage_preview_matches_the_simulator_in_the_same_room(lib3):
    """같은 방을 시뮬레이터(코어 Lidar 추적, 잡음·바닥 스침 빠짐 포함)로 돌린 점과 빔마다 비교"""
    from f1sim import Config, Simulator, Track
    from f1sim.server import lidar_preview as LP
    doc, _ = C.apply_edits(C.default(lib3), {"lidar.model": "Test Livox"}, "x")
    ov, _ = C.compose(doc)
    cfg = C.apply_config(Config(), ov)
    cfg.rand.enabled = False
    lp = cfg.lidar
    res, half = 0.02, LP.ROOM_R + 0.6
    xs = np.arange(-half, half + 1e-9, res)
    gx, gy = np.meshgrid(xs + lp.mount_x, xs)
    tall = np.abs(np.hypot(gx - lp.mount_x, gy) - LP.ROOM_R - res) <= res
    tr = Track.from_occupancy(tall, res, (xs[0] + lp.mount_x, xs[0]), duct=np.zeros_like(tall), tall=tall, duct_height=0.2)
    sim = Simulator(tr, cfg, num_envs=1, device="cpu")
    sim.lidar.keep_points = True
    sim.reset(poses=torch.zeros(1, 3))
    r = sim.step(torch.zeros(1, 2))
    rng = r.scan[0].numpy()
    val = sim.lidar.last_valid[0].numpy() & (np.abs(rng - float(sim.P["dropout_value"][0])) > 1e-3)
    az, el = (x.numpy() for x in sim.lidar.frame_table())
    ana = LP.room_points(az, el, lp)
    o, d = LP.beam_dirs(az, el, lp)
    assert ana.shape[0] == pytest.approx(int(val.sum()), rel=0.06)               # 반환 수: 바닥 스침 빠짐만큼 차이
    pts = sim.lidar.last_points[0].numpy()[val]
    rh = np.hypot(pts[:, 0] - o[0], pts[:, 1] - o[1])
    err = np.minimum(np.abs(pts[:, 2]), np.abs(rh - LP.ROOM_R))                   # 시뮬 점도 바닥 아니면 벽
    assert np.median(err) < 0.03 and np.percentile(err, 95) < 0.08
