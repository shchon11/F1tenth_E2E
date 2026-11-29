"""M6-S 2단계: 3D LiDAR 빔 표(고도 채널·비반복 무늬), 높은 벽의 높이, 최소 거리 사각 -- 해석해와 비교.
기본 구성(2D UST-10LX, 고도 없음, 벽 무한)이 비트까지 그대로인지는 docs/pm/sim-m6-2026-11-29/tools/scan_regress.py가 따로 확인."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from f1sim import Config, Simulator, Track
from f1sim.lidar import HIT_GROUND, HIT_NONE, HIT_TALL, PathPattern, beam_table_3d
from f1sim.track import StaticProp

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
D = math.radians


def strip(wall_x=100.0, wall_h=math.inf, res=0.05, size=16.0, props=()):
    """바닥 + x = wall_x의 높은 벽(y 방향으로 길게, 높이 wall_h)"""
    n = int(size / res)
    xs = (np.arange(n) - n / 2) * res
    gx, _ = np.meshgrid(xs, xs)
    tall = np.abs(gx - wall_x) <= 0.1
    t = Track.from_occupancy(tall, res, (xs[0], xs[0]), duct=np.zeros_like(tall), tall=tall, duct_height=0.2,
                             wall_height=wall_h)
    t.props = tuple(props)
    return t


def make(track, device="cpu", B=1, **lidar):
    cfg = Config()
    cfg.rand.enabled = False
    cfg.sim.compile = False
    L = cfg.lidar
    L.motion_distortion = False
    L.noise_std = L.noise_std_rel = L.dropout_prob = L.spike_prob = 0.0
    L.floor_dropout = 0.0
    L.kind, L.pattern, L.fov, L.range_max = "3d", "rotating", 2 * math.pi, 30.0
    L.mount_x, L.mount_y, L.mount_z = 0.0, 0.0, 0.11
    for k, v in lidar.items():
        setattr(L, k, v)
    sim = Simulator(track, cfg, num_envs=B, device=device)
    sim.reset(poses=torch.zeros(B, 3))
    return sim


def true_scan(sim, att=(0.0, 0.0)):
    a = torch.tensor([list(att)], device=sim.device, dtype=torch.float32)
    _, r, typ = sim.lidar.scan(torch.zeros(1, 3, device=sim.device), None, sim.P, False, noisy=False, att=a)
    return r[0].cpu(), typ[0].cpu()


def beam(sim, az, el):
    """방위 az, 고도 el [rad]에 가장 가까운 빔 번호"""
    a, e = sim.lidar.angles.cpu(), sim.lidar.elevations.cpu()
    da = torch.remainder(a - az + math.pi, 2 * math.pi) - math.pi
    return int(torch.argmin(da.abs() * 10 + (e - el).abs()))


ELS = [-15.0, -10.0, -5.0, -2.0, 2.0, 5.0, 10.0, 15.0]


def test_rotating_table_layout():
    cfg = Config().lidar
    cfg.kind, cfg.channels, cfg.n_beams, cfg.fov = "3d", 4, 4 * 8, 2 * math.pi
    cfg.fov_v_min, cfg.fov_v_max = D(-15), D(15)
    t = beam_table_3d(cfg)
    assert t.n == 32 and t.pattern is None
    assert torch.allclose(t.el[:4], torch.tensor([D(-15), D(-5), D(5), D(15)]))      # 같은 방위의 채널이 이웃
    assert torch.equal(t.az[:4], t.az[:1].expand(4)) and float(t.az[4] - t.az[0]) == pytest.approx(2 * math.pi / 8)
    assert float(t.az[0]) == pytest.approx(-math.pi + math.pi / 8)                    # 칸 가운데(-π + ½ 칸)
    assert float(t.tf[0]) == pytest.approx(7 / 8) and float(t.tf[-1]) == 0.0            # 시각 = 방위 순
    cfg.elevations = (D(3), D(-1), D(0), D(1))                                         # 규격서 표가 있으면 그것(아래부터)
    assert torch.allclose(beam_table_3d(cfg).el[:4], torch.tensor([D(-1), D(0), D(1), D(3)]))
    cfg.n_beams = 30
    with pytest.raises(ValueError):
        beam_table_3d(cfg)


@pytest.mark.parametrize("device", DEVICES)
def test_floor_range_per_channel_with_roll_and_pitch(device):
    h = 0.11
    # range_max 6 m: 위로 가는 빔이 지도 끝(8 m, 밖 = 높은 것)에 닿기 전에 끝남
    sim = make(strip(), device, channels=len(ELS), elevations=tuple(D(e) for e in ELS), n_beams=len(ELS) * 360,
               range_max=6.0)
    r, typ = true_scan(sim)
    for e in ELS:
        i = beam(sim, 0.0, D(e))
        if e < 0:            # 바닥: 비스듬한 거리 h / sin|e|, 수평 거리 h / tan|e|
            assert typ[i] == HIT_GROUND
            assert float(r[i]) == pytest.approx(h / math.sin(D(-e)), abs=1e-3)
            assert float(r[i]) * math.cos(D(e)) == pytest.approx(h / math.tan(D(-e)), abs=1e-3)
        else:
            assert typ[i] == HIT_NONE
    th = D(4.0)                                                   # 앞이 숙임(+피치): 앞 빔은 |e| + θ로 바닥을 봄
    r, typ = true_scan(sim, (0.0, th))
    for e in (-10.0, -5.0, -2.0, 2.0):
        i = beam(sim, 0.0, D(e))
        assert typ[i] == HIT_GROUND
        assert float(r[i]) == pytest.approx(h * math.cos(th) / math.sin(th - D(e)), rel=2e-3)
    i = beam(sim, math.pi, D(-2.0))                               # 뒤쪽 빔은 들림: -2° + 4° = 위 2° -> 반환 없음
    assert typ[i] == HIT_NONE
    ph = D(4.0)                                                   # 오른쪽이 내려감(+롤): 오른쪽 빔은 |e| + φ
    r, typ = true_scan(sim, (ph, 0.0))
    for e in (-5.0, 2.0):
        i = beam(sim, -math.pi / 2, D(e))
        assert typ[i] == HIT_GROUND
        assert float(r[i]) == pytest.approx(h * math.cos(ph) / math.sin(ph - D(e)), rel=2e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_wall_height_stops_only_channels_below_it(device):
    H, wx, h = 0.5, 4.0, 0.11
    face = wx - 0.1
    for wall_h in (H, math.inf):
        sim = make(strip(wall_x=wx, wall_h=wall_h), device, channels=len(ELS), elevations=tuple(D(e) for e in ELS),
                   n_beams=len(ELS) * 360)
        assert sim.track.has_wall_h == math.isfinite(wall_h)
        r, typ = true_scan(sim)
        for e in ELS:
            if e < 0:
                continue
            i = beam(sim, 0.0, D(e))
            z_at_wall = h + face * math.tan(D(e))
            if z_at_wall < H - 0.03 or not math.isfinite(wall_h):
                assert typ[i] == HIT_TALL, (e, wall_h)
                assert float(r[i]) == pytest.approx(face / math.cos(D(e)), abs=0.06)
            elif z_at_wall > H + 0.03:
                assert typ[i] == HIT_NONE, (e, wall_h)           # 벽 위로 넘어감(천장 없음)
    # 높이를 나중에 바꿔도(TrackTensors.set_wall_height) 같은 결과
    sim = make(strip(wall_x=wx), device, channels=len(ELS), elevations=tuple(D(e) for e in ELS), n_beams=len(ELS) * 360)
    sim.track.set_wall_height(H)
    r, typ = true_scan(sim)
    assert typ[beam(sim, 0.0, D(15.0))] == HIT_NONE and typ[beam(sim, 0.0, D(2.0))] == HIT_TALL


@pytest.mark.parametrize("device", DEVICES)
def test_box_seen_above_the_2d_plane(device):
    box = StaticProp("cardboard_box", 2.0, 0.0, dims=(("height", 0.30),))
    sim = make(strip(wall_x=6.0, props=(box,)), device, channels=len(ELS), elevations=tuple(D(e) for e in ELS),
               n_beams=len(ELS) * 360)
    r, typ = true_scan(sim)
    hits = {}
    for e in ELS:
        i = beam(sim, 0.0, D(e))
        hits[e] = (int(typ[i]), float(r[i]))
    near = lambda e: hits[e][0] == HIT_TALL and 1.7 < hits[e][1] < 2.0
    assert near(2.0) and near(5.0)                     # 2D 평면(0.11 m) 위: 0.11 + 1.8 tan5° = 0.27 m < 0.30
    assert hits[10.0][0] == HIT_TALL and hits[10.0][1] > 5.0   # 0.11 + 1.8 tan10° = 0.43 m: 상자 위로 -> 6 m 벽
    assert hits[-2.0][0] == HIT_TALL and hits[-2.0][1] < 2.0   # 상자 아래쪽 면(바닥 전에)


@pytest.mark.parametrize("device", DEVICES)
def test_blind_zone_vs_clamp(device):
    kw = dict(channels=2, elevations=(D(-1.0), D(1.0)), n_beams=2 * 360, range_min=0.5, range_max=5.0)
    for mode in ("clamp", "blind"):
        sim = make(strip(wall_x=0.35), device, min_mode=mode, **kw)
        r = sim.lidar.scan(torch.zeros(1, 3, device=sim.device), None, sim.P, False, True,
                           att=torch.zeros(1, 2, device=sim.device))[0][0].cpu()
        i = beam(sim, 0.0, D(1.0))
        if mode == "clamp":
            assert not sim.lidar.blind and float(r[i]) == pytest.approx(0.5)
        else:
            assert sim.lidar.blind and float(r[i]) == pytest.approx(sim.cfg.lidar.dropout_value)
        j = beam(sim, math.pi, D(1.0))                 # 뒤쪽(벽 없음): 어느 쪽이든 반환 없음
        assert float(r[j]) == pytest.approx(sim.cfg.lidar.dropout_value)


def _coverage(tables, el_lo, el_hi, cell_deg=0.5):
    s_lo, s_hi = math.sin(el_lo), math.sin(el_hi)
    W, H = int(360 / cell_deg), int(round((s_hi - s_lo) / math.radians(cell_deg)))
    seen = torch.zeros(H * W, dtype=torch.bool)
    out = []
    for az, el in tables:
        az, el = az.cpu().double(), el.cpu().double()
        c = ((az + math.pi) / (2 * math.pi) * W).long().clamp(0, W - 1)
        rr = ((torch.sin(el) - s_lo) / (s_hi - s_lo) * H).long().clamp(0, H - 1)
        seen[rr * W + c] = True
        out.append(float(seen.float().mean()))
    return out


def test_livox_table_changes_per_frame_and_coverage_grows():
    lo, hi = D(-7.0), D(52.0)
    sim = make(strip(wall_x=4.0), "cpu", pattern="livox", channels=4, n_beams=20000, fov_v_min=lo, fov_v_max=hi,
               rate=10.0, sensor_clock=True, min_mode="blind", range_min=0.1)
    assert sim.lidar.per_frame and sim.lidar.n == 20000
    tables, prev = [], None
    for step in range(39):                                        # 첫 프레임 + 박자 9번(4 제어 스텝마다) = 1 s
        r = sim.step(torch.zeros(1, 2))
        az, el = sim.lidar.frame_table()
        if prev is None or not torch.equal(az, prev):
            tables.append((az.clone(), el.clone()))
            prev = az.clone()
        assert r.scan.shape == (1, 20000)
    assert len(tables) == 10                                      # 박자마다 새 표, 사이에는 그대로
    assert all(not torch.equal(tables[i][0], tables[i + 1][0]) for i in range(9))
    assert float(torch.stack([t[1] for t in tables]).min()) >= lo - 1e-5
    assert float(torch.stack([t[1] for t in tables]).max()) <= hi + 1e-5
    cov = _coverage(tables, lo, hi)
    assert all(b > a for a, b in zip(cov, cov[1:]))               # 1 s 동안 덮임이 계속 자람
    assert 0.15 < cov[0] < 0.35 and 0.55 < cov[4] < 0.85 and cov[9] > 0.85, cov
    p = PathPattern("livox", 20000, 2 * math.pi, lo, hi, 4)       # 같은 프레임 번호는 같은 표(재현됨)
    assert torch.equal(p.table(7)[0], p.table(7)[0]) and not torch.equal(p.table(7)[0], p.table(8)[0])


def test_warmup_rewinds_the_pattern_frame():
    sim = make(strip(wall_x=4.0), "cpu", pattern="livox", channels=4, n_beams=2000, fov_v_min=D(-7), fov_v_max=D(52))
    k0, az0 = sim.lidar.frame_k, sim.lidar.angles.clone()
    sim.warmup()
    assert sim.lidar.frame_k == k0 and torch.equal(sim.lidar.angles, az0)


def test_default_2d_has_no_table():
    cfg = Config()
    cfg.rand.enabled = False
    sim = Simulator(strip(), cfg, num_envs=1, device="cpu")
    assert sim.lidar.elevations is None and sim.lidar.frame_table() is None and not sim.lidar.per_frame
    assert not sim.lidar.blind and not sim.track.has_wall_h


def test_range_image_from_a_real_3d_scan():
    """scan3d.project가 시뮬레이터의 진짜 3D 스캔으로 거리 영상을 만듦: 16채널 x 360 = 학습 축약 격자 16x360과 한 칸에 빔 하나"""
    from f1sim.learn import scan3d as S3
    g = S3.PRESETS["16x360"]
    els = [D(-15.0 + 2.0 * c) for c in range(16)]
    sim = make(strip(wall_x=4.0, wall_h=0.6), "cpu", channels=16, elevations=tuple(els), n_beams=16 * 360,
               noise_std=0.0, range_max=10.0)
    r = sim.step(torch.zeros(1, 2))
    env = SimpleNamespace(sim=sim, last_result=r)
    az, el = S3.sensor_beam_table(env)                            # 학습 쪽 연결점이 그대로 찾음
    assert az.shape == el.shape == (16 * 360,)
    proj = S3.RangeProjector(az, el, g)
    assert proj.src is not None                                   # 회전형 16 x 360 = 격자 16x360: 칸마다 빔 하나(모으기)
    img = S3.project(az, el, r.scan.float(), g)
    assert img.shape == (1, 16, 360, 2) and torch.equal(proj(r.scan.float()), img)
    assert bool((img[..., 1] == 1).all())
    rng = img[0, :, :, 0] * g.r_max                               # [m]
    col_az = g.col_az()
    z = sim.P["mount_z"][0].item()

    def col(row, a):                                              # a에 가장 가까운, 빔이 든 칸
        d = (torch.remainder(col_az - a + math.pi, 2 * math.pi) - math.pi).abs()
        d = torch.where(img[0, row, :, 1] > 0, d, torch.full_like(d, 9.0))
        return int(torch.argmin(d))
    for row in range(8):                                          # 아래 행(-15..-1°): 바닥 h / sin|e|, 방향과 상관없이
        e = -els[row]
        assert float(rng[row, col(row, math.pi)]) == pytest.approx(z / math.sin(e), abs=0.02)
    face = 4.0 - 0.1
    for row in range(8, 16):                                      # 위 행(1..15°), 앞: 0.6 m 벽까지는 면, 그 위는 반환 없음(1)
        e = els[row]
        zw = z + face * math.tan(e)
        c = col(row, 0.0)
        if zw < 0.55:
            assert float(rng[row, c]) == pytest.approx(face / math.cos(e), abs=0.06)
        elif zw > 0.65:
            assert float(img[0, row, c, 0]) == 1.0
        assert float(img[0, row, col(row, math.pi), 0]) == 1.0    # 뒤(벽 없음) 위로: 반환 없음
