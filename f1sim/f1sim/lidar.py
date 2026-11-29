"""Batched 2D LiDAR (Hokuyo UST-10LX class) with 3D beam geometry.

The scan plane follows the sprung body: roll/pitch (from the suspension model) and the
mounting misalignment tilt every beam, so beams hit the floor a few metres ahead under
braking, or pass over the duct hoses on the inside of a corner and return objects outside
the track. Ranges are the true 3D beam lengths, as the sensor reports them.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import torch

from .track import TrackTensors
from .lidar_triton import HAVE_TRITON, car_mesh_hits_triton, trace3d_triton
from .prop_math import ray_prisms_hits
from .prop_triton import prism_hits_triton

HIT_NONE, HIT_DUCT, HIT_TALL, HIT_GROUND, HIT_CAR = 0, 1, 2, 3, 4


_CAR_SLICES = {}
_CAR_MESH_TABLES = {}
_GATHERED_RAY_LIMIT = 4096
#: CUDA mesh beams go to the Triton kernel (`lidar_triton.car_mesh_hits_triton`). Off -- no Triton,
#: or a test switching it -- they take the eager gathered tiles below, which stay the reference.
MESH_TRITON = HAVE_TRITON
#: CUDA prop sections go to the Triton kernel (`prop_triton.prism_hits_triton`): the eager
#: `ray_prisms_hits` bit for bit where measured (sm_89, sm_120), within float32 rounding anywhere
#: (tests/test_prop_triton.py). Off -- no Triton, or a test switching it -- they take `Lidar._prisms`.
PROP_TRITON = HAVE_TRITON


def car_slices(device):
    """Outlines of the F1TENTH car mesh (assets/f1tenth_car.glb) at 1 cm height steps, in the car's
    CoG frame: z (L,), segments (L, S, 4) x0 y0 x1 y1, valid (L, S). Built by
    scripts/slice_car_mesh.py from the same model the viewer draws, so what the LiDAR hits is what
    is on screen -- the hand-placed part boxes read 0.60 m long from a rear quarter where the real
    car (competition bags) reads 0.33 m."""
    key = str(device)
    if key not in _CAR_SLICES:
        import os
        import numpy as np
        d = np.load(os.path.join(os.path.dirname(__file__), "assets", "f1tenth_car_slices.npz"))
        _CAR_SLICES[key] = (torch.as_tensor(d["z"], device=device), torch.as_tensor(d["segs"], device=device),
                            torch.as_tensor(d["valid"], device=device))
    return _CAR_SLICES[key]


def _car_mesh_tables(device):
    """The outlines as the Triton kernel reads them, built once per device from `car_slices`:
    x0, y0, x1, y1 planes (L, S), valid (L, S) uint8, count (L,) int32 = index of the level's last
    valid segment + 1 (the kernel's loop bound; `valid` still masks inside it), and three float32
    scalars: z0, inv_dz = fl(1 / dz) -- what torch's CUDA `x / dz` multiplies by when dz is a Python
    scalar, so the levels round from the same numbers -- and r_bound >= the largest valid endpoint
    radius, for the kernel's early-out."""
    key = str(device)
    if key not in _CAR_MESH_TABLES:
        z, segs, valid = car_slices("cpu")
        L, S, _ = segs.shape
        dz = z[1] - z[0]                                                     # float32, as `_ray_slices_hits_gathered`
        inv_dz = float(torch.ones((), dtype=torch.float32) / dz)             # IEEE float32 reciprocal
        idx = torch.arange(1, S + 1, dtype=torch.int32).expand(L, S)
        count = torch.where(valid, idx, torch.zeros_like(idx)).amax(1).to(torch.int32)
        ends = torch.cat([segs[..., 0:2], segs[..., 2:4]], 1).double()       # (L, 2S, 2)
        r = ends.norm(dim=-1)[torch.cat([valid, valid], 1)]
        r_bound = (float(r.max()) if r.numel() else 0.0) * (1.0 + 1e-6) + 1e-6
        planes = [segs[..., j].contiguous().to(device) for j in range(4)]
        _CAR_MESH_TABLES[key] = (*planes, valid.to(torch.uint8).contiguous().to(device), count.to(device),
                                 float(z[0]), inv_dz, r_bound)
    return _CAR_MESH_TABLES[key]


def ray_slices_hits(origin: torch.Tensor, dh: torch.Tensor, k: torch.Tensor, poses: torch.Tensor,
                    scale: torch.Tensor, chunk: int = 32):
    """Intersect car outlines: the Triton kernel on CUDA, else bounded gathered CUDA tiles.

    The kernel computes what `_ray_slices_hits_gathered` does, bit for bit where measured (sm_89,
    sm_120) and within float32 rounding anywhere (`lidar_triton`, tests/test_car_mesh_triton.py).
    Without Triton, the exact gathered helper is efficient for a
    few thousand rays, but its per-ray segment gather must stay bounded. CUDA batches are therefore
    tiled over beams (and over batch rows when a batch itself is larger than the limit); CPU keeps
    the streamed implementation.
    """
    if (k.is_cuda and MESH_TRITON
            and all(t.dtype == torch.float32 for t in (origin, dh, k, poses, scale))):
        return car_mesh_hits_triton(origin, dh, k, poses, scale, _car_mesh_tables(k.device))
    if k.is_cuda and k.numel() <= _GATHERED_RAY_LIMIT:
        return _ray_slices_hits_gathered(origin, dh, k, poses, scale)
    if k.is_cuda:
        return _ray_slices_hits_tiled(origin, dh, k, poses, scale)
    return _ray_slices_hits_streamed(origin, dh, k, poses, scale, chunk)


def _ray_slices_hits_gathered(origin, dh, k, poses, scale):
    # Height spacing is immutable asset metadata. Reading it on the CPU avoids
    # synchronizing CUDA for two Python scalars on every scan.
    z_cpu, _, _ = car_slices("cpu")
    _, segs, valid = car_slices(k.device)
    dz, z0 = float(z_cpu[1] - z_cpu[0]), float(z_cpu[0])
    levels = segs.shape[0]
    best = torch.full_like(k, float("inf"))
    slen = torch.sqrt(1.0 + k * k)
    for c in range(poses.shape[1]):
        px, py, pyaw = poses[:, c, 0:1], poses[:, c, 1:2], poses[:, c, 2:3]
        cy, sy = torch.cos(pyaw), torch.sin(pyaw)
        ox, oy = origin[..., 0] - px, origin[..., 1] - py
        lx, ly = ox * cy + oy * sy, -ox * sy + oy * cy
        dx, dy = dh[..., 0] * cy + dh[..., 1] * sy, -dh[..., 0] * sy + dh[..., 1] * cy
        t_c = (-lx * dx - ly * dy).clamp_min(0.0)
        lvl = ((origin[..., 2] + k * t_c - z0) / dz).round().long()
        in_band = (lvl >= 0) & (lvl < levels)
        safe_lvl = lvl.clamp(0, levels - 1)
        sg = segs[safe_lvl]
        sc = scale[:, c, None, None]
        ax, ay = sg[..., 0] * sc, sg[..., 1] * sc
        bx, by = sg[..., 2] * sc, sg[..., 3] * sc
        ex, ey = bx - ax, by - ay
        den = dx[..., None] * ey - dy[..., None] * ex
        den = torch.where(den.abs() < 1e-9, torch.full_like(den, 1e-9), den)
        wx, wy = ax - lx[..., None], ay - ly[..., None]
        t = (wx * ey - wy * ex) / den
        u = (wx * dy[..., None] - wy * dx[..., None]) / den
        ok = (t > 0.0) & (u >= 0.0) & (u <= 1.0) & in_band[..., None] & valid[safe_lvl]
        t_best = torch.where(ok, t, torch.full_like(t, float("inf"))).min(-1).values
        best = torch.minimum(best, t_best * slen)
    return best, torch.isfinite(best)


def _ray_slices_hits_tiled(origin: torch.Tensor, dh: torch.Tensor, k: torch.Tensor,
                            poses: torch.Tensor, scale: torch.Tensor):
    """Run the exact gathered implementation in bounded CUDA tiles.

    For normal training batches (``B <= 4096``), only beams are tiled so every environment
    remains in one helper call. If ``B`` is larger, batch rows are tiled too; each helper call
    still contains at most ``_GATHERED_RAY_LIMIT`` rays and receives matching car rows.
    """
    B, N = k.shape
    if B == 0 or N == 0:
        return torch.full_like(k, float("inf")), torch.zeros_like(k, dtype=torch.bool)

    if B <= _GATHERED_RAY_LIMIT:
        b_tile = B
        n_tile = max(1, _GATHERED_RAY_LIMIT // B)
    else:
        b_tile = max(1, _GATHERED_RAY_LIMIT // min(N, _GATHERED_RAY_LIMIT))
        n_tile = max(1, min(N, _GATHERED_RAY_LIMIT // b_tile))

    ranges_by_batch = []
    hits_by_batch = []
    for b0 in range(0, B, b_tile):
        b1 = min(B, b0 + b_tile)
        ranges_by_beam = []
        hits_by_beam = []
        for n0 in range(0, N, n_tile):
            n1 = min(N, n0 + n_tile)
            r, h = _ray_slices_hits_gathered(
                origin[b0:b1, n0:n1], dh[b0:b1, n0:n1], k[b0:b1, n0:n1],
                poses[b0:b1], scale[b0:b1])
            ranges_by_beam.append(r)
            hits_by_beam.append(h)
        ranges_by_batch.append(torch.cat(ranges_by_beam, dim=1))
        hits_by_batch.append(torch.cat(hits_by_beam, dim=1))
    return torch.cat(ranges_by_batch, dim=0), torch.cat(hits_by_batch, dim=0)


def _ray_slices_hits_original_streamed(origin: torch.Tensor, dh: torch.Tensor, k: torch.Tensor,
                             poses: torch.Tensor, scale: torch.Tensor, chunk: int = 32):
    """Beams against the car mesh outlines. origin (B,N,3), dh (B,N,2), k (B,N); poses (B,C,3) x, y,
    yaw of each car in view; scale (B,C) build size. Returns (3D range (B,N), hit (B,N)).

    The outline used for a beam is the one at the height the beam has where it reaches the car's
    centre, so a tilted scan plane sees the wheels low and the LiDAR tower high, as a level one at
    11 cm sees wheels and chassis side by side. Segments are streamed in chunks against every beam
    with a level mask -- gathering each beam's own outline would build a (B, N, S, 4) tensor, 4.5 GB
    at training batch size -- and the loop has no data-dependent branches, so it captures into the
    simulator's CUDA graph like the box path does."""
    z_lv, segs, valid = car_slices(k.device)
    B, N = k.shape; L, S, _ = segs.shape
    dz = float(z_lv[1] - z_lv[0]); z0 = float(z_lv[0])
    best = torch.full((B, N), float("inf"), device=k.device); hit = torch.zeros(B, N, dtype=torch.bool, device=k.device)
    slen = torch.sqrt(1.0 + k * k)
    for c in range(poses.shape[1]):
        px, py, pyaw = poses[:, c, 0:1], poses[:, c, 1:2], poses[:, c, 2:3]
        cy, sy = torch.cos(pyaw), torch.sin(pyaw)
        ox, oy = origin[..., 0] - px, origin[..., 1] - py
        lx, ly = ox * cy + oy * sy, -ox * sy + oy * cy                       # ray origin in the car frame
        dx, dy = dh[..., 0] * cy + dh[..., 1] * sy, -dh[..., 0] * sy + dh[..., 1] * cy
        t_c = (-lx * dx - ly * dy).clamp_min(0.0)                            # along-ray distance to the car centre
        z_c = origin[..., 2] + k * t_c
        lvl = ((z_c - z0) / dz).round().long()
        in_band = (lvl >= 0) & (lvl < L)
        sc_ = scale[:, c, None]                                              # (B,1)
        t_best = torch.full((B, N), float("inf"), device=k.device)
        for l in range(L):
            n_l = int(valid[l].sum())
            if n_l == 0:
                continue
            on_level = in_band & (lvl == l)
            for s0 in range(0, n_l, chunk):
                sg = segs[l, s0:s0 + chunk]                                  # (S',4), same for every beam
                ax, ay = sg[None, None, :, 0] * sc_[..., None], sg[None, None, :, 1] * sc_[..., None]
                bx, by = sg[None, None, :, 2] * sc_[..., None], sg[None, None, :, 3] * sc_[..., None]
                ex, ey = bx - ax, by - ay
                den = dx[..., None] * ey - dy[..., None] * ex
                den = torch.where(den.abs() < 1e-9, torch.full_like(den, 1e-9), den)
                wx, wy = ax - lx[..., None], ay - ly[..., None]
                t = (wx * ey - wy * ex) / den
                u = (wx * dy[..., None] - wy * dx[..., None]) / den
                ok = (t > 0.0) & (u >= 0.0) & (u <= 1.0) & on_level[..., None]
                t = torch.where(ok, t, torch.full_like(t, float("inf"))).min(-1).values
                t_best = torch.minimum(t_best, t)
        r = t_best * slen
        closer = torch.isfinite(t_best) & (r < best)
        best = torch.where(closer, r, best); hit = hit | torch.isfinite(t_best)
    return best, hit


def _ray_slices_hits_streamed(origin: torch.Tensor, dh: torch.Tensor, k: torch.Tensor,
                              poses: torch.Tensor, scale: torch.Tensor, chunk: int = 32):
    """Compatibility entry point for the unchanged streamed mesh oracle."""
    return _ray_slices_hits_original_streamed(origin, dh, k, poses, scale, chunk)


def ray_box_hits(origin: torch.Tensor, dh: torch.Tensor, k: torch.Tensor, boxes: torch.Tensor, dims: torch.Tensor,
                 zrange: Optional[torch.Tensor] = None):
    """Oriented boxes (other cars, their rear detection boxes). origin (B,N,3), dh (B,N,2) unit
    horizontal, k (B,N) dz/ds; boxes (B,C,3) x, y, yaw of the C boxes each env can see; dims (B,C,3)
    length, width, height; zrange (B,C,2) bottom/top above the floor (default 0..height). Returns
    (3D range to the nearest box (B,N), hit (B,N) bool). A beam above the top or below the bottom
    where it reaches the box passes it (tilted scan planes)."""
    B, N = k.shape
    best = torch.full((B, N), float("inf"), device=k.device); hit = torch.zeros(B, N, dtype=torch.bool, device=k.device)
    slen = torch.sqrt(1.0 + k * k)
    eps = 1e-9
    for c in range(boxes.shape[1]):
        bx, by, byaw = boxes[:, c, 0:1], boxes[:, c, 1:2], boxes[:, c, 2:3]
        hl, hw = 0.5 * dims[:, c, 0:1], 0.5 * dims[:, c, 1:2]
        z_lo, z_hi = (torch.zeros_like(hl), dims[:, c, 2:3]) if zrange is None else (zrange[:, c, 0:1], zrange[:, c, 1:2])
        cy, sy = torch.cos(byaw), torch.sin(byaw)
        ox, oy = origin[..., 0] - bx, origin[..., 1] - by
        lx, ly = ox * cy + oy * sy, -ox * sy + oy * cy                       # ray origin in the box frame
        dx, dy = dh[..., 0] * cy + dh[..., 1] * sy, -dh[..., 0] * sy + dh[..., 1] * cy
        idx_ = 1.0 / torch.where(dx.abs() < eps, torch.full_like(dx, eps), dx)
        idy_ = 1.0 / torch.where(dy.abs() < eps, torch.full_like(dy, eps), dy)
        tx1, tx2 = (-hl - lx) * idx_, (hl - lx) * idx_
        ty1, ty2 = (-hw - ly) * idy_, (hw - ly) * idy_
        t_in = torch.maximum(torch.minimum(tx1, tx2), torch.minimum(ty1, ty2))
        t_out = torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2))
        z_in = origin[..., 2] + k * t_in
        ok = (t_out >= t_in) & (t_in > 0.0) & (z_in >= z_lo) & (z_in <= z_hi)
        r = t_in * slen
        closer = ok & (r < best)
        best = torch.where(closer, r, best); hit = hit | ok
    return best, hit


def scan_schedule(rate: float, control_dt: float, max_cycle: int = 4000) -> Tuple[List[Optional[float]], int]:
    """(M6-S) Where a free-running scanner's frames end inside the control steps: `(ends, cycle)`, `ends[p]` = seconds
    before the end of cycle step `p` at which a frame's last beam fires, None when no frame ends in that step (at most
    one does: the scanner is not faster than the control loop), and `cycle` = control steps after which the two clocks
    realign. 10 Hz on 40 Hz: [None, None, None, 0.0], 4. 15 Hz: 8 steps, three frames, ends between steps."""
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"lidar rate must be a positive, finite frequency; got {rate!r}")
    if rate * control_dt > 1.0 + 1e-9:
        raise ValueError(f"lidar rate {rate:g} Hz is faster than the {1 / control_dt:g} Hz control loop")
    ratio = Fraction(rate * control_dt).limit_denominator(max_cycle)
    cycle, per = ratio.denominator, ratio.numerator
    ends: List[Optional[float]] = [None] * cycle
    for j in range(per):
        t = (j + 1) * cycle * control_dt / per                       # frame end, cycle-relative (exact in the cycle)
        p = max(0, math.ceil(t / control_dt - 1e-9) - 1)
        ends[p] = max(0.0, (p + 1) * control_dt - t)
    return ends, cycle


# ---------------------------------------------------------------------------------------------- 3D 빔 표 (M6-S 2단계)
# 빔 표 = 빔마다 (방위 az, 고도 el, 프레임 안 발사 시각 tf). 각도는 스캐너 좌표(방위 0 = 앞, + 왼쪽; 고도 0 = 수평, + 위).
# tf = 프레임 끝(스캔 시각)보다 앞선 정도, 프레임 주기의 비율(마지막 빔 0) -- 2D `Lidar.time_frac`과 같은 뜻.
def _tri(x: torch.Tensor) -> torch.Tensor:
    """주기 1의 삼각파 0 -> 1 -> 0"""
    f = torch.remainder(x, 1.0)
    return 1.0 - (2.0 * f - 1.0).abs()


def _azimuths(n_az: int, fov: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """(방위 (A,), tf (A,)): 360°면 2π/A 간격(같은 방향 두 번 없음), 칸 가운데 -π + (j + ½)·2π/A -- 거리 영상 격자
    (`learn.scan3d.RangeGrid`, 칸 가운데가 같은 자리)와 칸마다 빔 하나로 맞음(방위 0점은 기종마다 임의라 어느 쪽이든 물리는 같음;
    2D 360°는 -π + j·2π/A 그대로). 360° 아니면 2D처럼 양 끝 포함"""
    j = torch.arange(n_az, dtype=torch.float64)
    if fov >= 2 * math.pi - 1e-6:
        return -math.pi + (2 * math.pi / n_az) * (j + 0.5), (n_az - 1 - j) / n_az
    if n_az == 1:
        return torch.zeros(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64)
    return -fov / 2 + fov * j / (n_az - 1), (fov / (2 * math.pi)) * (1.0 - j / (n_az - 1))


def channel_elevations(lp) -> List[float]:
    """회전형의 채널 고도[rad], 아래부터: 규격서 표(`elevations`)가 있으면 그것, 없으면 fov_v_min..fov_v_max를 고르게"""
    if tuple(getattr(lp, "elevations", ()) or ()):
        return sorted(float(e) for e in lp.elevations)
    c = max(1, int(lp.channels))
    lo, hi = float(lp.fov_v_min), float(lp.fov_v_max)
    return [0.5 * (lo + hi)] if c == 1 else [lo + (hi - lo) * i / (c - 1) for i in range(c)]


class PathPattern:
    """비반복(Livox)·거울(Unitree) 주사: 프레임 k마다 다른 빔 표. 레이저 L개가 한 프레임 동안 경로를 그림:
      방위 -- 360° 센서는 한 프레임에 한 바퀴(레이저끼리 360/L° 떨어짐), 좁은 시야는 삼각파로 오감(Lissajous),
      고도 -- sin(고도)가 삼각파로 아래 끝 <-> 위 끝을 `lines`번 가로지름(sin으로 고르게 = 넓이로 고르게 덮음).
    **근사**(규격서에 기구가 안 나옴): Mid-360 설명서(Livox-Mid-360_UserManual_CHS_v1.2 p.5·p.22)가 주는 것은 시야
    360° x -7~52°, 200,000점/s, 10 Hz, '0.1 s 덮임 = 32선 회전형 수준, 0.5 s 약 70 %'뿐. 레이저 수(4)·경로 모양은 가정.
      livox  -- 프레임마다 경로의 시작 위상(방위·고도)을 k에서 정해진 의사난수로 바꿈 -> 프레임끼리 겹침이 무작위처럼 되어
                덮임이 1 - (1 - c1)^k 꼴로 자람(기본 60번, 0.5° 칸(넓이 같게)에서 1장 25 %, 5장 67 %, 10장 93 %: 설명서 문구, Mid-40 제품
                페이지 20/68/93 %와 같은 꼴). 실제 경로는 프레임 경계에서 끊기지 않음 -- 이 점이 근사.
      mirror -- 경로가 시간으로 이어짐(Unitree L1/L2: 머리 한 바퀴 = 한 프레임, 거울 세로 주사 f_v): 위상 = k x lines.
    점은 레이저마다 시간에 고르게(i = j x L + l, j = 시각 순번), tf = (M - 1 - j) / M, M = N / L."""

    def __init__(self, kind: str, n: int, fov_h: float, el_lo: float, el_hi: float, lasers: int = 4,
                 lines: float = 0.0, seed: int = 0):
        if kind not in ("livox", "mirror"):
            raise ValueError(f"lidar pattern {kind!r}: 'livox' | 'mirror' (or 'rotating')")
        if not el_hi > el_lo:
            raise ValueError("lidar pattern: fov_v_max must be above fov_v_min")
        self.kind, self.n, self.fov_h = kind, int(n), float(fov_h)
        self.lasers = max(1, int(lasers))
        self.M = -(-self.n // self.lasers)                              # 레이저 하나의 점 수(마지막 줄은 잘림)
        self.s_lo, self.s_hi = math.sin(el_lo), math.sin(el_hi)
        self.lines = float(lines) if lines and lines > 0 else (60.0 if kind == "livox" else 16.0)
        self.full = self.fov_h >= 2 * math.pi - 1e-6
        self.seed = int(seed)

    def _phase(self, k: int) -> Tuple[float, float]:
        if self.kind == "mirror":
            return 0.0, (k * self.lines * 0.5) % 1.0
        x = (k * 0x9E3779B1 + self.seed * 0x85EBCA77 + 0x165667B1) & 0xFFFFFFFF   # k마다 정해진 의사난수(재현됨)
        y = (x * 0xC2B2AE3D + 0x27D4EB2F) & 0xFFFFFFFF
        return x / 2 ** 32, y / 2 ** 32

    def table(self, k: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """프레임 k의 (az, el, tf), 각 (N,) float32 CPU"""
        pa, pe = self._phase(int(k))
        L, M = self.lasers, self.M
        j = torch.arange(M, dtype=torch.float64)[:, None]
        l = torch.arange(L, dtype=torch.float64)[None, :]
        t = j / M                                                         # 프레임 안 시각 0..1
        if self.full:
            az = torch.remainder(2 * math.pi * (t + pa) + 2 * math.pi * l / L + math.pi, 2 * math.pi) - math.pi
        else:                                       # 좁은 시야: 방위도 삼각파(세로와 어긋난 빈도 = 황금비)
            az = -self.fov_h / 2 + self.fov_h * _tri(0.5 * self.lines * 0.6180339887 * t + l / L * 0.5 + pa)
        u = _tri(0.5 * self.lines * t + l / L * 0.5 + pe)
        el = torch.asin(self.s_lo + u * (self.s_hi - self.s_lo))
        tf = ((M - 1 - j) / M).expand(M, L)
        f = lambda x: x.reshape(-1)[: self.n].float()
        return f(az), f(el), f(tf)


class BeamTable3D:
    """3D 빔 표: 회전형은 고정 표 az, el, tf (N,); 비반복·거울은 `pattern`(프레임마다 `PathPattern.table`)"""

    def __init__(self, az, el, tf, pattern: Optional[PathPattern] = None):
        self.az, self.el, self.tf, self.pattern = az, el, tf, pattern
        self.n = int(az.numel())


def beam_table_3d(lp) -> BeamTable3D:
    """`LidarParams`(kind "3d") -> 빔 표. rotating: 빔 i = 방위 칸 j x 채널 수 + 채널 c(같은 방위의 채널이 이웃, 시각 = 방위 순),
    n_beams = 채널 x 방위 칸(나누어떨어져야 함). livox·mirror: n_beams = 한 프레임 점 수(points/s / rate)."""
    n = int(lp.n_beams)
    pat = str(getattr(lp, "pattern", "rotating") or "rotating")
    if pat == "rotating":
        el = channel_elevations(lp)
        C = len(el)
        if n % C:
            raise ValueError(f"3D lidar: n_beams {n} is not channels {C} x azimuth steps")
        az1, tf1 = _azimuths(n // C, float(lp.fov))
        e = torch.tensor(el, dtype=torch.float64)
        return BeamTable3D(az1.repeat_interleave(C).float(), e.repeat(n // C).float(), tf1.repeat_interleave(C).float())
    p = PathPattern(pat, n, float(lp.fov), float(lp.fov_v_min), float(lp.fov_v_max), int(lp.channels),
                    float(getattr(lp, "scan_lines", 0.0) or 0.0))
    az, el, tf = p.table(0)
    return BeamTable3D(az, el, tf, p)


class Lidar:
    def __init__(self, track: TrackTensors, n_beams: int, fov: float, device, max_iters: int = 64, post_mode: str = "default",
                 compile: bool = True, occlusion=(), table3d: Optional[BeamTable3D] = None):
        self.track = track
        self.n = n_beams if table3d is None else table3d.n
        self.fov = fov
        self.device = torch.device(device)
        self.max_iters = max_iters
        self.post_mode = post_mode
        self._post_fast = self._post
        if post_mode == "reduce-overhead" and self.device.type == "cuda":
            try:
                self._post_fast = torch.compile(self._post, dynamic=False, mode="reduce-overhead")
            except Exception:
                self._post_fast = self._post
        # (M6-S) a 360 deg scanner: n beams 2 pi / n apart, the last one short of the first (no direction twice)
        self.full = fov >= 2 * math.pi - 1e-6
        if self.full:
            self.angles = -math.pi + (2 * math.pi / n_beams) * torch.arange(n_beams, device=self.device, dtype=torch.float32)
            self.time_frac = (n_beams - 1 - torch.arange(n_beams, device=self.device, dtype=torch.float32)) / n_beams
        else:
            self.angles = torch.linspace(-fov / 2, fov / 2, n_beams, device=self.device)   # (N,)
            # beam i is emitted at fraction time_frac[i] of the scan period before the scan timestamp
            self.time_frac = (fov / (2 * math.pi)) * (1.0 - torch.arange(n_beams, device=self.device) / (n_beams - 1))
        # (M6-S 2단계) 3D 빔 표: 빔마다 고도(`elevations`)와 방위·발사 시각. None(2D) = 위의 부채꼴 그대로, rays()는 지금 코드.
        # 비반복 무늬(`pattern`)는 프레임마다 다른 표: `advance_frame`이 같은 버퍼에 제자리로 써 넣음(컴파일된 rays가 그대로 읽음)
        self.elevations: Optional[torch.Tensor] = None
        self.pattern: Optional[PathPattern] = None
        self.per_frame = False
        self.frame_k = 0
        if table3d is not None:
            self.angles = table3d.az.to(self.device, torch.float32).clone()
            self.elevations = table3d.el.to(self.device, torch.float32).clone()
            self.time_frac = table3d.tf.to(self.device, torch.float32).clone()
            self.pattern = table3d.pattern
            self.per_frame = self.pattern is not None
        # (M6-S) triangulation range error (`LidarParams.noise_std_quad`); the simulator sets it when that is not 0
        self.noise_quad = False
        # (M6-S 2단계) 최소 거리 안쪽은 돌아오지 않음(`LidarParams.min_mode` "blind", 3D 센서의 사각). 꺼짐 = 지금처럼 붙임
        self.blind = False
        # (M6-S 2단계, 앱 표시용) 켜면 프레임마다 점 구름(세계 좌표, `last_points` (B, N, 3), `last_valid` (B, N))을 남김.
        # `frame_count` = 추적한 프레임 수(유지된 프레임은 안 셈): 앱이 새 프레임인지 앎
        self.keep_points = False
        self.last_points: Optional[torch.Tensor] = None
        self.last_valid: Optional[torch.Tensor] = None
        self.frame_count = 0
        # (M6-S) beams the car's own body blocks (`LidarParams.occlusion`): never return
        self.occl = None
        self._occlusion = tuple(occlusion or ())
        if occlusion:
            self.occl = self._occl_mask()
        self._rays = self.rays
        # `ray_prisms_hits` walks its prop slots in a Python loop of ~20 elementwise ops over
        # `(B, N, k_pad)`, and eagerly that is a kernel launch and a full round trip to memory for
        # every one of them: measured on an RTX 4060 Ti at B=256 x 1081 beams, 84.4 ms per call at
        # 52 slots, against a 53 ms step with no props at all. Inductor fuses the chain into one
        # kernel per slot and the same call takes 3.34 ms -- 25x. The per-track `+props` catalogue
        # never made this worth doing (three props, four slots); a procedural layout redrawn per env
        # is thirteen times that.
        #
        # Fused is not bit-for-bit: reassociated float32 arithmetic moves a range by up to 1.9 um
        # (mean 0.15 um) over 276 736 beams. Which beams *hit* is identical -- zero disagreements in
        # the hit mask at 16 and at 52 slots -- so no beam changes what it struck, only the last
        # digits of how far. That is four orders of magnitude below the 1 cm range noise the sensor
        # model adds anyway, but it is a change to the existing `+props` path and is written down
        # rather than called identical.
        #
        # With Triton on CUDA (`PROP_TRITON`), `_merge_props` calls `prop_triton.prism_hits_triton`
        # instead -- the eager function's bits, compiled or not -- and `_prisms` is the fallback.
        self._prisms = ray_prisms_hits
        if compile and self.device.type == "cuda":
            try:
                self._rays = torch.compile(self.rays, dynamic=False)
            except Exception:
                self._rays = self.rays
            try:
                self._prisms = torch.compile(ray_prisms_hits, dynamic=False)
            except Exception:
                self._prisms = ray_prisms_hits

    @property
    def angle_increment(self) -> float:
        return 2 * math.pi / self.n if self.full else self.fov / (self.n - 1)

    def _occl_mask(self) -> torch.Tensor:
        a_ = torch.remainder(self.angles + math.pi, 2 * math.pi) - math.pi
        m = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        for lo, hi in self._occlusion:
            m |= (a_ >= float(lo)) & (a_ <= float(hi))
        return m

    # ------------------------------------------------------------------ 3D 빔 표 (M6-S 2단계)
    def frame_table(self):
        """`learn.scan3d.sensor_beam_table`이 읽는 곳: 지금 스캔(마지막으로 추적한 프레임)의 빔 표 (az, el) [rad, 스캐너 좌표],
        각 (N,) -- 회전형은 고정, 비반복형은 이 프레임의 표(모든 차가 같은 프레임 번호). 2D 스캐너는 None.
        버퍼를 그대로 돌려줌(다음 프레임에서 제자리로 바뀜): 쓰는 쪽이 이 스텝 안에서 씀."""
        if self.elevations is None:
            return None
        return self.angles, self.elevations

    def advance_frame(self) -> None:
        """비반복 무늬의 다음 프레임 표를 버퍼에 써 넣음(시뮬이 새 프레임을 추적하기 직전에 부름). 고정 표면 아무것도 안 함"""
        if not self.per_frame:
            return
        self.frame_k += 1
        az, el, tf = self.pattern.table(self.frame_k)
        self.angles.copy_(az.to(self.device)); self.elevations.copy_(el.to(self.device)); self.time_frac.copy_(tf.to(self.device))
        if self.occl is not None:
            self.occl.copy_(self._occl_mask())

    def frame_state(self) -> int:
        return self.frame_k

    def set_frame_state(self, k: int) -> None:
        """`Simulator.warmup`이 되돌림: 프레임 번호 k의 표로"""
        if not self.per_frame or int(k) == self.frame_k:
            return
        self.frame_k = int(k) - 1
        self.advance_frame()

    # ------------------------------------------------------------------ ray casting
    def trace(self, origin: torch.Tensor, direction_h: torch.Tensor, k: torch.Tensor, range_max: torch.Tensor,
              tid: Optional[torch.Tensor] = None, duct_scale: Optional[torch.Tensor] = None,
              eid: Optional[torch.Tensor] = None):
        """origin (B,N,3), direction_h (B,N,2) unit horizontal, k (B,N) dz/ds, range_max (B,), tid (B,),
        duct_scale (B,) per-env multiplier on the hose diameter -> (ranges, types).
        eid (B,): env rows, for the per-env prop layouts (`TrackTensors.props_for`)."""
        tr = self.track
        if tid is None:
            tid = torch.zeros(origin.shape[0], dtype=torch.long, device=origin.device)
        if HAVE_TRITON and origin.is_cuda:
            r, typ = trace3d_triton(origin, direction_h, k, range_max, tr, tid, self.max_iters, duct_scale)
        else:
            r, typ = self._trace_torch(origin, direction_h, k, range_max, tid, duct_scale)
        # Props merge HERE, at the common return, not inside `_trace_torch`: on CUDA the call above
        # goes straight to the Triton kernel and never reaches it, so merging there would have given
        # the two backends different worlds.
        if getattr(tr, "has_props", False):
            r, typ = self._merge_props(origin, direction_h, k, range_max, tid, r, typ, eid)
        return r, typ

    def _merge_props(self, origin, direction_h, k, range_max, tid, r, typ, eid=None):
        """Nearest-hit merge of the finite prop sections, the way cars are merged below.

        Props report as HIT_TALL rather than a type of their own. A box in the lane is a static solid
        obstacle, which is exactly what that type already means, and adding a sixth value would
        change what every consumer of `typ` sees -- observation encodings included -- for a rebuild
        of how obstacles are *drawn*. The prop's finiteness is in its geometry, not in its label."""
        tr = self.track
        poses, pn, pd, z_lo, z_hi = tr.props_for(tid, eid)
        if (PROP_TRITON and k.is_cuda and pn.shape[2] > 0
                and all(t.dtype == torch.float32 for t in (origin, direction_h, k, poses, pn, pd, z_lo, z_hi))):
            # 69.6 ms of a 74 ms scan at 1024 envs in races of 4 with procedural props, eager
            # (training runs `compile=False`); the kernel, 0.29 ms, returns the eager function's bits.
            r_p, hit_p = prism_hits_triton(origin, direction_h, k, poses, pn, pd, z_lo, z_hi)
        else:
            r_p, hit_p = self._prisms(origin, direction_h, k, poses, pn, pd, z_lo, z_hi)
        closer = hit_p & (r_p < r) & (r_p <= range_max[:, None])
        return (torch.where(closer, r_p.to(r.dtype), r),
                torch.where(closer, torch.full_like(typ, HIT_TALL), typ))

    def _trace_torch(self, origin, direction_h, k, range_max, tid, duct_scale=None):
        tr = self.track
        tidN = tid[:, None].expand(k.shape)
        res = tr.t_res[tidN]; half, minstep = 0.5 * res, 0.25 * res; duct_h = tr.t_duct_h[tidN]
        if duct_scale is not None:
            duct_h = duct_h * duct_scale[:, None]
        ox, oy, oz = origin[..., 0], origin[..., 1], origin[..., 2]
        dx, dy = direction_h[..., 0], direction_h[..., 1]
        slen = torch.sqrt(1.0 + k * k)
        s_max = range_max[:, None] / slen
        desc = k < -1e-6
        s_ground = torch.where(desc & (oz > 0), -oz / torch.where(desc, k, -torch.ones_like(k)), torch.full_like(k, 1e9))
        s = torch.zeros_like(k); done = torch.zeros_like(k, dtype=torch.bool); typ = torch.zeros_like(k, dtype=torch.int32)
        # (M6-S 2단계) 높은 벽의 높이(트랙마다). 모든 트랙이 무한이면(기본) 이 분기는 없고 아래는 지금 코드 그대로
        wall = bool(getattr(tr, "has_wall_h", False))
        wall_h = tr.t_wall_h[tidN] if wall else None
        for it in range(self.max_iters):
            p = torch.stack([ox + dx * s, oy + dy * s], -1)
            z = oz + k * s
            d_duct, inside = tr.sample_edt(p, tidN, tr.edt_duct, with_inside=True)
            d_tall = tr.sample_edt(p, tidN, tr.edt_tall)
            d_duct = torch.where(inside, d_duct, torch.full_like(k, 1e9))
            if wall:
                above_w = z > wall_h
                d_tall = torch.where(above_w, torch.full_like(d_tall, 1e9), d_tall)
            above = z > duct_h
            d_eff = torch.where(above, d_tall, torch.minimum(d_duct, d_tall))
            hit = (d_eff <= half) & ~done
            hit_type = torch.where(above | (d_tall <= d_duct), 2, 1).to(torch.int32)
            step = (d_eff - half).clamp_min(minstep)
            s_desc = torch.where(desc, (z - duct_h) / torch.where(desc, -k, torch.ones_like(k)), torch.full_like(k, 1e9))
            step = torch.where(above, torch.minimum(step, s_desc.clamp_min(minstep)), step)
            if wall:     # 벽 위: 내려오면 벽 높이까지 한 번에, 아니면 끝까지(바닥 1e9와 헷갈리지 않게 s_max로)
                s_desc_w = torch.where(desc, (z - wall_h) / torch.where(desc, -k, torch.ones_like(k)), torch.full_like(k, 1e9))
                step = torch.where(above_w, torch.where(desc, torch.minimum(step, s_desc_w.clamp_min(minstep)),
                                                        (s_max - s).clamp_min(minstep)), step)
            s_next = s + step
            ground = ~done & ~hit & (s_next >= s_ground)
            far = ~done & ~hit & ~ground & (s_next >= s_max)
            typ = torch.where(hit, hit_type, typ); typ = torch.where(ground, torch.full_like(typ, 3), typ); typ = torch.where(far, torch.zeros_like(typ), typ)
            s_new = torch.where(hit, s, torch.where(ground, s_ground, torch.where(far, s_max, s_next)))
            s = torch.where(done, s, s_new)
            done = done | hit | ground | far
            # every iteration on the CPU, where reading the flag is free and the beams that are still
            # running are a shrinking minority. On CUDA the read is a device sync, so it stays coarse.
            if (done.all() if not done.is_cuda else (it % 8 == 7 and bool(done.all()))):
                break
        R = 0.5 * duct_h
        zh = oz + k * s
        w = torch.sqrt((R * R - (zh - R) ** 2).clamp_min(0.0))
        s = torch.where(typ == 1, s + (R - w), s)
        s = torch.minimum(s, s_max)
        typ = torch.where(done, typ, torch.zeros_like(typ))
        return s * slen, typ

    # ------------------------------------------------------------------ scan
    def rays(self, pose: torch.Tensor, att: torch.Tensor, P: Dict[str, torch.Tensor], per_beam: bool):
        """Build 3D rays. pose (B,N,3) or (B,3): x, y, yaw; att (B,N,2)/(B,2): roll, pitch.
        Returns origin (B,N,3), horizontal unit dir (B,N,2), slope k (B,N)."""
        B = pose.shape[0]
        if not per_beam:
            pose = pose[:, None, :].expand(B, self.n, 3); att = att[:, None, :].expand(B, self.n, 2)
        yaw = pose[..., 2]
        phi = att[..., 0] + P["mount_roll"][:, None]
        th = att[..., 1] + P["mount_pitch"][:, None]
        a = self.angles[None] + P["mount_yaw"][:, None]
        ca, sa = torch.cos(a), torch.sin(a)
        cph, sph, cth, sth = torch.cos(phi), torch.sin(phi), torch.cos(th), torch.sin(th)
        if self.elevations is None:
            # body-frame beam after Rx(roll) then Ry(pitch); ROS: +pitch = nose down, +roll = right side down
            bx = ca * cth + sa * sph * sth
            by = sa * cph
            bz = -ca * sth + sa * sph * cth
        else:
            # (M6-S 2단계) 3D: 몸체 빔 (cos e cos a, cos e sin a, sin e) -> Rx(롤) -> Ry(피치). e = 0이면 위 세 줄과 같은 식
            ce, se = torch.cos(self.elevations)[None], torch.sin(self.elevations)[None]
            x0, y0 = ce * ca, ce * sa
            y1 = y0 * cph - se * sph
            z1 = y0 * sph + se * cph
            bx = x0 * cth + z1 * sth
            by = y1
            bz = -x0 * sth + z1 * cth
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        wx = bx * cy - by * sy; wy = bx * sy + by * cy
        hn = torch.sqrt(wx * wx + wy * wy).clamp_min(1e-6)
        dh = torch.stack([wx / hn, wy / hn], -1)
        k = bz / hn
        mx, my, mz = P["mount_x"][:, None], P["mount_y"][:, None], P["mount_z"][:, None]
        t = my * sph + mz * cph
        ox_b = mx * cth + t * sth; oy_b = my * cph - mz * sph; oz_b = -mx * sth + t * cth
        origin = torch.stack([pose[..., 0] + ox_b * cy - oy_b * sy, pose[..., 1] + ox_b * sy + oy_b * cy, oz_b], -1)
        return origin, dh, k

    def scan(self, pose: torch.Tensor, pose_prev: Optional[torch.Tensor], P: Dict[str, torch.Tensor],
             motion_distortion: bool = True, noisy: bool = True, att: Optional[torch.Tensor] = None,
             att_prev: Optional[torch.Tensor] = None, tid: Optional[torch.Tensor] = None,
             compiled: bool = True, cars=None,
             eid: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """pose (B,3) base_link (x, y, yaw) at scan end time; pose_prev one scan period earlier;
        att (B,2) body roll/pitch (rad) at scan end, att_prev earlier. Returns
        cars: optional list of box sets [(boxes (B,C,3), dims (B,C,3), zrange (B,C,2), porosity (B,)), ...]
              = other cars (porous bodies) and their rear detection boxes (solid) in the scan.
        (ranges_noisy (B,N), ranges_true (B,N), hit_type (B,N) int32)."""
        B = pose.shape[0]
        if att is None:
            att = torch.zeros(B, 2, device=pose.device)
        if motion_distortion and pose_prev is not None:
            f = self.time_frac[None, :, None]                                  # (1,N,1)
            dyaw = torch.remainder(pose[:, 2] - pose_prev[:, 2] + math.pi, 2 * math.pi) - math.pi
            xy = pose[:, None, :2] - f * (pose[:, None, :2] - pose_prev[:, None, :2])
            yaw = pose[:, None, 2] - f[..., 0] * dyaw[:, None]
            pb = torch.cat([xy, yaw[..., None]], -1)
            ap = att_prev if att_prev is not None else att
            ab = att[:, None, :] - f * (att[:, None, :] - ap[:, None, :])
            origin, dh, k = self._rays(pb, ab, P, per_beam=True)
        else:
            # partial resets call this with varying batch sizes: use the eager path (no recompiles)
            origin, dh, k = (self._rays if compiled else self.rays)(pose, att, P, per_beam=False)
        return self._finish(origin, dh, k, P, noisy, tid, compiled, cars, eid, pose)

    def scan_beams(self, pb: torch.Tensor, ab: torch.Tensor, P: Dict[str, torch.Tensor], noisy: bool = True,
                   tid: Optional[torch.Tensor] = None, cars=None, eid: Optional[torch.Tensor] = None):
        """(M6-S, the scanner's own clock) beams already placed in time: pb (B,N,3) the pose each beam left from,
        ab (B,N,2) the body roll/pitch then -> what `scan` returns. Eager: it runs once per sensor frame."""
        origin, dh, k = self.rays(pb, ab, P, per_beam=True)
        return self._finish(origin, dh, k, P, noisy, tid, False, cars, eid, pb)

    def _finish(self, origin, dh, k, P, noisy, tid, compiled, cars, eid, pose):
        out = self._finish_scan(origin, dh, k, P, noisy, tid, compiled, cars, eid, pose)
        self.frame_count += 1
        if self.keep_points:                      # (M6-S 2단계) 앱 표시: 센서가 낸 거리로 세계 좌표 점(반환 없음은 빠짐)
            r = out[0].detach()
            rm = P["range_max"][:, None].to(r.dtype)
            s = r / torch.sqrt(1.0 + k * k)
            self.last_points = torch.stack([origin[..., 0] + dh[..., 0] * s, origin[..., 1] + dh[..., 1] * s,
                                            origin[..., 2] + k * s], -1).detach()
            self.last_valid = torch.isfinite(r) & (r > 0) & (r < rm - 1e-4) & (out[2] != HIT_NONE)
        return out

    def _finish_scan(self, origin, dh, k, P, noisy, tid, compiled, cars, eid, pose):
        B = pose.shape[0]
        rmax = P["range_max"]
        r_true, typ = self.trace(origin, dh, k, rmax, tid, P.get("duct_scale"), eid)
        car_poro = None
        if cars is not None:
            car_poro = torch.zeros_like(r_true)                   # per-beam porosity of whatever car part was hit
            for entry in cars:
                if entry[0] == "mesh":                                       # ("mesh", poses, scale, porosity)
                    _, poses_, scale_, poro = entry
                    r_car, hit_car = ray_slices_hits(origin, dh, k, poses_, scale_)
                else:
                    boxes, dims, zr, poro = entry
                    r_car, hit_car = ray_box_hits(origin, dh, k, boxes, dims, zr)
                closer = hit_car & (r_car < r_true)
                r_true = torch.where(closer, r_car, r_true)
                typ = torch.where(closer, torch.full_like(typ, HIT_CAR), typ)
                car_poro = torch.where(closer, poro[:, None].expand_as(car_poro), car_poro)
        if self.occl is not None:                 # (M6-S) the car's own body: nothing comes back from there
            o = self.occl[None, :]
            r_true = torch.where(o, rmax[:, None].to(r_true.dtype).expand_as(r_true), r_true)
            typ = torch.where(o, torch.zeros_like(typ), typ)
        if not noisy:
            return r_true, r_true, typ
        tid_ = torch.zeros(B, dtype=torch.long, device=pose.device) if tid is None else tid
        if compiled and self._post_fast is not self._post and car_poro is None:   # one CUDA graph for the whole post-processing (full batches only)
            try:
                r, r_true2, typ2 = self._post_fast(r_true, typ, origin, dh, k, tid_, P)
                return r.clone(), r_true2.clone(), typ2.clone()
            except Exception:
                self._post_fast = self._post                        # inductor/Triton failure: eager from now on
        return self._post(r_true, typ, origin, dh, k, tid_, P, car_poro)

    def _post(self, r_true, typ, origin, dh, k, tid, P, car_poro=None):
        """Noise, spikes, dropouts, incidence-dependent returns -> (ranges, ranges_true, types)."""
        B = r_true.shape[0]
        rm = P["range_max"][:, None]
        if self.noise_quad:                       # (M6-S) triangulation: + noise_std_quad * r^2
            r = r_true + torch.randn_like(r_true) * (P["noise_std"][:, None] + P["noise_std_rel"][:, None] * r_true
                                                     + P["noise_std_quad"][:, None] * r_true * r_true)
        else:
            r = r_true + torch.randn_like(r_true) * (P["noise_std"][:, None] + P["noise_std_rel"][:, None] * r_true)
        u = torch.rand_like(r)
        spike = u < P["spike_prob"][:, None]
        r = torch.where(spike, torch.rand_like(r) * rm, r)
        u = torch.rand_like(r)
        no_return = (u < P["dropout_prob"][:, None]) | (typ == HIT_NONE) | (r_true >= rm - 1e-4)
        if "floor_dropout" in P:
            theta = torch.atan(k.abs())
            p_floor = P["floor_dropout"][:, None] * (1.0 - theta / P["floor_graze"][:, None]).clamp(0.0, 1.0)
            tid_ = torch.zeros(B, dtype=torch.long, device=r.device) if tid is None else tid
            hit_xy = origin[..., :2] + dh * (r_true / torch.sqrt(1.0 + k * k))[..., None]
            nrm = self.track.edt_gradient(hit_xy, tid_[:, None].expand(k.shape), self.track.edt_duct)
            cos_inc = (nrm * dh).sum(-1).abs()
            p_duct = P["duct_graze_dropout"][:, None] * (1.0 - cos_inc / P["duct_graze_cos"][:, None]).clamp(0.0, 1.0)
            u2 = torch.rand_like(r)
            no_return = no_return | ((typ == HIT_GROUND) & (u2 < p_floor)) | ((typ == HIT_DUCT) & (u2 < p_duct))
        if car_poro is not None:
            no_return = no_return | ((typ == HIT_CAR) & (torch.rand_like(r) < car_poro))
        if self.blind:                            # (M6-S 2단계) 3D 센서의 사각: 참 거리가 최소 거리 안이면 안 나옴
            no_return = no_return | (r_true < P["range_min"][:, None])
        r = r.clamp_min(P["range_min"][:, None])
        r = torch.where(no_return, P["dropout_value"][:, None].expand_as(r), r)
        return r, r_true, typ
